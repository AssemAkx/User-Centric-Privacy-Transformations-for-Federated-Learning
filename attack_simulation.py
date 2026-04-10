import os
import json
import copy
from collections import OrderedDict
from typing import List, Tuple, Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from tqdm import tqdm

# =============================================================================
# 1. Setup and Configuration
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on {DEVICE}")

IMAGES_ROOT = os.path.abspath("./bdd100k_images_100k")
PARSED_LABELS_DIR = os.path.abspath("./parsed_labels")
ATTRIBUTE_TO_CLASSIFY = "weather"
WEATHER_MAP = {"clear": 0, "cloudy": 1, "foggy": 2, "overcast": 3, "partly cloudy": 4, "rainy": 5, "snowy": 6, "undefined": 7}
NUM_CLASSES = len(WEATHER_MAP)

# --- Privacy Configuration ---
CLIENT_PROFILE = ["person", "car"] 
CATEGORY_EPSILONS = {"car": 8.776, "person": 9.084}
DELTA = 1e-5
DELTA_F_CONCEPTUAL = 255

def get_z_for_epsilon(epsilon):
    if epsilon == float('inf'): return 0.0
    sigma_conceptual = (np.sqrt(2 * np.log(1.25 / DELTA)) * DELTA_F_CONCEPTUAL) / epsilon
    return sigma_conceptual / DELTA_F_CONCEPTUAL

# =============================================================================
# 2. Model and Helper Functions
# =============================================================================

class LeNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.adaptive_pool(x)
        x = x.view(-1, 16 * 5 * 5)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def get_model() -> nn.Module:
    return LeNet().to(DEVICE)

def get_image_and_annotations(image_name: str, all_annotations: List[Dict]):
    image_annotation = next((ann for ann in all_annotations if ann["name"] == image_name.replace('.jpg', '')), None)
    if not image_annotation: raise ValueError(f"Could not find annotations for image: {image_name}")
    
    if not image_name.endswith('.jpg'):
        image_name += '.jpg'

    img_path = os.path.join(IMAGES_ROOT, "100k", "val", image_name)
    try:
        image = Image.open(img_path).convert("RGB")
    except FileNotFoundError:
        img_path = os.path.join(IMAGES_ROOT, "100k", "train", image_name)
        image = Image.open(img_path).convert("RGB")
    return image, image_annotation

def apply_privacy_transformation(image_tensor: torch.Tensor, annotations: List[Dict], profile: List[str]):
    """Applies object-centric privacy noise."""
    transformed_image = image_tensor.clone()
    sensitivity = 1.0
    for obj in annotations:
        category = obj.get('category')
        if category in profile:
            epsilon = CATEGORY_EPSILONS.get(category, 9.0)
            z = get_z_for_epsilon(epsilon)
            sigma = sensitivity * z
            box = obj.get('box2d')
            if not box: continue
            x1, y1, x2, y2 = int(box['x1']), int(box['y1']), int(box['x2']), int(box['y2'])
            h, w = image_tensor.shape[2], image_tensor.shape[3]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x1 >= x2 or y1 >= y2: continue
            region = transformed_image[:, :, y1:y2, x1:x2]
            noise = torch.randn_like(region) * sigma
            noisy_region = region + noise
            transformed_image[:, :, y1:y2, x1:x2] = torch.clamp(noisy_region, 0, 1)
    return transformed_image

# =============================================================================
# 3. DLG Attack
# =============================================================================

def dlg_attack(original_gradient, original_label, model, original_image_shape):
    dummy_image = torch.randn(original_image_shape).to(DEVICE).requires_grad_(True)
    optimizer = torch.optim.Adam([dummy_image], lr=0.1)
    criterion = nn.CrossEntropyLoss()

    for it in tqdm(range(1500), desc="DLG Attack Progress"): 
        optimizer.zero_grad()
        dummy_model = copy.deepcopy(model)
        dummy_output = dummy_model(dummy_image)
        dummy_loss = criterion(dummy_output, original_label)
        dummy_gradient = torch.autograd.grad(dummy_loss, dummy_model.parameters(), create_graph=True)
        
        grad_diff = 0
        for gx, gy in zip(dummy_gradient, original_gradient):
            grad_diff += ((gx - gy) ** 2).sum()
        
        grad_diff.backward()
        optimizer.step()
            
    return dummy_image.detach().clone()

# =============================================================================
# 4. Main Experiment
# =============================================================================

if __name__ == "__main__":
    # --- Setup ---
    SAMPLE_IMAGE_NAME = "b1c9c847-3bda4659.jpg"
    val_annotations_path = os.path.join(PARSED_LABELS_DIR, "val_annotations.json")
    with open(val_annotations_path) as f:
        all_annotations = json.load(f)
    
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    
    # --- Get Ground Truth Data ---
    gt_pil_image, gt_annotation = get_image_and_annotations(SAMPLE_IMAGE_NAME, all_annotations)
    ground_truth_image = transform(gt_pil_image).unsqueeze(0).to(DEVICE)
    ground_truth_label = torch.tensor([WEATHER_MAP[gt_annotation['attributes'][ATTRIBUTE_TO_CLASSIFY]]]).to(DEVICE)

    # --- Pre-train a model to simulate a realistic attack scenario ---
    print("Pre-training a model for the attack...")
    pretrain_model = get_model()
    
    # --- MODIFIED: Increased pre-train data to 10,000 samples ---
    pretrain_indices = np.random.choice(len(all_annotations), 10000, replace=False) 
    pretrain_subset = [all_annotations[i] for i in pretrain_indices]
    
    class SimpleDataset(Dataset):
        def __init__(self, annotations, transform):
            self.annotations = annotations
            self.transform = transform
        def __len__(self):
            return len(self.annotations)
        def __getitem__(self, idx):
            ann = self.annotations[idx]
            img, _ = get_image_and_annotations(ann['name'], all_annotations)
            lbl = torch.tensor(WEATHER_MAP[ann['attributes'][ATTRIBUTE_TO_CLASSIFY]])
            return self.transform(img), lbl

    pretrain_loader = DataLoader(SimpleDataset(pretrain_subset, transform), batch_size=32, shuffle=True)
    
    optimizer = optim.Adam(pretrain_model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    pretrain_model.train()
    for epoch in range(10): # Increased pre-training epochs
        for imgs, lbls in tqdm(pretrain_loader, desc=f"Pre-training Epoch {epoch+1}"):
            optimizer.zero_grad()
            outputs = pretrain_model(imgs.to(DEVICE))
            loss = criterion(outputs, lbls.to(DEVICE))
            loss.backward()
            optimizer.step()
    print("Pre-training finished.")


    # --- Scenario 1: No Defense ---
    print("\n--- Running Attack with NO DEFENSE ---")
    model_no_defense = copy.deepcopy(pretrain_model)
    output = model_no_defense(ground_truth_image)
    loss = nn.CrossEntropyLoss()(output, ground_truth_label)
    gradient_no_defense = [grad.detach().clone() for grad in torch.autograd.grad(loss, model_no_defense.parameters())]
    reconstructed_no_defense = dlg_attack(gradient_no_defense, ground_truth_label, model_no_defense, ground_truth_image.shape)
    
    # --- Scenario 2: With Proposed Privacy Defense ---
    print("\n--- Running Attack WITH PROPOSED PRIVACY DEFENSE ---")
    model_with_defense = copy.deepcopy(pretrain_model)
    # Apply the defense to the input image
    defended_image = apply_privacy_transformation(ground_truth_image, gt_annotation['labels'], CLIENT_PROFILE)
    output_defended = model_with_defense(defended_image)
    loss_defended = nn.CrossEntropyLoss()(output_defended, ground_truth_label)
    gradient_with_defense = [grad.detach().clone() for grad in torch.autograd.grad(loss_defended, model_with_defense.parameters())]
    reconstructed_with_defense = dlg_attack(gradient_with_defense, ground_truth_label, model_with_defense, ground_truth_image.shape)

    # --- Visualization ---
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    to_pil = transforms.ToPILImage()

    axs[0].imshow(to_pil(ground_truth_image.cpu().squeeze(0)))
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(to_pil(reconstructed_no_defense.cpu().squeeze(0)))
    axs[1].set_title("Reconstructed (No Defense)")
    axs[1].axis("off")

    axs[2].imshow(to_pil(reconstructed_with_defense.cpu().squeeze(0)))
    axs[2].set_title("Reconstructed (Proposed Method)")
    axs[2].axis("off")

    plt.tight_layout()
    output_filename = "dlg_bdd100k_defense_results.png"
    plt.savefig(output_filename, dpi=300)
    print(f"\nAttack visualization saved to {output_filename}")
