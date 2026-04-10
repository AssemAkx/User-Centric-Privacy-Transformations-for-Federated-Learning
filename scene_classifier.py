import os
import json
from collections import OrderedDict
from typing import List, Tuple, Dict

import matplotlib
matplotlib.use('Agg') # Use a non-interactive backend for server-side plotting
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from PIL import Image

# =============================================================================
# 1. Centralized PyTorch pipeline
# =============================================================================

# Check for GPU availability
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {DEVICE} using Pytorch {torch.__version__}")

# Configuration
BATCH_SIZE = 64
EPOCHS = 10
# --- Use absolute paths for robustness ---
# --- CORRECTED PATHS TO MATCH YOUR EXACT FOLDER STRUCTURE ---
IMAGES_ROOT = os.path.abspath("./bdd100k_images_100k")
PARSED_LABELS_DIR = os.path.abspath("./parsed_labels") # Corrected to be a top-level directory

# We'll focus on the 'weather' attribute for scene classification
ATTRIBUTE_TO_CLASSIFY = "weather"

# Define the mapping from weather labels to integers
WEATHER_MAP = {
    "clear": 0, "cloudy": 1, "foggy": 2, "overcast": 3,
    "partly cloudy": 4, "rainy": 5, "snowy": 6, "undefined": 7,
}
NUM_CLASSES = len(WEATHER_MAP)


def load_parsed_annotations(path: str) -> List[Dict]:
    """Loads the pre-parsed, simplified annotation files."""
    with open(path) as f:
        annotations = json.load(f)
    return annotations


class BDDSceneDataset(Dataset):
    """Custom PyTorch Dataset for BDD100K scene classification."""
    def __init__(self, image_dir: str, annotations: List[Dict], label_map: Dict, attribute_key: str, transform=None):
        self.image_dir = image_dir
        self.annotations = annotations
        self.label_map = label_map
        self.attribute_key = attribute_key
        self.transform = transform

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        annotation = self.annotations[idx]
        img_name = annotation["name"]

        if not img_name.endswith('.jpg'):
            img_name += '.jpg'

        label_str = annotation["attributes"][self.attribute_key]
        label = self.label_map.get(label_str, self.label_map["undefined"])
        img_path = os.path.join(self.image_dir, img_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            print(f"ERROR: Could not find image at {img_path}")
            return torch.zeros((3, 224, 224)), -1
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label)


def get_model() -> nn.Module:
    """Returns a pre-trained ResNet18 model."""
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
    return model.to(DEVICE)


def train_one_epoch(net: nn.Module, trainloader: DataLoader) -> Tuple[float, float]:
    """Train the network for one epoch."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001)
    net.train()
    correct, total, epoch_loss = 0, 0, 0.0
    for images, labels in trainloader:
        valid_idx = labels != -1
        if not any(valid_idx): continue
        images, labels = images[valid_idx].to(DEVICE), labels[valid_idx].to(DEVICE)

        optimizer.zero_grad()
        outputs = net(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        total += labels.size(0)
        correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()

    if len(trainloader) == 0 or total == 0:
        return 0.0, 0.0

    epoch_loss /= len(trainloader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def test(net: nn.Module, testloader: DataLoader) -> Tuple[float, float]:
    """Evaluate the network on the test set."""
    criterion = nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    net.eval()
    with torch.no_grad():
        for images, labels in testloader:
            valid_idx = labels != -1
            if not any(valid_idx): continue
            images, labels = images[valid_idx].to(DEVICE), labels[valid_idx].to(DEVICE)

            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if len(testloader) == 0 or total == 0:
        return 0.0, 0.0

    loss /= len(testloader)
    accuracy = correct / total
    return loss, accuracy


def load_centralized_dataset() -> Tuple[DataLoader, DataLoader]:
    """Creates dataloaders for centralized training."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_annotations_path = os.path.join(PARSED_LABELS_DIR, "train_annotations.json")
    val_annotations_path = os.path.join(PARSED_LABELS_DIR, "val_annotations.json")

    if not os.path.exists(train_annotations_path) or not os.path.exists(val_annotations_path):
        raise FileNotFoundError("Parsed annotation files not found. Please run the parsing script first.")

    train_annotations = load_parsed_annotations(train_annotations_path)
    val_annotations = load_parsed_annotations(val_annotations_path)

    train_dataset = BDDSceneDataset(
        os.path.join(IMAGES_ROOT, "100k", "train"), train_annotations,
        WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform
    )
    test_dataset = BDDSceneDataset(
        os.path.join(IMAGES_ROOT, "100k", "val"), val_annotations,
        WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform
    )

    trainloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    return trainloader, testloader


def plot_history(train_history: List, val_history: List, title: str, filename: str):
    """Plots the training and validation history and saves it to a file."""
    plt.figure()
    plt.plot(train_history, label=f"Training {title}")
    plt.plot(val_history, label=f"Validation {title}")
    plt.title(f"Centralized Training - {title} over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename) # Save the plot to a file
    plt.close() # Close the figure to free up memory
    print(f"Plot saved to {filename}")


if __name__ == "__main__":
    print("Loading centralized dataset...")
    trainloader, testloader = load_centralized_dataset()

    print("Initializing model...")
    net = get_model()

    print(f"Starting centralized training for {EPOCHS} epochs...")
    train_loss_history, train_acc_history = [], []
    val_loss_history, val_acc_history = [], []

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(net, trainloader)
        val_loss, val_acc = test(net, testloader)

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.3f}, Train Acc: {train_acc:.3f} | Val Loss: {val_loss:.3f}, Val Acc: {val_acc:.3f}")

        train_loss_history.append(train_loss)
        train_acc_history.append(train_acc)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)

    print("\nFinished centralized training.")

    # Final evaluation on the test set
    final_loss, final_accuracy = test(net, testloader)
    print(f"\n--- Centralized Baseline Performance ---")
    print(f"Final Test Loss: {final_loss:.4f}")
    print(f"Final Test Accuracy: {final_accuracy:.4f}")
    print(f"------------------------------------")

    # Save plotting results to files instead of showing them
    plot_history(train_loss_history, val_loss_history, "Loss", "centralized_loss.png")
    plot_history(train_acc_history, val_acc_history, "Accuracy", "centralized_accuracy.png")
