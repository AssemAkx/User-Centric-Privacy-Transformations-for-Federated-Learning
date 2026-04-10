import os
import json
import time # --- NEW: Import the time library ---
from collections import OrderedDict
from typing import List, Tuple, Dict, Optional
import warnings

# --- Suppress specific Flower DeprecationWarning ---
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset, random_split
from PIL import Image

import flwr as fl
from flwr.common import Metrics, FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

# =============================================================================
# 1. Regular PyTorch pipeline
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {DEVICE} using Pytorch {torch.__version__} and Flower {fl.__version__}")

NUM_CLIENTS = 50
BATCH_SIZE = 32
IMAGES_ROOT = os.path.abspath("./bdd100k_images_100k")
PARSED_LABELS_DIR = os.path.abspath("./parsed_labels")
ATTRIBUTE_TO_CLASSIFY = "weather"
WEATHER_MAP = {
    "clear": 0, "cloudy": 1, "foggy": 2, "overcast": 3,
    "partly cloudy": 4, "rainy": 5, "snowy": 6, "undefined": 7,
}
NUM_CLASSES = len(WEATHER_MAP)
CLASS_NAMES = {v: k for k, v in WEATHER_MAP.items()}

# =============================================================================
# 2. PROPOSED METHOD: Object-Centric Privacy Configuration
# =============================================================================

base_profiles = {
    "0": [], "1": ["person", "rider"], "2": ["car"],
    "3": ["traffic sign", "traffic light"], "4": ["truck", "bus", "train"],
    "5": ["person", "rider", "bike", "motor"], "6": ["car", "truck"],
    "7": ["person"], "8": ["traffic sign"], "9": ["car", "person"],
}
CLIENT_PROFILES = {str(i): base_profiles[str(i % 10)] for i in range(NUM_CLIENTS)}

CATEGORY_EPSILONS = {
    "car": 8.776, "traffic sign": 9.008, "traffic light": 8.627,
    "person": 9.084, "truck": 8.574, "bus": 8.731, "bike": 9.159,
    "rider": 9.148, "motor": 9.076, "train": 9.344,
}
DELTA = 1e-5
DELTA_F_CONCEPTUAL = 255

def get_z_for_epsilon(epsilon):
    if epsilon == float('inf'): return 0.0
    sigma_conceptual = (np.sqrt(2 * np.log(1.25 / DELTA)) * DELTA_F_CONCEPTUAL) / epsilon
    return sigma_conceptual / DELTA_F_CONCEPTUAL

def apply_privacy_transformation(images: torch.Tensor, annotations: List[List[Dict]], client_profile: List[str]):
    transformed_images = images.clone()
    sensitivity_implementation = 1.0
    for i in range(images.size(0)):
        for obj in annotations[i]:
            category = obj['category']
            if category in client_profile:
                epsilon = CATEGORY_EPSILONS.get(category)
                if epsilon is None: continue
                z = get_z_for_epsilon(epsilon)
                sigma = sensitivity_implementation * z
                box = obj['box2d']
                x1, y1, x2, y2 = int(box['x1']), int(box['y1']), int(box['x2']), int(box['y2'])
                h, w = images[i].shape[1], images[i].shape[2]
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x1 >= x2 or y1 >= y2: continue
                region = transformed_images[i][:, y1:y2, x1:x2]
                noise = torch.randn_like(region) * sigma
                noisy_region = region + noise
                transformed_images[i][:, y1:y2, x1:x2] = torch.clamp(noisy_region, 0, 1)
    return transformed_images

# =============================================================================
# 3. PyTorch and Flower Code
# =============================================================================
def load_parsed_annotations(path: str) -> List[Dict]:
    with open(path) as f:
        return json.load(f)

class BDDSceneDataset(Dataset):
    def __init__(self, image_dir: str, annotations: List[Dict], label_map: Dict, attribute_key: str, transform=None):
        self.image_dir = image_dir
        self.annotations = annotations
        self.label_map = label_map
        self.attribute_key = attribute_key
        self.transform = transform
    def __len__(self) -> int:
        return len(self.annotations)
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, List[Dict]]:
        annotation = self.annotations[idx]
        img_name = annotation["name"]
        if not img_name.endswith('.jpg'): img_name += '.jpg'
        label_str = annotation["attributes"][self.attribute_key]
        label = self.label_map.get(label_str, self.label_map["undefined"])
        object_annotations = annotation.get("labels", [])
        
        # Try both train and val paths for robustness
        img_path = os.path.join(IMAGES_ROOT, "100k", "train", img_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            img_path = os.path.join(IMAGES_ROOT, "100k", "val", img_name)
            try:
                image = Image.open(img_path).convert("RGB")
            except FileNotFoundError:
                return torch.zeros((3, 224, 224)), -1, []

        original_size = image.size
        if self.transform: image = self.transform(image)
        
        scaled_annotations = []
        if self.transform:
            new_size = image.shape[1:]
            for obj in object_annotations:
                if 'box2d' in obj:
                    box = obj['box2d']
                    x_scale, y_scale = new_size[1] / original_size[0], new_size[0] / original_size[1]
                    scaled_box = {'x1': box['x1'] * x_scale, 'y1': box['y1'] * y_scale, 'x2': box['x2'] * x_scale, 'y2': box['y2'] * y_scale}
                    scaled_annotations.append({'category': obj['category'], 'box2d': scaled_box})
        return image, torch.tensor(label), scaled_annotations

def get_model() -> nn.Module:
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)

def train(net: nn.Module, trainloader: DataLoader, epochs: int, client_profile: List[str]):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters())
    net.train()
    for _ in range(epochs):
        for images, labels, annotations in trainloader:
            images = apply_privacy_transformation(images, annotations, client_profile)
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

def test(net: nn.Module, testloader: DataLoader) -> Tuple[float, float, Dict]:
    criterion = nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    net.eval()
    with torch.no_grad():
        for images, labels, _ in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    if len(testloader) == 0 or total == 0: return 0.0, 0.0, {}
    loss /= len(testloader)
    accuracy = correct / total
    return loss, accuracy, {}

def collate_fn(batch):
    images = torch.stack([item[0] for item in batch if item[1] != -1])
    labels = torch.tensor([item[1] for item in batch if item[1] != -1])
    annotations = [item[2] for item in batch if item[1] != -1]
    return images, labels, annotations

def load_datasets() -> Tuple[List[DataLoader], List[DataLoader], DataLoader]:
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    train_annotations = load_parsed_annotations(os.path.join(PARSED_LABELS_DIR, "train_annotations.json"))
    val_annotations = load_parsed_annotations(os.path.join(PARSED_LABELS_DIR, "val_annotations.json"))
    
    train_dataset = BDDSceneDataset(os.path.join(IMAGES_ROOT, "100k", "train"), train_annotations, WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform)
    test_dataset = BDDSceneDataset(os.path.join(IMAGES_ROOT, "100k", "val"), val_annotations, WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform)
    
    partition_size = len(train_dataset) // NUM_CLIENTS
    lengths = [partition_size] * NUM_CLIENTS
    datasets = random_split(train_dataset, lengths, torch.Generator().manual_seed(42))
    
    trainloaders, valloaders = [], []
    for ds in datasets:
        len_val = len(ds) // 10
        len_train = len(ds) - len_val
        ds_train, ds_val = random_split(ds, [len_train, len_val], torch.Generator().manual_seed(42))
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE, collate_fn=collate_fn))
    
    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    return trainloaders, valloaders, testloader

trainloaders, valloaders, testloader = load_datasets()

def get_parameters(net: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_parameters(net: nn.Module, parameters: List[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, net, trainloader, valloader, client_profile):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.client_profile = client_profile
    def get_parameters(self, config): return get_parameters(self.net)
    def fit(self, parameters, config):
        set_parameters(self.net, parameters)
        train(self.net, self.trainloader, epochs=1, client_profile=self.client_profile)
        return get_parameters(self.net), len(self.trainloader.dataset), {}
    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, accuracy, _ = test(self.net, self.valloader)
        return loss, len(self.valloader.dataset), {"accuracy": accuracy}

def client_fn(cid: str) -> FlowerClient:
    net = get_model()
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    profile = CLIENT_PROFILES[cid]
    return FlowerClient(net, trainloader, valloader, profile)

class FedAvgWithLogging(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = {"global_accuracy": [], "client_accuracies": {}}
    def aggregate_evaluate(self, server_round, results, failures):
        if not results: return None, {}
        for client_proxy, evaluate_res in results:
            cid, accuracy = client_proxy.cid, evaluate_res.metrics['accuracy']
            if cid not in self.history["client_accuracies"]:
                self.history["client_accuracies"][cid] = []
            self.history["client_accuracies"][cid].append(accuracy)
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)
        if aggregated_metrics:
            global_accuracy = aggregated_metrics['accuracy']
            self.history["global_accuracy"].append((server_round, global_accuracy))
        return aggregated_loss, aggregated_metrics

if __name__ == "__main__":
    strategy = FedAvg(evaluate_metrics_aggregation_fn=lambda metrics: {"accuracy": sum([num_examples * m["accuracy"] for num_examples, m in metrics]) / sum([num_examples for num_examples, _ in metrics])})
    
    client_resources = {"num_gpus": 0.25} if DEVICE.type == "cuda" else None

    # --- NEW: Start the timer ---
    start_time = time.time()
    
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=50),
        strategy=strategy,
        client_resources=client_resources,
    )
    
    # --- NEW: Stop the timer and calculate duration ---
    end_time = time.time()
    duration_seconds = end_time - start_time
    
    print("Simulation finished. Saving results...")
    final_results = {
        "run_duration_seconds": duration_seconds, # --- NEW: Added duration ---
        "loss_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
    }
    
    results_filename = f"fl_results_{NUM_CLIENTS}_clients_privacy.json"
    with open(results_filename, "w") as f:
        json.dump(final_results, f, indent=4)
    print(f"Results, including run time of {duration_seconds:.2f} seconds, saved to {results_filename}")