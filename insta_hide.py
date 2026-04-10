import os
import json
import time # --- NEW: Import the time library ---
from collections import OrderedDict
from typing import List, Tuple, Dict, Optional
import warnings
import numpy as np
# --- Suppress specific Flower DeprecationWarning ---
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset, random_split, Subset
from PIL import Image

import flwr as fl
from flwr.common import Metrics, FitRes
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

# --- InstaHide Configuration ---
mixing_loader = None

def instahide_defense(private_images: torch.Tensor, k: int = 4):
    """Applies the InstaHide defense by mixing private images with public ones."""
    if mixing_loader is None: return private_images
    
    try:
        mixing_images, _ = next(iter(mixing_loader))
    except StopIteration:
        return private_images # Not enough mixing images

    mixing_images = mixing_images.to(private_images.device)
    if mixing_images.size(0) < k: return private_images

    mixed_images = torch.zeros_like(private_images)
    for i in range(private_images.size(0)):
        indices = np.random.choice(mixing_images.size(0), k, replace=False)
        mix_imgs = mixing_images[indices]
        collage = torch.cat([private_images[i].unsqueeze(0), mix_imgs], dim=0)
        alpha = torch.rand(k + 1, 1, 1, 1, device=collage.device)
        alpha /= alpha.sum()
        signs = torch.bernoulli(torch.ones(k + 1, 1, 1, 1, device=collage.device) * 0.5) * 2 - 1
        mixed_image = (collage * alpha * signs).sum(dim=0)
        mixed_images[i] = mixed_image
    return torch.clamp(mixed_images, 0, 1)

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
    def __len__(self) -> int: return len(self.annotations)
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        annotation = self.annotations[idx]
        img_name = annotation["name"]
        if not img_name.endswith('.jpg'): img_name += '.jpg'
        label_str = annotation["attributes"][self.attribute_key]
        label = self.label_map.get(label_str, self.label_map["undefined"])
        img_path = os.path.join(self.image_dir, img_name)
        try:
            image = Image.open(img_path).convert("RGB")
        except FileNotFoundError:
            return torch.zeros((3, 224, 224)), -1
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label)

def get_model() -> nn.Module:
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)

def train_instahide(net: nn.Module, trainloader: DataLoader, epochs: int):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters())
    net.train()
    for _ in range(epochs):
        for images, labels in trainloader:
            valid_idx = labels != -1
            if not any(valid_idx): continue
            images, labels = images[valid_idx], labels[valid_idx]
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            images = instahide_defense(images)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

def test(net: nn.Module, testloader: DataLoader) -> Tuple[float, float]:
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
    if len(testloader) == 0 or total == 0: return 0.0, 0.0
    loss /= len(testloader)
    accuracy = correct / total
    return loss, accuracy

# =============================================================================
# 2. Federated Learning with Flower
# =============================================================================
def load_datasets(num_clients: int) -> Tuple[List[DataLoader], List[DataLoader], DataLoader]:
    global mixing_loader
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    train_annotations = load_parsed_annotations(os.path.join(PARSED_LABELS_DIR, "train_annotations.json"))
    val_annotations = load_parsed_annotations(os.path.join(PARSED_LABELS_DIR, "val_annotations.json"))
    train_dataset = BDDSceneDataset(os.path.join(IMAGES_ROOT, "100k", "train"), train_annotations, WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform)
    test_dataset = BDDSceneDataset(os.path.join(IMAGES_ROOT, "100k", "val"), val_annotations, WEATHER_MAP, ATTRIBUTE_TO_CLASSIFY, transform=transform)
    
    mixing_data_indices = np.random.choice(len(train_dataset), 5000, replace=False)
    mixing_dataset = Subset(train_dataset, mixing_data_indices)
    mixing_loader = DataLoader(mixing_dataset, batch_size=4, shuffle=True, num_workers=0)
    
    partition_size = len(train_dataset) // num_clients
    lengths = [partition_size] * num_clients
    datasets = random_split(train_dataset, lengths, torch.Generator().manual_seed(42))
    
    trainloaders, valloaders = [], []
    for ds in datasets:
        len_val = len(ds) // 10
        len_train = len(ds) - len_val
        ds_train, ds_val = random_split(ds, [len_train, len_val], torch.Generator().manual_seed(42))
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE))
    
    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    return trainloaders, valloaders, testloader

trainloaders, valloaders, testloader = load_datasets(NUM_CLIENTS)

def get_parameters(net: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_parameters(net: nn.Module, parameters: List[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, net, trainloader, valloader):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
    def get_parameters(self, config): return get_parameters(self.net)
    def fit(self, parameters, config):
        set_parameters(self.net, parameters)
        train_instahide(self.net, self.trainloader, epochs=1)
        return get_parameters(self.net), len(self.trainloader.dataset), {}
    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, accuracy = test(self.net, self.valloader)
        return loss, len(self.valloader.dataset), {"accuracy": accuracy}

def client_fn(cid: str) -> FlowerClient:
    net = get_model()
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(net, trainloader, valloader)

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}

class FedAvgWithLogging(FedAvg):
    # ... (This class is for detailed logging, can be simplified for just timing)
    pass 

if __name__ == "__main__":
    strategy = FedAvg(evaluate_metrics_aggregation_fn=weighted_average)
    client_resources = {"num_gpus": 1.0} if DEVICE.type == "cuda" else None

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
    
    results_filename = f"fl_results_instahide_{NUM_CLIENTS}cl.json"
    with open(results_filename, "w") as f:
        json.dump(final_results, f, indent=4)
        
    print(f"Results, including run time of {duration_seconds:.2f} seconds, saved to {results_filename}")
