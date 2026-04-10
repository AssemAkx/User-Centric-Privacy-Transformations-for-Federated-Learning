import os
import json
from collections import OrderedDict
from typing import List, Tuple, Dict, Optional
import warnings

# --- NEW: Suppress specific Flower DeprecationWarning ---
# This will hide the warnings about the client_fn signature
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")


import matplotlib
matplotlib.use('Agg') # Use a non-interactive backend for server-side plotting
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

# Check for GPU availability
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"Training on {DEVICE} using Pytorch {torch.__version__} and Flower {fl.__version__}"
)

# Configuration
NUM_CLIENTS = 100
BATCH_SIZE = 32
# --- Use absolute paths for simulation robustness ---
IMAGES_ROOT = os.path.abspath("./bdd100k_images_100k")
PARSED_LABELS_DIR = os.path.abspath("./parsed_labels") # Corrected to be a top-level directory

ATTRIBUTE_TO_CLASSIFY = "weather"
WEATHER_MAP = {
    "clear": 0, "cloudy": 1, "foggy": 2, "overcast": 3,
    "partly cloudy": 4, "rainy": 5, "snowy": 6, "undefined": 7,
}
NUM_CLASSES = len(WEATHER_MAP)
# Create a reverse map for printing class names
CLASS_NAMES = {v: k for k, v in WEATHER_MAP.items()}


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


def train(net: nn.Module, trainloader: DataLoader, epochs: int):
    """Train the network on the training set."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters())
    net.train()
    for epoch in range(epochs):
        for images, labels in trainloader:
            valid_idx = labels != -1
            if not any(valid_idx): continue
            images, labels = images[valid_idx].to(DEVICE), labels[valid_idx].to(DEVICE)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()


def test(net: nn.Module, testloader: DataLoader) -> Tuple[float, float, Dict]:
    """Evaluate the network and return per-class accuracy."""
    criterion = nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    
    class_correct = list(0. for i in range(NUM_CLASSES))
    class_total = list(0. for i in range(NUM_CLASSES))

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

            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    if len(testloader) == 0: return 0.0, 0.0, {}
    
    loss /= len(testloader)
    accuracy = correct / total
    
    per_class_accuracy = {}
    for i in range(NUM_CLASSES):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            per_class_accuracy[CLASS_NAMES[i]] = acc
        else:
            per_class_accuracy[CLASS_NAMES[i]] = 0.0

    return loss, accuracy, per_class_accuracy


# =============================================================================
# 2. Federated Learning with Flower
# =============================================================================

def load_datasets() -> Tuple[List[DataLoader], List[DataLoader], DataLoader]:
    """Creates the dataloaders for federated learning."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_annotations_path = os.path.join(PARSED_LABELS_DIR, "train_annotations.json")
    val_annotations_path = os.path.join(PARSED_LABELS_DIR, "val_annotations.json")
    
    if not os.path.exists(train_annotations_path) or not os.path.exists(val_annotations_path):
        raise FileNotFoundError("Parsed annotation files not found.")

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

    partition_size = len(train_dataset) // NUM_CLIENTS
    lengths = [partition_size] * NUM_CLIENTS
    datasets = random_split(train_dataset, lengths, torch.Generator().manual_seed(42))

    trainloaders, valloaders = [], []
    for ds in datasets:
        len_val = len(ds) // 10
        len_train = len(ds) - len_val
        ds_train, ds_val = random_split(ds, [len_train, len_val], torch.Generator().manual_seed(42))
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE, num_workers=0))

    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    return trainloaders, valloaders, testloader

trainloaders, valloaders, testloader = load_datasets()


def get_parameters(net: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_parameters(net: nn.Module, parameters: List[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, net: nn.Module, trainloader: DataLoader, valloader: DataLoader):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_parameters(self.net)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        set_parameters(self.net, parameters)
        train(self.net, self.trainloader, epochs=1)
        return get_parameters(self.net), len(self.trainloader.dataset), {}

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        set_parameters(self.net, parameters)
        loss, accuracy, per_class_accuracy = test(self.net, self.valloader)
        
        metrics = {"accuracy": accuracy}
        metrics.update({f"acc_{cls.replace(' ', '_')}": acc for cls, acc in per_class_accuracy.items()})
        
        return loss, len(self.valloader.dataset), metrics


# --- REVERTED to old client_fn signature to ensure stability ---
def client_fn(cid: str) -> FlowerClient:
    """Create a Flower client for a given client ID."""
    net = get_model()
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(net, trainloader, valloader)


# --- Custom Strategy to save all results ---
class FedAvgWithLogging(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = {"global_accuracy": [], "client_accuracies": {}}

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        
        if not results:
            return None, {}

        # Log per-client results
        print(f"\n--- Round {server_round} Evaluation ---")
        for client_proxy, evaluate_res in results:
            cid = client_proxy.cid
            metrics = evaluate_res.metrics
            accuracy = metrics['accuracy']
            print(f"  Client {cid}: accuracy = {accuracy:.4f}")
            
            # Store client accuracy in history
            if cid not in self.history["client_accuracies"]:
                self.history["client_accuracies"][cid] = []
            self.history["client_accuracies"][cid].append(accuracy)

        # Aggregate and log global results
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)

        if aggregated_metrics:
            global_accuracy = aggregated_metrics['accuracy']
            print(f"  Global Model Accuracy (FedAvg): {global_accuracy:.4f}")
            self.history["global_accuracy"].append((server_round, global_accuracy))

        print("---------------------------\n")

        return aggregated_loss, aggregated_metrics


if __name__ == "__main__":
    strategy = FedAvgWithLogging(
        fraction_fit=1.0,
        fraction_evaluate=1.0, # Evaluate all clients for robust metrics
        min_fit_clients=100,
        min_evaluate_clients=100,
        min_available_clients=NUM_CLIENTS,
    )

    client_resources = None
    if DEVICE.type == "cuda":
        client_resources = {"num_gpus": 1.0}

    # Start the simulation
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=50),
        strategy=strategy,
        client_resources=client_resources,
    )

    # --- Save the results to a file ---
    print("Simulation finished. Saving results...")
    
    # The history object from start_simulation contains aggregated loss and metrics
    # We can combine it with our custom history from the strategy object
    final_results = {
        "loss_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
        "custom_history": strategy.history
    }

    results_filename = "fl_results_100cl_50r.json"
    with open(results_filename, "w") as f:
        json.dump(final_results, f, indent=4)
        
    print(f"Results saved to {results_filename}")
