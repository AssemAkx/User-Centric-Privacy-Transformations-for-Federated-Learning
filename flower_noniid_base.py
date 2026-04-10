import os
import json
from collections import OrderedDict
from typing import List, Tuple, Dict, Optional
import warnings

# --- Suppress specific Flower DeprecationWarning ---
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
from torch.utils.data import DataLoader, Dataset, random_split, Subset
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

            # --- FIX: Handle batch size of 1 correctly ---
            c = (predicted == labels).squeeze()
            if labels.size(0) == 1:
                # If batch size is 1, c is a 0-dim tensor
                label = labels[0]
                class_correct[label] += c.item()
                class_total[label] += 1
            else:
                # If batch size > 1, c is a 1-dim tensor
                for i in range(len(labels)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1
    
    if len(testloader) == 0 or total == 0: return 0.0, 0.0, {}
    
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

def load_datasets_non_iid(num_clients: int, alpha: float = 0.5) -> Tuple[List[DataLoader], List[DataLoader], DataLoader]:
    """Creates non-IID dataloaders for federated learning."""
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

    # --- Non-IID Partitioning Logic ---
    np.random.seed(42)

    labels_str = [ann['attributes'][ATTRIBUTE_TO_CLASSIFY] for ann in train_annotations]
    labels = np.array([WEATHER_MAP.get(s, WEATHER_MAP["undefined"]) for s in labels_str])
    num_classes = len(WEATHER_MAP)
    
    client_class_proportions = np.random.dirichlet(np.repeat(alpha, num_clients), num_classes)
    
    client_indices = [[] for _ in range(num_clients)]
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    
    for c in range(num_classes):
        class_c_indices = class_indices[c]
        
        if len(class_c_indices) == 0:
            continue
            
        np.random.shuffle(class_c_indices)
        proportions = client_class_proportions[c]
        
        samples_per_client = (proportions * len(class_c_indices)).astype(int)
        
        samples_per_client = samples_per_client[:num_clients]
        samples_per_client[-1] = len(class_c_indices) - sum(samples_per_client[:-1])

        start = 0
        for i in range(num_clients):
            end = start + samples_per_client[i]
            client_indices[i].extend(class_c_indices[start:end])
            start = end

    # Create client datasets
    client_datasets = [Subset(train_dataset, indices) for indices in client_indices]

    # Create dataloaders
    trainloaders, valloaders = [], []
    for ds in client_datasets:
        len_val = len(ds) // 10 if len(ds) > 10 else 1
        len_train = len(ds) - len_val
        if len_train <= 0:
            ds_train, ds_val = ds, Subset(ds, [])
        else:
            ds_train, ds_val = random_split(ds, [len_train, len_val], torch.Generator().manual_seed(42))
        
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE, num_workers=0))

    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    return trainloaders, valloaders, testloader

# --- Call the new non-IID data loading function ---
trainloaders, valloaders, testloader = load_datasets_non_iid(NUM_CLIENTS)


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


def client_fn(cid: str) -> FlowerClient:
    """Create a Flower client for a given client ID."""
    net = get_model()
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(net, trainloader, valloader)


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

        print(f"\n--- Round {server_round} Evaluation ---")
        for client_proxy, evaluate_res in results:
            cid = client_proxy.cid
            metrics = evaluate_res.metrics
            accuracy = metrics['accuracy']
            print(f"  Client {cid}: accuracy = {accuracy:.4f}")
            
            if cid not in self.history["client_accuracies"]:
                self.history["client_accuracies"][cid] = []
            self.history["client_accuracies"][cid].append(accuracy)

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
        fraction_evaluate=1.0,
        min_fit_clients=100,
        min_evaluate_clients=100,
        min_available_clients=NUM_CLIENTS,
    )

    client_resources = None
    if DEVICE.type == "cuda":
        client_resources = {"num_gpus": 1.0}

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=50),
        strategy=strategy,
        client_resources=client_resources,
    )

    print("Simulation finished. Saving results...")
    
    final_results = {
        "loss_distributed": history.losses_distributed,
        "metrics_distributed": history.metrics_distributed,
        "custom_history": strategy.history
    }

    results_filename = "fl_results_100clients_non_iid.json"
    with open(results_filename, "w") as f:
        json.dump(final_results, f, indent=4)
        
    print(f"Results saved to {results_filename}")
