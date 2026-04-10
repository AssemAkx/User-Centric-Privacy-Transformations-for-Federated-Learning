import os
import json
import time  # --- NEW: Import the time library ---
from collections import OrderedDict
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

import flwr as fl
from flwr.common import Metrics

# =============================================================================
# 1. PyTorch Pipeline Components (Dataset, Model, Train/Test)
# (This section is unchanged)
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {DEVICE} using Pytorch {torch.__version__} and Flower {fl.__version__}")

# Configuration
NUM_CLIENTS = 30
BATCH_SIZE = 64
SEQUENCE_LENGTH = 50

class TurbofanDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = torch.tensor(x_data, dtype=torch.float32)
        self.y_data = torch.tensor(y_data, dtype=torch.float32)
    def __len__(self):
        return len(self.x_data)
    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=100, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def get_model(num_features: int) -> nn.Module:
    return LSTMModel(input_size=num_features).to(DEVICE)

def train(net: nn.Module, trainloader: DataLoader, epochs: int):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters())
    net.train()
    for _ in range(epochs):
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels.unsqueeze(1))
            loss.backward()
            optimizer.step()

def test(net: nn.Module, testloader: DataLoader) -> float:
    criterion = nn.MSELoss()
    loss = 0.0
    net.eval()
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = net(inputs)
            loss += criterion(outputs, labels.unsqueeze(1)).item()
    return loss / len(testloader) if len(testloader) > 0 else 0.0

# =============================================================================
# 2. Federated Learning Data Preparation (This section is unchanged)
# =============================================================================

def create_sequences(df, feature_cols, sequence_length=50):
    sequences, labels = [], []
    for unit_id in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit_id].copy()
        unit_data['RUL'] = unit_data['RUL'].clip(upper=125)
        for i in range(len(unit_data) - sequence_length):
            sequences.append(unit_data[feature_cols].iloc[i:i + sequence_length].values)
            labels.append(unit_data['RUL'].iloc[i + sequence_length - 1])
    return np.array(sequences), np.array(labels)

def load_datasets() -> Tuple[List[DataLoader], List[DataLoader], int]:
    # ... (This function is unchanged)
    print("--- Loading and partitioning data with feature selection ---")
    cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3'] + [f's_{i}' for i in range(1, 22)]
    train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=cols)
    useful_sensors = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']
    feature_cols = ['setting_1', 'setting_2'] + useful_sensors
    max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_cycles']
    train_df = pd.merge(train_df, max_cycles, on='unit_number', how='left')
    train_df['RUL'] = train_df['max_cycles'] - train_df['time_in_cycles']
    scaler = MinMaxScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    all_unit_ids = train_df['unit_number'].unique()
    client_unit_ids = np.array_split(all_unit_ids, NUM_CLIENTS)
    trainloaders, valloaders = [], []
    for i in range(NUM_CLIENTS):
        client_df = train_df[train_df['unit_number'].isin(client_unit_ids[i])]
        x_client, y_client = create_sequences(client_df, feature_cols, sequence_length=SEQUENCE_LENGTH)
        client_dataset = TurbofanDataset(x_client, y_client)
        len_val = len(client_dataset) // 10
        len_train = len(client_dataset) - len_val
        ds_train, ds_val = random_split(client_dataset, [len_train, len_val], torch.Generator().manual_seed(42))
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE))
    return trainloaders, valloaders, len(feature_cols)


trainloaders, valloaders, num_features = load_datasets()

# =============================================================================
# 3. Flower Client and Simulation Setup (This section is unchanged)
# =============================================================================

class FlowerClient(fl.client.NumPyClient):
    # ... (This class is unchanged)
    def __init__(self, net: nn.Module, trainloader: DataLoader, valloader: DataLoader):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]
    def set_parameters(self, parameters: List[np.ndarray]):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        train(self.net, self.trainloader, epochs=30)
        return self.get_parameters(config={}), len(self.trainloader.dataset), {}
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        loss = test(self.net, self.valloader)
        rmse = np.sqrt(loss)
        return loss, len(self.valloader.dataset), {"rmse": rmse}

def client_fn(cid: str) -> FlowerClient:
    # ... (This function is unchanged)
    net = get_model(num_features)
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(net, trainloader, valloader)

def weighted_average_rmse(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # ... (This function is unchanged)
    total_examples = sum([num_examples for num_examples, _ in metrics])
    weighted_rmse_sum = sum([num_examples * m["rmse"] for num_examples, m in metrics])
    return {"rmse": weighted_rmse_sum / total_examples}

# =============================================================================
# 4. Main Simulation Execution with Timing
# =============================================================================

if __name__ == "__main__":
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=weighted_average_rmse,
    )

    client_resources = None
    if DEVICE.type == "cuda":
        client_resources = {"num_gpus": 1.0 / NUM_CLIENTS if NUM_CLIENTS > 0 else 1.0}

    # --- NEW: Start the timer ---
    start_time = time.time()

    # Start the simulation and capture the history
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

    # --- NEW: Save results, including the run time ---
    print("\n--- Saving results to JSON file ---")
    
    # Prepare the results dictionary
    results = {
        "run_duration_seconds": duration_seconds,
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": {
            "rmse": history.metrics_distributed["rmse"]
        }
    }
    
    # Define the filename
    filename = f"fl_results_nasa_{NUM_CLIENTS}_base.json"
    
    # Write to the file
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Results, including run time of {duration_seconds:.2f} seconds, saved to {filename}")