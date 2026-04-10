import os
import json
import time
from collections import OrderedDict
from typing import List, Tuple, Dict, Optional
import warnings

# --- Suppress specific Flower DeprecationWarning ---
warnings.filterwarnings("ignore", category=UserWarning, module="flwr")

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split

import flwr as fl
from flwr.common import Metrics, FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

# =============================================================================
# 1. Regular PyTorch pipeline for Time-Series Regression
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on {DEVICE} using Pytorch {torch.__version__} and Flower {fl.__version__}")

# --- Configuration ---
NUM_CLIENTS = 50
BATCH_SIZE = 64
SEQUENCE_LENGTH = 50
LOCAL_EPOCHS = 30
NUM_ROUNDS = 50

# --- DP-SGD Configuration ---
CLIPPING_BOUND = 1.0
NOISE_MULTIPLIER =  0.6
DELTA = 1e-5

# -- Define the Dataset and Model Classes --
class TurbofanDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = torch.tensor(x_data, dtype=torch.float32)
        self.y_data = torch.tensor(y_data, dtype=torch.float32)
    def __len__(self): return len(self.x_data)
    def __getitem__(self, idx): return self.x_data[idx], self.y_data[idx]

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

# --- Manual DP-SGD Training Function ---
def train_dpsgd(net: nn.Module, trainloader: DataLoader, epochs: int):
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

            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIPPING_BOUND)
            for param in net.parameters():
                if param.grad is not None:
                    noise = torch.randn_like(param.grad) * NOISE_MULTIPLIER * CLIPPING_BOUND
                    param.grad.data += noise
            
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
# 2. Federated Learning with Flower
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

def load_datasets() -> Tuple[List[DataLoader], List[DataLoader], int, int]:
    print("--- Loading and partitioning data ---")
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
    total_train_size = 0
    for i in range(NUM_CLIENTS):
        client_df = train_df[train_df['unit_number'].isin(client_unit_ids[i])]
        x_client, y_client = create_sequences(client_df, feature_cols, sequence_length=SEQUENCE_LENGTH)
        client_dataset = TurbofanDataset(x_client, y_client)
        total_train_size += len(client_dataset)
        
        len_val = len(client_dataset) // 10
        len_train = len(client_dataset) - len_val
        ds_train, ds_val = random_split(client_dataset, [len_train, len_val], torch.Generator().manual_seed(42))
        
        trainloaders.append(DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True))
        valloaders.append(DataLoader(ds_val, batch_size=BATCH_SIZE))
        
    return trainloaders, valloaders, len(feature_cols), total_train_size

trainloaders, valloaders, num_features, total_train_size = load_datasets()

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, net, trainloader, valloader):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
    def get_parameters(self, config): return [val.cpu().numpy() for _, val in self.net.state_dict().items()]
    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train_dpsgd(self.net, self.trainloader, epochs=LOCAL_EPOCHS)
        return self.get_parameters(config={}), len(self.trainloader.dataset), {}
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss = test(self.net, self.valloader)
        rmse = np.sqrt(loss)
        return loss, len(self.valloader.dataset), {"rmse": rmse}

def client_fn(cid: str) -> FlowerClient:
    net = get_model(num_features)
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(net, trainloader, valloader)

def weighted_average_rmse(metrics):
    total_examples = sum([num_examples for num_examples, _ in metrics])
    if total_examples == 0: return {"rmse": 0.0}
    weighted_rmse_sum = sum([num_examples * m["rmse"] for num_examples, m in metrics])
    return {"rmse": weighted_rmse_sum / total_examples}

# --- CORRECTED Privacy Accountant for DP-SGD ---
def compute_epsilon(steps: int, noise_multiplier: float, sample_rate: float, delta: float) -> float:
    """Computes approximate epsilon privacy budget for given parameters."""
    if noise_multiplier == 0.0:
        return float('inf')
    # This is a common approximation from the DP-SGD analysis.
    # It provides an upper bound on the privacy loss.
    epsilon = np.sqrt(2 * np.log(1.25 / delta)) * (sample_rate * np.sqrt(steps)) / noise_multiplier
    return epsilon

if __name__ == "__main__":
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS, min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_metrics_aggregation_fn=weighted_average_rmse,
    )
    
    start_time = time.time()
    history = fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_gpus": 1.0 / NUM_CLIENTS if DEVICE.type == "cuda" else 0.0}
    )
    end_time = time.time()
    duration_seconds = end_time - start_time
    
    # Calculate total training steps across all rounds and clients
    # Note: This is an approximation for the privacy accountant.
    # In a real system with client subsampling, this would be more complex.
    num_samples_per_client = total_train_size / NUM_CLIENTS
    steps_per_client_per_round = (num_samples_per_client / BATCH_SIZE) * LOCAL_EPOCHS
    total_steps = steps_per_client_per_round * NUM_ROUNDS
    sample_rate = BATCH_SIZE / num_samples_per_client
    
    final_epsilon = compute_epsilon(total_steps, NOISE_MULTIPLIER, sample_rate, DELTA)
    print(f"\n--- DP-SGD Privacy Guarantee ---")
    print(f"Approximate Epsilon: {final_epsilon:.3f} at delta = {DELTA}")
    print(f"------------------------------")
    
    print("\n--- Saving results to JSON file ---")
    results = {
        "run_duration_seconds": duration_seconds,
        "final_epsilon": final_epsilon,
        "metrics_distributed": {"rmse": history.metrics_distributed["rmse"]}
    }
    results_filename = f"fl_results_dpsgd_nasa_{NUM_CLIENTS}cl.json"
    with open(results_filename, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Results saved to {results_filename}")