import os
import json
import time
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
# 1. User-Centric Privacy Framework Configuration
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running IID PRIVATE on {DEVICE}")
NUM_CLIENTS = 30
BATCH_SIZE = 64
SEQUENCE_LENGTH = 50
NUM_ROUNDS = 50
LOCAL_EPOCHS = 30

SENSOR_EPSILONS = {
    's_2': 9.1, 's_3': 7.7, 's_4': 7.9, 's_7': 7.7, 's_8': 4.8, 's_11': 7.2, 
    's_12': 9.7, 's_13': 2.6, 's_14': 9.8, 's_15': 7.9, 's_17': 9.1, 's_20': 7.6, 's_21': 9.9
}
DELTA = 1e-5
DELTA_F = 1.0 

base_profiles = {
    "0": [], "1": ['s_2', 's_3', 's_4'], "2": ['s_7', 's_8'], 
    "3": ['s_11', 's_12', 's_13'], "4": ['s_14', 's_15', 's_17']
}
CLIENT_PROFILES = {str(i): base_profiles[str(i % len(base_profiles))] for i in range(NUM_CLIENTS)}

# =============================================================================
# 2. PyTorch Pipeline (Dataset, Model, Train/Test)
# =============================================================================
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

def train(net, trainloader, epochs):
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

def test(net, testloader):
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
# 3. Flower Client with Integrated User-Centric Privacy
# =============================================================================
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, x_data: np.ndarray, y_data: np.ndarray, feature_cols: List[str]):
        self.cid = cid
        self.net = get_model(len(feature_cols))
        
        # --- PRIVACY TRANSFORMATION HAPPENS HERE, INSIDE THE CLIENT ---
        x_private = self.apply_user_centric_privacy(x_data, feature_cols)
        
        # Create DataLoaders from the client's own private data
        dataset = TurbofanDataset(x_private, y_data)
        len_val = len(dataset) // 10
        len_train = len(dataset) - len_val
        ds_train, ds_val = random_split(dataset, [len_train, len_val], torch.Generator().manual_seed(42))
        self.trainloader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
        self.valloader = DataLoader(ds_val, batch_size=BATCH_SIZE)

    def apply_user_centric_privacy(self, x_data: np.ndarray, feature_cols: List[str]) -> np.ndarray:
        """Applies DP noise based on this client's specific profile to its IID data."""
        profile_sensors = CLIENT_PROFILES[self.cid]
        
        if not profile_sensors:
            print(f"Client {self.cid}: Is in control group. No privacy applied.")
            return x_data
        
        x_private = x_data.copy()
        
        for sensor in profile_sensors:
            if sensor in feature_cols and sensor in SENSOR_EPSILONS:
                # Find the index of the sensor column
                sensor_idx = feature_cols.index(sensor)
                
                epsilon = SENSOR_EPSILONS[sensor]
                sigma = np.sqrt(2 * np.log(1.25 / DELTA)) * (DELTA_F / epsilon)
                
                # Add noise only to the specific sensor column (feature)
                noise = np.random.normal(0, sigma, x_private[:, :, sensor_idx].shape)
                x_private[:, :, sensor_idx] += noise
        
        print(f"Client {self.cid}: Applied privacy profile protecting {profile_sensors}")
        return x_private

    def get_parameters(self, config): return [val.cpu().numpy() for _, val in self.net.state_dict().items()]
    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.net.load_state_dict(state_dict, strict=True)
    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train(self.net, self.trainloader, epochs=LOCAL_EPOCHS)
        return self.get_parameters(config={}), len(self.trainloader.dataset), {}
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss = test(self.net, self.valloader)
        rmse = np.sqrt(loss)
        return loss, len(self.valloader.dataset), {"rmse": rmse}
def create_sequences(df, feature_cols, sequence_length=50):
    """Creates 3D sequences from a dataframe of multiple engines."""
    sequences, labels = [], []
    # This function processes a DataFrame that can contain multiple engines.
    for unit_id in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit_id].copy()
        unit_data['RUL'] = unit_data['RUL'].clip(upper=125)
        for i in range(len(unit_data) - sequence_length):
            sequences.append(unit_data[feature_cols].iloc[i:i + sequence_length].values)
            labels.append(unit_data['RUL'].iloc[i + sequence_length - 1])
    return np.array(sequences), np.array(labels)

# =============================================================================
# 4. Simulation Setup
# =============================================================================
def load_and_partition_IID() -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    # ... (Slightly modified to return lists of numpy arrays instead of dataloaders)
    print("--- Loading and creating IID partitions ---")
    cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3'] + [f's_{i}' for i in range(1, 22)]
    train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=cols)
    useful_sensors = list(SENSOR_EPSILONS.keys())
    feature_cols = ['setting_1', 'setting_2'] + useful_sensors
    max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_cycles']
    train_df = pd.merge(train_df, max_cycles, on='unit_number', how='left')
    train_df['RUL'] = train_df['max_cycles'] - train_df['time_in_cycles']
    scaler = MinMaxScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    
    x_total, y_total = create_sequences(train_df, feature_cols, sequence_length=SEQUENCE_LENGTH)
    
    permutation = np.random.permutation(len(x_total))
    x_shuffled, y_shuffled = x_total[permutation], y_total[permutation]
    
    partitions_x = np.array_split(x_shuffled, NUM_CLIENTS)
    partitions_y = np.array_split(y_shuffled, NUM_CLIENTS)
        
    return partitions_x, partitions_y, feature_cols

client_partitions_x, client_partitions_y, feature_cols = load_and_partition_IID()

def client_fn(cid: str) -> FlowerClient:
    x_data = client_partitions_x[int(cid)]
    y_data = client_partitions_y[int(cid)]
    return FlowerClient(cid, x_data, y_data, feature_cols)

def weighted_average_rmse(metrics):
    total_examples = sum([num_examples for num_examples, _ in metrics])
    weighted_rmse_sum = sum([num_examples * m["rmse"] for num_examples, m in metrics])
    return {"rmse": weighted_rmse_sum / total_examples}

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

    print("\n--- Saving results to JSON file ---")
    results = {
        "run_duration_seconds": duration_seconds,
        "losses_distributed": history.losses_distributed,
        "metrics_distributed": {"rmse": history.metrics_distributed["rmse"]}
    }
    
    filename = f"fl_results_nasa_{NUM_CLIENTS}_IID_private.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Results saved to {filename}")