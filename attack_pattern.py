import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# =============================================================================
# 1. Setup and Configuration
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
SEQUENCE_LENGTH = 50
NUM_PATTERNS_TO_ATTACK = 100

# =============================================================================
# 2. PyTorch Model and Helper Functions
# =============================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=100, num_layers=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def create_sequences(df, feature_cols, sequence_length=50):
    """Creates 3D sequences from the entire dataset."""
    sequences, labels = [], []
    for unit_id in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit_id].copy()
        unit_data['RUL'] = unit_data['RUL'].clip(upper=125)
        for i in range(len(unit_data) - sequence_length):
            sequences.append(unit_data[feature_cols].iloc[i:i + sequence_length].values)
            labels.append(unit_data['RUL'].iloc[i + sequence_length - 1])
    return np.array(sequences), np.array(labels)

# =============================================================================
# 3. DLG Attack Implementation
# =============================================================================
def perform_dlg_attack(model, criterion, original_gradients, original_data_shape, iterations=1000):
    """Performs the DLG attack to reconstruct data from gradients."""
    dummy_data = torch.randn(original_data_shape).to(DEVICE).requires_grad_(True)
    dummy_label = torch.randn(original_data_shape[0], 1).to(DEVICE).requires_grad_(True)
    optimizer = torch.optim.LBFGS([dummy_data, dummy_label], lr=0.1)
    
    for i in range(iterations):
        def closure():
            optimizer.zero_grad()
            
            # WORKAROUND: Temporarily disable cuDNN to allow for the double backward pass
            with torch.backends.cudnn.flags(enabled=False):
                dummy_pred = model(dummy_data)
            
            dummy_loss = criterion(dummy_pred, dummy_label)
            # The create_graph=True is necessary here for the second-order derivative
            dummy_gradients = torch.autograd.grad(dummy_loss, model.parameters(), create_graph=True)
            
            grad_diff_loss = 0
            for dg, og in zip(dummy_gradients, original_gradients):
                grad_diff_loss += ((dg - og) ** 2).sum()
            
            grad_diff_loss.backward()
            return grad_diff_loss
        
        optimizer.step(closure)
        if (i + 1) % 50 == 0:
            current_loss = closure().item()
            print(f"Attack iteration {i+1}/{iterations}, Gradient Loss: {current_loss:.4f}")

    return dummy_data.detach()

# =============================================================================
# 4. Main Script Execution
# =============================================================================
if __name__ == '__main__':
    # a. Load and Preprocess Data
    print("--- Loading data and preparing sequences ---")
    cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3'] + [f's_{i}' for i in range(1, 22)]
    train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=cols)
    
    max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_cycles']
    train_df = pd.merge(train_df, max_cycles, on='unit_number', how='left')
    train_df['RUL'] = train_df['max_cycles'] - train_df['time_in_cycles']
    train_df = train_df.drop(columns=['max_cycles'])
    
    useful_sensors = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']
    feature_cols = ['setting_1', 'setting_2'] + useful_sensors
    scaler = MinMaxScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])

    x_total, y_total = create_sequences(train_df, feature_cols, sequence_length=SEQUENCE_LENGTH)

    # b. Train a target model to attack
    print("--- Training a target model ---")
    num_features = x_total.shape[2]
    target_model = LSTMModel(input_size=num_features).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(target_model.parameters(), lr=0.001)
    
    train_dataset = torch.utils.data.TensorDataset(torch.tensor(x_total, dtype=torch.float32), torch.tensor(y_total, dtype=torch.float32))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=256, shuffle=True)
    
    for epoch in range(10):
        target_model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = target_model(inputs)
            loss = criterion(outputs, labels.unsqueeze(1))
            loss.backward()
            optimizer.step()
        print(f"Target model training... Epoch [{epoch+1}/10]")
    
    print("Target model trained.")
    
    # c. Run Attacks and Evaluate
    print(f"\n--- Starting DLG attack on {NUM_PATTERNS_TO_ATTACK} patterns ---")
    reconstruction_errors = []

    attack_indices = np.random.choice(len(x_total), NUM_PATTERNS_TO_ATTACK, replace=False)
    patterns_to_attack = x_total[attack_indices]
    labels_of_patterns = y_total[attack_indices]

    # Model must be in train mode for the DLG backward passes to work with cuDNN issues
    target_model.train()

    for i in range(NUM_PATTERNS_TO_ATTACK):
        print(f"\nAttacking pattern {i+1}/{NUM_PATTERNS_TO_ATTACK}...")
        
        original_data = torch.tensor(patterns_to_attack[i], dtype=torch.float32).unsqueeze(0).to(DEVICE)
        original_label = torch.tensor(labels_of_patterns[i], dtype=torch.float32).view(1, 1).to(DEVICE)
        
        # Victim's Step: Compute real gradients
        pred = target_model(original_data)
        loss = criterion(pred, original_label)
        
        # The real gradients are targets, so they should NOT have a computation graph.
        real_gradients = torch.autograd.grad(loss, target_model.parameters())
        
        # Attacker's Step: Reconstruct data
        reconstructed_data = perform_dlg_attack(
            target_model, criterion, real_gradients, original_data.shape
        )
        
        # Evaluate Reconstruction
        mse = ((original_data - reconstructed_data)**2).mean().item()
        reconstruction_errors.append(mse)
        print(f"Reconstruction MSE for pattern {i+1}: {mse:.4f}")

    print("\n-------------------------------------------------")
    print(f"Average Reconstruction MSE over {NUM_PATTERNS_TO_ATTACK} attacks: {np.mean(reconstruction_errors):.4f}")
    print("-------------------------------------------------")

    # d. Visualize one example
    print("Visualizing reconstruction for the last attacked pattern...")
    original_pattern_np = original_data.squeeze(0).cpu().numpy()
    reconstructed_pattern_np = reconstructed_data.squeeze(0).cpu().numpy()

    sensors_to_plot = [0, 1, 2, 3] # Corresponds to setting_1, setting_2, s_2, s_3
    fig, axes = plt.subplots(len(sensors_to_plot), 1, figsize=(12, 8), sharex=True)
    fig.suptitle("DLG Attack: Original vs. Reconstructed Sensor Patterns", fontsize=16)

    for i, sensor_idx in enumerate(sensors_to_plot):
        axes[i].plot(original_pattern_np[:, sensor_idx], label=f'Original ({feature_cols[sensor_idx]})', color='blue')
        axes[i].plot(reconstructed_pattern_np[:, sensor_idx], label=f'Reconstructed ({feature_cols[sensor_idx]})', color='red', linestyle='--')
        axes[i].legend()
        axes[i].grid(True)

    plt.xlabel("Time-steps in Sequence")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()