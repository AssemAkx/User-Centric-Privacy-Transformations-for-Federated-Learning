import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# =============================================================================
# 1. Configuration and Setup
# =============================================================================
# --- List of sensitive sensors to find an epsilon for ---
SENSITIVE_SENSORS_TO_ANALYZE = ['s_2', 's_3', 's_4', 's_7', 's_8', 's_11', 's_12', 's_13', 's_14', 's_15', 's_17', 's_20', 's_21']

# -- Adversary Thresholds --
MACHINE_CONFIDENCE_THRESHOLD = 0.5 
HUMAN_SNR_THRESHOLD = 1.0 

# -- DP Parameters --
DELTA = 1e-5
DELTA_F = 1.0 # L2 sensitivity for scaled data (range is 0 to 1)
EPSILON_RANGE = np.arange(0.1, 10.0, 0.1)

# -- Data and Pattern Setup --
SEQUENCE_LENGTH = 50
SENSITIVE_ENGINE_ID = 3

# =============================================================================
# 2. Helper Functions & Adversary Model
# =============================================================================

def calculate_snr(signal, noise):
    """Calculates the Signal-to-Noise Ratio."""
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    return 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')

def apply_dp_noise(pattern, epsilon):
    """Applies Gaussian noise based on (epsilon, delta)-DP."""
    sigma = np.sqrt(2 * np.log(1.25 / DELTA)) * (DELTA_F / epsilon)
    noise = np.random.normal(0, sigma, pattern.shape)
    return pattern + noise, noise

def create_adversary_dataset(df, sensor_col, sensitive_pattern, num_samples=200):
    """Creates a dataset for a single-sensor adversary."""
    X, y = [], []
    # Add positive samples
    for _ in range(num_samples // 2):
        X.append(sensitive_pattern)
        y.append(1)
    # Add negative samples
    for _ in range(num_samples // 2):
        rand_unit = np.random.choice(df[df['unit_number'] != SENSITIVE_ENGINE_ID]['unit_number'].unique())
        unit_data = df[df['unit_number'] == rand_unit]
        start_idx = np.random.randint(0, len(unit_data) - SEQUENCE_LENGTH)
        neg_sample = unit_data[[sensor_col]].iloc[start_idx:start_idx + SEQUENCE_LENGTH].values
        X.append(neg_sample)
        y.append(0)
    return np.array(X), np.array(y)

# =============================================================================
# 3. The Optimization Process
# =============================================================================

def find_optimal_epsilon(pattern_np, adversary_model):
    """Finds the largest epsilon for a single-sensor pattern."""
    valid_epsilons = []
    print(f"\n--- Searching Epsilon Range ---")
    for epsilon in EPSILON_RANGE:
        noisy_pattern_np, noise_np = apply_dp_noise(pattern_np, epsilon)
        
        # Test against machine adversary
        pattern_reshaped = np.expand_dims(noisy_pattern_np, axis=0)
        confidence = adversary_model.predict(pattern_reshaped, verbose=0)[0][0]
        
        # Test against human adversary (metric)
        snr = calculate_snr(pattern_np, noise_np)
        
        # Check constraints
        if confidence <= MACHINE_CONFIDENCE_THRESHOLD and snr <= HUMAN_SNR_THRESHOLD:
            valid_epsilons.append(epsilon)
    
    return max(valid_epsilons) if valid_epsilons else None

# =============================================================================
# 4. Main Execution
# =============================================================================

if __name__ == '__main__':
    # a. Load and Preprocess Data
    cols = ['unit_number', 'time_in_cycles', 'setting_1', 'setting_2', 'setting_3'] + [f's_{i}' for i in range(1, 22)]
    train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=cols)
    all_feature_cols = ['setting_1', 'setting_2'] + [f's_{i}' for i in range(1, 22)]
    scaler = MinMaxScaler()
    train_df[all_feature_cols] = scaler.fit_transform(train_df[all_feature_cols])

    # Dictionary to store the final results
    optimal_epsilons_per_sensor = {}

    # --- MAIN LOOP: Iterate through each sensitive sensor ---
    for sensor in SENSITIVE_SENSORS_TO_ANALYZE:
        print("\n" + "="*60)
        print(f"ANALYZING SENSOR: {sensor}")
        print("="*60)

        # b. Isolate the single-sensor secret pattern
        sensitive_pattern = train_df[train_df['unit_number'] == SENSITIVE_ENGINE_ID][[sensor]].tail(SEQUENCE_LENGTH).values

        # c. Create and Train a specialized Machine Adversary for this sensor
        print(f"--- Training adversary for {sensor} ---")
        X_adv, y_adv = create_adversary_dataset(train_df, sensor, sensitive_pattern)
        
        adversary_model = Sequential([
            LSTM(units=32, input_shape=(X_adv.shape[1], X_adv.shape[2])),
            Dense(1, activation='sigmoid')
        ])
        adversary_model.compile(optimizer='adam', loss='binary_crossentropy')
        adversary_model.fit(X_adv, y_adv, epochs=10, batch_size=32, verbose=0)
        print("Adversary training complete.")

        # d. Run the Optimization for this sensor
        optimal_epsilon = find_optimal_epsilon(sensitive_pattern, adversary_model)
        
        optimal_epsilons_per_sensor[sensor] = optimal_epsilon

    # e. Report the Final Results
    print("\n\n" + "="*54)
    print("  DERIVED OPTIMAL EPSILON PER SENSOR ATTRIBUTE")
    print("="*54)
    for sensor, epsilon in optimal_epsilons_per_sensor.items():
        if epsilon:
            print(f"- {sensor:<15}: ε ≈ {epsilon:.3f}")
        else:
            print(f"- {sensor:<15}: No valid epsilon found in range.")
    print("="*54)