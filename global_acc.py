import json
import numpy as np
import os

# --- Configuration ---
# Add all the result files you want to process to this list
RESULTS_DIR = "results/noniid"
FILES_TO_PROCESS = [
    "fl_results_10clients_non_iid.json",
    "fl_results_10cl_50r_non_iid_privacy.json",
    "fl_results_50clients_non_iid.json",
    "fl_results_50cl_50r_non_iid_privacy.json",
    "fl_results_100clients_non_iid.json",
    "fl_results_100cl_50r_non_iid_privacy.json",
    # Add your non-IID result files here as well
]

def calculate_and_update_global_accuracy(filename: str):
    """
    Loads a result file, calculates the global accuracy from per-client
    data, and saves the updated file.
    """
    filepath = os.path.join(RESULTS_DIR, filename)
    
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading {filename}: {e}")
        return

    custom_history = data.get("custom_history", {})
    client_accuracies = custom_history.get("client_accuracies", {})

    if not client_accuracies:
        print(f"No client accuracy data found in {filename}. Skipping.")
        return

    # Determine the number of rounds from the first client's history
    try:
        num_rounds = len(next(iter(client_accuracies.values())))
    except StopIteration:
        print(f"Client accuracy data is empty in {filename}. Skipping.")
        return

    # Calculate the average accuracy for each round
    global_accuracy_history = []
    for i in range(num_rounds):
        round_accuracies = []
        for client_id, history in client_accuracies.items():
            if i < len(history):
                round_accuracies.append(history[i])
        
        if round_accuracies:
            avg_acc = np.mean(round_accuracies)
            # Format as a tuple (round_number, accuracy)
            global_accuracy_history.append((i + 1, avg_acc))

    # Update the data with the new global accuracy history
    data["custom_history"]["global_accuracy"] = global_accuracy_history

    # Save the updated data back to the file
    try:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Successfully calculated and updated global accuracy for {filename}")
    except Exception as e:
        print(f"Error saving updated file {filename}: {e}")


if __name__ == "__main__":
    for filename in FILES_TO_PROCESS:
        calculate_and_update_global_accuracy(filename)
