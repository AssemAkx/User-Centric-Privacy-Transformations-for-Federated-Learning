import json
import os
from collections import defaultdict
from tqdm import tqdm  # A library to show progress bars, useful for 100k files!

# --- Configuration ---
# This section has been updated to match your folder structure.
LABELS_ROOT = "./bdd100k_labels"  # Path to your main labels folder
OUTPUT_DIR = os.path.join(LABELS_ROOT, "parsed_labels")  # Where to save the new files

# Define the subdirectories for train and val labels based on your structure
TRAIN_LABELS_DIR = os.path.join(LABELS_ROOT, "100k", "train")
VAL_LABELS_DIR = os.path.join(LABELS_ROOT, "100k", "val")

# New, clean output files we will create
TRAIN_LABELS_OUT = os.path.join(OUTPUT_DIR, "train_annotations.json")
VAL_LABELS_OUT = os.path.join(OUTPUT_DIR, "val_annotations.json")

# The attributes we want to extract for our scene classification task
ATTRIBUTES_TO_EXTRACT = ["weather", "timeofday", "scene"]


def parse_and_save_labels_from_folder(input_dir: str, output_path: str, attributes: list):
    """
    Walks through a directory of individual JSON files, extracts relevant attributes,
    and saves them to a single, simplified JSON file.
    """
    print(f"Parsing all .json files in {input_dir}...")

    if not os.path.isdir(input_dir):
        print(f"Error: Input directory not found at '{input_dir}'")
        return

    # List to store our simplified annotations
    parsed_annotations = []

    # Counters for statistics
    attribute_counts = defaultdict(lambda: defaultdict(int))

    # Get list of all json files to process
    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]

    # Use tqdm for a nice progress bar
    for filename in tqdm(json_files, desc=f"Processing {os.path.basename(input_dir)}"):
        file_path = os.path.join(input_dir, filename)

        with open(file_path, 'r') as f:
            try:
                item = json.load(f)
            except json.JSONDecodeError:
                print(f"Warning: Could not decode JSON from {filename}. Skipping.")
                continue

        image_name = item.get("name")
        if not image_name:
            continue

        # Extract the attributes we care about
        extracted_attrs = {}
        for attr in attributes:
            value = item.get("attributes", {}).get(attr, "undefined")
            extracted_attrs[attr] = value
            attribute_counts[attr][value] += 1

        parsed_annotations.append({
            "name": image_name,
            "attributes": extracted_attrs
        })

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save the new, clean list of annotations to a file
    with open(output_path, 'w') as f:
        json.dump(parsed_annotations, f, indent=4)

    print(f"Successfully parsed {len(parsed_annotations)} files.")
    print(f"Saved simplified annotations to {output_path}\n")

    # Print statistics
    for attr, counts in attribute_counts.items():
        print(f"--- Statistics for '{attr}' ---")
        for value, count in sorted(counts.items()):
            print(f"  {value}: {count} images")
        print("-" * (25 + len(attr)))


if __name__ == "__main__":
    # Install tqdm if you don't have it: pip install tqdm
    try:
        from tqdm import tqdm
    except ImportError:
        print("Please install tqdm for progress bars: pip install tqdm")
        exit()

    # Process both the training and validation label directories
    parse_and_save_labels_from_folder(TRAIN_LABELS_DIR, TRAIN_LABELS_OUT, ATTRIBUTES_TO_EXTRACT)
    parse_and_save_labels_from_folder(VAL_LABELS_DIR, VAL_LABELS_OUT, ATTRIBUTES_TO_EXTRACT)