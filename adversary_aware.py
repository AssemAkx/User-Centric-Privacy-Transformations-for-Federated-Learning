import os
import json
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from PIL import Image, ImageDraw
import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.multiprocessing as mp # NEW IMPORT for parallel processing

# =============================================================================
# 1. Configuration and Setup
# =============================================================================

# --- Build paths relative to the script's location for robustness ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_ROOT = os.path.join(SCRIPT_DIR, "bdd100k_images_100k")
LABELS_ROOT = os.path.join(SCRIPT_DIR, "bdd100k_labels")
PARSED_LABELS_DIR = os.path.join(SCRIPT_DIR,  "parsed_labels")


# --- Adversary-Aware Optimization Parameters ---
TAU_M = 0.1  # Machine adversary: Max confidence score allowed (e.g., 10%)
TAU_H = 0.08 # Human adversary: Max SSIM score allowed (e.g., 8% similarity)
DELTA = 1e-5 # A small, fixed failure probability for (epsilon, delta)-DP

# --- User-Desired Epsilon Range ---
DESIRED_EPSILON_RANGE = (0.1, 10.0) 

# --- Conceptual Sensitivity (as stated in the paper) ---
DELTA_F_CONCEPTUAL = 255

# --- All Object Categories to be Evaluated ---
ALL_OBJECT_CATEGORIES = [
    "car", "traffic sign", "traffic light", "person", "truck", 
    "bus", "bike", "rider", "motor", "train"
]


def get_image_from_annotation(annotation):
    """Loads a single image based on its annotation data."""
    image_name = annotation["name"]
    if not image_name.endswith('.jpg'):
        image_name += '.jpg'
    
    img_path = os.path.join(IMAGES_ROOT, "100k", "val", image_name)
    try:
        image = Image.open(img_path).convert("RGB")
        return image
    except FileNotFoundError:
        img_path = os.path.join(IMAGES_ROOT, "100k", "train", image_name)
        try:
            image = Image.open(img_path).convert("RGB")
            return image
        except FileNotFoundError:
            return None


# =============================================================================
# 2. Adversary Metric Calculation
# =============================================================================

def calculate_iou(boxA, boxB):
    """Calculates Intersection over Union (IoU) between two bounding boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def get_machine_confidence(model, model_labels, image_tensor, ground_truth_box, category_name, device):
    """
    Calculates the confidence score for the specific object we are targeting.
    """
    with torch.no_grad():
        prediction = model([image_tensor.to(device)])[0]

    gt_box_coords = [ground_truth_box['x1'], ground_truth_box['y1'], ground_truth_box['x2'], ground_truth_box['y2']]
    
    best_iou = 0
    confidence_at_best_iou = 0.0

    try:
        category_index = model_labels.index(category_name)
    except ValueError:
        return 0.0

    pred_boxes = prediction['boxes'].cpu().numpy()
    pred_labels = prediction['labels'].cpu().numpy()
    pred_scores = prediction['scores'].cpu().numpy()

    for i in range(len(pred_boxes)):
        if pred_labels[i] == category_index:
            iou = calculate_iou(gt_box_coords, pred_boxes[i])
            if iou > best_iou:
                best_iou = iou
                confidence_at_best_iou = pred_scores[i]
    
    if best_iou > 0.5:
        return confidence_at_best_iou
    else:
        return 0.0


def get_human_dissimilarity(original_tensor, noised_tensor, box):
    """Calculates the Structural Similarity Index (SSIM) within a bounding box."""
    x1, y1, x2, y2 = int(box['x1']), int(box['y1']), int(box['x2']), int(box['y2'])
    
    original_region = original_tensor[:, y1:y2, x1:x2]
    noised_region = noised_tensor[:, y1:y2, x1:x2]
    
    original_np = original_region.permute(1, 2, 0).numpy()
    noised_np = noised_region.permute(1, 2, 0).numpy()
    
    similarity_index = ssim(original_np, noised_np, data_range=1.0, channel_axis=-1)
    
    return similarity_index

# =============================================================================
# 3. The Optimization Process
# =============================================================================

def find_optimal_noise(image, obj, adversary_model, model_labels, device):
    """
    Finds the optimal noise multiplier (z*) that satisfies all constraints.
    """
    box = obj['box2d']
    transform = transforms.ToTensor()
    original_image_tensor = transform(image)

    noise_multipliers_to_test = np.linspace(0.0, 1.0, 21)
    
    best_z = 1.0
    effective_epsilon = None
    found_solution = False

    for z in noise_multipliers_to_test:
        sensitivity_implementation = 1.0
        sigma = sensitivity_implementation * z
        
        sigma_conceptual = DELTA_F_CONCEPTUAL * z
        if sigma_conceptual > 0:
            current_epsilon = (np.sqrt(2 * np.log(1.25 / DELTA)) * DELTA_F_CONCEPTUAL) / sigma_conceptual
        else:
            current_epsilon = float('inf')

        epsilon_in_range = DESIRED_EPSILON_RANGE[0] <= current_epsilon <= DESIRED_EPSILON_RANGE[1]

        noisy_image_tensor = original_image_tensor.clone()
        x1, y1, x2, y2 = int(box['x1']), int(box['y1']), int(box['x2']), int(box['y2'])
        region = noisy_image_tensor[:, y1:y2, x1:x2]
        noise = torch.randn_like(region) * sigma
        noisy_region = region + noise
        noisy_image_tensor[:, y1:y2, x1:x2] = torch.clamp(noisy_region, 0, 1)

        confidence = get_machine_confidence(adversary_model, model_labels, noisy_image_tensor, box, obj['category'], device)
        similarity = get_human_dissimilarity(original_image_tensor, noisy_image_tensor, box)

        if confidence <= TAU_M and similarity <= TAU_H and epsilon_in_range:
            best_z = z
            found_solution = True
            effective_epsilon = current_epsilon
            break

    if not found_solution:
        return None, None

    return best_z, effective_epsilon

# --- NEW: Worker function to be run in parallel on each GPU ---
def worker(gpu_id, annotations_chunk):
    """
    Worker process that handles a chunk of the dataset on a specific GPU.
    """
    # Set the device for this specific worker process
    device = torch.device(f"cuda:{gpu_id}")
    print(f"Worker started on GPU {gpu_id}")

    # Each worker loads its own copy of the model onto its assigned GPU
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    adversary_model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.1)
    adversary_model = adversary_model.to(device)
    adversary_model.eval()
    model_labels = weights.meta["categories"]

    # Dictionary to store results from this worker
    worker_epsilons = {category: [] for category in ALL_OBJECT_CATEGORIES}

    for annotation in annotations_chunk:
        image = get_image_from_annotation(annotation)
        if image is None:
            continue

        for category in ALL_OBJECT_CATEGORIES:
            sensitive_objects = []
            for obj in annotation.get('labels', []):
                if obj['category'] == category:
                    box = obj.get('box2d')
                    if box:
                        width = box['x2'] - box['x1']
                        height = box['y2'] - box['y1']
                        if width > 50 and height > 50:
                            sensitive_objects.append(obj)
            
            for obj in sensitive_objects:
                _, effective_eps = find_optimal_noise(image, obj, adversary_model, model_labels, device)
                if effective_eps is not None:
                    worker_epsilons[category].append(effective_eps)

    return worker_epsilons


if __name__ == "__main__":
    # Ensure multiprocessing starts correctly
    mp.set_start_method('spawn', force=True)

    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        print("Please install scikit-image: pip install scikit-image")
        exit()

    # Load all annotations in the main process
    val_annotations_path = os.path.join(PARSED_LABELS_DIR, "val_annotations.json")
    with open(val_annotations_path) as f:
        val_annotations = json.load(f)

    # --- NEW: Split the dataset for parallel processing ---
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        raise SystemError("No CUDA GPUs found. This script requires GPUs.")
    
    print(f"Found {num_gpus} GPUs. Distributing workload...")
    
    chunk_size = len(val_annotations) // num_gpus
    chunks = [val_annotations[i:i + chunk_size] for i in range(0, len(val_annotations), chunk_size)]
    
    # Create a pool of worker processes
    with mp.Pool(processes=num_gpus) as pool:
        # Map each chunk to a worker on a different GPU
        results = pool.starmap(worker, zip(range(num_gpus), chunks))

    # --- NEW: Aggregate results from all workers ---
    final_epsilons = {category: [] for category in ALL_OBJECT_CATEGORIES}
    for worker_result in results:
        for category, epsilons in worker_result.items():
            final_epsilons[category].extend(epsilons)

    # --- Print the final aggregated report ---
    print("\n\n======================================================")
    print(f"  AVERAGE OPTIMAL EPSILON PER CATEGORY (within range {DESIRED_EPSILON_RANGE})")
    print("======================================================")
    for category, epsilons in final_epsilons.items():
        if epsilons:
            average_epsilon = np.mean(epsilons)
            num_objects = len(epsilons)
            print(f"- {category:<15}: ε ≈ {average_epsilon:.3f} (from {num_objects} objects)")
        else:
            print(f"- {category:<15}: No objects found that satisfy all constraints.")
    print("======================================================")