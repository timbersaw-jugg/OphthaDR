
import random
from pathlib import Path

import yaml
import torch
import pandas as pd
import numpy as np
from PIL import Image

from src.model import build_model
from src.transforms import get_val_transforms


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = PROJECT_ROOT / "data/kaggle/labels.csv"
IMAGE_DIR = PROJECT_ROOT / "data/kaggle/images"
CONFIG_PATH = PROJECT_ROOT / "configs/config.yaml"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "experiments/mul4_sampler/best_model.pth"
)

SEED = 42

LABEL_MAP = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative",
}

IMAGE_EXTENSIONS = [".jpeg", ".jpg", ".png", ".tif", ".tiff"]


# --------------------------------------------------
# 2. Device selection
# --------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


device = get_device()
print(f"\nInference device: {device}")


# --------------------------------------------------
# 3. Load model and validation transforms
# --------------------------------------------------

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

model = build_model(cfg, load_pretrained=False)

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict, strict=True)
model.to(device)
model.eval()

transforms = get_val_transforms(cfg)

print("IDRiD-trained checkpoint loaded successfully.")


# --------------------------------------------------
# 4. Load Kaggle ground-truth labels
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

df = df[["image", "level"]].copy()
df["level"] = df["level"].astype(int)


# --------------------------------------------------
# 5. Randomly select one image per class
# --------------------------------------------------

random.seed(SEED)

selected = []

for class_id in sorted(LABEL_MAP.keys()):

    class_df = df[df["level"] == class_id]

    if class_df.empty:
        print(f"WARNING: No samples for class {class_id}")
        continue

    sample = class_df.sample(
        n=1,
        random_state=SEED + class_id
    ).iloc[0]

    selected.append({
        "image": str(sample["image"]),
        "ground_truth": int(sample["level"]),
    })


# Sort selected images by numeric patient/image ID.
# This is identifier order, not actual capture chronology.
def image_sort_key(item):
    stem = Path(item["image"]).stem
    digits = "".join(c for c in stem if c.isdigit())

    return (
        int(digits) if digits else float("inf"),
        stem.lower()
    )


selected.sort(key=image_sort_key)


# --------------------------------------------------
# 6. Resolve image filename
# --------------------------------------------------

def resolve_image_path(image_name):

    image_stem = Path(image_name).stem

    for ext in IMAGE_EXTENSIONS:
        candidate = IMAGE_DIR / f"{image_stem}{ext}"

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Image not found: {image_name} in {IMAGE_DIR}"
    )


# --------------------------------------------------
# 7. Run predictions
# --------------------------------------------------

results = []

print("\n" + "=" * 85)
print("CROSS-DATASET EVALUATION: IDRiD TRAINED MODEL -> KAGGLE")
print("=" * 85)

with torch.inference_mode():

    for item in selected:

        image_path = resolve_image_path(item["image"])
        ground_truth = item["ground_truth"]

        pil_img = Image.open(image_path).convert("RGB")

        image_tensor = (
            transforms(pil_img)
            .unsqueeze(0)
            .to(device)
        )

        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_class = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[predicted_class].item())

        correct = predicted_class == ground_truth

        results.append({
            "image": image_path.name,
            "ground_truth": ground_truth,
            "prediction": predicted_class,
            "confidence": confidence,
            "correct": correct,
        })

        print(f"\nImage       : {image_path.name}")
        print(
            f"Ground truth: {ground_truth} - "
            f"{LABEL_MAP[ground_truth]}"
        )
        print(
            f"Prediction  : {predicted_class} - "
            f"{LABEL_MAP[predicted_class]}"
        )
        print(f"Confidence  : {confidence:.2%}")
        print(f"Result      : {'CORRECT' if correct else 'INCORRECT'}")

        print("Probabilities:")
        for class_id, probability in enumerate(probabilities.tolist()):
            print(
                f"  {class_id} - {LABEL_MAP[class_id]}: "
                f"{probability:.4f}"
            )


# --------------------------------------------------
# 8. Summary
# --------------------------------------------------

print("\n" + "=" * 85)
print("EVALUATION SUMMARY")
print("=" * 85)

correct_count = sum(r["correct"] for r in results)
total_count = len(results)

for result in results:
    print(
        f"{result['image']:25s} | "
        f"GT: {result['ground_truth']} | "
        f"Pred: {result['prediction']} | "
        f"{'PASS' if result['correct'] else 'FAIL'}"
    )

if total_count:
    print(
        f"\nCorrect: {correct_count}/{total_count}"
        f" | Accuracy: {correct_count / total_count:.2%}"
    )

print("\nEvaluation completed.")
