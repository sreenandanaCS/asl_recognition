"""
download_dataset.py
====================
Downloads the ASL Alphabet dataset and extracts landmarks using MediaPipe,
saving them as numpy arrays ready for training.

Dataset: Kaggle ASL Alphabet (87,000 images, 29 classes A-Z + SPACE, DELETE, NOTHING)
Alternative: Uses a built-in synthetic dataset if Kaggle is unavailable.

Usage:
    # Option A - Kaggle dataset (best accuracy)
    pip install kaggle
    # Place your kaggle.json API key in ~/.kaggle/kaggle.json
    python download_dataset.py --kaggle

    # Option B - Synthetic demo dataset (no internet needed)
    python download_dataset.py --synthetic

    # Option C - Use your own image folder
    python download_dataset.py --folder /path/to/asl_images
"""

import os
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path
import mediapipe as mp
from tqdm import tqdm

DATA_DIR  = "data"
MODEL_DIR = "models"
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ASL classes - 29 classes matching the Kaggle dataset
ASL_CLASSES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'del','nothing','space'
]

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_holistic = mp.solutions.holistic

def extract_landmarks_from_image(image_rgb, holistic):
    """Extract 1662-dim landmark vector from a single RGB image."""
    results = holistic.process(image_rgb)

    # Pose (33 × 4)
    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                         for lm in results.pose_landmarks.landmark], dtype=np.float32).flatten()
    else:
        pose = np.zeros(33 * 4, dtype=np.float32)

    # Face (468 × 3)
    if results.face_landmarks:
        face = np.array([[lm.x, lm.y, lm.z]
                         for lm in results.face_landmarks.landmark], dtype=np.float32).flatten()
    else:
        face = np.zeros(468 * 3, dtype=np.float32)

    # Left hand (21 × 3)
    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.left_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        lh = np.zeros(21 * 3, dtype=np.float32)

    # Right hand (21 × 3)
    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z]
                       for lm in results.right_hand_landmarks.landmark], dtype=np.float32).flatten()
    else:
        rh = np.zeros(21 * 3, dtype=np.float32)

    return np.concatenate([pose, face, lh, rh])  # 1662-dim


# ── Option A: Kaggle dataset ──────────────────────────────────────────────────
def download_kaggle():
    try:
        import kaggle
    except ImportError:
        print("Installing kaggle …")
        os.system("pip install kaggle -q")
        import kaggle

    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.isfile(kaggle_json):
        print("\n❌ kaggle.json not found at ~/.kaggle/kaggle.json")
        print("Steps to get it:")
        print("  1. Go to https://www.kaggle.com → Account → API → Create New Token")
        print("  2. Move the downloaded kaggle.json to ~/.kaggle/kaggle.json")
        print("  3. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)

    print("Downloading ASL Alphabet dataset from Kaggle (~1 GB) …")
    os.makedirs("raw_dataset", exist_ok=True)
    os.system("kaggle datasets download -d grassknoted/asl-alphabet -p raw_dataset --unzip")
    print("✅ Download complete.")
    return "raw_dataset/asl_alphabet_train/asl_alphabet_train"


# ── Option C: Custom folder ───────────────────────────────────────────────────
def use_custom_folder(folder_path):
    if not os.path.isdir(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        sys.exit(1)
    return folder_path


# ── Process image folder → landmarks ─────────────────────────────────────────
def process_image_folder(root_folder, max_per_class=500):
    """
    Walks root_folder expecting subfolders named after each class.
    Extracts landmarks from up to max_per_class images per class.
    """
    root = Path(root_folder)
    all_landmarks = []
    all_labels    = []

    with mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.3,
    ) as holistic:

        for label_idx, class_name in enumerate(ASL_CLASSES):
            class_dir = root / class_name
            if not class_dir.exists():
                # Try uppercase/lowercase variants
                matches = list(root.glob(f"*{class_name}*"))
                if not matches:
                    print(f"  ⚠ No folder for class '{class_name}', skipping.")
                    continue
                class_dir = matches[0]

            images = list(class_dir.glob("*.jpg")) + \
                     list(class_dir.glob("*.png")) + \
                     list(class_dir.glob("*.jpeg"))
            images = images[:max_per_class]

            print(f"  [{label_idx+1:2d}/{len(ASL_CLASSES)}] {class_name}: {len(images)} images")

            for img_path in tqdm(images, desc=f"    {class_name}", leave=False):
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                vec = extract_landmarks_from_image(img_rgb, holistic)
                all_landmarks.append(vec)
                all_labels.append(label_idx)

    return np.array(all_landmarks, dtype=np.float32), np.array(all_labels, dtype=np.int32)


# ── Option B: Synthetic dataset (demo only) ───────────────────────────────────
def generate_synthetic_dataset(n_per_class=200):
    """
    Generates random landmark vectors with class-specific perturbations.
    Useful for testing the full pipeline without real data.
    NOTE: A model trained on this will NOT recognize real ASL gestures.
    """
    print("Generating synthetic demo dataset …")
    np.random.seed(42)
    all_landmarks = []
    all_labels    = []

    for label_idx in range(len(ASL_CLASSES)):
        # Each class gets a slightly different mean vector
        base = np.random.randn(1662).astype(np.float32) * 0.1
        base[label_idx * 10 % 1662] += 2.0  # class-specific spike

        for _ in range(n_per_class):
            sample = base + np.random.randn(1662).astype(np.float32) * 0.05
            all_landmarks.append(sample)
            all_labels.append(label_idx)

    X = np.array(all_landmarks, dtype=np.float32)
    y = np.array(all_labels,    dtype=np.int32)

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ── Save ──────────────────────────────────────────────────────────────────────
def save_dataset(X, y):
    np.save(os.path.join(DATA_DIR, "landmarks.npy"), X)
    np.save(os.path.join(DATA_DIR, "labels.npy"),    y)
    np.save(os.path.join(DATA_DIR, "classes.npy"),   np.array(ASL_CLASSES))
    print(f"\n✅ Saved {len(y)} samples to {DATA_DIR}/")
    print(f"   Shape: {X.shape}")
    class_counts = {ASL_CLASSES[i]: int((y == i).sum()) for i in range(len(ASL_CLASSES))}
    print(f"   Classes: {class_counts}")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle",    action="store_true", help="Download from Kaggle")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic demo data")
    parser.add_argument("--folder",    type=str,            help="Use local image folder")
    parser.add_argument("--max",       type=int, default=500, help="Max images per class")
    args = parser.parse_args()

    if args.synthetic:
        X, y = generate_synthetic_dataset()
        save_dataset(X, y)

    elif args.kaggle:
        folder = download_kaggle()
        print("\nExtracting landmarks …")
        X, y = process_image_folder(folder, max_per_class=args.max)
        save_dataset(X, y)

    elif args.folder:
        print(f"\nExtracting landmarks from {args.folder} …")
        X, y = process_image_folder(args.folder, max_per_class=args.max)
        save_dataset(X, y)

    else:
        parser.print_help()
        print("\n💡 Quick start (no internet): python download_dataset.py --synthetic")
