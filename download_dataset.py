"""
download_dataset.py (v2 - uses MediaPipe Hands for better Kaggle image detection)
==================================================================================
The Kaggle ASL Alphabet images are close-up 200x200 hand shots.
MediaPipe Holistic needs full-body context and often fails on these.
MediaPipe Hands works much better for isolated hand images.

For the landmark vector we use:
  - Right hand: 21 x 3 = 63 values
  - Left hand:  21 x 3 = 63 values
  - Total: 126 values (simpler but more accurate for this dataset)

Usage:
    python download_dataset.py --kaggle --max 2000
    python download_dataset.py --synthetic
"""

import os
import sys
import argparse
import numpy as np
import cv2
from pathlib import Path

DATA_DIR  = "data"
MODEL_DIR = "models"
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

ASL_CLASSES = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z',
    'del','nothing','space'
]

# ── Extract landmarks using MediaPipe Hands ────────────────────────────────────
def extract_hand_landmarks(image_rgb, hands):
    """
    Extract hand landmark vector from image using MediaPipe Hands.
    Returns 126-dim vector: left_hand(63) + right_hand(63)
    Falls back to trying both orientations if first attempt fails.
    """
    import mediapipe as mp

    results = hands.process(image_rgb)

    lh = np.zeros(63, dtype=np.float32)
    rh = np.zeros(63, dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            vec = np.array([[lm.x, lm.y, lm.z]
                            for lm in hand_lm.landmark],
                           dtype=np.float32).flatten()
            label = handedness.classification[0].label
            if label == 'Left':
                lh = vec
            else:
                rh = vec

    return np.concatenate([lh, rh])  # 126-dim


def extract_hand_landmarks_augmented(image_rgb, hands):
    """
    Try original + flipped image to maximise detection rate.
    Kaggle images are sometimes mirrored.
    """
    vec = extract_hand_landmarks(image_rgb, hands)

    # If no hand detected, try flipped image
    if np.all(vec == 0):
        flipped = cv2.flip(image_rgb, 1)
        vec = extract_hand_landmarks(flipped, hands)

    # If still nothing, try with enhanced contrast
    if np.all(vec == 0):
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        enhanced = cv2.equalizeHist(gray)
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        vec = extract_hand_landmarks(enhanced_rgb, hands)

    return vec


# ── Download from Kaggle ───────────────────────────────────────────────────────
def download_kaggle():
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.isfile(kaggle_json):
        print("kaggle.json not found at ~/.kaggle/kaggle.json")
        sys.exit(1)

    print("Downloading ASL Alphabet dataset from Kaggle (~1 GB)...")
    os.makedirs("raw_dataset", exist_ok=True)
    os.system("kaggle datasets download -d grassknoted/asl-alphabet -p raw_dataset --unzip")
    print("Download complete.")

    # Find the training folder
    for candidate in [
        "raw_dataset/asl_alphabet_train/asl_alphabet_train",
        "raw_dataset/asl_alphabet_train",
        "raw_dataset",
    ]:
        if os.path.isdir(candidate):
            subdirs = [d for d in os.listdir(candidate)
                      if os.path.isdir(os.path.join(candidate, d))]
            if len(subdirs) >= 20:
                print(f"Found dataset at: {candidate}")
                return candidate

    print("Could not find dataset folder. Check raw_dataset/ manually.")
    sys.exit(1)


# ── Process image folder ───────────────────────────────────────────────────────
def process_image_folder(root_folder, max_per_class=2000):
    import mediapipe as mp
    from tqdm import tqdm

    root = Path(root_folder)
    all_landmarks = []
    all_labels    = []
    detection_stats = {}

    mp_hands = mp.solutions.hands

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3,  # lower threshold for close-up images
        model_complexity=1,
    ) as hands:

        for label_idx, class_name in enumerate(ASL_CLASSES):
            # Find class folder
            class_dir = root / class_name
            if not class_dir.exists():
                matches = list(root.glob(f"*{class_name}*"))
                if not matches:
                    print(f"  No folder for '{class_name}', skipping.")
                    continue
                class_dir = matches[0]

            images = (list(class_dir.glob("*.jpg")) +
                     list(class_dir.glob("*.png")) +
                     list(class_dir.glob("*.jpeg")))
            images = images[:max_per_class]

            detected = 0
            class_lm = []

            for img_path in tqdm(images, desc=f"[{label_idx+1:2d}/29] {class_name:8s}", ncols=70):
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue

                # Resize to 400x400 - helps MediaPipe detect better
                img_bgr = cv2.resize(img_bgr, (400, 400))
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                vec = extract_hand_landmarks_augmented(img_rgb, hands)

                # For 'nothing' class, zero vectors are valid
                if class_name == 'nothing' or not np.all(vec == 0):
                    class_lm.append(vec)
                    all_labels.append(label_idx)
                    if not np.all(vec == 0):
                        detected += 1

            detection_rate = detected / len(images) if images else 0
            detection_stats[class_name] = f"{detected}/{len(images)} ({detection_rate:.0%})"
            all_landmarks.extend(class_lm)
            print(f"  {class_name}: {detected}/{len(images)} hands detected ({detection_rate:.0%})")

    print("\nDetection summary:")
    for cls, stat in detection_stats.items():
        print(f"  {cls}: {stat}")

    return np.array(all_landmarks, dtype=np.float32), np.array(all_labels, dtype=np.int32)


# ── Synthetic dataset ──────────────────────────────────────────────────────────
def generate_synthetic_dataset(n_per_class=300):
    print("Generating synthetic demo dataset (126-dim hand landmarks)...")
    np.random.seed(42)
    all_lm, all_lb = [], []

    for label_idx in range(len(ASL_CLASSES)):
        base = np.random.randn(126).astype(np.float32) * 0.1
        base[label_idx * 4 % 126] += 2.0
        for _ in range(n_per_class):
            sample = base + np.random.randn(126).astype(np.float32) * 0.03
            all_lm.append(sample)
            all_lb.append(label_idx)

    X = np.array(all_lm, dtype=np.float32)
    y = np.array(all_lb, dtype=np.int32)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ── Save ───────────────────────────────────────────────────────────────────────
def save_dataset(X, y):
    np.save(os.path.join(DATA_DIR, "landmarks.npy"), X)
    np.save(os.path.join(DATA_DIR, "labels.npy"),    y)
    np.save(os.path.join(DATA_DIR, "classes.npy"),   np.array(ASL_CLASSES))
    print(f"\nSaved {len(y)} samples, shape: {X.shape}")
    for i, c in enumerate(ASL_CLASSES):
        count = int((y == i).sum())
        print(f"  {c}: {count}")


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle",    action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--folder",    type=str)
    parser.add_argument("--max",       type=int, default=2000)
    args = parser.parse_args()

    if args.synthetic:
        X, y = generate_synthetic_dataset()
        save_dataset(X, y)

    elif args.kaggle:
        folder = download_kaggle()
        print(f"\nExtracting landmarks from {folder}...")
        X, y = process_image_folder(folder, max_per_class=args.max)
        save_dataset(X, y)

    elif args.folder:
        X, y = process_image_folder(args.folder, max_per_class=args.max)
        save_dataset(X, y)

    else:
        parser.print_help()
