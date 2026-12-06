#!/usr/bin/env python3
"""
prepare_asl_alphabet.py — Extract Landmarks + Train Model for ASL Alphabet (Kaggle)
====================================================================================
Sibling script to prepare_bisindo_alphabet.py. Deliberately mirrors its structure,
feature format, augmentation strategy, and model architecture so the two languages
are interchangeable at inference time in the browser — same input shape (86),
same output convention (softmax over labels.json, index-aligned).

Dataset (Kaggle):
  grassknoted/asl-alphabet
    asl_alphabet_train/asl_alphabet_train/<LETTER>/*.jpg   ← ~3000 images/class
    asl_alphabet_train/asl_alphabet_train/nothing/*.jpg
    asl_alphabet_train/asl_alphabet_train/space/*.jpg      ← NOT USED (not part of A-Z)
    asl_alphabet_train/asl_alphabet_train/del/*.jpg        ← NOT USED (not part of A-Z)
    asl_alphabet_test/asl_alphabet_test/<LETTER>_test.jpg  ← only 1/class, not enough
                                                              for validation; we do our
                                                              own stratified split of
                                                              the train folder instead.

Why NOT the 1,352-image subsample used in this project's basic-cnn.ipynb /
interpret-sign-language-with-deep-learning.ipynb: that subsample is small and the
resulting image-CNN overfit (76.7% val accuracy, confidences as low as 36% on
correct predictions). The full ~87,000-image dataset above, run through the same
landmark-extraction + augmentation pipeline that produced the BISINDO model, is a
straightforward quality upgrade using assets already available on Kaggle.

ASL fingerspelling is one-handed. Rather than inventing a separate 42-dim feature
format for ASL, this script reuses prepare_bisindo_alphabet.py's EXISTING
`make_features_single_hand()` path, which already zero-pads the unused hand slot
to produce an 86-dim vector. Net effect: ASL and BISINDO models take an IDENTICAL
input tensor shape, so the browser only needs one feature-extraction function,
not two — same 86-number vector, same normalization, fed to whichever of the two
models is currently active. Less code shipped to Replit, less to get wrong.

J and Z involve motion in real ASL and are only APPROXIMATED here as static held
poses (matching how this dataset itself represents them — see the dataset's J/Z
sample images). This is a known, accepted accuracy limitation, not a bug.

REQUIRED first cell (not included in this script — add it to the notebook):
  !pip install mediapipe tensorflowjs -q

Usage (Kaggle Notebook, run in order):
  !python prepare_asl_alphabet.py extract
  !python prepare_asl_alphabet.py train
  !python prepare_asl_alphabet.py stats
  # or: !python prepare_asl_alphabet.py all

Output:
  /kaggle/working/dataset_asl_alphabet/<LETTER>/landmarks.npy  shape=(N, 86)
  /kaggle/working/tfjs_model/model.json + group1-shard*.bin     ← browser-ready
  /kaggle/working/labels.json                                    ← index-ordered
  /kaggle/working/asl_alphabet_model.keras                       ← provenance only
  /kaggle/working/asl_web_model.zip           ← THE deliverable: unzip → /models/asl/

Feature spec (MUST match prepare_bisindo_alphabet.py and the browser-side
extractor exactly — see MODEL_ASSET_MANIFEST.md):
  86 floats = [hand_42, zeros_42, 0.0, 0.0]   (ASL is always single-hand)
  hand_42: 21 MediaPipe landmarks x (x, y), landmark-index order 0-20,
  bbox-normalized to [0, 1] (Bohacek normalization) using that hand's own
  bounding box.
"""

import argparse
import json
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# ─── Kaggle paths ────────────────────────────────────────────────────────────
DATASET_ROOT = Path("/kaggle/input/asl-alphabet/asl_alphabet_train/asl_alphabet_train")

WORKING_DIR = Path("/kaggle/working")
SAVE_DIR = WORKING_DIR / "dataset_asl_alphabet"

# ─── Constants (identical contract to prepare_bisindo_alphabet.py) ──────────
NUM_LANDMARKS = 21
NUM_FEATURES_PER_HAND = NUM_LANDMARKS * 2   # 42
NUM_FEATURES = NUM_FEATURES_PER_HAND * 2 + 2  # 86 — same shape as BISINDO

# ASL alphabet is one-handed; letters map 1:1 to folder names. "nothing" -> NOTHING.
# "space" and "del" folders exist in the raw dataset but are intentionally excluded:
# this product only spells A-Z names, it has no use for space/delete signs.
EXPECTED_CLASSES = sorted([
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "NOTHING",
])
EXCLUDED_FOLDERS = {"space", "del"}

mp_hands = mp.solutions.hands


# ═══════════════════════════════════════════════════════════════════════════════
#  NORMALIZATION + FEATURES  (identical to prepare_bisindo_alphabet.py — kept
#  duplicated here rather than imported, so each Kaggle notebook is self-contained)
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_hand(coords: np.ndarray) -> np.ndarray:
    """Bohacek bbox-normalization: (21, 2) -> 42 floats in [0, 1]."""
    min_xy = coords.min(axis=0)
    max_xy = coords.max(axis=0)
    span = max_xy - min_xy
    span = np.maximum(span, 1e-6)
    norm = (coords - min_xy) / span
    return norm.flatten()


def make_features_single_hand(hand: np.ndarray) -> np.ndarray:
    """86-dim feature from a single hand (zero-pad the unused second slot).

    ASL is one-handed, so every sample goes through this path — never the
    two-hand path. This keeps the tensor shape identical to BISINDO's.
    """
    hand_norm = normalize_hand(hand)
    zeros = np.zeros(42, dtype=np.float32)
    offset = np.zeros(2, dtype=np.float32)
    return np.concatenate([hand_norm, zeros, offset]).astype(np.float32)


def extract_primary_hand(landmarks_list):
    """Return (21, 2) coords for the first detected hand, or None."""
    if not landmarks_list:
        return None
    lm = landmarks_list[0]
    return np.array([[l.x, l.y] for l in lm.landmark], dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  AUGMENTATION (identical strategy to prepare_bisindo_alphabet.py's single-hand path)
# ═══════════════════════════════════════════════════════════════════════════════

def _flip_hand(coords: np.ndarray) -> np.ndarray:
    flipped = coords.copy()
    flipped[:, 0] = 1.0 - flipped[:, 0]
    return flipped


def augment_single_hand(hand: np.ndarray) -> list[np.ndarray]:
    """~28 augmented feature vectors per source image. Mirrors
    prepare_bisindo_alphabet.py's augment_single_hand exactly, so both
    languages get comparable robustness to hand size, rotation, and jitter."""
    results = []
    results.append(make_features_single_hand(hand))

    flipped = _flip_hand(hand)
    results.append(make_features_single_hand(flipped))

    cx, cy = hand[:, 0].mean(), hand[:, 1].mean()
    for angle_deg in [-25, -20, -15, -10, -5, 5, 10, 15, 20, 25]:
        rad = np.radians(angle_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        r = hand.copy()
        dx = r[:, 0] - cx
        dy = r[:, 1] - cy
        r[:, 0] = dx * cos_a - dy * sin_a + cx
        r[:, 1] = dx * sin_a + dy * cos_a + cy
        results.append(make_features_single_hand(r))

    for scale in [0.80, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 1.20]:
        sc = hand.copy()
        sc[:, 0] = (sc[:, 0] - cx) * scale + cx
        sc[:, 1] = (sc[:, 1] - cy) * scale + cy
        results.append(make_features_single_hand(sc))

    rng = np.random.default_rng()
    for std in [0.003, 0.005, 0.008, 0.010]:
        for _ in range(2):
            noisy = hand + rng.normal(0, std, hand.shape).astype(np.float32)
            results.append(make_features_single_hand(noisy))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 1: EXTRACT LANDMARKS
# ═══════════════════════════════════════════════════════════════════════════════

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(root: Path) -> dict[str, list[Path]]:
    """folder-per-class -> {LETTER: [img_paths]}. Excludes space/del folders,
    maps 'nothing' -> NOTHING, everything else uppercased 1:1."""
    out: dict[str, list[Path]] = {}
    if not root.exists():
        return out
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.lower() in EXCLUDED_FOLDERS:
            continue
        letter = "NOTHING" if sub.name.lower() == "nothing" else sub.name.upper()
        imgs = sorted(f for f in sub.iterdir() if f.suffix.lower() in IMG_EXTS)
        if imgs:
            out.setdefault(letter, []).extend(imgs)
    return out


def _process_images(letter: str, images: list[Path], hands) -> list[np.ndarray]:
    samples: list[np.ndarray] = []
    detected = 0
    skipped = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            skipped += 1
            continue

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = hands.process(img)

        if result.multi_hand_landmarks:
            hand = extract_primary_hand(result.multi_hand_landmarks)
            if hand is not None:
                samples.extend(augment_single_hand(hand))
                detected += 1
            else:
                skipped += 1
        elif letter == "NOTHING":
            feats = np.zeros(NUM_FEATURES, dtype=np.float32)
            samples.append(feats)
            rng = np.random.default_rng()
            for _ in range(4):
                noisy = rng.normal(0, 0.01, NUM_FEATURES).astype(np.float32)
                samples.append(noisy)
        else:
            skipped += 1

    print(f"    {letter:>8s}:  detected={detected:<5} skip={skipped:<5} "
          f"-> {len(samples):>6} features")
    return samples


def extract_all(letters: list[str] | None = None, max_per_class: int | None = 600):
    """Extract landmarks from the ASL alphabet dataset.

    max_per_class caps how many source images are processed per letter before
    augmentation (each becomes ~28 samples). The raw dataset has ~3000
    images/class; capping keeps extraction time and class balance reasonable
    versus BISINDO's much smaller per-class counts (~350-450). Raise or set to
    None for a larger/full run if extraction time on Kaggle allows it.
    """
    combined = _collect_images(DATASET_ROOT)

    if not combined:
        print(f"\n[ERROR] No images found under {DATASET_ROOT}. "
              f"Check that the 'grassknoted/asl-alphabet' dataset is attached.")
        return 0

    if letters is None:
        letters_sorted = sorted(combined.keys())
    else:
        letters_sorted = sorted(l.upper() for l in letters if l.upper() in combined)

    print(f"\nFound dataset at {DATASET_ROOT}")
    print(f"Will process {len(letters_sorted)} classes: {letters_sorted}")
    print(f"Output: {SAVE_DIR}\n")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    per_class_summary: dict[str, int] = {}

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,          # ASL is one-handed — never look for a 2nd hand
        min_detection_confidence=0.3,
    ) as hands:
        print("-- extraction --------------------------------------------")
        for letter in letters_sorted:
            imgs = combined.get(letter, [])
            if max_per_class is not None:
                imgs = imgs[:max_per_class]
            if not imgs:
                print(f"    {letter:>8s}:  (empty, skipped)")
                continue
            print(f"  [{letter}] {len(imgs)} source images")
            samples = _process_images(letter, imgs, hands)
            if samples:
                save_dir = SAVE_DIR / letter
                save_dir.mkdir(parents=True, exist_ok=True)
                arr = np.array(samples, dtype=np.float32)
                np.save(save_dir / "landmarks.npy", arr)
                total += len(samples)
                per_class_summary[letter] = len(samples)

    print(f"\n{'-'*60}")
    print(f"  Total: {total} samples from {len(per_class_summary)} classes")
    if per_class_summary:
        mn = min(per_class_summary.values())
        mx = max(per_class_summary.values())
        print(f"  Min: {mn} ({min(per_class_summary, key=per_class_summary.get)})  "
              f"Max: {mx} ({max(per_class_summary, key=per_class_summary.get)})  "
              f"Ratio: {mx/max(mn,1):.1f}x")
    print(f"{'-'*60}\n")
    return total


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 2: TRAIN MODEL  (identical architecture to prepare_bisindo_alphabet.py,
#  so behavior/latency in the browser is symmetric between the two languages)
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset():
    X_all, y_all = [], []
    labels = sorted(
        d.name for d in SAVE_DIR.iterdir()
        if d.is_dir() and (d / "landmarks.npy").exists()
        and not d.name.startswith("_")
    )

    if not labels:
        raise FileNotFoundError(f"No data in {SAVE_DIR}. Run 'extract' first!")

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    for lbl in labels:
        arr = np.load(SAVE_DIR / lbl / "landmarks.npy")
        X_all.append(arr)
        y_all.extend([label_to_idx[lbl]] * len(arr))

    X = np.concatenate(X_all, axis=0)
    y = np.array(y_all, dtype=np.int32)

    print(f"Dataset: {len(X)} samples, {len(labels)} classes, {X.shape[1]} features")
    print(f"Labels: {labels}\n")

    return X, y, labels


def train_model(epochs: int = 150, batch_size: int = 128):
    """Train Dense classifier for ASL alphabet -> export TFJS.
    Architecture intentionally identical to prepare_bisindo_alphabet.py."""
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    X, y, labels = load_dataset()
    num_classes = len(labels)

    assert X.shape[1] == NUM_FEATURES, (
        f"Feature dimension mismatch: got {X.shape[1]}, expected {NUM_FEATURES}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    unique, counts = np.unique(y_train, return_counts=True)
    min_count = counts.min()
    max_count = counts.max()
    print(f"    Class balance: min={min_count}, max={max_count}, "
          f"ratio={max_count/max(min_count,1):.1f}x\n")

    total_samples = len(y_train)
    class_weight = {}
    for c, cnt in zip(unique, counts):
        class_weight[int(c)] = total_samples / (num_classes * cnt)

    def augment(x):
        noise = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=0.01)
        return x + noise

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_ds = train_ds.shuffle(len(X_train)).batch(batch_size)
    train_ds = train_ds.map(lambda x, y: (augment(x), y))
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(NUM_FEATURES,)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=20, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6
        ),
    ]

    print(f"\nTraining {epochs} epochs...\n")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nVal accuracy: {val_acc:.4f}")

    y_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    print(f"\nPer-class accuracy:")
    for i, lbl in enumerate(labels):
        mask = y_val == i
        if mask.sum() == 0:
            continue
        acc = (y_pred[mask] == i).mean()
        flag = "  <-- check J/Z: motion letters approximated as static" if lbl in ("J", "Z") else ""
        print(f"    {lbl:>8s}: {acc:.3f} ({mask.sum()} samples){flag}")

    from collections import Counter
    confusions = Counter()
    for true, pred in zip(y_val, y_pred):
        if true != pred:
            confusions[(labels[true], labels[pred])] += 1

    if confusions:
        print(f"\nTop confusions:")
        for (true_lbl, pred_lbl), count in confusions.most_common(10):
            print(f"    {true_lbl} -> {pred_lbl}: {count}x")

    # ─── Export TensorFlow.js (PRIMARY — this is what the web app loads) ──
    import tensorflowjs as tfjs

    tfjs_dir = WORKING_DIR / "tfjs_model"
    tfjs_dir.mkdir(parents=True, exist_ok=True)
    tfjs.converters.save_keras_model(model, str(tfjs_dir))
    tfjs_files = list(tfjs_dir.glob("*"))
    tfjs_size_kb = sum(f.stat().st_size for f in tfjs_files) / 1024
    print(f"\nTFJS model: {tfjs_dir}/  ({len(tfjs_files)} files, {tfjs_size_kb:.1f} KB total)")
    for f in sorted(tfjs_files):
        print(f"       {f.name}")

    labels_path = WORKING_DIR / "labels.json"
    labels_path.write_text(json.dumps(labels, indent=2))
    print(f"Labels: {labels_path}")

    keras_path = WORKING_DIR / "asl_alphabet_model.keras"
    model.save(keras_path)
    print(f"Keras (source of truth, not deployed): {keras_path}")

    import shutil
    deploy_dir = WORKING_DIR / "deploy_asl"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    for f in tfjs_dir.glob("*"):
        shutil.copy(f, deploy_dir / f.name)
    shutil.copy(labels_path, deploy_dir / "labels.json")
    zip_path = shutil.make_archive(str(WORKING_DIR / "asl_web_model"), "zip", deploy_dir)

    print(f"\n{'-'*60}")
    print(f"  Done. Download this ONE zip and hand it to Replit as-is:")
    print(f"       {zip_path}")
    print(f"      It unzips to: model.json, group1-shard*.bin, labels.json")
    print(f"      Target path in the app: /models/asl/")
    print(f"{'-'*60}\n")

    return model, history


# ═══════════════════════════════════════════════════════════════════════════════
#  STATS
# ═══════════════════════════════════════════════════════════════════════════════

def print_stats():
    if not SAVE_DIR.exists():
        print("Dataset doesn't exist yet. Run 'extract' first.")
        return

    print(f"\nASL Alphabet dataset ({SAVE_DIR}/)\n")
    total = 0
    per_class = {}
    for d in sorted(SAVE_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        npy = d / "landmarks.npy"
        if npy.exists():
            arr = np.load(npy)
            n = len(arr)
            dims = arr.shape[1] if arr.ndim == 2 else "?"
            status = "OK" if n >= 100 else "LOW"
            print(f"  [{status}]  {d.name:>8s}:  {n:>6} samples  ({dims} features)")
            total += n
            per_class[d.name] = n
        else:
            print(f"  [MISSING]  {d.name:>8s}:  0 samples")

    print(f"\n  Total: {total} samples, {len(per_class)} classes")
    if per_class:
        print(f"  Min:   {min(per_class.values()):>6} ({min(per_class, key=per_class.get)})")
        print(f"  Max:   {max(per_class.values()):>6} ({max(per_class, key=per_class.get)})")
        avg = total / len(per_class)
        print(f"  Avg:   {avg:>6.0f}")

    print(f"\nOutput files:")
    for fname in ["labels.json", "asl_alphabet_model.keras", "asl_web_model.zip"]:
        fpath = WORKING_DIR / fname
        if fpath.exists():
            size = fpath.stat().st_size
            unit = "KB" if size < 1_000_000 else "MB"
            val = size / 1024 if unit == "KB" else size / (1024 * 1024)
            print(f"  OK  {fname} ({val:.1f} {unit})")
        else:
            print(f"  --  {fname}")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="ASL Alphabet: Extract single-hand landmarks + Train Dense classifier (Kaggle)",
        epilog="""
Commands:
  extract   -- Extract MediaPipe landmarks (1 hand) from ASL alphabet images
  train     -- Train Dense classifier -> export TensorFlow.js
  stats     -- Show dataset & output summary
  all       -- Extract + Train (full pipeline)

Dataset (Kaggle): grassknoted/asl-alphabet
Output: /kaggle/working/asl_web_model.zip

Features (86-dim, SAME contract as prepare_bisindo_alphabet.py):
  [hand_42, zeros_42, 0.0, 0.0]
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=["extract", "train", "stats", "all"])
    parser.add_argument("--letters", nargs="+", help="Specific classes only (extract)")
    parser.add_argument("--max-per-class", type=int, default=600,
                        help="Cap source images per class before augmentation (default: 600)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)

    args = parser.parse_args()

    if args.command == "extract":
        extract_all(args.letters, max_per_class=args.max_per_class)
    elif args.command == "train":
        train_model(epochs=args.epochs, batch_size=args.batch_size)
    elif args.command == "stats":
        print_stats()
    elif args.command == "all":
        extract_all(args.letters, max_per_class=args.max_per_class)
        train_model(epochs=args.epochs, batch_size=args.batch_size)
        print_stats()


if __name__ == "__main__":
    main()
