"""End-to-End Scalable Random Forest Image Classifier Training Pipeline.

Handles all 6 core stages of the Machine Learning lifecycle:
1. Dataset Collection & Ingestion (Demo digits or custom image folders)
2. Preprocessing & Cleansing:
   - Corrupted/unreadable file removal
   - Cryptographic duplicate file removal (SHA-256)
   - Image resizing & pixel value normalization (0.0 to 1.0)
   - Label encoding with persistent mapping
3. Feature Extraction (Parallel multi-core HOG / Hybrid descriptors)
4. Model Training (Random Forest with multi-core parallelism, OOB score, warm_start)
5. Prediction Verification
6. Comprehensive Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, Latency)

Usage:
  python train_model.py                                  # Train on built-in demo dataset
  python train_model.py --data-dir data/my_set --clean   # Train on custom images with automated data cleaning
  python train_model.py --generate-benchmark             # Generate synthetic geometric benchmark dataset and train
"""
import argparse
import json
import logging
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from joblib import dump, load
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from dataset_collection import generate_benchmark_dataset, scan_dataset
from evaluator import evaluate_model, format_evaluation_markdown
from features import (
    DEFAULT_HOG_PARAMS,
    DEFAULT_IMAGE_SIZE,
    batch_extract_features,
    extract_features_from_path,
)
from preprocessor import (
    LabelEncoderManager,
    preprocess_image,
    remove_corrupted_images,
    remove_duplicate_images,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)


def load_and_preprocess_custom_dataset(
    data_dir: Path,
    clean_data: bool = True,
    feature_mode: str = "hog",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    n_jobs: int = -1
) -> Tuple[np.ndarray, np.ndarray, LabelEncoderManager]:
    """Cleans, preprocesses, and extracts parallel features from custom image directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # Stage 1: Data Cleansing (Corrupted & Duplicate files)
    if clean_data:
        logger.info("Running data cleaning on %s...", data_path)
        corrupted = remove_corrupted_images(data_path)
        if corrupted:
            logger.info("Removed %d corrupted image(s)", len(corrupted))

        duplicates = remove_duplicate_images(data_path)
        if duplicates:
            logger.info("Removed %d duplicate image(s)", len(duplicates))

    # Stage 2: Dataset Collection & Discovery
    class_map = scan_dataset(data_path)
    if not class_map:
        raise ValueError(f"No valid class subfolders with images found in {data_dir}")

    raw_paths: List[Path] = []
    raw_labels: List[str] = []
    for class_name, paths in class_map.items():
        for p in paths:
            raw_paths.append(p)
            raw_labels.append(class_name)

    logger.info("Discovered %d images across %d classes.", len(raw_paths), len(class_map))

    # Stage 3: Label Encoding
    label_mgr = LabelEncoderManager()
    y = label_mgr.fit_transform(raw_labels)
    label_mgr.save(MODEL_DIR / "label_encoder.json")
    logger.info("Encoded classes: %s", label_mgr.classes_)

    # Stage 4: Feature Extraction in Parallel
    logger.info("Extracting %s features across CPU cores (n_jobs=%s)...", feature_mode, n_jobs)
    X = batch_extract_features(
        raw_paths,
        feature_mode=feature_mode,
        image_size=image_size,
        n_jobs=n_jobs
    )

    return X, y, label_mgr


def load_demo_dataset() -> Tuple[np.ndarray, np.ndarray, LabelEncoderManager]:
    """Loads and normalizes sklearn's built-in digits dataset."""
    digits = load_digits()
    # Normalize 0-16 range to 0.0-1.0
    X = (digits.data / 16.0).astype(np.float64)
    raw_labels = [str(i) for i in digits.target]

    label_mgr = LabelEncoderManager()
    y = label_mgr.fit_transform(raw_labels)
    label_mgr.save(MODEL_DIR / "label_encoder.json")

    return X, y, label_mgr


def main():
    parser = argparse.ArgumentParser(description="End-to-End Scalable ML Image Classifier Pipeline")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Path to folder of class subfolders. Omit for demo digits dataset.")
    parser.add_argument("--generate-benchmark", action="store_true",
                        help="Generate a synthetic geometric benchmark dataset in data/benchmark/ and train on it.")
    parser.add_argument("--clean", action="store_true",
                        help="Run corrupted and duplicate file removal pass before training.")
    parser.add_argument("--feature-mode", type=str, default="hog", choices=["hog", "hybrid", "raw_pixels_8x8"],
                        help="Feature representation technique (default: hog).")
    parser.add_argument("--n-estimators", type=int, default=200,
                        help="Number of trees in Random Forest ensemble.")
    parser.add_argument("--max-depth", type=int, default=None,
                        help="Maximum tree depth.")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Holdout test split ratio.")
    parser.add_argument("--incremental", action="store_true",
                        help="Expand existing model using warm_start without retraining from scratch.")
    parser.add_argument("--add-trees", type=int, default=50,
                        help="Number of trees to add when running --incremental.")
    args = parser.parse_args()

    # Stage 1 & 2: Dataset Collection & Preprocessing
    if args.generate_benchmark:
        benchmark_dir = Path("data/benchmark")
        generate_benchmark_dataset(benchmark_dir, samples_per_class=60)
        args.data_dir = str(benchmark_dir)

    if args.data_dir:
        X, y, label_mgr = load_and_preprocess_custom_dataset(
            Path(args.data_dir),
            clean_data=args.clean or True,
            feature_mode=args.feature_mode,
            image_size=DEFAULT_IMAGE_SIZE
        )
        feature_mode = args.feature_mode
        image_size = DEFAULT_IMAGE_SIZE
    else:
        logger.info("Loading built-in normalized demo dataset...")
        X, y, label_mgr = load_demo_dataset()
        feature_mode = "raw_pixels_8x8"
        image_size = (8, 8)

    class_names = label_mgr.classes_

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    model_file = MODEL_DIR / "rf_model.joblib"

    # Stage 3: Model Training (Multi-core Random Forest)
    if args.incremental and model_file.exists():
        logger.info("Loading existing model for incremental expansion...")
        clf = load(model_file)
        current_estimators = clf.n_estimators
        new_estimators = current_estimators + args.add_trees
        clf.set_params(n_estimators=new_estimators, warm_start=True, n_jobs=-1)
        logger.info("Expanding forest from %d to %d trees...", current_estimators, new_estimators)
    else:
        clf = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            n_jobs=-1,            # Parallelize across all available cores
            oob_score=True,       # Out-of-bag error estimation
            warm_start=True,      # Allows online tree addition
            random_state=42,
        )

    logger.info("Training Random Forest ensemble on %d samples with %d features...", len(X_train), X.shape[1])
    t_start = time.time()
    clf.fit(X_train, y_train)
    train_seconds = round(time.time() - t_start, 3)
    logger.info("Training completed in %.3fs.", train_seconds)

    # Persist trained model
    dump(clf, model_file)

    # Stage 4: Comprehensive Model Evaluation
    logger.info("Evaluating model on %d holdout test samples...", len(X_test))
    eval_results = evaluate_model(clf, X_test, y_test, class_names=class_names)

    # Save full metadata & metrics report
    metadata = {
        "pipeline_version": "2.0",
        "architecture": "Random Forest Ensemble (Scalable Multi-core & Big Data Pipeline)",
        "class_names": class_names,
        "feature_mode": feature_mode,
        "image_size": list(image_size),
        "hog_params": DEFAULT_HOG_PARAMS if "hog" in feature_mode else None,
        "n_estimators": clf.n_estimators,
        "max_depth": args.max_depth,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "n_features": int(X.shape[1]),
        "accuracy": eval_results["accuracy"],
        "precision_weighted": eval_results["precision_weighted"],
        "recall_weighted": eval_results["recall_weighted"],
        "f1_weighted": eval_results["f1_weighted"],
        "oob_score": eval_results["oob_score"],
        "train_seconds": train_seconds,
        "latency_benchmarks": eval_results["latency_benchmarks"],
        "confusion_matrix": eval_results["confusion_matrix"],
        "classification_report": eval_results["classification_report"],
        "parallel_backend": "joblib/multiprocessing (n_jobs=-1)",
        "scaling_profile": {
            "feature_extraction": "Parallel multi-threaded/distributed HOG",
            "incremental_training": True,
            "warm_start": True,
            "big_data_ready": True
        },
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    with open(MODEL_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Print markdown evaluation summary
    print("\n" + "=" * 60)
    print(format_evaluation_markdown(eval_results, title="Random Forest Evaluation Report"))
    print("=" * 60)
    print(f"Model saved to: {model_file}")
    print(f"Metadata saved to: {MODEL_DIR / 'metadata.json'}\n")


if __name__ == "__main__":
    main()
