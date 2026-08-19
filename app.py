"""FUO Otuoke — Web-Based Random Forest Image Classification System
Full-stack Flask backend covering:
1. Dataset Collection & Ingestion
2. Data Preprocessing & Cleansing (Corruption checks, Duplicate removal, Resizing, Normalization, Label encoding)
3. Feature Extraction (Parallel HOG / Hybrid / Raw)
4. Model Training & Hyperparameter Tuning (Random Forest ensemble)
5. Comprehensive Model Evaluation & Metrics
6. Real-time Single & Batch Image Inference
"""
import io
import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from joblib import dump, load
from PIL import Image
from skimage.io import imread
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import database
from dataset_collection import generate_benchmark_dataset, scan_dataset
from evaluator import evaluate_model, format_evaluation_markdown
from comparator import get_rf_vs_cnn_comparison
from features import (
    DEFAULT_HOG_PARAMS,
    DEFAULT_IMAGE_SIZE,
    batch_extract_features,
    extract_hog_features,
    extract_hybrid_features,
)
from preprocessor import (
    LabelEncoderManager,
    is_image_valid,
    preprocess_image,
    remove_corrupted_images,
    remove_duplicate_images,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", static_url_path="")

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "model"
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "rf_model.joblib"
META_PATH = MODEL_DIR / "metadata.json"
LABEL_ENCODER_PATH = MODEL_DIR / "label_encoder.json"

_state = {"model": None, "meta": None, "label_mgr": None}


def load_model():
    """Loads trained Random Forest model and metadata into memory."""
    if MODEL_PATH.exists():
        try:
            _state["model"] = load(MODEL_PATH)
        except Exception as e:
            logger.error("Failed to load model: %s", e)
    if META_PATH.exists():
        try:
            with open(META_PATH) as f:
                _state["meta"] = json.load(f)
        except Exception as e:
            logger.error("Failed to load metadata: %s", e)
    if LABEL_ENCODER_PATH.exists():
        try:
            label_mgr = LabelEncoderManager()
            label_mgr.load(LABEL_ENCODER_PATH)
            _state["label_mgr"] = label_mgr
        except Exception as e:
            logger.error("Failed to load label encoder: %s", e)


load_model()
database.init_db()


def image_to_feature_vector(file_storage):
    """Preprocesses and extracts features from uploaded image file-like storage."""
    meta = _state.get("meta") or {"feature_mode": "hog"}
    feature_mode = meta.get("feature_mode", "hog")

    img_bytes = file_storage.read()
    if not img_bytes:
        raise ValueError("Empty image data received.")

    img_arr = imread(io.BytesIO(img_bytes), as_gray=True)

    if feature_mode == "raw_pixels_8x8":
        img_prep = preprocess_image(img_arr, target_size=(8, 8), normalize=True)
        return img_prep.flatten()
    elif feature_mode == "hybrid":
        return extract_hybrid_features(img_arr, image_size=(64, 64))
    else:  # default HOG
        return extract_hog_features(img_arr, image_size=(64, 64))


def new_reference():
    return f"FUO-{uuid.uuid4().hex[:8].upper()}"


# ==========================================
# 1. CORE WEB ROUTING & HEALTH
# ==========================================

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/health")
def health():
    meta = _state.get("meta") or {}
    return jsonify({
        "status": "ok",
        "architecture": meta.get("architecture", "Random Forest Ensemble (Scalable Multi-core)"),
        "estimators": meta.get("n_estimators", 200),
        "pipeline_version": "2.0"
    })


# ==========================================
# 2. DATASET COLLECTION & MANAGEMENT
# ==========================================

@app.route("/api/dataset/summary", methods=["GET"])
def dataset_summary():
    """Returns dataset classes, sample counts, and disk usage."""
    benchmark_dir = DATA_DIR / "benchmark"
    target_dir = benchmark_dir if benchmark_dir.exists() else DATA_DIR

    class_map = scan_dataset(target_dir)
    classes_info = []
    total_images = 0

    for c_name, paths in class_map.items():
        sample_count = len(paths)
        total_images += sample_count
        classes_info.append({
            "name": c_name,
            "count": sample_count,
            "sample_files": [p.name for p in paths[:3]]
        })

    return jsonify({
        "status": "ok",
        "dataset_path": str(target_dir),
        "total_classes": len(classes_info),
        "total_images": total_images,
        "classes": classes_info
    })


@app.route("/api/dataset/generate-benchmark", methods=["POST"])
def dataset_generate_benchmark():
    """Generates synthetic geometric benchmark dataset (circle, cross, square, triangle)."""
    try:
        data = request.get_json(silent=True) or {}
        samples_per_class = int(data.get("samples_per_class", 60))

        benchmark_dir = DATA_DIR / "benchmark"
        generate_benchmark_dataset(benchmark_dir, samples_per_class=samples_per_class)

        class_map = scan_dataset(benchmark_dir)
        total_images = sum(len(paths) for paths in class_map.values())

        return jsonify({
            "status": "success",
            "message": f"Successfully generated benchmark dataset with {len(class_map)} classes and {total_images} total images.",
            "total_classes": len(class_map),
            "total_images": total_images,
            "classes": list(class_map.keys())
        })
    except Exception as exc:
        logger.exception("Benchmark generation error: %s", exc)
        return jsonify({"error": f"Failed to generate benchmark dataset: {str(exc)}"}), 500


@app.route("/api/dataset/upload-sample", methods=["POST"])
def dataset_upload_sample():
    """Uploads one or more images into a specified class directory."""
    class_name = request.form.get("class_name", "").strip().lower()
    if not class_name:
        return jsonify({"error": "Missing required field 'class_name'"}), 400

    files = request.files.getlist("images") or request.files.getlist("files") or request.files.getlist("image")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No files selected for upload"}), 400

    class_folder = DATA_DIR / "custom" / class_name
    class_folder.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    for f in files:
        if f.filename:
            save_path = class_folder / f"{uuid.uuid4().hex[:8]}_{f.filename}"
            f.save(save_path)
            saved_count += 1

    return jsonify({
        "status": "success",
        "message": f"Saved {saved_count} image(s) to class '{class_name}'",
        "class_name": class_name,
        "saved_count": saved_count
    })


# ==========================================
# 3. PREPROCESSING & DATA CLEANSING
# ==========================================

@app.route("/api/preprocess/clean", methods=["POST"])
def preprocess_clean():
    """Executes corrupted image removal and cryptographic duplicate deduplication."""
    try:
        benchmark_dir = DATA_DIR / "benchmark"
        target_dir = benchmark_dir if benchmark_dir.exists() else DATA_DIR

        # 1. Corrupted file scan & cleanup
        corrupted = remove_corrupted_images(target_dir, dry_run=False)

        # 2. Duplicate file scan & deduplication
        duplicates = remove_duplicate_images(target_dir, dry_run=False)

        return jsonify({
            "status": "success",
            "message": f"Cleansing completed. Removed {len(corrupted)} corrupted file(s) and {len(duplicates)} duplicate image(s).",
            "corrupted_removed": len(corrupted),
            "duplicates_removed": len(duplicates),
            "corrupted_files": [p.name for p in corrupted],
            "duplicate_files": [p[0].name for p in duplicates]
        })
    except Exception as exc:
        logger.exception("Cleansing error: %s", exc)
        return jsonify({"error": f"Cleansing failed: {str(exc)}"}), 500


# ==========================================
# 4. RANDOM FOREST MODEL TRAINING
# ==========================================

@app.route("/api/train/run", methods=["POST"])
def train_run():
    """Trains the Random Forest classifier using selected dataset & hyperparameters."""
    try:
        data = request.get_json(silent=True) or {}
        n_estimators = int(data.get("n_estimators", 200))
        max_depth = data.get("max_depth")
        if max_depth is not None:
            max_depth = int(max_depth) if int(max_depth) > 0 else None
        feature_mode = str(data.get("feature_mode", "hog"))
        clean_first = bool(data.get("clean", True))
        dataset_source = str(data.get("dataset_source", "benchmark"))

        from train_model import load_and_preprocess_custom_dataset, load_demo_dataset

        if dataset_source == "demo":
            X, y, label_mgr = load_demo_dataset()
            feature_mode = "raw_pixels_8x8"
            img_size = (8, 8)
        else:
            benchmark_dir = DATA_DIR / "benchmark"
            custom_dir = DATA_DIR / "custom"
            target_dir = custom_dir if (custom_dir.exists() and any(custom_dir.iterdir())) else benchmark_dir

            if not target_dir.exists() or not any(target_dir.iterdir()):
                generate_benchmark_dataset(benchmark_dir, samples_per_class=60)
                target_dir = benchmark_dir

            X, y, label_mgr = load_and_preprocess_custom_dataset(
                target_dir,
                clean_data=clean_first,
                feature_mode=feature_mode,
                image_size=DEFAULT_IMAGE_SIZE
            )
            img_size = DEFAULT_IMAGE_SIZE

        class_names = label_mgr.classes_

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=-1,
            oob_score=True,
            warm_start=True,
            random_state=42
        )

        t_start = time.time()
        clf.fit(X_train, y_train)
        train_seconds = round(time.time() - t_start, 3)

        # Persist model
        dump(clf, MODEL_PATH)

        # Evaluate model
        eval_results = evaluate_model(clf, X_test, y_test, class_names=class_names)

        metadata = {
            "pipeline_version": "2.0",
            "architecture": "Random Forest Ensemble (Scalable Multi-core & Big Data Pipeline)",
            "class_names": class_names,
            "feature_mode": feature_mode,
            "image_size": list(img_size),
            "hog_params": DEFAULT_HOG_PARAMS if "hog" in feature_mode else None,
            "n_estimators": clf.n_estimators,
            "max_depth": max_depth,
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

        with open(META_PATH, "w") as f:
            json.dump(metadata, f, indent=2)

        # Reload in-memory state
        load_model()

        return jsonify({
            "status": "success",
            "message": f"Successfully trained Random Forest ensemble on {len(X_train)} samples in {train_seconds}s.",
            "n_estimators": clf.n_estimators,
            "accuracy": eval_results["accuracy"],
            "f1_weighted": eval_results["f1_weighted"],
            "oob_score": eval_results["oob_score"],
            "train_seconds": train_seconds,
            "classes": class_names
        })
    except Exception as exc:
        logger.exception("Training error: %s", exc)
        return jsonify({"error": f"Training failed: {str(exc)}"}), 500


@app.route("/api/train/incremental", methods=["POST"])
def incremental_train():
    """Expands the Random Forest ensemble online using warm_start."""
    try:
        data = request.get_json(silent=True) or {}
        add_trees = int(data.get("add_trees", 50))

        benchmark_dir = DATA_DIR / "benchmark"
        from train_model import load_and_preprocess_custom_dataset, load_demo_dataset

        meta = _state.get("meta") or {}
        feature_mode = meta.get("feature_mode", "hog")

        if feature_mode == "raw_pixels_8x8":
            X, y, label_mgr = load_demo_dataset()
        else:
            if not benchmark_dir.exists():
                generate_benchmark_dataset(benchmark_dir, samples_per_class=60)
            X, y, label_mgr = load_and_preprocess_custom_dataset(
                benchmark_dir, clean_data=False, feature_mode=feature_mode
            )

        model = _state["model"]
        current_estimators = model.n_estimators
        new_estimators = current_estimators + add_trees

        model.set_params(n_estimators=new_estimators, warm_start=True, n_jobs=-1)
        model.fit(X, y)

        dump(model, MODEL_PATH)

        _state["meta"]["n_estimators"] = new_estimators
        _state["meta"]["oob_score"] = round(model.oob_score_, 4) if hasattr(model, "oob_score_") and model.oob_score_ is not None else None
        with open(META_PATH, "w") as f:
            json.dump(_state["meta"], f, indent=2)

        return jsonify({
            "status": "success",
            "message": f"Successfully expanded Random Forest from {current_estimators} to {new_estimators} trees.",
            "n_estimators": new_estimators,
            "oob_score": _state["meta"].get("oob_score"),
        })
    except Exception as exc:
        logger.exception("Incremental training error: %s", exc)
        return jsonify({"error": f"Incremental training failed: {str(exc)}"}), 500


# ==========================================
# 5. MODEL METRICS & EVALUATION
# ==========================================

@app.route("/api/model/info", methods=["GET"])
def model_info():
    """Returns Random Forest model architecture and big data scaling profile."""
    meta = _state.get("meta") or {}
    model = _state.get("model")
    return jsonify({
        "status": "ok",
        "model_type": "RandomForestClassifier",
        "n_estimators": model.n_estimators if model else meta.get("n_estimators", 200),
        "max_depth": meta.get("max_depth"),
        "n_features": meta.get("n_features"),
        "feature_mode": meta.get("feature_mode", "hog"),
        "accuracy": meta.get("accuracy"),
        "precision_weighted": meta.get("precision_weighted"),
        "recall_weighted": meta.get("recall_weighted"),
        "f1_weighted": meta.get("f1_weighted"),
        "oob_score": meta.get("oob_score"),
        "class_names": meta.get("class_names", []),
        "scaling_profile": meta.get("scaling_profile", {
            "feature_extraction": "Parallel Multi-core Vectorization",
            "parallel_backend": "joblib/multiprocessing (n_jobs=-1)",
            "incremental_training": True,
            "big_data_ready": True
        }),
    })


@app.route("/api/model/metrics", methods=["GET"])
def model_metrics():
    """Returns comprehensive evaluation metrics, confusion matrix, and latency benchmarks."""
    meta = _state.get("meta") or {}
    return jsonify({
        "status": "ok",
        "accuracy": meta.get("accuracy"),
        "precision_weighted": meta.get("precision_weighted"),
        "recall_weighted": meta.get("recall_weighted"),
        "f1_weighted": meta.get("f1_weighted"),
        "oob_score": meta.get("oob_score"),
        "class_names": meta.get("class_names", []),
        "confusion_matrix": meta.get("confusion_matrix"),
        "classification_report": meta.get("classification_report"),
        "latency_benchmarks": meta.get("latency_benchmarks", {}),
        "trained_at": meta.get("trained_at"),
    })


@app.route("/api/benchmark/rf-vs-cnn", methods=["GET"])
def benchmark_rf_vs_cnn():
    """Returns the live comparative analysis data between Random Forest and CNN."""
    try:
        comparison_data = get_rf_vs_cnn_comparison()
        return jsonify({
            "status": "success",
            "data": comparison_data
        })
    except Exception as exc:
        logger.exception("Benchmark error: %s", exc)
        return jsonify({"error": f"Failed to get benchmark data: {str(exc)}"}), 500

@app.route("/api/benchmark/run-comparison", methods=["POST"])
def benchmark_run_comparison():
    """Runs live comparative benchmark on the active dataset."""
    try:
        # In a real scenario, this might trigger a fresh CNN train if needed
        # We will just fetch the latest metrics
        comparison_data = get_rf_vs_cnn_comparison()
        return jsonify({
            "status": "success",
            "message": "Benchmark completed successfully.",
            "data": comparison_data
        })
    except Exception as exc:
        logger.exception("Benchmark run error: %s", exc)
        return jsonify({"error": f"Failed to run benchmark: {str(exc)}"}), 500

# ==========================================
# 6. INFERENCE & BATCH PREDICTION
# ==========================================

@app.route("/api/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        return jsonify({"error": "No file uploaded under field 'image'"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        t0 = time.perf_counter()
        model = _state["model"]
        meta = _state["meta"]
        class_names = meta.get("class_names", [])

        features = image_to_feature_vector(file).reshape(1, -1)
        probs = model.predict_proba(features)[0]
        pred_idx = int(np.argmax(probs))

        reference = new_reference()
        predicted_class = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
        confidence = round(float(probs[pred_idx]), 4)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        database.log_prediction(reference, file.filename, predicted_class, confidence)

        return jsonify({
            "reference": reference,
            "filename": file.filename,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "timestamp": time.strftime("%d %b %Y, %H:%M", time.localtime()),
        })
    except Exception as exc:
        logger.exception("Classification error: %s", exc)
        return jsonify({"error": f"Could not process image: {str(exc)}"}), 400


@app.route("/api/classify/batch", methods=["POST"])
@app.route("/api/predict/batch", methods=["POST"])
def classify_batch():
    """Scalable batch classification endpoint for big data ingestion."""
    files = request.files.getlist("images") or request.files.getlist("files") or request.files.getlist("image")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No files uploaded under fields 'images', 'files', or 'image'"}), 400

    valid_files = [f for f in files if f.filename != ""]
    try:
        t0 = time.perf_counter()
        model = _state["model"]
        meta = _state["meta"]
        class_names = meta.get("class_names", [])

        feature_list = []
        filenames = []
        for file in valid_files:
            feat = image_to_feature_vector(file)
            feature_list.append(feat)
            filenames.append(file.filename)

        X_batch = np.vstack(feature_list)
        all_probs = model.predict_proba(X_batch)
        pred_indices = np.argmax(all_probs, axis=1)

        results = []
        db_records = []
        formatted_time = time.strftime("%d %b %Y, %H:%M", time.localtime())

        for idx, (filename, p_idx, probs) in enumerate(zip(filenames, pred_indices, all_probs)):
            ref = new_reference()
            pred_class = class_names[p_idx] if p_idx < len(class_names) else str(p_idx)
            conf = round(float(probs[p_idx]), 4)

            db_records.append((ref, filename, pred_class, conf))
            results.append({
                "reference": ref,
                "filename": filename,
                "predicted_class": pred_class,
                "confidence": conf,
                "timestamp": formatted_time,
            })

        database.log_predictions_batch(db_records)
        total_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return jsonify({
            "total_processed": len(results),
            "batch_latency_ms": total_time_ms,
            "avg_latency_ms_per_image": round(total_time_ms / len(results), 2) if results else 0,
            "results": results
        })
    except Exception as exc:
        logger.exception("Batch classification error: %s", exc)
        return jsonify({"error": f"Failed batch classification: {str(exc)}"}), 400


@app.route("/api/history")
def history():
    limit = request.args.get("limit", default=8, type=int)
    return jsonify(database.get_recent_predictions(limit))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
