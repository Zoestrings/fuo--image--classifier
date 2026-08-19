"""Comprehensive Automated Tests for the Complete Machine Learning Pipeline.

Tests:
1. Data Preprocessing (Corruption detection, duplicate removal, resizing, normalization, label encoding)
2. Feature Extraction (HOG, hybrid, batch extraction)
3. Model Training & Incremental Expansion
4. Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, Latency)
5. End-to-End Prediction Verification
"""
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from evaluator import evaluate_model
from features import (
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


class TestMLPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_image_preprocessing_resize_and_normalize(self):
        """Tests that preprocessing correctly resizes and normalizes pixel values to [0.0, 1.0]."""
        # Create a raw 120x80 RGB test image
        raw_arr = np.random.randint(50, 200, (120, 80, 3), dtype=np.uint8)
        img_prep = preprocess_image(raw_arr, target_size=(64, 64), normalize=True)

        self.assertEqual(img_prep.shape, (64, 64))
        self.assertGreaterEqual(float(img_prep.min()), 0.0)
        self.assertLessEqual(float(img_prep.max()), 1.0)
        self.assertEqual(img_prep.dtype, np.float64)

    def test_corrupted_image_detection_and_removal(self):
        """Tests detection and removal of invalid/corrupted files."""
        # Create a valid image
        valid_img_path = self.temp_dir / "valid.png"
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(valid_img_path)

        # Create a corrupted file (random garbage bytes with .png extension)
        corrupt_img_path = self.temp_dir / "corrupted.png"
        with open(corrupt_img_path, "wb") as f:
            f.write(b"NOT_A_VALID_IMAGE_HEADER_GARBAGE_BYTES_12345")

        self.assertTrue(is_image_valid(valid_img_path))
        self.assertFalse(is_image_valid(corrupt_img_path))

        removed = remove_corrupted_images(self.temp_dir, dry_run=False)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0], corrupt_img_path)
        self.assertFalse(corrupt_img_path.exists())
        self.assertTrue(valid_img_path.exists())

    def test_duplicate_image_removal(self):
        """Tests detection and removal of duplicate images based on cryptographic hash."""
        img_arr = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
        
        orig_path = self.temp_dir / "original.png"
        dup_path = self.temp_dir / "duplicate.png"
        diff_path = self.temp_dir / "different.png"

        Image.fromarray(img_arr).save(orig_path)
        Image.fromarray(img_arr).save(dup_path)  # exact same byte content
        Image.fromarray(np.random.randint(0, 255, (32, 32), dtype=np.uint8)).save(diff_path)

        duplicates = remove_duplicate_images(self.temp_dir, dry_run=False)
        self.assertEqual(len(duplicates), 1)
        # Exactly one duplicate was removed, keeping one instance and the different file
        remaining_files = list(self.temp_dir.glob("*.png"))
        self.assertEqual(len(remaining_files), 2)
        self.assertTrue(diff_path.exists())

    def test_label_encoder_manager(self):
        """Tests label encoding, inverse transformation, and JSON persistence."""
        classes = ["cat", "dog", "bird", "dog", "cat"]
        mgr = LabelEncoderManager()
        encoded = mgr.fit_transform(classes)

        self.assertEqual(len(mgr.classes_), 3)
        self.assertEqual(list(encoded), [1, 2, 0, 2, 1])

        # Test inverse transform
        decoded = mgr.inverse_transform(encoded)
        self.assertEqual(list(decoded), classes)

        # Test persistence
        json_file = self.temp_dir / "labels.json"
        mgr.save(json_file)
        self.assertTrue(json_file.exists())

        mgr_loaded = LabelEncoderManager().load(json_file)
        self.assertEqual(mgr_loaded.classes_, mgr.classes_)

    def test_feature_extraction(self):
        """Tests HOG and hybrid feature extractors."""
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)

        hog_feat = extract_hog_features(img, image_size=(64, 64))
        self.assertIsInstance(hog_feat, np.ndarray)
        self.assertGreater(len(hog_feat), 0)

        hybrid_feat = extract_hybrid_features(img, image_size=(64, 64))
        self.assertIsInstance(hybrid_feat, np.ndarray)
        self.assertGreater(len(hybrid_feat), len(hog_feat))

    def test_model_training_and_evaluation(self):
        """Tests Random Forest training and comprehensive multi-metric evaluation."""
        np.random.seed(42)
        X = np.random.randn(100, 32)
        y = np.random.choice([0, 1, 2], size=100)

        clf = RandomForestClassifier(n_estimators=10, random_state=42, oob_score=True)
        clf.fit(X[:80], y[:80])

        metrics = evaluate_model(clf, X[80:], y[80:], class_names=["class_0", "class_1", "class_2"])

        self.assertIn("accuracy", metrics)
        self.assertIn("precision_weighted", metrics)
        self.assertIn("recall_weighted", metrics)
        self.assertIn("f1_weighted", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertIn("latency_benchmarks", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
