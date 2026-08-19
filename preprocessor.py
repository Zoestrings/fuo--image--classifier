"""Data Preprocessing and Cleansing Module for Image Classification.

Handles:
1. Detection & removal of corrupted or unreadable image files
2. Detection & removal of duplicate image files via cryptographic hashing
3. Standardized image resizing with anti-aliasing
4. Pixel value normalization (0.0 to 1.0)
5. Label encoding and persistence with scikit-learn LabelEncoder
"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
from skimage.io import imread
from skimage.transform import resize
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


def is_image_valid(file_path: Union[str, Path]) -> bool:
    """Checks if an image file is readable and uncorrupted using PIL and skimage."""
    try:
        path = Path(file_path)
        if not path.is_file() or path.stat().st_size == 0:
            return False

        # Step 1: Verify header integrity
        with Image.open(path) as img:
            img.verify()

        # Step 2: Ensure pixel decode succeeds
        with Image.open(path) as img:
            img.load()

        # Step 3: Ensure numpy/skimage can read as grayscale array
        arr = imread(path, as_gray=True)
        if arr is None or arr.size == 0 or np.isnan(arr).any():
            return False

        return True
    except Exception as e:
        logger.warning("Corrupted or invalid image detected: %s (Error: %s)", file_path, e)
        return False


def remove_corrupted_images(data_dir: Union[str, Path], dry_run: bool = False) -> List[Path]:
    """Scans directory and removes/reports any corrupted or unreadable images.
    
    Args:
        data_dir: Path to directory containing class subfolders or images.
        dry_run: If True, only identifies corrupted files without deleting them.
        
    Returns:
        List of paths of removed/corrupted image files.
    """
    data_path = Path(data_dir)
    corrupted_files: List[Path] = []

    if not data_path.exists():
        return corrupted_files

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    all_files = [p for p in data_path.rglob("*") if p.suffix.lower() in valid_extensions and p.is_file()]

    for file_path in all_files:
        if not is_image_valid(file_path):
            corrupted_files.append(file_path)
            if not dry_run:
                try:
                    file_path.unlink()
                    logger.info("Removed corrupted image: %s", file_path)
                except Exception as e:
                    logger.error("Failed to delete %s: %s", file_path, e)

    return corrupted_files


def calculate_file_hash(file_path: Union[str, Path], chunk_size: int = 65536) -> str:
    """Calculates SHA-256 hash of a file for cryptographic deduplication."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def remove_duplicate_images(data_dir: Union[str, Path], dry_run: bool = False) -> List[Tuple[Path, Path]]:
    """Finds and removes duplicate images based on SHA-256 content hashing.
    
    Args:
        data_dir: Path to directory containing images.
        dry_run: If True, only identifies duplicates without deleting them.
        
    Returns:
        List of tuples (duplicate_file_removed, original_file_kept).
    """
    data_path = Path(data_dir)
    duplicates: List[Tuple[Path, Path]] = []
    seen_hashes: Dict[str, Path] = {}

    if not data_path.exists():
        return duplicates

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    all_files = sorted([p for p in data_path.rglob("*") if p.suffix.lower() in valid_extensions and p.is_file()])

    for file_path in all_files:
        try:
            file_hash = calculate_file_hash(file_path)
            if file_hash in seen_hashes:
                original = seen_hashes[file_hash]
                duplicates.append((file_path, original))
                if not dry_run:
                    file_path.unlink()
                    logger.info("Removed duplicate image: %s (Duplicate of: %s)", file_path, original)
            else:
                seen_hashes[file_hash] = file_path
        except Exception as e:
            logger.error("Error hashing %s: %s", file_path, e)

    return duplicates


def preprocess_image(
    img: Union[np.ndarray, Image.Image],
    target_size: Tuple[int, int] = (64, 64),
    normalize: bool = True
) -> np.ndarray:
    """Resizes and normalizes an image to standardized floating point values in [0.0, 1.0].
    
    Args:
        img: 2D or 3D numpy array or PIL Image.
        target_size: Desired (height, width) dimensions.
        normalize: If True, scales pixel values to range [0.0, 1.0].
        
    Returns:
        Preprocessed 2D grayscale float64 numpy array.
    """
    # Convert PIL Image to numpy if needed
    if isinstance(img, Image.Image):
        img = np.array(img.convert("L"), dtype=np.float64)
    elif isinstance(img, np.ndarray):
        if img.ndim == 3:
            # Convert RGB/RGBA to grayscale using luminosity weights
            if img.shape[2] >= 3:
                img = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]
            else:
                img = img[:, :, 0]
        img = img.astype(np.float64)

    # 1. Resize image with anti-aliasing
    if img.shape != target_size:
        img = resize(img, target_size, anti_aliasing=True, preserve_range=True)

    # 2. Normalize pixel values to [0.0, 1.0]
    if normalize:
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img, dtype=np.float64)

    return img


class LabelEncoderManager:
    """Manages label encoding, decoding, and JSON persistence using scikit-learn."""

    def __init__(self):
        self.encoder = LabelEncoder()
        self.classes_: List[str] = []
        self.is_fitted: bool = False

    def fit(self, labels: List[Union[str, int]]) -> "LabelEncoderManager":
        """Fits the encoder on raw class names or integers."""
        str_labels = [str(l) for l in labels]
        self.encoder.fit(str_labels)
        self.classes_ = [str(c) for c in self.encoder.classes_]
        self.is_fitted = True
        return self

    def transform(self, labels: List[Union[str, int]]) -> np.ndarray:
        """Transforms class names into integer indices."""
        str_labels = [str(l) for l in labels]
        return self.encoder.transform(str_labels)

    def fit_transform(self, labels: List[Union[str, int]]) -> np.ndarray:
        """Fits encoder and transforms labels in a single call."""
        return self.fit(labels).transform(labels)

    def inverse_transform(self, indices: Union[List[int], np.ndarray]) -> List[str]:
        """Transforms integer indices back to original class names."""
        return [str(c) for c in self.encoder.inverse_transform(indices)]

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves class mapping to JSON."""
        data = {
            "classes": self.classes_,
            "mapping": {name: int(idx) for idx, name in enumerate(self.classes_)}
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, filepath: Union[str, Path]) -> "LabelEncoderManager":
        """Loads class mapping from JSON."""
        with open(filepath, "r") as f:
            data = json.load(f)
        self.classes_ = data["classes"]
        self.encoder.classes_ = np.array(self.classes_)
        self.is_fitted = True
        return self
