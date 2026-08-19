"""Feature Extraction Module for Scalable Image Classification.

Provides:
1. Histogram of Oriented Gradients (HOG) feature extraction
2. Spatial Intensity & Texture Distribution Descriptors
3. Multi-Core Parallel Batch Feature Vectorization using joblib
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog
from skimage.io import imread

from preprocessor import preprocess_image

DEFAULT_IMAGE_SIZE = (64, 64)
DEFAULT_HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extract_hog_features(
    img_2d: np.ndarray,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    hog_params: Optional[Dict] = None
) -> np.ndarray:
    """Extracts HOG descriptors from a 2D image array with preprocessing."""
    params = hog_params or DEFAULT_HOG_PARAMS
    # Ensure image is resized and normalized
    img_preprocessed = preprocess_image(img_2d, target_size=image_size, normalize=True)
    return hog(img_preprocessed, **params)


def extract_intensity_histogram(img_2d: np.ndarray, bins: int = 16) -> np.ndarray:
    """Extracts normalized spatial pixel intensity histogram."""
    hist, _ = np.histogram(img_2d, bins=bins, range=(0.0, 1.0), density=True)
    norm = np.linalg.norm(hist)
    return hist / norm if norm > 0 else hist


def extract_hybrid_features(
    img_2d: np.ndarray,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    hog_params: Optional[Dict] = None
) -> np.ndarray:
    """Extracts concatenated HOG + Intensity histogram features for high discriminative power."""
    hog_feat = extract_hog_features(img_2d, image_size=image_size, hog_params=hog_params)
    img_preprocessed = preprocess_image(img_2d, target_size=image_size, normalize=True)
    hist_feat = extract_intensity_histogram(img_preprocessed)
    return np.hstack([hog_feat, hist_feat])


def extract_features_from_path(
    file_path: Union[str, Path],
    feature_mode: str = "hog",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    hog_params: Optional[Dict] = None
) -> np.ndarray:
    """Loads an image from file and extracts the requested feature representation."""
    img = imread(str(file_path), as_gray=True)
    if feature_mode == "hog":
        return extract_hog_features(img, image_size=image_size, hog_params=hog_params)
    elif feature_mode == "hybrid":
        return extract_hybrid_features(img, image_size=image_size, hog_params=hog_params)
    elif feature_mode == "raw_pixels_8x8":
        preprocessed = preprocess_image(img, target_size=(8, 8), normalize=True)
        return preprocessed.flatten()
    else:
        preprocessed = preprocess_image(img, target_size=image_size, normalize=True)
        return preprocessed.flatten()


def batch_extract_features(
    image_paths: List[Union[str, Path]],
    feature_mode: str = "hog",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    hog_params: Optional[Dict] = None,
    n_jobs: int = -1
) -> np.ndarray:
    """Extracts features in parallel across all available CPU cores.
    
    Args:
        image_paths: List of file paths to process.
        feature_mode: 'hog', 'hybrid', or 'raw_pixels_8x8'.
        image_size: Target (height, width) dimensions.
        hog_params: Optional custom HOG parameters.
        n_jobs: Number of parallel jobs (-1 for all cores).
        
    Returns:
        2D numpy array of shape (N_samples, N_features).
    """
    if not image_paths:
        return np.empty((0, 0))

    features_list = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(extract_features_from_path)(
            path,
            feature_mode=feature_mode,
            image_size=image_size,
            hog_params=hog_params
        )
        for path in image_paths
    )

    return np.array(features_list)
