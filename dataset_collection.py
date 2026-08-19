"""Dataset Collection & Generation Utilities.

Provides:
1. Auto-discovery and scanning of image folders
2. Benchmark dataset generator (synthetic shapes/digits for testing custom pipeline without manual downloads)
3. Dataset structure validation & summary statistics
"""
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def scan_dataset(data_dir: Path) -> Dict[str, List[Path]]:
    """Discovers classes and image paths in a directory structured as data/<class_name>/*."""
    data_path = Path(data_dir)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    class_map: Dict[str, List[Path]] = {}

    if not data_path.exists():
        return class_map

    for class_dir in sorted([d for d in data_path.iterdir() if d.is_dir()]):
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in valid_exts and p.is_file()]
        if images:
            class_map[class_dir.name] = images

    return class_map


def generate_benchmark_dataset(
    output_dir: Path,
    classes: Tuple[str, ...] = ("circle", "square", "triangle", "cross"),
    samples_per_class: int = 50,
    image_size: Tuple[int, int] = (64, 64)
) -> Path:
    """Generates a synthetic geometric dataset for testing and benchmarking the pipeline.
    
    Creates data/<class> images with variations in position, size, and rotation.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)

    for class_name in classes:
        class_folder = out_path / class_name
        class_folder.mkdir(parents=True, exist_ok=True)

        for i in range(samples_per_class):
            img = Image.new("L", image_size, color=0)
            draw = ImageDraw.Draw(img)

            # Randomize offset and dimensions slightly
            cx = image_size[0] // 2 + np.random.randint(-4, 5)
            cy = image_size[1] // 2 + np.random.randint(-4, 5)
            radius = np.random.randint(14, 22)

            if class_name == "circle":
                draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=255)
            elif class_name == "square":
                draw.rectangle([cx - radius, cy - radius, cx + radius, cy + radius], fill=255)
            elif class_name == "triangle":
                points = [(cx, cy - radius), (cx - radius, cy + radius), (cx + radius, cy + radius)]
                draw.polygon(points, fill=255)
            elif class_name == "cross":
                w = 4
                draw.rectangle([cx - w, cy - radius, cx + w, cy + radius], fill=255)
                draw.rectangle([cx - radius, cy - w, cx + radius, cy + w], fill=255)

            # Add subtle noise for realistic variability
            arr = np.array(img, dtype=np.int16)
            noise = np.random.randint(-15, 16, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

            file_path = class_folder / f"sample_{i:04d}.png"
            Image.fromarray(arr).save(file_path)

    logger.info("Generated benchmark dataset in %s (%d classes, %d samples each)", output_dir, len(classes), samples_per_class)
    return out_path
