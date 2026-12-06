"""P1 integration: reproducible NN3 synthetic-dataset preparation.

This module wires the all-category training/dev split and a saved P2 student
checkpoint to Ben Schuller's existing P3 SyntheticDefectDataset.  It does NOT
implement or claim ownership of P3's synthetic-defect generation.

Run from the shared Colab notebook after importing P3/synthetic.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class NN3DataBundle:
    """Synthetic data and provenance required by the NN3 training stage."""

    train_dataset: Any
    dev_dataset: Any
    student: torch.nn.Module
    student_checkpoint: Path
    train_paths: list[Path]
    dev_paths: list[Path]
    cache_tag: str
    cache_dir: Path
    cache_manifest: Path
    map_scale: float
    synthetic_module_file: Path


def prepare_nn3_datasets(
    *,
    categories: Sequence[str],
    category_train_paths: Mapping[str, Sequence[Path]],
    category_dev_paths: Mapping[str, Sequence[Path]],
    teacher: Any,
    student: torch.nn.Module,
    student_checkpoint: Path | str,
    checkpoint_dir: Path | str,
    synthetic_module: Any,
    train_originals_per_category: int = 8,
    dev_originals_per_category: int = 3,
    per_image: int = 2,
    clean_fraction: float = 0.20,
    map_scale: float = 10.0,
    seed: int = 42,
    synthetic_batch_size: int = 8,
    force_rebuild: bool = False,
) -> NN3DataBundle:
    """Prepare synthetic NN3 datasets from disjoint normal train/dev originals.

    Ensures the selected Student CNN is loaded from the exact saved checkpoint
    before Ben's discrepancy maps are generated. Cache names incorporate the
    checkpoint CONTENT hash, synthetic-generator source, data paths and config.
    The official MVTec ``test/`` and ``ground_truth/`` sets are never accessed.
    """
    category_names = list(categories)
    if not category_names or len(category_names) != len(set(category_names)):
        raise ValueError("Pass a nonempty sequence of unique category names.")
    if train_originals_per_category < 1 or dev_originals_per_category < 1:
        raise ValueError("Train/dev originals per category must be >= 1.")
    if per_image < 1 or synthetic_batch_size < 1:
        raise ValueError("per_image and synthetic_batch_size must be >= 1.")
    if not 0 <= clean_fraction < 1 or map_scale <= 0:
        raise ValueError("Require 0 <= clean_fraction < 1 and map_scale > 0.")

    student_checkpoint = Path(student_checkpoint)
    checkpoint_dir = Path(checkpoint_dir)
    if not student_checkpoint.is_file():
        raise FileNotFoundError(f"Student weights not found: {student_checkpoint}")

    # Verify weights loaded in memory are the saved weights used for the cache.
    state = torch.load(student_checkpoint, map_location=teacher.device, weights_only=True)
    if "model_state_dict" not in state:
        raise KeyError("Student checkpoint lacks 'model_state_dict'.")
    student.load_state_dict(state["model_state_dict"], strict=True)
    student.to(teacher.device).eval().requires_grad_(False)
    teacher.model.eval()

    train_paths: list[Path] = []
    dev_paths: list[Path] = []
    for category in category_names:
        if category not in category_train_paths or category not in category_dev_paths:
            raise KeyError(f"Missing normal train/dev lists for {category!r}.")
        train = list(map(Path, category_train_paths[category]))
        dev = list(map(Path, category_dev_paths[category]))
        if len(train) < train_originals_per_category:
            raise ValueError(f"Insufficient normal training originals for {category}.")
        if len(dev) < dev_originals_per_category:
            raise ValueError(f"Insufficient normal development originals for {category}.")
        train_paths += train[:train_originals_per_category]
        dev_paths += dev[:dev_originals_per_category]

    train_ids = {str(p.resolve()) for p in train_paths}
    dev_ids = {str(p.resolve()) for p in dev_paths}
    if len(train_ids) != len(train_paths) or len(dev_ids) != len(dev_paths):
        raise ValueError("Duplicate paths in a train or dev split.")
    if train_ids & dev_ids:
        raise ValueError("Training and development originals must not overlap.")

    for path in train_paths + dev_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        # Enforce usage of only the *normal* training images in this stage.
        if path.parent.name != "good" or path.parent.parent.name != "train":
            raise ValueError(f"Expected <category>/train/good/<file>: {path}")

    source_file = Path(inspect.getfile(synthetic_module))
    student_sha = _sha256_file(student_checkpoint)
    manifest = {
        "role": "P1 integration of Ben's P3 synthetic generator",
        "student_checkpoint": str(student_checkpoint),
        "student_sha256": student_sha,
        "synthetic_generator_file": str(source_file),
        "synthetic_generator_sha256": _sha256_file(source_file),
        "categories": category_names,
        "normal_train_paths": sorted(train_ids),
        "normal_dev_paths": sorted(dev_ids),
        "train_originals_per_category": train_originals_per_category,
        "dev_originals_per_category": dev_originals_per_category,
        "per_image": per_image,
        "clean_fraction": clean_fraction,
        "map_scale": map_scale,
        "seed": seed,
        "synthetic_batch_size": synthetic_batch_size,
    }
    tag = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    cache_dir = checkpoint_dir / "synthetic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = cache_dir / f"train_{tag}.pt"
    dev_cache = cache_dir / f"dev_{tag}.pt"
    cache_manifest = cache_dir / f"manifest_{tag}.json"

    if force_rebuild:
        for path in (train_cache, dev_cache):
            path.unlink(missing_ok=True)

    # Existing Ben P3 class owns the scratch/stain/cut-paste and mask code.
    train_ds = synthetic_module.SyntheticDefectDataset(
        train_paths, teacher, student,
        per_image=per_image, clean_fraction=clean_fraction,
        seed=seed, batch_size=synthetic_batch_size,
        cache_file=train_cache, augment=False, map_scale=map_scale,
    )
    dev_ds = synthetic_module.SyntheticDefectDataset(
        dev_paths, teacher, student,
        per_image=per_image, clean_fraction=clean_fraction,
        seed=seed + 4200, batch_size=synthetic_batch_size,
        cache_file=dev_cache, augment=False, map_scale=map_scale,
    )

    expected_train = len(train_paths) * per_image
    expected_dev = len(dev_paths) * per_image
    if len(train_ds) != expected_train or len(dev_ds) != expected_dev:
        raise RuntimeError("Synthetic dataset sizes did not match the configuration.")
    x, y = train_ds[0]
    if tuple(x.shape) != (4, 224, 224) or tuple(y.shape) != (1, 224, 224):
        raise ValueError(f"Unexpected P3 dataset shapes: {x.shape}, {y.shape}")

    cache_manifest.write_text(json.dumps(manifest, indent=2))
    print(f"P1 synthetic datasets: {len(train_ds)} train / {len(dev_ds)} dev")
    print("Shape:", tuple(x.shape), "input;", tuple(y.shape), "target")
    print("Student SHA-256:", student_sha[:12], "| Cache tag:", tag)
    return NN3DataBundle(
        train_dataset=train_ds, dev_dataset=dev_ds,
        student=student, student_checkpoint=student_checkpoint,
        train_paths=train_paths, dev_paths=dev_paths,
        cache_tag=tag, cache_dir=cache_dir,
        cache_manifest=cache_manifest, map_scale=map_scale,
        synthetic_module_file=source_file,
    )
