"""P1 integration: NN3 experiment orchestration and dev-only calibration.

Calls Ben Schuller's P3 NN3 training/inference functions, calibrates the baseline
and NN3 mask thresholds on the same SYNTHETIC development masks, and saves
provenance to Google Drive. This module does not redefine Ben's U-Net/loss or
Hans's held-out real-test evaluation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class NN3TrainingResult:
    model: torch.nn.Module
    checkpoint_path: Path
    threshold_path: Path
    nn3_pixel_threshold: float
    baseline_pixel_threshold: float
    nn3_dev_metrics: dict
    baseline_dev_metrics: dict
    dev_probabilities: torch.Tensor
    dev_masks: torch.Tensor
    history: dict | None
    experiment_tag: str


def train_and_calibrate_nn3(
    *,
    data: Any,
    teacher: Any,
    nn3_module: Any,
    checkpoint_dir: Path | str,
    epochs: int = 5,
    batch_size: int = 4,
    base_channels: int = 16,
    learning_rate: float = 1e-3,
    use_dice: bool = True,
    seed: int = 42,
    force_retrain: bool = False,
    plot_examples: int = 2,
) -> NN3TrainingResult:
    """Train or restore NN3, then calibrate both pixel mask thresholds.

    Thresholds use only SYNTHETIC development masks and never real MVTec
    defective-test ground-truth masks. Saves NN3 weights via Ben's trainer and
    P1-managed calibrated thresholds and experiment provenance as JSON.

    Note: Ben's trainer saves BEST weights, not per-epoch optimizer state;
    an interrupted first NN3 run restarts training rather than resuming.
    """
    if epochs < 1 or batch_size < 1 or base_channels < 1 or learning_rate <= 0:
        raise ValueError("Invalid NN3 training hyperparameters.")
    if not 0 <= plot_examples <= len(data.dev_dataset):
        raise ValueError("plot_examples out of bounds.")
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    nn3_source = Path(inspect.getfile(nn3_module))
    config = {
        "stage": "P1 NN3 training and calibration integration",
        "cache_tag": data.cache_tag,
        "student_checkpoint": str(data.student_checkpoint),
        "student_sha256": _sha256_file(data.student_checkpoint),
        "nn3_source": str(nn3_source),
        "nn3_sha256": _sha256_file(nn3_source),
        "epochs": epochs,
        "batch_size": batch_size,
        "base_channels": base_channels,
        "learning_rate": learning_rate,
        "use_dice": use_dice,
        "seed": seed,
        "map_scale": data.map_scale,
    }
    tag = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    checkpoint = checkpoint_dir / f"nn3_{tag}_best.pt"
    threshold_file = checkpoint_dir / f"nn3_{tag}_thresholds.json"
    history = None

    if checkpoint.is_file() and not force_retrain:
        weights = torch.load(checkpoint, map_location=teacher.device, weights_only=True)
        if int(weights["base"]) != base_channels or float(weights["map_scale"]) != data.map_scale:
            raise ValueError("Saved NN3 architecture or map scale does not match.")
        model = nn3_module.NN3(base=base_channels).to(teacher.device)
        model.load_state_dict(weights["model_state_dict"], strict=True)
        model.eval()
        print("Loaded NN3 best weights:", checkpoint)
    else:
        if torch.device(teacher.device).type != "cuda":
            raise RuntimeError("Choose a Colab GPU runtime to train NN3.")
        model, history = nn3_module.train_nn3(
            data.train_dataset, data.dev_dataset, checkpoint,
            epochs=epochs, batch_size=batch_size, lr=learning_rate,
            base=base_channels, use_dice=use_dice,
            device=teacher.device, seed=seed,
        )
        print("Saved NN3 best weights:", checkpoint)

    model.eval()
    probs, masks = nn3_module.predict_probs(
        model, data.dev_dataset, teacher.device, batch_size=batch_size
    )
    if not bool(masks.any()):
        raise ValueError("Synthetic development masks contain no defects; cannot calibrate Dice.")

    nn3_threshold, _ = nn3_module.pick_threshold(probs, masks)
    nn3_metrics = nn3_module.segmentation_metrics(probs, masks, nn3_threshold)

    # The baseline maps cached by P3 are the raw (not x10-scaled) cosine maps.
    baseline_maps = data.dev_dataset.maps.float()
    candidates = np.unique(np.quantile(
        baseline_maps.flatten()[::25].numpy(), np.linspace(0.40, 0.995, 18)
    ))
    baseline_threshold, _ = nn3_module.pick_threshold(
        baseline_maps, masks, grid=candidates
    )
    baseline_metrics = nn3_module.segmentation_metrics(
        baseline_maps, masks, baseline_threshold
    )

    config.update({
        "best_checkpoint": str(checkpoint),
        "baseline_pixel_threshold": baseline_threshold,
        "nn3_pixel_threshold": nn3_threshold,
        "threshold_source": "synthetic development masks only",
        "nn3_synthetic_dev_metrics": nn3_metrics,
        "baseline_synthetic_dev_metrics": baseline_metrics,
    })
    threshold_file.write_text(json.dumps(config, indent=2))
    print(f"NN3 dev: threshold={nn3_threshold:.5f}, metrics={nn3_metrics}")
    print(f"Baseline dev: threshold={baseline_threshold:.5f}, metrics={baseline_metrics}")
    print("Threshold metadata:", threshold_file)

    chosen = [i for i, kind in enumerate(data.dev_dataset.kinds) if kind != "clean"][:plot_examples]
    if chosen:
        nn3_module.plot_overlays(
            data.dev_dataset, probs, indices=chosen, threshold=nn3_threshold
        )

    return NN3TrainingResult(
        model=model, checkpoint_path=checkpoint,
        threshold_path=threshold_file,
        nn3_pixel_threshold=float(nn3_threshold),
        baseline_pixel_threshold=float(baseline_threshold),
        nn3_dev_metrics=nn3_metrics,
        baseline_dev_metrics=baseline_metrics,
        dev_probabilities=probs, dev_masks=masks,
        history=history, experiment_tag=tag,
    )
