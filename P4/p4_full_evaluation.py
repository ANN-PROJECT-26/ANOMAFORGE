"""P1: full, reproducible MVTec AD evaluation for AnomaForge.

Compares the frozen DINOv3 teacher + Student CNN baseline with the same
teacher/student followed by Ben Schuller's trained NN3 segmentation U-Net.

This evaluator implements its OWN AUROC, Dice, IoU, precision, recall,
image-threshold calibration, data discovery, result export and figures. It
DOES NOT import or call P4/Hans's evaluation.py. The NN3 architecture and
checkpoint are supplied by Ben's P3/nn3.py (credited to P3).

Evaluation protocol
-------------------
* Models: frozen weights selected before evaluating the official test set.
* Pixel thresholds: accepts a scalar or category-specific dictionaries, selected
  using synthetic DEVELOPMENT masks (not official real-test masks).
* Image thresholds: 95th-percentile scores from NORMAL DEVELOPMENT images
  (independently per category and model); never derived from official test.
* Metrics: per-category image accuracy, balanced accuracy and AUROC; pixel
  AUROC, Dice, IoU, precision and recall; image TPR/FPR and inference timing.
  Summary reports both category-macro image accuracy and exact pooled image
  accuracy. Other summary metrics are category-macro averages.
* Ground-truth masks: official MVTec test masks, used ONLY for scoring/plots.
* Results: per-category and per-image CSVs, category PNG comparisons, JSON
  threshold/provenance manifests; individual categories can be resumed.

Requires: torch, numpy, PIL, pandas, scikit-learn, matplotlib, Ben's nn3.py.
No Colab dependencies are imported here; the calling notebook supplies models,
paths, and the original normal-development split.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score


SIZE = 224
METRIC_COLUMNS = [
    "Image Accuracy", "Image Balanced Accuracy",
    "Image AUROC", "Pixel AUROC", "Dice", "IoU", "Precision", "Recall",
    "Image TPR", "Image FPR", "Inference ms/image",
]


@dataclass
class EvaluationResult:
    per_category: pd.DataFrame
    per_image: pd.DataFrame
    summary: pd.DataFrame
    output_dir: Path
    threshold_path: Path
    per_category_path: Path
    per_image_path: Path
    summary_path: Path
    run_id: str


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pngs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing folder: {directory}")
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png")


def _test_images(mvtec_root: Path, category: str, max_per_class: int | None, seed: int):
    test_dir = mvtec_root / category / "test"
    normal = _pngs(test_dir / "good")
    defects = []
    for folder in sorted(test_dir.iterdir()):
        if folder.is_dir() and folder.name != "good":
            defects.extend(_pngs(folder))

    if not normal or not defects:
        raise ValueError(f"{category}: need both normal and defective test images")
    if max_per_class is not None:
        if max_per_class < 1:
            raise ValueError("max_test_per_class must be >= 1")
        normal = sorted(random.Random(seed).sample(normal, min(max_per_class, len(normal))))
        defects = sorted(random.Random(seed + 1).sample(defects, min(max_per_class, len(defects))))
    return normal + defects


def _load_gt(image_path: Path, mvtec_root: Path, category: str) -> np.ndarray:
    if image_path.parent.name == "good":
        return np.zeros((SIZE, SIZE), dtype=bool)
    mask = (mvtec_root / category / "ground_truth" /
            image_path.parent.name / f"{image_path.stem}_mask.png")
    if not mask.is_file():
        raise FileNotFoundError(f"Official defect mask missing: {mask}")
    with Image.open(mask) as im:
        gt = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
    if not np.any(gt):
        raise ValueError(f"Defective test image has empty ground-truth mask: {mask}")
    return gt


def _score_top1(maps: torch.Tensor) -> np.ndarray:
    """Mean of the highest-scoring 1% of pixels, same as P1 baseline/P3."""
    flat = maps.reshape(maps.shape[0], -1)
    k = max(1, math.ceil(flat.shape[1] * 0.01))
    return flat.topk(k, dim=1).values.mean(dim=1).cpu().numpy()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _predict_batch(
    images: Sequence[Image.Image], teacher: Any, student: torch.nn.Module,
    nn3_model: torch.nn.Module, map_scale: float, device: torch.device,
    measure_time: bool = False,
):
    """Match P3/NN3Refiner preprocessing; inference is batched for Colab speed."""
    rgb_images = [im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                  for im in images]

    if measure_time:
        _sync(device)
        start = time.perf_counter()

    pixels, t_feat = teacher.extract(rgb_images)
    s_feat = student(pixels)
    if t_feat.shape != s_feat.shape:
        raise ValueError(f"Teacher/student feature shapes differ: {t_feat.shape} != {s_feat.shape}")
    patch_map = 1.0 - F.cosine_similarity(t_feat, s_feat, dim=1)
    baseline = F.interpolate(
        patch_map[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False
    )[:, 0]
    if measure_time:
        _sync(device)
        baseline_elapsed = time.perf_counter() - start
        full_start = time.perf_counter()

    # P3 synthetic.py stores RGB as uint8 then converts it back to [0,1].
    rgb = torch.from_numpy(
        np.stack([np.asarray(im, dtype=np.uint8).copy() for im in rgb_images])
    ).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    nn3_input = torch.cat([rgb, baseline[:, None] * map_scale], dim=1)
    refined = torch.sigmoid(nn3_model(nn3_input))[:, 0]
    if measure_time:
        _sync(device)
        refined_elapsed = time.perf_counter() - full_start
    else:
        baseline_elapsed, refined_elapsed = float("nan"), float("nan")

    scores_baseline = _score_top1(baseline)
    scores_nn3 = _score_top1(refined)
    return (
        baseline.cpu().numpy().astype(np.float32),
        refined.cpu().numpy().astype(np.float32),
        scores_baseline, scores_nn3,
        baseline_elapsed, baseline_elapsed + refined_elapsed,
    )


def _normal_dev_thresholds(
    category: str, paths: Sequence[Path], teacher: Any,
    student: torch.nn.Module, nn3_model: torch.nn.Module,
    map_scale: float, device: torch.device, batch_size: int,
    max_dev_per_category: int | None, seed: int,
) -> dict:
    dev_paths = [Path(p) for p in paths]
    if not dev_paths:
        raise ValueError(f"No normal development images for category: {category}")
    if max_dev_per_category is not None:
        if max_dev_per_category < 2:
            raise ValueError("max_dev_per_category must be >= 2")
        dev_paths = sorted(random.Random(seed).sample(
            dev_paths, min(len(dev_paths), max_dev_per_category)
        ))
    for path in dev_paths:
        if path.parent.name != "good" or path.parent.parent.name != "train":
            raise ValueError(f"Expected NORMAL training/development image: {path}")

    baseline_scores, nn3_scores = [], []
    for start in range(0, len(dev_paths), batch_size):
        batch = dev_paths[start:start + batch_size]
        with_images = []
        for path in batch:
            with Image.open(path) as im:
                with_images.append(im.convert("RGB"))
        _, _, a, b, _, _ = _predict_batch(
            with_images, teacher, student, nn3_model, map_scale, device
        )
        baseline_scores.extend(a.tolist())
        nn3_scores.extend(b.tolist())

    return {
        "Teacher + Student": float(np.percentile(baseline_scores, 95)),
        "Teacher + Student + NN3": float(np.percentile(nn3_scores, 95)),
        "normal_dev_count": len(dev_paths),
    }


def _binary_metrics(tp: int, fp: int, fn: int) -> dict:
    div = lambda numerator, denom: float(numerator / denom) if denom else 0.0
    return {
        "Dice": div(2 * tp, 2 * tp + fp + fn),
        "IoU": div(tp, tp + fp + fn),
        "Precision": div(tp, tp + fp),
        "Recall": div(tp, tp + fn),
    }


def _pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    truth = masks.reshape(-1).astype(np.uint8, copy=False)
    scores = maps.reshape(-1)
    if np.unique(truth).size != 2:
        return float("nan")
    return float(roc_auc_score(truth, scores))


def _color_range(m: np.ndarray):
    lower, upper = (float(v) for v in np.quantile(m, (0.02, 0.98)))
    if upper <= lower:
        upper = lower + 1e-6
    return lower, upper


def _save_comparison(
    image_path: Path, gt: np.ndarray, base_map: np.ndarray,
    nn3_map: np.ndarray, base_threshold: float, nn3_threshold: float,
    output_path: Path,
):
    import matplotlib.pyplot as plt

    with Image.open(image_path) as im:
        rgb = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Original test image")
    axes[0, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Real MVTec defect mask")
    bmin, bmax = _color_range(base_map)
    im1 = axes[0, 2].imshow(base_map, cmap="magma", vmin=bmin, vmax=bmax)
    axes[0, 2].set_title("Teacher–student cosine discrepancy")
    fig.colorbar(im1, ax=axes[0, 2], fraction=0.046, pad=0.03)

    axes[1, 0].imshow(base_map >= base_threshold, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"Baseline mask (t={base_threshold:.4f})")
    nmin, nmax = _color_range(nn3_map)
    im2 = axes[1, 1].imshow(nn3_map, cmap="magma", vmin=nmin, vmax=nmax)
    axes[1, 1].set_title("NN3 probability map")
    fig.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.03)
    axes[1, 2].imshow(nn3_map >= nn3_threshold, cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(f"NN3 predicted mask (t={nn3_threshold:.3f})")

    for axis in axes.flat:
        axis.axis("off")
    fig.suptitle(f"{image_path.parent.parent.parent.name} / {image_path.parent.name} / {image_path.name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _resolve_pixel_thresholds(
    value: float | Mapping[str, float], categories: Sequence[str], name: str,
) -> dict[str, float]:
    """Normalize one global threshold or per-category thresholds.

    Category maps may contain additional categories when evaluating a subset,
    but must supply every category in the current evaluation.
    """
    if isinstance(value, Mapping):
        missing = sorted(set(categories) - set(value))
        if missing:
            raise ValueError(f"{name} is missing thresholds for: {missing}")
        result = {category: float(value[category]) for category in categories}
    else:
        result = {category: float(value) for category in categories}
    if not all(np.isfinite(t) for t in result.values()):
        raise ValueError(f"{name} has a non-finite pixel threshold")
    return result


def run_final_evaluation(
    *,
    mvtec_root: str | Path,
    categories: Sequence[str],
    category_dev_paths: Mapping[str, Sequence[Path]],
    teacher: Any,
    student: torch.nn.Module,
    student_checkpoint: str | Path,
    nn3_checkpoint: str | Path,
    nn3_module: Any,
    checkpoint_dir: str | Path,
    baseline_pixel_threshold: float | Mapping[str, float],
    nn3_pixel_threshold: float | Mapping[str, float],
    batch_size: int = 4,
    max_test_per_class: int | None = None,
    max_dev_per_category: int | None = None,
    seed: int = 42,
    save_visualizations: bool = True,
    force_recompute: bool = False,
) -> EvaluationResult:
    """Run complete official MVTec AD test evaluation with no test-set tuning.

    Default runs ALL images of ALL supplied categories. `max_*` parameters are
    only for smoke testing; report the full results when both are None.

    Saved outputs in Google Drive:
      final_evaluation/<unique_run_id>/
          manifest.json
          normal_dev_image_thresholds.json
          per_category.csv, per_image.csv, macro_summary.csv
          categories/<category>_metrics.csv, <category>_images.csv
          examples/<category>_comparison.png
    """
    mvtec_root, checkpoint_dir = Path(mvtec_root), Path(checkpoint_dir)
    student_checkpoint, nn3_checkpoint = Path(student_checkpoint), Path(nn3_checkpoint)
    categories = list(categories)
    device = torch.device(teacher.device)
    if not categories or len(categories) != len(set(categories)):
        raise ValueError("Provide a nonempty list of unique MVTec categories")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    base_thresholds = _resolve_pixel_thresholds(
        baseline_pixel_threshold, categories, "baseline_pixel_threshold"
    )
    nn3_thresholds = _resolve_pixel_thresholds(
        nn3_pixel_threshold, categories, "nn3_pixel_threshold"
    )
    if not mvtec_root.is_dir():
        raise FileNotFoundError(f"Missing MVTec root: {mvtec_root}")
    for path in (student_checkpoint, nn3_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"Missing trained checkpoint: {path}")
    for category in categories:
        if category not in category_dev_paths:
            raise KeyError(f"Missing normal development split: {category}")

    # Strictly restore the student weights used to generate the NN3 data.
    student_state = torch.load(student_checkpoint, map_location=device, weights_only=True)
    student.load_state_dict(student_state["model_state_dict"], strict=True)
    student.to(device).eval()
    teacher.model.eval()
    nn3_state = torch.load(nn3_checkpoint, map_location=device, weights_only=True)
    nn3_model = nn3_module.NN3(base=int(nn3_state["base"])).to(device)
    nn3_model.load_state_dict(nn3_state["model_state_dict"], strict=True)
    nn3_model.eval()
    map_scale = float(nn3_state["map_scale"])

    manifest = {
        "evaluation": "P1 full real-test baseline vs NN3, no P4 dependency",
        "evaluator_source_sha256": _sha256_file(Path(__file__)),
        "data_root": str(mvtec_root.resolve()),
        "categories": categories,
        "student_checkpoint": str(student_checkpoint),
        "student_sha256": _sha256_file(student_checkpoint),
        "nn3_checkpoint": str(nn3_checkpoint),
        "nn3_sha256": _sha256_file(nn3_checkpoint),
        "nn3_source_sha256": _sha256_file(Path(inspect.getfile(nn3_module))),
        "baseline_pixel_threshold": base_thresholds,
        "nn3_pixel_threshold": nn3_thresholds,
        "pixel_threshold_calibration": "synthetic development masks, optionally category-specific",
        "image_threshold_calibration": "per category, 95th percentile, normal development only",
        "map_scale": map_scale,
        "image_size": SIZE,
        "batch_size": batch_size,
        "max_test_per_class": max_test_per_class,
        "max_dev_per_category": max_dev_per_category,
        "seed": seed,
        "save_visualizations": bool(save_visualizations),
        "dev_ids": {
            category: [str(Path(p).resolve()) for p in category_dev_paths[category]]
            for category in categories
        },
        "note": "Official test masks used only for metric evaluation, never calibration",
    }
    run_id = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    out_dir = checkpoint_dir / "final_evaluation" / run_id
    category_dir = out_dir / "categories"
    figure_dir = out_dir / "examples"
    category_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    threshold_path = out_dir / "normal_dev_image_thresholds.json"
    if threshold_path.is_file() and not force_recompute:
        normal_thresholds = json.loads(threshold_path.read_text())
        if set(normal_thresholds) != set(categories):
            raise RuntimeError("Cached normal-development thresholds don't match categories")
        print("Restored normal-development image thresholds")
    else:
        normal_thresholds = {}
        for category in categories:
            normal_thresholds[category] = _normal_dev_thresholds(
                category, category_dev_paths[category], teacher, student,
                nn3_model, map_scale, device, batch_size,
                max_dev_per_category, seed,
            )
            print(f"  Normal development calibrated: {category} "
                  f"({normal_thresholds[category]['normal_dev_count']} originals)")
        threshold_path.write_text(json.dumps(normal_thresholds, indent=2))

    all_metrics, all_images = [], []
    for category in categories:
        category_base_t = base_thresholds[category]
        category_nn3_t = nn3_thresholds[category]
        metrics_path = category_dir / f"{category}_metrics.csv"
        image_path_csv = category_dir / f"{category}_images.csv"
        if (not force_recompute and metrics_path.is_file()
                and image_path_csv.is_file()):
            all_metrics.append(pd.read_csv(metrics_path))
            all_images.append(pd.read_csv(image_path_csv))
            print(f"[{category}] restored saved evaluation")
            continue

        paths = _test_images(mvtec_root, category, max_test_per_class, seed)
        image_labels: list[int] = []
        gts: list[np.ndarray] = []
        maps_baseline: list[np.ndarray] = []
        maps_nn3: list[np.ndarray] = []
        score_baseline: list[float] = []
        score_nn3: list[float] = []
        image_rows: list[dict] = []
        time_baseline, time_nn3 = 0.0, 0.0
        example_done = False

        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            base, refined, scores_a, scores_b, elapsed_base, elapsed_full = _predict_batch(
                images, teacher, student, nn3_model, map_scale, device, measure_time=True
            )
            time_baseline += elapsed_base
            time_nn3 += elapsed_full

            for idx, path in enumerate(batch_paths):
                y = int(path.parent.name != "good")
                gt = _load_gt(path, mvtec_root, category)
                image_labels.append(y)
                gts.append(gt)
                maps_baseline.append(base[idx])
                maps_nn3.append(refined[idx])
                score_baseline.append(float(scores_a[idx]))
                score_nn3.append(float(scores_b[idx]))
                image_rows.append({
                    "Category": category,
                    "Image": path.relative_to(mvtec_root).as_posix(),
                    "Defect type": path.parent.name,
                    "Ground truth defective": y,
                    "Baseline score": float(scores_a[idx]),
                    "NN3 score": float(scores_b[idx]),
                    "Baseline image threshold": normal_thresholds[category]["Teacher + Student"],
                    "NN3 image threshold": normal_thresholds[category]["Teacher + Student + NN3"],
                    "Baseline decision": "REVIEW" if scores_a[idx] > normal_thresholds[category]["Teacher + Student"] else "PASS",
                    "NN3 decision": "REVIEW" if scores_b[idx] > normal_thresholds[category]["Teacher + Student + NN3"] else "PASS",
                })
                if save_visualizations and y and not example_done:
                    _save_comparison(
                        path, gt, base[idx], refined[idx],
                        category_base_t, category_nn3_t,
                        figure_dir / f"{category}_comparison.png"
                    )
                    example_done = True

        labels = np.asarray(image_labels, dtype=np.uint8)
        if np.unique(labels).size != 2:
            raise ValueError(f"{category} has only one image class")
        gt_stack = np.stack(gts)
        model_rows = []
        for model_name, prediction_maps, image_scores, pixel_t, inference_sec in (
            ("Teacher + Student", maps_baseline, score_baseline,
             category_base_t, time_baseline),
            ("Teacher + Student + NN3", maps_nn3, score_nn3,
             category_nn3_t, time_nn3),
        ):
            predicted = np.stack(prediction_maps)
            scores = np.asarray(image_scores, dtype=np.float64)
            true_pixels = gt_stack
            predicted_pixels = predicted >= pixel_t
            tp = int(np.count_nonzero(predicted_pixels & true_pixels))
            fp = int(np.count_nonzero(predicted_pixels & ~true_pixels))
            fn = int(np.count_nonzero(~predicted_pixels & true_pixels))
            image_t = normal_thresholds[category][model_name]
            decisions = scores > image_t
            n_pos = int(labels.sum())
            n_neg = int(len(labels) - n_pos)
            image_tp = int(np.count_nonzero(decisions & (labels == 1)))
            image_fp = int(np.count_nonzero(decisions & (labels == 0)))
            image_fn = n_pos - image_tp
            image_tn = n_neg - image_fp

            model_rows.append({
                "Category": category, "Model": model_name,
                "Images": len(paths), "Normal images": n_neg, "Defective images": n_pos,
                "Image Accuracy": (image_tp + image_tn) / len(paths),
                "Image Balanced Accuracy": 0.5 * (
                    image_tp / n_pos + image_tn / n_neg
                ),
                "Image AUROC": float(roc_auc_score(labels, scores)),
                "Pixel AUROC": _pixel_auroc(gt_stack, predicted),
                **_binary_metrics(tp, fp, fn),
                "Image TPR": image_tp / n_pos,
                "Image FPR": image_fp / n_neg,
                "Image TP": image_tp, "Image FP": image_fp,
                "Image TN": image_tn, "Image FN": image_fn,
                "Inference ms/image": 1000.0 * inference_sec / len(paths),
                "Pixel threshold": float(pixel_t),
                "Image threshold": float(image_t),
                "TP pixels": tp, "FP pixels": fp, "FN pixels": fn,
            })

        category_metrics = pd.DataFrame(model_rows)
        category_images = pd.DataFrame(image_rows)
        category_metrics.to_csv(metrics_path, index=False)
        category_images.to_csv(image_path_csv, index=False)
        all_metrics.append(category_metrics)
        all_images.append(category_images)
        print(f"[{category}] {len(paths)} tests | "
              f"baseline AUROC {model_rows[0]['Image AUROC']:.4f} | "
              f"NN3 AUROC {model_rows[1]['Image AUROC']:.4f}")

    per_category = pd.concat(all_metrics, ignore_index=True)
    per_image = pd.concat(all_images, ignore_index=True)
    # Macro average: all categories get equal weight, not all individual pixels.
    summary = per_category.groupby("Model", as_index=False)[METRIC_COLUMNS].mean()
    counts = per_category.groupby("Model", as_index=False).agg(
        Categories=("Category", "nunique"),
        **{"Test images": ("Images", "sum")},
    )
    summary = counts.merge(summary, on="Model", how="inner")

    # Exact overall image accuracy weights every official test image equally.
    # Macro 'Image Accuracy' above instead weights every category equally.
    image_truth = per_image["Ground truth defective"].astype(int).to_numpy()
    decision_columns = {
        "Teacher + Student": "Baseline decision",
        "Teacher + Student + NN3": "NN3 decision",
    }
    overall_accuracy = {}
    overall_balanced = {}
    for model_name, decision_column in decision_columns.items():
        predictions = (per_image[decision_column] == "REVIEW").to_numpy()
        true_positive = (predictions & (image_truth == 1)).sum()
        true_negative = ((~predictions) & (image_truth == 0)).sum()
        n_positive = (image_truth == 1).sum()
        n_negative = (image_truth == 0).sum()
        overall_accuracy[model_name] = float(
            (true_positive + true_negative) / len(image_truth)
        )
        overall_balanced[model_name] = float(0.5 * (
            true_positive / n_positive + true_negative / n_negative
        ))
    summary["Overall Image Accuracy"] = summary["Model"].map(overall_accuracy)
    summary["Overall Image Balanced Accuracy"] = summary["Model"].map(overall_balanced)

    per_category_path = out_dir / "per_category.csv"
    per_image_path = out_dir / "per_image.csv"
    summary_path = out_dir / "macro_summary.csv"
    per_category.to_csv(per_category_path, index=False)
    per_image.to_csv(per_image_path, index=False)
    summary.to_csv(summary_path, index=False)

    # Comparison chart: identical category macro averaging for both models.
    import matplotlib.pyplot as plt
    shown = ["Image AUROC", "Pixel AUROC", "Image Balanced Accuracy", "Dice"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    positions = np.arange(len(shown))
    for j, (_, row) in enumerate(summary.iterrows()):
        ax.bar(positions + (j - (len(summary) - 1) / 2) * 0.34,
               [row[key] for key in shown], width=0.32, label=row["Model"])
    ax.set_xticks(positions, shown)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-average score (higher is better)")
    ax.set_title("AnomaForge — real MVTec AD test metrics")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "metric_comparison.png", dpi=150)
    plt.close(fig)

    print("\nFINAL MODEL COMPARISON (category macro, plus pooled accuracy)")
    display_cols = [
        "Model", "Categories", "Test images", "Overall Image Accuracy",
        "Image Balanced Accuracy", "Image AUROC", "Pixel AUROC",
        "Dice", "Precision", "Recall",
    ]
    print(summary[display_cols].round(4).to_string(index=False))
    print("Full metrics including IoU, FPR and latency are in macro_summary.csv")
    print("\nSaved all results to", out_dir)
    return EvaluationResult(
        per_category=per_category, per_image=per_image,
        summary=summary, output_dir=out_dir,
        threshold_path=threshold_path,
        per_category_path=per_category_path,
        per_image_path=per_image_path,
        summary_path=summary_path, run_id=run_id,
    )
