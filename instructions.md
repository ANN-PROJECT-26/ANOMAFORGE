# AnomaForge — Instructions for Reproducing Results

This guide describes how to reproduce the AnomaForge final project using the submitted `a9.ipynb` notebook in Google Colab. The notebook contains the complete pipeline for industrial anomaly detection and localization on all 15 categories of MVTec AD.

The final pipeline consists of a frozen DINOv3 ViT-S/16 teacher, a ResNet-18 student trained on normal images, and an NN3 segmentation network trained on synthetic defects. The final evaluation compares the teacher–student model with and without NN3, using the **same category-aware fine-tuned ResNet-18 student** in both configurations.

## 1. Required resources

| Resource | Link / location |
|---|---|
| Submitted notebook | `a9.ipynb` (included in the submission) |
| Complete MVTec AD dataset | [Download dataset](https://drive.google.com/drive/folders/1dL21Agp8VwsK7qLYJySwL9-lHSj6BNJa?usp=drive_link) |
| Saved model checkpoints and associated artifacts | [Download checkpoint bundle](https://github.com/ANN-PROJECT-26/ANOMAFORGE/blob/main/checkpoints/checkpoints-20261210T011736Z-1-001.zip) |
| checkpoint for nn3 | [Link](https://github.com/ANN-PROJECT-26/ANOMAFORGE/blob/main/checkpoints/checkpoints-20261210T011738Z-1-001.zip)
| Project source code | [AnomaForge GitHub repository](https://github.com/ANN-PROJECT-26/ANOMAFORGE) |
| Pretrained DINOv3 teacher | [DINOv3 ViT-S/16 on Hugging Face](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) |
| Google Colab | [Open Colab](https://colab.research.google.com/drive/13bP3so_mlS9Ubvu5esNMEWwN5tQXeEJ9?usp=sharing) |
| Hugging Face access tokens | [Token settings](https://huggingface.co/settings/tokens) |

The dataset and checkpoint links should provide the complete folders, not only individual example images or a single model file. Download and extract archives before running the notebook. If the resources are shared via Google Drive, copy or extract them into the executing user's own Drive, following the structure below.

## 2. Choose a reproduction method

**Recommended — reproduce using the supplied checkpoints.** Copy the full checkpoint bundle to Google Drive and execute every notebook cell in order. The notebook restores compatible trained weights, skips completed training epochs, and reuses or regenerates calibration and evaluation artifacts as appropriate. This avoids repeating the full training process.

**Alternative — train from scratch.** Set up the same dataset and environment, but start with an empty `checkpoints/` directory. Execute every cell in order to train the student, fine-tune it, train NN3, calibrate thresholds, and evaluate the official test set. No supplied student or NN3 weights are necessary in this mode. Access to the pretrained DINOv3 teacher is still required.

The checkpoint-based approach is preferable for reproducing the reported numerical results. Fresh training may produce slightly different metrics because of GPU operations, dependency versions, and changes to externally retrieved code or model files.

## 3. Set up Google Drive

1. Sign in to the Google account that will be used to run Colab.
2. In **My Drive**, create a folder named `ANOMAFORGE`.
3. Inside it, create a folder named `mvtec_anomaly_detection`.
4. Download and extract the complete MVTec AD dataset. Place all 15 category folders directly inside `mvtec_anomaly_detection`.
5. For checkpoint-based reproduction, download and extract the checkpoint bundle into a folder named `checkpoints` inside `mvtec_anomaly_detection`. Retain all original filenames and subdirectories. Do not create an additional nested `checkpoints/checkpoints/` folder.
6. Ensure that the mounted Drive contains actual accessible files and that the executing user can write to `checkpoints/`.

The recommended folder structure is:

```text
MyDrive/
└── ANOMAFORGE/
    └── mvtec_anomaly_detection/
        ├── bottle/
        │   ├── train/
        │   │   └── good/
        │   │       ├── 000.png
        │   │       └── ...
        │   ├── test/
        │   │   ├── good/
        │   │   ├── broken_large/
        │   │   ├── broken_small/
        │   │   └── contamination/
        │   └── ground_truth/
        │       ├── broken_large/
        │       ├── broken_small/
        │       └── contamination/
        ├── cable/
        ├── capsule/
        ├── carpet/
        ├── grid/
        ├── hazelnut/
        ├── leather/
        ├── metal_nut/
        ├── pill/
        ├── screw/
        ├── tile/
        ├── toothbrush/
        ├── transistor/
        ├── wood/
        ├── zipper/
        └── checkpoints/
            ├── student_all_15_f0e7a5d55544_best.pt
            ├── student_all_15_f0e7a5d55544_last.pt
            ├── student_all_15_f0e7a5d55544_thresholds.json
            ├── student_aug_069ee7a54c02_best.pt
            ├── student_aug_069ee7a54c02_last.pt
            ├── nn3_b697138f2d8c_best.pt
            ├── nn3_b697138f2d8c_thresholds.json
            ├── category_pixel_calibration/
            └── ... (other saved artifacts and caches)
```

Each category must retain its original `train/good/`, `test/` and `ground_truth/` structure and image/mask filenames. Do not resize or modify the dataset manually; preprocessing is performed by the notebook.

### 3.1. Dataset path used in the notebook

The dataset path in the executable code (Cell 5) is:

```python
PROJECT_DIR = Path('/content/drive/MyDrive/ANOMAFORGE/mvtec_anomaly_detection')
```

The notebook also detects category folders inside `PROJECT_DIR / 'mvtec_ad'` or `PROJECT_DIR / 'MVTec_AD'`. In all cases, checkpoints are read and written at `PROJECT_DIR / 'checkpoints'`, not inside the detected dataset subfolder.

The executable path above takes precedence over the shorter path mentioned in the notebook's introductory Markdown. Keeping the original path is recommended because some downstream cache identities include absolute dataset paths. If another location is necessary, modify `PROJECT_DIR` in Cell 5 and expect some caches to be regenerated.

### 3.2. Checkpoint bundle contents

The following filenames correspond to the saved execution in the submitted notebook.

| File or folder | Purpose |
|---|---|
| `student_all_15_f0e7a5d55544_best.pt` | Best original student weights, selected by development loss (epoch 9). |
| `student_all_15_f0e7a5d55544_last.pt` | Original student state at epoch 10, including Adam state and training history. Required as the starting point for Cell 36. |
| `student_all_15_f0e7a5d55544_thresholds.json` | Original student's image-level thresholds, estimated on normal development data. Can be regenerated. |
| `student_aug_069ee7a54c02_best.pt` | Best category-aware fine-tuned student, used in the final evaluation (epoch 14 in the recorded run). |
| `student_aug_069ee7a54c02_last.pt` | Fine-tuned student state at epoch 15. Allows Cell 36 to skip completed training. |
| `nn3_b697138f2d8c_best.pt` | Best trained NN3 segmentation weights. |
| `nn3_b697138f2d8c_thresholds.json` | NN3 and baseline synthetic development threshold metadata. |
| `category_pixel_calibration/` | Per-category calibration data, threshold JSON files and summary CSVs. The recorded threshold file is `thresholds_1050cc2513aa.json`. |
| Other NN3 training-state files, synthetic dataset caches and metadata | Preserve all files included in the bundle, including any NN3 resume state, to maximize reuse. |
| `final_evaluation/` (if supplied) | Previously computed evaluation results and visualizations; can be regenerated. |

**Copy both the best and last student checkpoints.** A best checkpoint alone does not necessarily contain the final training epoch, and Cell 36 explicitly loads the original `last.pt` file. Likewise, Cell 36 checks the augmented `last.pt` to decide whether additional training is required.

The notebook computes experiment identifiers from data splits, source-code hashes, configurations and (in later stages) checkpoint file hashes. Do not rename checkpoints to force a match. A different identifier can indicate that the code, data, or weights differ from the original experiment.

## 4. Obtain access to the DINOv3 teacher on Hugging Face

The teacher weights are retrieved from the gated Meta DINOv3 model repository. The student and NN3 checkpoint bundle does not replace this dependency.

1. Create or sign in to a personal [Hugging Face account](https://huggingface.co/join).
2. Open the [DINOv3 ViT-S/16 model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).
3. Review and accept the applicable model license/access conditions, complete the access request if prompted, and confirm that access has been granted. Being signed in to Hugging Face alone is not sufficient.
4. Open [Settings → Access Tokens](https://huggingface.co/settings/tokens).
5. Create a token with **read access** to the gated model. A fine-grained token must explicitly allow reading the relevant gated repository or gated repositories to which the account has access.
6. Copy the token securely. When Cell 15 executes `login()`, paste the token into the Hugging Face login prompt. If asked whether to add it as a Git credential, this is not required for downloading the teacher.
7. Continue only after the login and model download succeed.

Do not paste the token into a notebook code cell, save it in a submitted notebook, or share it with others. Each evaluator should use their own token. Access may need to be authenticated again after a Colab runtime reset.

## 5. Open the notebook and configure Colab

1. Go to [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload `a9.ipynb`. Alternatively, open the notebook from Google Drive.
3. Select **Runtime → Change runtime type**.
4. Choose a Python 3 runtime and a GPU hardware accelerator (T4 or equivalent). The submitted notebook metadata specifies a T4 GPU.
5. Connect to the runtime.
6. Run cells from top to bottom, waiting for each stage to complete. In particular, manually complete the Drive authorization in Cell 3 and Hugging Face authentication in Cell 15.

The notebook uses PyTorch, NumPy, Pillow, Matplotlib, pandas, IPython and Python's standard library, along with imported project modules. Cell 13 installs the following explicitly pinned packages:

```python
%pip install -q "transformers==5.21.0" "huggingface-hub==1.32.0"
```

Use the versions specified in the submitted notebook. Other library versions are not pinned in the notebook; the standard Colab environment is the intended starting point. If an import reports a missing dependency, install that dependency in the runtime. If Colab requests a runtime restart after package installation, restart and execute the preceding setup cells again before proceeding.

Optional GPU check in a temporary code cell:

```python
import torch
print(torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

Training stages require CUDA under the default settings. A GPU is also recommended for evaluation, even when using saved weights.

## 6. GitHub source-code access

The notebook automatically clones the relevant project branches or downloads Python modules from GitHub. No separate manual cloning is necessary when the repository is accessible.

| Branch | Files used |
|---|---|
| `feature/kshitija` | `P1/teacher.py`, `P2/student_resnet18.py`, `P2/train_img_augmentation.py`, `P2/trn_img_augmentation_category.py` |
| `feature/bschuller` | `P3/synthetic.py`, `P3/nn3.py` |
| `main` (Karthikeya's code) | `P1/p1_nn3_dataset.py`, `P1/p1_nn3_training.py` |
| `feature/hans` | `P4/evaluation.py`, `P4/p4_full_evaluation.py` |

Ensure that the repository and all four branches are accessible from Colab, including the raw GitHub download URLs used in Cells 38 and 41. The notebook's Git commands and raw downloads assume unauthenticated access. If the repository is private, request access and obtain an accessible source distribution or configure authenticated Git **and** authenticated raw-file retrieval; Hugging Face credentials do not grant GitHub access.

The notebook fetches live branch contents rather than fixed commit IDs. For strict reproducibility, use the original source revisions corresponding to the supplied checkpoint bundle. If an archived source snapshot is provided, its revisions should be used instead of newer branch contents.

Original source revision record / archived source snapshot (if supplied): <INSERT_SOURCE_SNAPSHOT_LINK_OR_COMMIT_IDS_HERE>

## 7. Execute the notebook in sequence

Cell numbers below refer to the positions in the submitted `a9.ipynb`, counting both Markdown and code cells. They are not the execution counters shown by Colab.

### Stage 1 — Mount Drive and inspect the dataset (Cells 2–11)

- Run Cell 3 to mount Google Drive. Select the account containing the dataset and approve access.
- Run Cell 5 to locate the dataset. Confirm that it reports `Training categories available: 15 of 15`.
- Run Cells 7, 9 and 11 to inspect the image counts, visualize a normal and defective bottle with its ground-truth mask, and verify the resized input tensor `(3, 224, 224)`.

The bottle examples are exploratory only. Training uses normal images from all 15 categories. No official defective test image or test mask is used for training or threshold calibration.

### Stage 2 — Load the frozen DINOv3 teacher (Cells 12–15)

- Execute Cell 13 to install the pinned dependencies.
- Execute Cell 14 to clone or update `feature/kshitija` and import `DINOv3Teacher` from `P1/teacher.py`.
- Execute Cell 15 and complete the Hugging Face login as described in Section 4.

Expected output:

```text
Device: cuda
DINOv3 preprocessed pixels: (1, 3, 224, 224)
Teacher spatial features: (1, 384, 14, 14)
Teacher frozen: True
```

### Stage 3 — Initialize the ResNet-18 student (Cells 16–17)

Run Cell 17. Although some notebook comments use the name `StudentCNN`, the actual student is `StudentResNet18` imported from `P2/student_resnet18.py` under that alias.

Verify that the student and teacher feature shapes match `(1, 384, 14, 14)`. The recorded implementation has 2,881,472 trainable student parameters.

### Stage 4 and 4B — Split the data and preview augmentation (Cells 18–21)

- Execute Cell 19 to split normal training images independently within each category using seed 42 and an approximately 80/20 train/development split.
- Confirm **2,905 training images and 726 development images** (3,631 normal images in total).
- Execute Cell 21 to import and preview the original P2 augmentation module.

Cell 21 is an augmentation preview. The initial student training loop in Cell 26 does not apply this augmentation; the category-aware augmentation is applied later in Cell 36. Leave the default settings unchanged.

### Stage 5 — Verify gradients (Cells 22–23)

Run Cell 23. It performs a forward/backward pass and an Adam update on a temporary student. Both the gradient norm and weight change must be positive. This sanity check does not modify the student used for the main training run.

### Stage 6 — Restore or train the original student (Cells 24–28)

Keep the following settings in Cell 25:

```python
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-3
FORCE_RETRAIN = False
REQUIRE_GPU_FOR_TRAINING = True
```

- Run Cell 25 to initialize the student and restore the matching `last.pt` (preferred) or `best.pt` checkpoint.
- Run Cell 26. If the complete original training state is present, it should skip training and load the best checkpoint. Otherwise it trains from scratch or resumes from the saved epoch, minimizing MSE between L2-normalized teacher and student feature maps.
- Run Cell 28 to display the training/development loss curves.

The reference run completed 10 epochs and selected epoch 9 as the best checkpoint, with development MSE approximately `0.000198`. Both the best and last states are saved to Drive.

### Stage 7 — Original student anomaly maps and thresholds (Cells 29–34)

- Execute Cell 30 to define the cosine-discrepancy heatmap. It upsamples the patch map to 224 × 224 and calculates an image score from the mean of the highest-scoring 1% of pixels.
- Execute Cell 32 to load or estimate the 95th-percentile image-score threshold independently for each category, using only normal development images.
- Execute Cells 33 and 34 to visualize anomaly heatmaps and PASS/REVIEW predictions.

Cell 34 selects a random category and image by default; its visualization may differ between executions. To display a specific example, set `CATEGORY` and `IMAGE_TYPE` within that cell. This does not affect final training or evaluation.

### Stage 8 — Synthetic defect demonstration (Cell 35)

Run Cell 35 to import the synthetic defect generator from `feature/bschuller`. The cell uses the original student's best checkpoint to generate a small demonstration set: three normal training originals per category, two samples per original.

Expected output: 45 originals, 90 synthetic samples, input shape `(4, 224, 224)` and target-mask shape `(1, 224, 224)`. This demonstration is separate from the larger NN3 training dataset.

### Stage 9 — Category-aware student fine-tuning (Cell 36)

Run Cell 36 without changing `AUG_EXTRA_EPOCHS = 5`.

This stage restores the original **last** checkpoint and its optimizer state, then fine-tunes the student for five additional epochs (epochs 11–15). Category-aware augmentation is applied only to training images; the teacher and student receive the same augmented image.

If the matching augmented `last.pt` has already reached epoch 15, the fine-tuning loop is skipped. The best augmented checkpoint is loaded for later use. The reference run selected epoch 14, with development MSE approximately `0.000177`.

### Stage 10 — Import NN3 and evaluation modules (Cell 37)

Run Cell 37 to clone or update `feature/bschuller` and `feature/hans`, import the synthetic generator, NN3 and evaluation modules, and verify the segmentation network's output.

Expected NN3 output shape: `(1, 1, 224, 224)` for an input of `(1, 4, 224, 224)`.

### Stage 11 — Prepare the NN3 datasets (Cell 38)

Run Cell 38 to download the P1 dataset and training modules and generate or restore the synthetic training/development datasets.

Keep the reference configuration:

| Setting | Value |
|---|---:|
| `USE_AUG_STUDENT_FOR_NN3` | `True` |
| Training originals per category | 32 |
| Development originals per category | 3 |
| Samples per original (`per_image`) | 2 |
| Clean fraction | 0.20 |
| Discrepancy map scale | 10.0 |
| Seed | 42 |

Expected totals: **960 NN3 training samples and 90 NN3 development samples**. NN3 receives four channels (RGB and a scaled teacher–student discrepancy map) and predicts a one-channel synthetic defect mask.

The selected student must be the **best augmented student**, not the original student. Changing this selection changes the experiment and the corresponding NN3 cache/checkpoint identifiers.

### Stage 12 — Restore or train NN3 (Cell 39)

Run Cell 39 with the original arguments:

```text
epochs = 5
batch_size = 4
base_channels = 16
learning_rate = 0.001
use_dice = True
seed = 42
force_retrain = False
```

The imported training module loads matching saved weights or trains NN3 and calibrates initial global pixel thresholds on synthetic development data. Confirm that the checkpoint path and threshold metadata are printed.

The recorded synthetic development Dice scores are approximately `0.4023` for NN3 and `0.3699` for the teacher–student baseline. These are not the final real-test Dice scores.

### Stage 13 — Category-specific pixel threshold calibration (Cell 40)

Execute Cell 40 after NN3 training/loading and before final evaluation. It uses additional normal development originals not used in NN3 development to generate synthetic calibration data.

The reference configuration uses up to 10 originals per category, four variants per original, 20% clean samples, F-beta with beta = 1, and seed 9000. The recorded run uses 40 calibration samples per category except toothbrush (36).

The cell restores matching saved calibration or creates separate pixel thresholds for both models for each of the 15 categories. It saves the threshold JSON and, when newly computed, the calibration summary CSV under `checkpoints/category_pixel_calibration/`.

**Do not skip this cell or replace its category-specific thresholds with the global thresholds from Cell 39.** The official MVTec test masks are not used in calibration.

### Stage 14 — Full real-test evaluation (Cell 41)

Run Cell 41 to download the final evaluation module from `feature/hans` and evaluate every official test image across all 15 categories.

Maintain the defaults:

```text
batch_size = 2
max_test_per_class = None
max_dev_per_category = None
seed = 42
save_visualizations = True
force_recompute = False
```

The evaluator receives the same selected augmented student for both model configurations and the two category-specific pixel-threshold dictionaries from Cell 40. It also calibrates image-level scoring using the normal development data as shown in the reference output.

By default, the evaluator may restore previously computed results when matching artifacts exist. To independently recompute the final metrics from the supplied model weights rather than merely reload saved metrics, change **only** `force_recompute=False` to `force_recompute=True` in Cell 41. Keep all other settings unchanged.

The cell displays the overall comparison, a per-category metrics table, and saved tile/screw prediction examples.

### Stage 15 — Final diagnostics (Cell 42)

Run Cell 42 to generate the five weakest NN3 categories, NN3 improvements/regressions relative to the baseline, and normal-versus-defective image-score statistics for screw. The diagnostic CSV files are written to the evaluation output folder.

## 8. Expected final results

The reference execution of Cell 41 evaluates **1,725 real test images per model across all 15 categories**. The following metrics are copied from its saved output (rounded to four decimal places):

| Metric | Teacher + Student | Teacher + Student + NN3 |
|---|---:|---:|
| Overall image accuracy | 0.7751 | 0.7542 |
| Image AUROC | 0.8933 | 0.8888 |
| Pixel AUROC | 0.9386 | 0.9396 |
| Dice | 0.4090 | 0.3977 |
| Precision | 0.5146 | 0.5576 |
| Recall | 0.4200 | 0.3767 |

NN3 improves Dice in 5 of the 15 categories in the reference execution.

Note: The saved Cell 41 output contains two different pairs of values for balanced image accuracy: its evaluator-printed summary reports 0.8134/0.7997, whereas the displayed `final_results.summary` table reports 0.7993/0.7810. The other metrics above agree. Balanced accuracy is therefore not included as a single reference value here; use the recomputed table and verify the evaluator's aggregation definition if reporting this metric.

## 9. Locate the generated results

The notebook prints `final_results.output_dir` at the end of Cell 41. The recorded evaluation was saved to:

```text
/content/drive/MyDrive/ANOMAFORGE/mvtec_anomaly_detection/
    checkpoints/final_evaluation/ce9f5923806b/
```

The directory identifier is generated by the experiment and may differ for another run. Inspect the path printed by the notebook rather than hard-coding this identifier.

The saved output includes `macro_summary.csv` (including additional metrics such as IoU, FPR and latency), evaluation artifacts, and example visualizations (`examples/tile_comparison.png` and `examples/screw_comparison.png`). Cell 42 additionally writes:

```text
diagnostics/weakest_categories.csv
diagnostics/nn3_improvements.csv
```

All intermediate model checkpoints, threshold metadata and cached artifacts are stored on Google Drive and persist after the Colab session ends.

## 10. Full retraining and interrupted sessions

For a clean training run, first back up or move the supplied `checkpoints/` directory outside the project folder and create an empty `checkpoints/` directory in its place. Start a fresh Colab runtime and run all cells in order with the default flags. This is safer than enabling only `FORCE_RETRAIN` in Cell 25, which does not reset every downstream cache or checkpoint.

If Colab disconnects during training, reconnect to a GPU runtime, mount Drive again, and repeat the notebook from the beginning. The original and augmented student training stages save their latest state after each completed epoch and restore compatible checkpoints automatically. NN3 and later stages handle saved artifacts through their imported modules. Work completed after the last successful save may need to be repeated.

## 11. Troubleshooting

| Problem | Recommended action |
|---|---|
| `Could not find bottle/train/good` | Check Cell 5's `PROJECT_DIR`, ensure the dataset is extracted, and verify the actual category-folder nesting. |
| Fewer than 15 categories detected | Copy the complete dataset, keeping original category names and `train/good/` folders. |
| Google Drive cannot write checkpoints | Confirm that Drive is mounted with the correct account and that the destination is writable. |
| Hugging Face `401`, `403`, or gated-repository error | Confirm model access approval, check the read token permissions, and rerun login using the same approved account. |
| Git clone error, raw download `404`, or missing source module | Confirm repository and branch access and that the required files are present at the intended source revisions. Restart the runtime if stale local checkouts are suspected. |
| Training begins instead of restoring weights | Check the printed checkpoint paths, extracted folder nesting, exact filenames, source revisions and data splits. The run identifier may have changed. Do not rename unrelated checkpoints to bypass validation. |
| Missing original or augmented `last.pt` | Restore the full bundle. The original last checkpoint is required by Cell 36; the augmented last checkpoint is required for skipping its fine-tuning loop. |
| CUDA unavailable | Select a GPU accelerator in Colab and reconnect before training. |
| CUDA out of memory or insufficient Drive space | Free unused runtime memory, use a suitable GPU, and ensure adequate storage. If the batch size must be changed, treat it as a changed experiment rather than an exact reproduction. |
| Undefined variable or missing thresholds | Execute all preceding cells in order in the current runtime, particularly Cells 38–40 before Cell 41. |
| Cache identifiers differ | Some identifiers depend on source code, checkpoint bytes and/or dataset paths. Verify the original setup. Missing calibration and evaluation caches can be regenerated with matching models. |

## 12. Reproducibility checklist

- [ ] Complete MVTec AD dataset with all 15 categories and test masks is accessible.
- [ ] Full checkpoint bundle has been extracted under the correct Drive path (for checkpoint-based reproduction).
- [ ] Colab is connected to a GPU runtime.
- [ ] Hugging Face access and authentication for DINOv3 are successful.
- [ ] All required GitHub branches and raw-file downloads are accessible.
- [ ] All cells have been run sequentially; the split is 2,905 training / 726 development images.
- [ ] Original and fine-tuned student weights are restored or trained, and the augmented student is selected for NN3.
- [ ] NN3 datasets contain 960 training and 90 development samples.
- [ ] Both category-specific threshold dictionaries contain all 15 categories.
- [ ] Final evaluation includes 1,725 test images for each model, and the results/diagnostics are saved to Drive.

The supplied notebook records the reference execution, but does not pin every dependency, Git commit, or teacher model revision. Exact numerical equality after retraining is therefore not guaranteed. The supplied trained weights, matching source files, original dataset and unchanged evaluation settings provide the closest reproduction of the reported results.
