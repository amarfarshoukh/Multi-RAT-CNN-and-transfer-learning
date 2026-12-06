# MultiRAT Reproducibility Audit

**Audit date:** 2026-12-06  
**Audited directory:** `results/MultiRAT_Results/`  
**Scope:** Read-only inspection of all 105 pre-existing files, plus a code-level cross-check against:

- `notebooks/01_MultiRAT_Custom_CNN_Colab.ipynb`
- `notebooks/02_MultiRAT_Transfer_Learning_and_Fine_Tuning_Colab.ipynb`
- `notebooks/5G_Sentinel_MultiRAT_Final_Notebook_Presentable.ipynb` (the original, monolithic executed study)

This report is the only file created by the audit. No existing result, model, notebook, dataset, history, or figure was modified, deleted, retrained, or overwritten. Model validation was limited to file signatures, archive structure, embedded Keras metadata, names, sizes, and hashes; models were not retrained and inference was not rerun.

## Executive conclusion

The directory is a substantial and internally coherent archive of the **original monolithic experiment**: it contains 33 model/checkpoint files, 34 result tables, 32 figures, and 6 audit files. All 23 `.keras` files are structurally valid Keras v3 full-model ZIP archives containing `metadata.json`, `config.json`, and `model.weights.h5`; their embedded Keras version is `3.9.2`. All 10 `*.weights.h5` files have valid HDF5 signatures and are weight-only checkpoints.

The archive is **not yet sufficient for an exact, verified Reproduce mode in the two newer notebooks**. The principal blocker is the missing `Audits/02_preprocessing_record.json`, which the notebooks are designed to use for the dataset SHA-256, split SHA-256, exact normalization scale, encoded-image SHA-256, image size, feature encoding, library versions, and selected-checkpoint hash. The current archive also has no saved prediction/probability arrays or machine-readable confusion matrices, and several raw per-epoch histories were never saved.

The original monolithic experiment families are accounted for at the checkpoint and/or aggregate-result level. The exceptions are outputs added only to the newer split notebooks, especially the focal-loss comparison and new provenance/history files; those additions are not represented in `MultiRAT_Results`.

The complete archive can be hosted as a GitHub Release. The pre-existing artifact set is 633,540,040 bytes (604.191 MiB), its largest file is 48,313,962 bytes (46.076 MiB), and there are only 105 files. GitHub currently permits up to 1,000 assets per release, requires each asset to be under 2 GiB, and does not impose a total release-size or release-bandwidth limit ([GitHub: About releases](https://docs.github.com/en/enterprise-cloud@latest/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas)). A single versioned ZIP plus a SHA-256 manifest is the simplest distribution format.

## 1. Folder totals

Sizes below describe the 105 pre-existing artifacts and intentionally exclude this report.

| Folder | Files | Bytes | MiB |
|---|---:|---:|---:|
| `MultiRAT_Results/` | 105 | 633,540,040 | 604.191 |
| `Audits/` | 6 | 285,682 | 0.272 |
| `Figures/` | 32 | 2,223,545 | 2.121 |
| `Models/` | 33 | 631,013,455 | 601.781 |
| `Tables/` | 34 | 17,358 | 0.017 |

File-type totals:

| Extension | Files | Bytes | Purpose |
|---|---:|---:|---|
| `.keras` | 23 | 322,882,535 | Full Keras models |
| `.h5` | 10 | 308,130,920 | Weight-only HDF5 checkpoints |
| `.csv` | 37 | 301,495 | Metrics, histories, manifests, audits |
| `.json` | 3 | 1,545 | Source/evaluation/project summaries |
| `.png` | 32 | 2,223,545 | Curves, comparisons, confusion matrices |

## 2. Complete folder structure

```text
MultiRAT_Results/
├── Reproducibility_Audit.md                         # created by this audit
├── Audits/
│   ├── 01_exact_duplicates.csv
│   ├── 01_selected_sample_inventory.csv
│   ├── 02_split_manifest.csv
│   ├── 02_validation_split_comparison.csv
│   ├── mat_variables.csv
│   └── source_inventory.json
├── Figures/
│   ├── 02_feature_map_examples.png
│   ├── 03_baseline_learning_curves.png
│   ├── 03_improved_cnn_confusion_matrix.png
│   ├── 03_improved_learning_curves.png
│   ├── 04_architecture_comparison.png
│   ├── 04_frequency_1d_cnn_learning_curves.png
│   ├── 04_global_average_learning_curves.png
│   ├── 04_high_dropout_learning_curves.png
│   ├── 04_input_noise_learning_curves.png
│   ├── 04_leaky_relu_learning_curves.png
│   ├── 04_no_batchnorm_learning_curves.png
│   ├── 05_hyperparameter_tuning.png
│   ├── 05_random_seed_stability.png
│   ├── 05_seed42_failure_diagnostic_learning_curves.png
│   ├── 05_validation_split_robustness.png
│   ├── 06_all_models_confusion_comparison.png
│   ├── 06_cnn_vs_transfer_confusion.png
│   ├── 06_complete_transfer_learning_comparison.png
│   ├── 06_continue_80_layers_learning_curves.png
│   ├── 06_efficient_continue_80_layers_learning_curves.png
│   ├── 06_efficient_extended_160_learning_curves.png
│   ├── 06_efficient_unfreeze_160_layers_learning_curves.png
│   ├── 06_efficientnet_final_comparison.png
│   ├── 06_efficientnet_finetuned_80_learning_curves.png
│   ├── 06_efficientnet_frozen_learning_curves.png
│   ├── 06_finetuned_80_layers_learning_curves.png
│   ├── 06_finetuned_learning_curves.png
│   ├── 06_frozen_learning_curves.png
│   ├── 06_progressive_finetuning_comparison.png
│   ├── 06_unfreeze_120_layers_learning_curves.png
│   ├── 07_final_validation_confusion.png
│   └── 08_final_test_confusion_matrices.png
├── Models/
│   ├── 03_baseline_5class.keras
│   ├── 03_improved_5class.keras
│   ├── 04_frequency_1d_cnn.keras
│   ├── 04_global_average.keras
│   ├── 04_high_dropout.keras
│   ├── 04_input_noise.keras
│   ├── 04_leaky_relu.keras
│   ├── 04_no_batchnorm.keras
│   ├── 05_best_cnn.keras
│   ├── 05_seed42_diagnostic.keras
│   ├── 05_split_123_cnn.keras
│   ├── 05_split_2026_cnn.keras
│   ├── 05_split_42_cnn.keras
│   ├── 06_continue_80_layers_best.weights.h5
│   ├── 06_continue_80_layers.keras
│   ├── 06_efficient_continue_80_layers_best.weights.h5
│   ├── 06_efficient_continue_80_layers.keras
│   ├── 06_efficient_extended_160.keras
│   ├── 06_efficient_extended_best.weights.h5
│   ├── 06_efficient_unfreeze_160_layers_best.weights.h5
│   ├── 06_efficient_unfreeze_160_layers.keras
│   ├── 06_efficientnet_finetuned_80_best.weights.h5
│   ├── 06_efficientnet_finetuned_80.keras
│   ├── 06_efficientnet_frozen_best.weights.h5
│   ├── 06_efficientnet_frozen.keras
│   ├── 06_finetuned_80_best.weights.h5
│   ├── 06_finetuned_best.weights.h5
│   ├── 06_frozen_best.weights.h5
│   ├── 06_mobilenet_finetuned_80.keras
│   ├── 06_mobilenet_finetuned.keras
│   ├── 06_mobilenet_frozen.keras
│   ├── 06_unfreeze_120_layers_best.weights.h5
│   └── 06_unfreeze_120_layers.keras
└── Tables/
    ├── 03_baseline_vs_improved.csv
    ├── 03_improved_cnn_first_bin_analysis.csv
    ├── 04_1d_vs_2d_comparison.csv
    ├── 04_architecture_comparison.csv
    ├── 05_random_seed_stability.csv
    ├── 05_random_seed_summary.csv
    ├── 05_seed42_diagnostic_history.csv
    ├── 05_tuning_trials.csv
    ├── 05_validation_split_robustness.csv
    ├── 06_complete_transfer_learning_comparison.csv
    ├── 06_continue_80_layers_history.csv
    ├── 06_efficient_continue_80_layers_history.csv
    ├── 06_efficient_extended_comparison.csv
    ├── 06_efficient_extended_history.csv
    ├── 06_efficient_unfreeze_160_layers_history.csv
    ├── 06_efficientnet_finetuned_80_history.csv
    ├── 06_efficientnet_finetuning_comparison.csv
    ├── 06_efficientnet_frozen_history.csv
    ├── 06_efficientnet_initial_comparison.csv
    ├── 06_efficientnet_progressive_comparison.csv
    ├── 06_finetuning_class_comparison.csv
    ├── 06_finetuning_depth_comparison.csv
    ├── 06_finetuning_recall_improvement.csv
    ├── 06_progressive_finetuning_comparison.csv
    ├── 06_transfer_vs_custom_cnn.csv
    ├── 06_unfreeze_120_layers_history.csv
    ├── 07_final_validation_comparison.csv
    ├── 07_model_error_overlap.csv
    ├── 08_evaluation_protocol.json
    ├── 08_final_test_comparison.csv
    ├── 08_test_per_class_metrics.csv
    ├── 08_validation_vs_test.csv
    ├── 09_checkpoint_audit.csv
    └── 09_final_project_summary.json
```

## 3. Saved model checkpoints

### 3.1 Format verification

- Every `.keras` file begins with a ZIP signature and contains the three expected Keras v3 members: `metadata.json`, `config.json`, and `model.weights.h5`.
- All 23 full models report Keras `3.9.2` in `metadata.json`.
- Every `*.weights.h5` file begins with the HDF5 signature and is a weight-only checkpoint. It requires the matching architecture to be constructed or a corresponding full `.keras` model to be loaded.
- `05_best_cnn.keras` is byte-for-byte identical to `04_leaky_relu.keras` (same SHA-256). It is a semantic alias/copy of the selected tuning winner, not an independent trained model.

### 3.2 Complete checkpoint inventory

| Filename | Format | Bytes | MiB |
|---|---|---:|---:|
| `03_baseline_5class.keras` | Keras v3 full model | 134,024 | 0.128 |
| `03_improved_5class.keras` | Keras v3 full model | 1,159,924 | 1.106 |
| `04_frequency_1d_cnn.keras` | Keras v3 full model | 782,797 | 0.747 |
| `04_global_average.keras` | Keras v3 full model | 422,730 | 0.403 |
| `04_high_dropout.keras` | Keras v3 full model | 1,159,992 | 1.106 |
| `04_input_noise.keras` | Keras v3 full model | 1,162,048 | 1.108 |
| `04_leaky_relu.keras` | Keras v3 full model | 1,159,597 | 1.106 |
| `04_no_batchnorm.keras` | Keras v3 full model | 1,138,216 | 1.085 |
| `05_best_cnn.keras` | Keras v3 full model; duplicate of `04_leaky_relu.keras` | 1,159,597 | 1.106 |
| `05_seed42_diagnostic.keras` | Keras v3 full model | 1,159,638 | 1.106 |
| `05_split_123_cnn.keras` | Keras v3 full model | 1,159,639 | 1.106 |
| `05_split_2026_cnn.keras` | Keras v3 full model | 1,159,639 | 1.106 |
| `05_split_42_cnn.keras` | Keras v3 full model | 1,159,639 | 1.106 |
| `06_continue_80_layers_best.weights.h5` | HDF5 weights only | 25,886,680 | 24.687 |
| `06_continue_80_layers.keras` | Keras v3 full model | 26,037,234 | 24.831 |
| `06_efficient_continue_80_layers_best.weights.h5` | HDF5 weights only | 42,567,768 | 40.596 |
| `06_efficient_continue_80_layers.keras` | Keras v3 full model | 42,780,682 | 40.799 |
| `06_efficient_extended_160.keras` | Keras v3 full model | 48,313,962 | 46.076 |
| `06_efficient_extended_best.weights.h5` | HDF5 weights only | 48,101,336 | 45.873 |
| `06_efficient_unfreeze_160_layers_best.weights.h5` | HDF5 weights only | 48,101,336 | 45.873 |
| `06_efficient_unfreeze_160_layers.keras` | Keras v3 full model | 48,313,962 | 46.076 |
| `06_efficientnet_finetuned_80_best.weights.h5` | HDF5 weights only | 42,567,768 | 40.596 |
| `06_efficientnet_finetuned_80.keras` | Keras v3 full model | 42,780,682 | 40.799 |
| `06_efficientnet_frozen_best.weights.h5` | HDF5 weights only | 16,901,720 | 16.119 |
| `06_efficientnet_frozen.keras` | Keras v3 full model | 17,121,591 | 16.328 |
| `06_finetuned_80_best.weights.h5` | HDF5 weights only | 25,886,680 | 24.687 |
| `06_finetuned_best.weights.h5` | HDF5 weights only | 21,635,968 | 20.634 |
| `06_frozen_best.weights.h5` | HDF5 weights only | 9,544,064 | 9.102 |
| `06_mobilenet_finetuned_80.keras` | Keras v3 full model | 26,037,234 | 24.831 |
| `06_mobilenet_finetuned.keras` | Keras v3 full model | 21,792,600 | 20.783 |
| `06_mobilenet_frozen.keras` | Keras v3 full model | 9,699,580 | 9.250 |
| `06_unfreeze_120_layers_best.weights.h5` | HDF5 weights only | 26,937,600 | 25.690 |
| `06_unfreeze_120_layers.keras` | Keras v3 full model | 27,087,528 | 25.833 |

The 10 HDF5 weight checkpoints are useful for resuming or diagnosing staged fine-tuning, but they are not strictly necessary for inference when the corresponding full `.keras` models are present.

## 4. Available training histories

### 4.1 Machine-readable per-epoch histories

All eight history CSVs use the columns `accuracy`, `loss`, `val_accuracy`, and `val_loss`.

| History file | Epoch rows | Corresponding experiment/model |
|---|---:|---|
| `Tables/05_seed42_diagnostic_history.csv` | 12 | Seed-42 diagnostic CNN / `05_seed42_diagnostic.keras` |
| `Tables/06_continue_80_layers_history.csv` | 10 | Continued MobileNetV2 80-layer fine-tuning |
| `Tables/06_unfreeze_120_layers_history.csv` | 10 | MobileNetV2 120-layer fine-tuning |
| `Tables/06_efficientnet_frozen_history.csv` | 12 | Frozen EfficientNetB0 |
| `Tables/06_efficientnet_finetuned_80_history.csv` | 12 | EfficientNetB0 80-layer fine-tuning |
| `Tables/06_efficient_continue_80_layers_history.csv` | 10 | Continued EfficientNetB0 80-layer fine-tuning |
| `Tables/06_efficient_unfreeze_160_layers_history.csv` | 10 | EfficientNetB0 160-layer fine-tuning |
| `Tables/06_efficient_extended_history.csv` | 8 | Extended EfficientNetB0 160-layer fine-tuning |

### 4.2 History plots without raw epoch data

Learning-curve PNGs exist, but no corresponding per-epoch CSV exists, for:

- Baseline CNN and improved CNN.
- The five controlled 2D variants: no batch normalization, global average pooling, LeakyReLU, high dropout, and input noise.
- Frequency-domain 1D CNN.
- Frozen MobileNetV2, 30-layer fine-tuned MobileNetV2, and 80-layer fine-tuned MobileNetV2.

The tuning, random-seed, and validation-split tables contain final metrics and completed-epoch counts, not full epoch-by-epoch histories. Individual per-trial/per-seed checkpoints are also absent except for the dedicated seed-42 diagnostic and the three validation-split models.

## 5. Evaluation metrics, predictions, and confusion matrices

### 5.1 Available metrics

The archive includes:

- Baseline-versus-improved validation macro-F1, balanced accuracy, and cross-entropy.
- First-bin ablation macro-F1.
- Seven-model architecture comparison and four-model 1D-versus-2D comparison.
- Seven tuning trials with optimizer, learning rate, batch size, dropout, validation metrics, and completed epochs.
- Six random-seed runs plus mean/sample-standard-deviation summaries.
- Three validation-partition robustness runs, including each split's fitted scale.
- MobileNetV2 and EfficientNetB0 stage comparisons, progressive fine-tuning comparisons, per-class precision/recall/F1, and recall changes.
- Final validation metrics for the selected custom CNN and MobileNetV2 models.
- Final held-out test accuracy, macro-F1, balanced accuracy, cross-entropy, correct/error counts, and per-class precision/recall/F1/support.
- Validation-to-test generalization differences and cross-model error overlap counts.
- Evaluation protocol and final project summary JSON files.

Headline archived results are:

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy |
|---|---:|---:|---:|
| Custom CNN + LeakyReLU | 0.920152 | 0.886937 | 0.887519 |
| MobileNetV2, 120 layers | 0.846156 | 0.800556 | 0.802171 |
| EfficientNetB0, extended 160 layers | 0.821290 | Not evaluated in saved final-test table | Not evaluated in saved final-test table |

### 5.2 Saved predictions

**No prediction artifacts are saved.** There are no `.npy`, `.npz`, parquet, pickle, CSV, or JSON files containing per-sample predicted classes, class probabilities/logits, or paired `y_true`/`y_pred` values. Predictions existed only as in-memory notebook variables during execution.

Consequences:

- Aggregate tables cannot be independently recomputed from stored predictions.
- Calibration, ROC/PR curves, threshold analyses, and sample-level error audits cannot be reconstructed without the dataset, exact preprocessing, and model inference.
- The 4-row `07_model_error_overlap.csv` preserves only aggregate overlap counts, not the affected sample indices.

### 5.3 Confusion matrices

Five confusion-matrix image files are available:

- `Figures/03_improved_cnn_confusion_matrix.png`
- `Figures/06_cnn_vs_transfer_confusion.png`
- `Figures/06_all_models_confusion_comparison.png`
- `Figures/07_final_validation_confusion.png`
- `Figures/08_final_test_confusion_matrices.png`

No numeric confusion-matrix arrays are saved in CSV, JSON, or NumPy format. Therefore the PNGs are the only archived confusion-matrix representations unless inference is rerun.

## 6. Preprocessing records, dataset partitions, and normalization

### 6.1 Available records

| File | Contents | Audit result |
|---|---|---|
| `Audits/source_inventory.json` | Local input/MAT paths and MAT byte size | The referenced MAT exists locally and its size matches, but the JSON lacks DOI, archive checksum, MAT SHA-256, and archive-verification status expected by the newer notebooks. |
| `Audits/mat_variables.csv` | `X`: `(1760, 92500)` float32; `X_label`: `(92500, 1)` int16; HDF5 | Present. |
| `Audits/01_selected_sample_inventory.csv` | 10,000 selected `file_index,label` pairs | Present; exactly 2,000 rows per numeric class 0–4. |
| `Audits/01_exact_duplicates.csv` | Duplicate index pairs | Header only; zero exact duplicates were found. |
| `Audits/02_split_manifest.csv` | File index, label, source-order block, partition | Present and internally consistent. |
| `Audits/02_validation_split_comparison.csv` | Three alternate development splits | Present. |

The split-manifest audit found:

- 10,000 rows and 10,000 unique file indices.
- 5,915 train, 2,058 validation, and 2,027 test samples.
- 2,000 samples for each class 0–4.
- 925 source-order blocks.
- Zero source-order blocks crossing partitions.
- Exact agreement between the sample inventory and split manifest.
- `02_split_manifest.csv` SHA-256: `290F4F51F3FC86B1DE7F24202D6D1631CBAC74C50745D4A9C5FEF88171F03B96`.
- `01_selected_sample_inventory.csv` SHA-256: `405502F12FC1EA1E02E76EBC7C71FFCD922F1C46793211A31D0007B9417A3004`.

The raw dataset is **not inside `MultiRAT_Results`**. The stored source inventory points to `data/raw/dataset_multirat/dataset_noise_added.mat`; that file currently exists, is 1,247,198,434 bytes, and the audit independently computed SHA-256 `C7E4ED799473AEEA2EAB9E23A35AC34E899E75652C7A51ED02EE911FCBCAAF03`. This hash is not recorded in the existing result artifacts.

### 6.2 Normalization and encoding parameters

The original notebook code uses:

- Seed `2026`.
- Five numeric classes `0,1,2,3,4`.
- A training-fitted symmetric clipping magnitude at the `0.997` absolute-value quantile.
- Two 880-value halves plus log magnitude, arranged as a `40×22` three-channel representation.
- Bilinear resize to `96×96`, stored as `uint8`.
- A grouped, stratified split based on 100-record source-order blocks.

The executed notebook output printed an original fitted scale rounded to **48.3864**, but the exact full-precision value is not saved in this directory. The three alternate split scales are saved in `Tables/05_validation_split_robustness.csv` as `48.39939498901367`, `48.559913635253906`, and `48.508941650390625`; none is the original 5,915/2,058/2,027 split's scale.

The missing `Audits/02_preprocessing_record.json` was intended to preserve the exact original scale, dataset SHA-256, split SHA-256, encoded-image SHA-256, seed, image size, class IDs, feature-encoding description, split sizes, and relevant package versions. Its absence prevents an exact cross-notebook preprocessing identity check.

## 7. Notebook-to-artifact cross-check

### 7.1 Current execution-mode status

Neither newer notebook currently defines a `REPRODUCE`/`RETRAIN` execution-mode switch. Both define only `FAST_RUN`, default it to `False`, create new output directories, preprocess the dataset, and contain training cells. As written, running all cells performs training.

The newer notebooks also write to different roots:

- Notebook 1: `results/Custom_CNN/`
- Notebook 2: `results/Transfer_Learning/`
- Original archived run: `results/MultiRAT_Results/`

A Reproduce implementation must either point both notebooks at the release archive's `MultiRAT_Results` layout or provide an explicit deterministic mapping/copy into the two newer layouts. It must never silently train when a required artifact is missing.

### 7.2 Experiment accounting

| Experiment family | Original notebook artifacts | Status in `MultiRAT_Results` |
|---|---|---|
| Dataset schema, sample selection, duplicate check | Audit CSV/JSON | Present, but source JSON lacks current checksum fields. |
| Grouped 60/20/20 split and alternate validation splits | Manifest and comparison CSV | Present and internally consistent. |
| Baseline CNN | Full model, curve, comparison metrics | Accounted for; raw epoch history missing. |
| Improved CNN | Full model, curve, metrics, first-bin ablation, confusion PNG | Accounted for; raw predictions, numeric confusion matrix, and epoch history missing. |
| Five controlled 2D variants | Five full models, curves, comparison table | Accounted for; raw epoch histories missing. |
| Frequency-domain 1D CNN | Full model, curve, comparison table | Accounted for; raw epoch history missing. |
| Hyperparameter tuning | Seven-trial table, selected model alias, summary plot | Accounted for at aggregate level; per-trial models/histories missing. |
| Three-seed stability | Six-run table, summary, plot | Accounted for at aggregate level; per-seed models/histories missing. |
| Seed-42 failure diagnostic | Full model, 12-epoch history, curve | Accounted for. |
| Validation-partition robustness | Three full models, table, plot | Accounted for; per-epoch histories missing. |
| Focal-loss comparison | Added to newer Notebook 1 | **Not accounted for:** `Tables/05_loss_function_comparison.csv` is absent and no focal-loss checkpoint/history is saved. This experiment is not part of the original monolithic artifact set. |
| MobileNetV2 frozen, last-30, last-80 | Full models, best weights, curves, comparisons | Accounted for; three raw history CSVs expected by newer Notebook 2 are absent. |
| MobileNetV2 continue-80 and unfreeze-120 | Full models, best weights, histories, curves, comparisons | Accounted for. |
| EfficientNetB0 frozen, last-80, continue-80, unfreeze-160, extended-160 | Full models, best weights, histories, curves, comparisons | Accounted for. |
| Final validation selection | Metrics table, error overlap, confusion PNG | Accounted for; predictions and numeric confusion matrices missing. |
| Final held-out test | Aggregate/per-class metrics, protocol JSON, confusion PNG | Accounted for; predictions and numeric confusion matrices missing. |
| Submission checkpoint audit | Five-model audit table and project summary | Present, but the audit covers only the selected CNN and MobileNetV2 stages, not all EfficientNet checkpoints. |

### 7.3 Outputs expected by the two newer notebooks but absent here

Required or unconditional outputs missing from the archived run:

- `Audits/02_preprocessing_record.json`
- `Audits/02_cnn_reference_record.json` (Notebook 2)
- `Tables/05_loss_function_comparison.csv` (newer Notebook 1)
- `Tables/06_frozen_history.csv` (newer Notebook 2)
- `Tables/06_finetuned_history.csv` (newer Notebook 2)
- `Tables/06_finetuned_80_layers_history.csv` (newer Notebook 2)
- `Tables/08_model_complexity.csv` (newer Notebook 2)

Conditional outputs that are correctly absent if Notebook 2 reuses a verified Notebook 1 checkpoint rather than replicating it:

- `Tables/02_reference_cnn_replication_history.csv`
- `Figures/02_reference_cnn_replication_learning_curves.png`

However, the archive cannot currently pass Notebook 2's `verified_reference()` path because `Audits/02_preprocessing_record.json` is missing.

## 8. Missing artifacts and reproducibility risks

### Critical for exact Reproduce mode

1. **Exact preprocessing provenance:** `Audits/02_preprocessing_record.json` is missing. The printed scale is rounded and cannot serve as a bit-exact replacement.
2. **Current source provenance record:** the existing `source_inventory.json` has only machine-local paths and byte size. It does not store the newer notebooks' DOI, MAT SHA-256, or archive-verification flag.
3. **Mode-specific artifact layout/manifest:** no release manifest maps the monolithic archive into Notebook 1 and Notebook 2 roots, and neither notebook has an explicit fail-closed Reproduce mode.
4. **Environment lock:** no `requirements.txt`, `environment.yml`, `pip freeze`, TensorFlow version record, CUDA/cuDNN record, or Colab runtime snapshot is stored. Keras `3.9.2` can be recovered from the full-model metadata, but the rest of the training environment cannot.

### Preventing independent metric reconstruction

5. **Per-sample predictions and probabilities:** absent for validation and test sets.
6. **Machine-readable confusion matrices:** absent; only PNGs remain.
7. **Per-sample error identities:** absent; only aggregate overlap counts remain.
8. **Many epoch histories and intermediate trial checkpoints:** absent as detailed in Sections 4 and 7.

### Scientific provenance limitations already acknowledged by the notebooks

9. Numeric label IDs are preserved, but the technology-name codebook is unverified.
10. Source-order blocks are deterministic and non-overlapping, but are not verified recording-session or device identifiers.
11. The experiment uses a 10,000-sample research subset of the 92,500-observation dataset.
12. The exact official dataset archive is not bundled in the results directory; offline reproduction therefore depends on a separately supplied dataset or successful access to the DOI/Zenodo record.

## 9. Files strictly necessary for Reproduce mode

“Reproduce” can mean either showing the original saved evidence or re-evaluating the original trained models. The necessary set differs.

### 9.1 Saved-evidence Reproduce mode (no inference)

To display and compare every archived original experiment without training or inference, include:

- All 34 files in `Tables/`.
- All 32 files in `Figures/`, because several histories and all confusion matrices exist only as PNGs.
- All 6 current files in `Audits/`.
- The missing `Audits/02_preprocessing_record.json` once recovered from the original run or regenerated under a clearly documented, verified process.
- A release-level SHA-256 manifest covering every distributed file.

Models are not required merely to render saved tables and figures, but this mode should be labeled “recorded-results replay,” not independent evaluation.

### 9.2 Model-backed Reproduce mode for every archived experiment

In addition to the saved-evidence set, include:

- All 23 full `.keras` models in `Models/`.
- The exact official dataset, or a verified downloader using DOI `10.5281/zenodo.10811147`, archive MD5 `d670815d8a1be8a8e7a0132f7b45666e`, and MAT SHA-256 `C7E4ED799473AEEA2EAB9E23A35AC34E899E75652C7A51ED02EE911FCBCAAF03`.
- Exact preprocessing metadata, especially the full-precision original scale and encoded-image checksum.
- Compatible TensorFlow/Keras/scientific-package versions.

The 10 `*.weights.h5` files are **not strictly necessary for inference** because corresponding full `.keras` models exist. Retain them only if Reproduce mode will demonstrate checkpoint restoration or Retrain mode will resume staged fine-tuning.

Even with all 23 full models, metrics for tuning trials and seed-stability runs whose checkpoints were never saved can only be replayed from the aggregate CSVs; they cannot be independently re-inferred.

### 9.3 Minimal headline-result model set

If Reproduce mode is deliberately limited to the final architecture comparison rather than every experiment, the minimum model set is:

- `Models/04_leaky_relu.keras` — selected custom CNN.
- `Models/06_unfreeze_120_layers.keras` — best archived MobileNetV2.
- `Models/06_efficient_extended_160.keras` — best archived EfficientNetB0 validation model.

For the exact saved held-out test comparison, only the first two were evaluated in `08_final_test_comparison.csv`; EfficientNetB0 has saved validation results but no archived final-test row.

## 10. GitHub Release feasibility and recommended packaging

### Feasibility

Yes. The complete pre-existing results folder is 604.191 MiB, every individual artifact is under 47 MiB, and a single ZIP of the folder would remain well below GitHub's 2 GiB per-asset limit. The 105 individual files are also below GitHub's 1,000-assets-per-release limit. GitHub Releases are preferable to committing the binary models directly to Git history; GitHub blocks ordinary repository files above 100 MiB and recommends Releases for distributing large binaries ([GitHub: About large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)).

The raw MAT dataset is 1,247,198,434 bytes (about 1.162 GiB), so it also fits technically as a separate release asset. Nevertheless, the notebooks should normally download it from its official DOI/Zenodo source unless its license and redistribution terms have been explicitly checked.

### Recommended release assets

1. `multirat-reproduce-v1.zip`
   - `Audits/`, `Figures/`, `Models/`, and `Tables/`.
   - Recovered `02_preprocessing_record.json`.
   - A machine-readable `artifact_manifest.json` or `SHA256SUMS` file.
2. `multirat-notebooks-v1.zip` or the tagged repository source containing the two mode-aware notebooks.
3. Optional `multirat-weight-checkpoints-v1.zip` containing only the 10 `*.weights.h5` files if resume-training support is desired. These may be omitted from the core inference bundle.
4. Keep the official dataset external by default and record DOI, archive URL, archive MD5, extracted MAT SHA-256, member filename, and byte size in the release manifest.

Each notebook should accept a versioned release URL, verify the archive and per-file SHA-256 hashes, extract into a fresh directory, and fail with a clear missing/incompatible-artifact error in Reproduce mode. It should not fall back to training unless the user explicitly selected Retrain mode.

## 11. Final readiness assessment

| Capability | Readiness | Reason |
|---|---|---|
| Replay saved tables and figures | **Mostly ready** | All original tables/figures are present; newer focal-loss and complexity/history additions are absent. |
| Load final original models | **Ready with environment caveat** | Full Keras archives are present and structurally valid; exact TensorFlow environment is not recorded. |
| Recompute final metrics exactly | **Not yet ready** | Exact preprocessing record is missing; predictions and numeric confusion matrices are absent. |
| Reproduce every original experiment without training | **Partially ready** | Full models exist for main architectures, but many trial/seed checkpoints and raw histories were never saved. |
| Run the two newer notebooks in explicit Reproduce mode | **Not implemented** | No mode switch, artifact-root mapping, or complete required provenance bundle. |
| Run all experiments from scratch in Retrain mode | **Code largely present** | Requires dataset access, dependency pinning, and intentional output/versioning safeguards to avoid overwriting originals. |
| Host artifacts in a GitHub Release | **Ready** | Size and asset count are comfortably within current GitHub Release limits. |

The immediate prerequisite for a trustworthy two-mode implementation is to recover or deterministically reconstruct and clearly label `Audits/02_preprocessing_record.json`, then add a release manifest and explicit fail-closed `REPRODUCE`/`RETRAIN` branching in both notebooks.
