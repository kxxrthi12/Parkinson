# Second Review Technical Notes

## Current Working Model

The current runnable demo uses a custom CNN ensemble for binary MRI classification:

- Classes: `Normal` and `Parkinson`
- Input: grayscale MRI image resized to `128 x 128`
- Active demo model: `custom_cnn_ensemble`
- Active checkpoints: `models/best_model.pt` and `models/final_model.pt`
- Held-out test accuracy currently recorded in `reports/evaluation/test_metrics.json`: `99.19%`

This result is still a research-prototype result, not clinical validation.

## Dataset Expansion Tracking

The project now separates dataset expansion into three counted stages:

- Previous/original dataset: configured by `dataset.path`
- Additional newly collected images: staged under `dataset.additional_path`
- Final expanded training dataset: configured by `dataset.expanded_path`

The command below generates the official numbers for the review:

```powershell
python -m src.experiments.research_matrix --config configs/config.yaml
```

The generated file `experiments/research_matrix.json` reports:

- Previous dataset image count and class distribution
- Additional/new image count and class distribution
- Final total image count after expansion
- Accuracy, precision, recall, sensitivity, specificity, F1, and ROC-AUC only when actual evaluation artifacts exist

If no new images have been collected yet, the additional-image count remains `0` and the expanded experiments remain `not_run`. The project does not claim that adding images automatically improves accuracy.

## CNN Architecture Used

The baseline CNN is `CustomCNN` in `src/models/cnn.py`.

Baseline learned layers:

- 6 convolution layers: 3 convolution blocks, each block has 2 Conv2D layers
- 6 batch-normalization layers
- 3 max-pooling layers
- 3 spatial dropout layers
- 2 fully connected layers

So, when asked for the main learnable architecture depth, the baseline has 8 primary learned layers: 6 convolution layers plus 2 dense layers.

## Preprocessing Used

The original preprocessing pipeline was:

1. EXIF orientation correction
2. Grayscale conversion
3. Resize to `128 x 128`
4. Min-max normalization
5. Channel conversion to `CHW` format for PyTorch

The improved preprocessing pipeline now also supports:

1. Foreground/background cropping to reduce black border noise
2. Median denoising for unclear or noisy MRI images
3. Auto-contrast or histogram equalization for low-contrast images
4. Optional gamma correction for brightness imbalance
5. Unsharp-mask sharpening for slightly blurred images

These settings are configurable under `preprocessing` in `configs/config.yaml`.

## Poor-Quality MRI Improvement Techniques

For unclear MRI images, useful preprocessing techniques include:

- Denoising: median filtering, Gaussian filtering, non-local means, or deep-learning denoisers
- Contrast improvement: histogram equalization, CLAHE, auto-contrast, gamma correction
- Intensity normalization: min-max normalization or z-score standardization
- Background cleanup: foreground cropping, skull stripping, or black-border removal
- Blur handling: cautious sharpening or rejecting very blurry images through quality checks
- Artifact handling: motion-artifact detection, bias-field correction, and slice-quality scoring

In this project, the implemented methods are foreground cropping, median denoising, contrast enhancement, gamma correction, sharpening, resizing, and normalization.

## Proposed Method Added

To avoid presenting the project as only "upload image -> CNN prediction", a proposed method has been added:

**Explainable CNN Ensemble with Enhanced MRI Preprocessing, Transformer Experiments, and GenAI Reporting**

Code name:

```text
custom_cnn_ensemble
```

Technical contribution:

- Combines two trained CNN checkpoints instead of depending on a single model snapshot
- Uses threshold tuning and uncertainty reporting instead of only raw argmax prediction
- Adds Grad-CAM heatmap and overlay for interpretability
- Adds a configurable enhanced preprocessing pipeline for unclear MRI images
- Adds MRI blur/image-quality detection with before/after preprocessing comparison
- Adds a post-classification GenAI explanation/report layer
- Reports accuracy, precision, recall, specificity, F1, ROC-AUC, and confusion matrix on a held-out test split

Current held-out test comparison:

| Method | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single CNN final checkpoint | 95.16% | 86.49% | 96.97% | 94.51% | 91.43% | 99.53% |
| Single CNN best checkpoint | 99.19% | 100.00% | 96.97% | 100.00% | 98.46% | 99.47% |
| Proposed explainable CNN ensemble | 99.19% | 100.00% | 96.97% | 100.00% | 98.46% | 99.53% |

The ensemble gives a stronger deployable pipeline than a single final checkpoint because it combines model snapshots, keeps perfect specificity on the current held-out split, and slightly improves ROC-AUC over the single best checkpoint. This is still not clinical validation.

## Additional Architecture Extension

Additional architectures have also been implemented:

**Enhanced Preprocessing + Residual SE Attention CNN**

Code name:

```text
proposed_attention_cnn
```

Technical contribution:

- Uses the enhanced MRI preprocessing pipeline before classification
- Adds residual connections to improve gradient flow
- Adds squeeze-and-excitation channel attention so the CNN can emphasize more informative MRI feature maps
- Keeps the model lightweight and grayscale-specific instead of simply using a large pretrained natural-image network
- Supports Grad-CAM, so prediction is paired with visual interpretability

This architecture is available for further training through `configs/proposed_method.yaml`. Do not claim it improves the result until a full completed training and evaluation run proves it.

**ViT-style Transformer**

Code name:

```text
vit_transformer
```

This model uses patch embeddings and Transformer self-attention for global MRI feature learning. Transformer attention maps are available where feasible.

**Hybrid CNN + Transformer**

Code name:

```text
hybrid_cnn_transformer
```

This model uses CNN layers for local MRI feature extraction, Transformer blocks for global relationships, and feature fusion before classification.

## Updated Overall Pipeline

```text
MRI Dataset
     |
Blur/Image Quality Detection
     |
Enhanced Preprocessing
     |
CNN Feature Extraction
     +
Transformer Feature Learning
     |
Feature Fusion
     |
Classification
     |
Confidence Score
     |
Grad-CAM / Transformer Attention XAI
     |
GenAI Explanation
     |
Final Report
```

## Research Experiment Structure

```text
Baseline
   |
Improved Preprocessing
   |
Expanded Dataset
   |
CNN
   |
Transformer
   |
Hybrid CNN + Transformer
   |
XAI + GenAI
```

The project now includes an experiment matrix that compares:

- Original Dataset + CNN
- Expanded Dataset + CNN
- Expanded Dataset + Transformer
- Expanded Dataset + Hybrid CNN + Transformer

Missing experiment results are marked `not_run`. Do not claim that more images automatically improve accuracy; accuracy must come from completed training and held-out evaluation only.

## Difference From Existing Simple Projects

Many simple projects only load a dataset, train a CNN, and create an upload screen. This project is stronger because it includes:

- Dataset analysis and class-distribution reporting
- Leakage and duplicate-image warning support
- Configurable enhanced preprocessing for unclear MRI images
- Baseline CNN, proposed ensemble pipeline, and proposed attention-CNN extension
- ViT-style Transformer and hybrid CNN+Transformer experiment configs
- Model comparison on the same train/validation/test split
- Threshold tuning and uncertainty reporting
- Grad-CAM heatmap and overlay output
- Medical disclaimer and responsible-AI framing
- One-command local demo launcher

## Research Gap Addressed

The project addresses a practical gap in small medical-image AI prototypes:

- Many works report accuracy but do not clearly show preprocessing impact, data leakage risk, or model interpretability.
- MRI datasets are often small and imbalanced, so accuracy alone can be misleading.
- Existing upload-based demos often hide the preprocessing and decision process from the user.

This project focuses on a reproducible and explainable pipeline: preprocessing, CNN classification, comparison, confidence reporting, uncertainty handling, and Grad-CAM visualization.

## How To Demonstrate In Review

Run the existing demo:

```powershell
.\run_project.bat
```

Generate the honest research matrix:

```powershell
python -m src.experiments.research_matrix --config configs/config.yaml
```

Train the proposed attention-CNN extension:

```powershell
python -m src.training.train --config configs/proposed_method.yaml
```

Evaluate the proposed attention-CNN extension:

```powershell
python -m src.evaluation.evaluate --config configs/proposed_method.yaml --model models/proposed_attention_cnn_best_model.pt --output-prefix proposed_attention_cnn_
```

Compare baseline, proposed ensemble, and proposed attention-CNN models on the same split:

```powershell
python -m src.models.compare --config configs/config.yaml --models custom_cnn proposed_attention_cnn resnet18 mobilenet_v2
```

Train expanded-dataset experiments after placing images in `data/raw_expanded`:

```powershell
python -m src.training.train --config configs/expanded_cnn.yaml
python -m src.training.train --config configs/transformer.yaml
python -m src.training.train --config configs/hybrid_cnn_transformer.yaml
```

Evaluate those expanded-dataset experiments:

```powershell
python -m src.evaluation.evaluate --config configs/expanded_cnn.yaml --model models/expanded_dataset_cnn_best_model.pt --output-prefix expanded_dataset_cnn_
python -m src.evaluation.evaluate --config configs/transformer.yaml --model models/transformer_best_model.pt --output-prefix expanded_dataset_transformer_
python -m src.evaluation.evaluate --config configs/hybrid_cnn_transformer.yaml --model models/hybrid_cnn_transformer_best_model.pt --output-prefix expanded_dataset_hybrid_
python -m src.experiments.research_matrix --config configs/config.yaml
python -m src.reports.generate --config configs/config.yaml
```

For the second review, present the contribution as:

```text
We propose an explainable MRI classification pipeline that combines enhanced preprocessing, blur/image-quality detection, CNN classification, Transformer and hybrid CNN+Transformer experiment paths, XAI visualization, and a post-classification GenAI explanation layer. All dataset sizes and accuracy values are reported only from actual generated experiment artifacts.
```
