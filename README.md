# Parkinson's Disease MRI Detection Research Prototype

This repository contains a single integrated research-oriented platform for binary MRI image classification:

- `Normal`
- `Parkinson`

It includes dataset analysis, leakage warnings, reproducible splitting, CNN training, model comparison, held-out evaluation, Grad-CAM explainability, a Streamlit interface, and a FastAPI inference API.

The second-review proposed contribution is documented in `docs/review_response.md`: an explainable CNN ensemble pipeline with enhanced MRI preprocessing, blur/image-quality checks, Transformer and hybrid CNN+Transformer experiment paths, XAI, and post-classification GenAI reporting.

## Medical Safety Notice

This system is an AI research prototype for MRI image classification. It is not a clinically validated diagnostic tool and must not be used to diagnose, treat, or make medical decisions about Parkinson's disease.

Model confidence is an estimated model probability, not clinical certainty. Grad-CAM highlights regions that contributed to the model's prediction and must not be treated as independently validated clinical biomarkers.

## Project Objectives

The platform is designed to support serious academic experimentation with MRI classifiers while preserving honest reporting around limitations, leakage risk, class imbalance, and reproducibility.

The current project context reports an approximate dataset size of 831 images, with 610 Normal images and 221 Parkinson images. The code never hard-codes those values into training or evaluation; it calculates actual statistics from the configured dataset path.

## Architecture

```text
app/                  Streamlit research UI
api/                  FastAPI inference service
configs/              YAML configuration
data/raw/             Place dataset class folders here
data/additional_images/ Newly collected images before merging into the final expanded dataset
data/raw_expanded/    Final expanded training dataset for CNN, Transformer, and Hybrid experiments
data/processed/       Temporary safe uploads and derived files
data/splits/          Train/validation/test split manifests
experiments/          Training and comparison logs
models/               Saved models and metadata
reports/figures/      Training, ROC, PR, and confusion-matrix figures
reports/gradcam/      Grad-CAM outputs
reports/evaluation/   Metrics, predictions, and generated reports
src/                  Reusable ML, data, evaluation, and inference code
tests/                Automated tests
```

## Dataset Format

Place data under `data/raw` or update `configs/config.yaml`:

```text
data/raw/
  Normal/
    image1.jpg
    image2.png
  Parkinson/
    image1.jpg
    image2.tif
```

Supported formats are JPG, JPEG, PNG, BMP, TIF, and TIFF.

If subject IDs are available, configure `dataset.subject_id_regex`. The splitter will keep all images from a subject in one split. If subject IDs are unavailable, reports explicitly warn that subject-level independence could not be verified.

For the dataset-expansion experiment:

- `dataset.path` is the previous/original dataset.
- `dataset.additional_path` is where newly collected images can be staged.
- `dataset.expanded_path` is the final expanded dataset used by the expanded CNN, Transformer, and Hybrid training configs.

The command `python -m src.experiments.research_matrix --config configs/config.yaml` reports previous image count, additional image count, and final total image count from the folders that actually exist. It marks missing model results as `not_run` so the project does not fabricate accuracy improvements.

## One-Command Run on Windows

To share this project with a friend, send the whole project folder including `models/` and, if present, `work/py312-runtime`. Your friend should have Windows with Python installed. Python 3.12 is best when sharing the bundled `work/py312-runtime` folder.

From the project folder, run:

```powershell
.\run_project.bat
```

You can also double-click `run_project.bat`.

The launcher starts the upload web app, opens it in the browser, and uses the trained CNN model with Grad-CAM. If Python 3.12 and the bundled runtime are available, no manual `pip install` is needed. If the runtime is not included, the launcher will try to create `.venv` and install the minimal prediction packages from `requirements-runtime.txt`.

The app URL is usually:

```text
http://127.0.0.1:8501
```

Do not open `http://127.0.0.1:8000/predict` directly in the browser; that is a raw API endpoint. Use the web app for uploading an MRI image.

## Manual Installation

Python 3.10 to 3.12 is recommended for the full PyTorch/Streamlit stack.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

Edit `configs/config.yaml` for:

- Dataset path
- Image size
- Split ratios
- Batch size
- Epochs
- Learning rate
- Optimizer
- Model architecture
- Augmentation settings
- Grad-CAM layer
- Uncertainty threshold
- Upload limits

## Command-Line Workflow

Analyze the dataset:

```bash
python -m src.data.analyze --config configs/config.yaml
```

Prepare train/validation/test splits:

```bash
python -m src.data.prepare --config configs/config.yaml
```

Train the configured model:

```bash
python -m src.training.train --config configs/config.yaml
```

Evaluate only on the held-out test set:

```bash
python -m src.evaluation.evaluate --config configs/config.yaml
```

Generate Grad-CAM examples:

```bash
python -m src.explainability.gradcam --config configs/config.yaml --split data/splits/test.csv
```

Compare model families on the same split:

```bash
python -m src.models.compare --config configs/config.yaml --models custom_cnn proposed_attention_cnn resnet18 mobilenet_v2
```

Train the proposed enhanced-preprocessing attention CNN:

```bash
python -m src.training.train --config configs/proposed_method.yaml
```

Generate the research experiment matrix without fabricating missing results:

```bash
python -m src.experiments.research_matrix --config configs/config.yaml
```

Train expanded-dataset experiments after adding images under `data/raw_expanded`:

```bash
python -m src.training.train --config configs/expanded_cnn.yaml
python -m src.training.train --config configs/transformer.yaml
python -m src.training.train --config configs/hybrid_cnn_transformer.yaml
```

Then evaluate each trained model and regenerate the matrix/report:

```bash
python -m src.evaluation.evaluate --config configs/expanded_cnn.yaml --model models/expanded_dataset_cnn_best_model.pt --output-prefix expanded_dataset_cnn_
python -m src.evaluation.evaluate --config configs/transformer.yaml --model models/transformer_best_model.pt --output-prefix expanded_dataset_transformer_
python -m src.evaluation.evaluate --config configs/hybrid_cnn_transformer.yaml --model models/hybrid_cnn_transformer_best_model.pt --output-prefix expanded_dataset_hybrid_
python -m src.experiments.research_matrix --config configs/config.yaml
python -m src.reports.generate --config configs/config.yaml
```

Generate a research-style report:

```bash
python -m src.reports.generate --config configs/config.yaml
```

Run tests:

```bash
pytest
```

## Web Application

One-command lightweight web app:

```powershell
.\run_project.bat
```

Full Streamlit research dashboard:

```bash
streamlit run app/streamlit_app.py
```

The app contains sections for dashboard, dataset analysis, training, evaluation, MRI prediction, Grad-CAM, error analysis, model comparison, research report, and responsible AI notes.

## API

```bash
uvicorn api.main:app --reload
```

Endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict`

`POST /predict` accepts MRI image bytes and returns prediction probabilities, confidence, uncertainty status, model version, and the medical disclaimer.

## Evaluation Integrity

Only held-out test data is used for final evaluation. Validation metrics are used for model selection and are never reported as test metrics. Reports distinguish image-level validation from subject-level validation.

## Limitations

- Limited dataset size
- Reported class imbalance in the current project context: approximately 610 Normal and 221 Parkinson images out of 831 total
- Possible image-level leakage when subject identifiers are unavailable
- Lack of external validation
- Lack of clinical validation
- Dataset representativeness limitations
- Grad-CAM is not a clinical biomarker
- Research prototype status

## Future Work

Potential future improvements include larger multi-institution datasets, stronger subject-level metadata, external validation, additional CNN architectures, secure deployment research, and clinical decision-support studies. These are directions for future research, not current clinical capabilities.
