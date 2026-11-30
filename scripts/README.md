# Workflow Commands

Run the upload web app with one command:

```powershell
.\run_project.bat
```

Analyze the dataset:

```bash
python -m src.data.analyze --config configs/config.yaml
```

Prepare splits:

```bash
python -m src.data.prepare --config configs/config.yaml
```

Train:

```bash
python -m src.training.train --config configs/config.yaml
```

Evaluate:

```bash
python -m src.evaluation.evaluate --config configs/config.yaml
```

Generate Grad-CAM:

```bash
python -m src.explainability.gradcam --config configs/config.yaml --split data/splits/test.csv
```

Compare models:

```bash
python -m src.models.compare --config configs/config.yaml --models custom_cnn resnet18 mobilenet_v2
```

Generate report:

```bash
python -m src.reports.generate --config configs/config.yaml
```

Start API:

```bash
uvicorn api.main:app --reload
```

Start web UI:

```bash
streamlit run app/streamlit_app.py
```
