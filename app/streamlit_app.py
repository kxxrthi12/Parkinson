"""Streamlit web interface for the MRI research prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.constants import CONFIDENCE_NOTICE, DISCLAIMER, GRADCAM_NOTICE
from src.data.dataset import analyze_dataset, save_dataset_report
from src.data.split import build_splits, save_splits
from src.evaluation.evaluate import evaluate_model
from src.inference.predictor import load_model_bundle, model_status, predict_image
from src.models.compare import compare_models
from src.reports.generate import generate_report
from src.training.train import train_model
from src.utils.config import load_config, resolve_path
from src.utils.dependencies import MissingDependencyError, optional_import

st = optional_import("streamlit")


def _read_json(path: str | Path) -> dict[str, Any] | None:
    resolved = resolve_path(path)
    if not resolved.exists():
        return None
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric(label: str, value: Any) -> None:
    if value is None:
        st.metric(label, "N/A")
    elif isinstance(value, float):
        st.metric(label, f"{value:.3f}")
    else:
        st.metric(label, value)


def run_app() -> None:
    config = load_config()
    st.set_page_config(page_title="Parkinson's MRI Research Prototype", layout="wide")
    st.title("Parkinson's MRI Research Prototype")
    st.warning(DISCLAIMER)

    tabs = st.tabs(
        [
            "Dashboard",
            "Dataset Analysis",
            "Train Model",
            "Model Evaluation",
            "MRI Prediction",
            "Grad-CAM",
            "Error Analysis",
            "Model Comparison",
            "Research Report",
            "Responsible AI",
        ]
    )

    with tabs[0]:
        st.subheader("Research Prototype Results")
        dataset_report = _read_json("reports/evaluation/dataset_report.json")
        test_report = _read_json("reports/evaluation/test_metrics.json")
        status = model_status(config)
        metrics = (test_report or {}).get("metrics", {})

        columns = st.columns(4)
        with columns[0]:
            _metric("Dataset size", (dataset_report or {}).get("total_images"))
            _metric("Normal count", (dataset_report or {}).get("class_counts", {}).get("Normal"))
        with columns[1]:
            _metric("Parkinson count", (dataset_report or {}).get("class_counts", {}).get("Parkinson"))
            _metric("Current model", status.get("metadata", {}).get("model_name", "N/A"))
        with columns[2]:
            _metric("Test accuracy", metrics.get("accuracy"))
            _metric("Precision", metrics.get("precision"))
        with columns[3]:
            _metric("Recall", metrics.get("recall"))
            _metric("ROC-AUC", metrics.get("roc_auc"))

        if dataset_report:
            st.bar_chart(dataset_report.get("class_counts", {}))
        st.caption(CONFIDENCE_NOTICE)

    with tabs[1]:
        if st.button("Run Dataset Analysis"):
            report = analyze_dataset(config)
            output = save_dataset_report(report, "reports/evaluation/dataset_report.json")
            st.success(f"Saved dataset report to {output}")
            st.json({key: report[key] for key in ["total_images", "class_counts", "validation_scope"]})

        report = _read_json("reports/evaluation/dataset_report.json")
        if report:
            st.json(
                {
                    "class_percentages": report.get("class_percentages"),
                    "file_formats": report.get("file_formats"),
                    "class_imbalance": report.get("class_imbalance"),
                    "potential_leakage_indicators": report.get("potential_leakage_indicators"),
                    "subject_level_warning": report.get("subject_level_warning"),
                }
            )
            for class_name, samples in report.get("sample_images", {}).items():
                st.write(class_name)
                st.image(samples[:6], width=150)

    with tabs[2]:
        if st.button("Prepare Splits"):
            report = analyze_dataset(config)
            splits, split_report = build_splits(config, report)
            save_splits(splits, split_report, "data/splits")
            st.json(split_report)

        if st.button("Train Configured Model"):
            try:
                result = train_model(config)
                st.success("Training completed.")
                st.json(result["metadata"])
            except (MissingDependencyError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    with tabs[3]:
        if st.button("Evaluate Held-Out Test Split"):
            try:
                result = evaluate_model(config)
                st.success("Evaluation completed.")
                st.json(result["metrics"])
            except (MissingDependencyError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

        for image_path in [
            "reports/figures/confusion_matrix.png",
            "reports/figures/roc_curve.png",
            "reports/figures/precision_recall_curve.png",
            "reports/figures/accuracy_curve.png",
            "reports/figures/loss_curve.png",
        ]:
            resolved = resolve_path(image_path)
            if resolved.exists():
                st.image(str(resolved), caption=resolved.name)

    with tabs[4]:
        uploaded = st.file_uploader("MRI image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
        if uploaded is not None:
            bytes_payload = uploaded.getvalue()
            st.image(Image.open(uploaded), caption="Uploaded MRI", width=320)
            try:
                bundle = load_model_bundle(config)
                result = predict_image(bundle, bytes_payload, include_gradcam=True)
                st.metric("Prediction", result["prediction"])
                st.metric("Model confidence", f"{result['confidence']:.2%}")
                st.progress(result["parkinson_probability"], text="Parkinson probability")
                st.write(CONFIDENCE_NOTICE)
                if result["uncertain"]:
                    st.warning("Uncertain prediction - additional evaluation is recommended.")
                st.json(
                    {
                        "normal_probability": result["normal_probability"],
                        "parkinson_probability": result["parkinson_probability"],
                        "model_version": result["model_version"],
                    }
                )
                st.image(result["gradcam"]["overlay_image"], caption="Grad-CAM overlay", width=320)
                st.caption(GRADCAM_NOTICE)
            except (MissingDependencyError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    with tabs[5]:
        st.caption(GRADCAM_NOTICE)
        st.write("Batch outputs are saved under `reports/gradcam/`.")
        if st.button("Generate Batch Grad-CAM From Test Split"):
            try:
                from src.explainability.gradcam import batch_gradcam

                results = batch_gradcam(config, "data/splits/test.csv", limit=12)
                st.success(f"Generated {len(results)} Grad-CAM examples.")
            except (MissingDependencyError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    with tabs[6]:
        error_analysis = _read_json("reports/evaluation/error_analysis.json")
        if not error_analysis:
            st.info("Run held-out evaluation to populate error analysis.")
        else:
            for category, rows in error_analysis.items():
                st.subheader(category.replace("_", " ").title())
                st.write(f"{len(rows)} examples")
                for row in rows[:5]:
                    st.write(row["path"])

    with tabs[7]:
        selected = st.multiselect(
            "Models",
            ["custom_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"],
            default=["custom_cnn", "resnet18", "mobilenet_v2"],
        )
        if st.button("Run Model Comparison"):
            try:
                result = compare_models(config, selected)
                st.json(result["results"])
            except (MissingDependencyError, FileNotFoundError, ValueError) as exc:
                st.error(str(exc))

    with tabs[8]:
        if st.button("Generate Research Report"):
            path = generate_report(config)
            st.success(f"Saved report to {path}")
        report_path = resolve_path("reports/evaluation/research_report.md")
        if report_path.exists():
            st.markdown(report_path.read_text(encoding="utf-8"))

    with tabs[9]:
        st.subheader("Responsible AI and Medical Safety")
        st.write(DISCLAIMER)
        st.write(CONFIDENCE_NOTICE)
        st.write(GRADCAM_NOTICE)
        st.write(
            "The platform avoids patient identifiers, validates uploads, limits file size, "
            "and does not transmit MRI images to external services."
        )


if st is None:
    raise RuntimeError(
        "Streamlit is required to run the web app. Install dependencies with "
        "'pip install -r requirements.txt'."
    )

run_app()
