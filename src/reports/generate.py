"""Generate a research-style Markdown report from project artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.constants import DISCLAIMER, GENAI_NOTICE, GRADCAM_NOTICE, SUBJECT_LEVEL_WARNING, TRANSFORMER_ATTENTION_NOTICE
from src.utils.config import load_config, resolve_path


def _read_json(path: str | Path) -> dict[str, Any] | None:
    resolved = resolve_path(path)
    if not resolved.exists():
        return None
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _format_metric(value: Any) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _compact_counts(value: Any) -> Any:
    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            if isinstance(item, (list, dict, tuple, set)):
                compact[key] = len(item)
            else:
                compact[key] = item
        return compact
    if isinstance(value, (list, tuple, set)):
        return len(value)
    return value


def generate_report(config: dict[str, Any], output_path: str | Path | None = None) -> Path:
    """Generate a Markdown report without fabricating unavailable results."""
    dataset_report = _read_json("reports/evaluation/dataset_report.json")
    test_report = _read_json("reports/evaluation/test_metrics.json")
    split_report = _read_json("data/splits/split_report.json")
    comparison = _read_json("experiments/model_comparison.json")
    research_matrix = _read_json("experiments/research_matrix.json")
    metadata = _read_json("models/model_metadata.json")

    lines: list[str] = [
        "# Parkinson's MRI Classification Research Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Responsible AI Notice",
        "",
        DISCLAIMER,
        "",
        GRADCAM_NOTICE,
        "",
        TRANSFORMER_ATTENTION_NOTICE,
        "",
        GENAI_NOTICE,
        "",
        "## Dataset Statistics",
        "",
    ]

    if dataset_report is None:
        lines.extend(
            [
                "Dataset analysis has not been run yet.",
                "",
                "The current project context reports approximately 831 images: 610 Normal and 221 Parkinson. These values are contextual notes and are not used as computed results.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"Dataset path: `{dataset_report.get('dataset_path')}`",
                f"Total validated images: {_format_metric(dataset_report.get('total_images'))}",
                f"Class counts: `{dataset_report.get('class_counts', {})}`",
                f"Class percentages: `{dataset_report.get('class_percentages', {})}`",
                f"File formats: `{dataset_report.get('file_formats', {})}`",
                f"Validation scope: `{dataset_report.get('validation_scope')}`",
                "",
            ]
        )
        if dataset_report.get("subject_level_warning"):
            lines.extend([f"Warning: {dataset_report['subject_level_warning']}", ""])
        class_imbalance = dataset_report.get("class_imbalance") or {}
        if class_imbalance.get("warning"):
            lines.extend([f"Class imbalance warning: `{class_imbalance}`", ""])

    lines.extend(["## Split Integrity", ""])
    if split_report is None:
        lines.extend(["Dataset splits have not been prepared yet.", ""])
    else:
        leakage_checks = _compact_counts(split_report.get("leakage_checks", {}))
        lines.extend(
            [
                f"Validation scope: `{split_report.get('validation_scope')}`",
                f"Split counts: `{split_report.get('split_counts', {})}`",
                f"Class counts by split: `{split_report.get('class_counts', {})}`",
                f"Leakage check counts: `{leakage_checks}`",
                "Detailed leakage candidates are kept in the generated split JSON artifact.",
                "",
            ]
        )
        for warning in split_report.get("warnings", []):
            lines.append(f"Warning: {warning}")
        lines.append("")

    lines.extend(["## Model Architecture", ""])
    if metadata is None:
        lines.extend(["No trained model metadata is available.", ""])
    else:
        lines.extend(
            [
                f"Model: `{metadata.get('model_name')}`",
                f"Model version: `{metadata.get('model_version')}`",
                f"Parameter count: `{metadata.get('parameter_count')}`",
                f"Training date: `{metadata.get('training_date')}`",
                f"Completed epochs: `{metadata.get('completed_epochs')}`",
                f"Best epoch: `{metadata.get('best_epoch')}`",
                f"Dataset sizes: `{metadata.get('dataset_sizes', {})}`",
                f"Class weights: `{metadata.get('class_weights')}`",
                "",
            ]
        )

    lines.extend(["## Held-Out Test Evaluation", ""])
    if test_report is None:
        lines.extend(["Held-out test evaluation has not been run yet. No performance metrics are claimed.", ""])
    else:
        metrics = test_report.get("metrics", {})
        lines.extend(
            [
                f"Model path: `{test_report.get('model_path')}`",
                f"Model name: `{test_report.get('model_name')}`",
                f"Model version: `{test_report.get('model_version')}`",
                "| Metric | Value |",
                "| --- | ---: |",
                f"| Accuracy | {_format_metric(metrics.get('accuracy'))} |",
                f"| Precision | {_format_metric(metrics.get('precision'))} |",
                f"| Recall / Sensitivity | {_format_metric(metrics.get('recall'))} |",
                f"| Specificity | {_format_metric(metrics.get('specificity'))} |",
                f"| F1-score | {_format_metric(metrics.get('f1'))} |",
                f"| ROC-AUC | {_format_metric(metrics.get('roc_auc'))} |",
                f"| Average precision | {_format_metric(metrics.get('average_precision'))} |",
                "",
                f"Confusion matrix: `{metrics.get('confusion_matrix')}`",
                f"Error-analysis counts: `{test_report.get('error_analysis_counts', {})}`",
                "",
            ]
        )

    lines.extend(["## Model Comparison", ""])
    if comparison is None:
        lines.extend(["Model comparison has not been run yet.", ""])
    else:
        for row in comparison.get("results", []):
            lines.append(f"- `{row.get('model')}`: {row.get('status')} - F1 {_format_metric(row.get('f1'))}, ROC-AUC {_format_metric(row.get('roc_auc'))}")
        lines.append("")

    lines.extend(["## Research Experiment Matrix", ""])
    if research_matrix is None:
        lines.extend(
            [
                "Research matrix has not been generated yet.",
                "",
                "Run `python -m src.experiments.research_matrix --config configs/config.yaml` to compare original and expanded dataset readiness.",
                "",
            ]
        )
    else:
        expansion = research_matrix.get("dataset_expansion", {})
        if expansion:
            lines.extend(
                [
                    "### Dataset Expansion Accounting",
                    "",
                    f"Previous dataset images: {_format_metric(expansion.get('previous_dataset_images'))}",
                    f"Previous class counts: `{expansion.get('previous_class_counts', {})}`",
                    f"Additional/new images collected: {_format_metric(expansion.get('additional_images_collected'))}",
                    f"Additional class counts: `{expansion.get('additional_class_counts', {})}`",
                    f"Final total images after expansion: {_format_metric(expansion.get('final_total_images'))}",
                    f"Final class counts: `{expansion.get('final_class_counts', {})}`",
                    f"Expanded training dataset images: {_format_metric(expansion.get('expanded_training_dataset_images'))}",
                    f"Expanded training dataset ready: `{expansion.get('expanded_training_dataset_ready')}`",
                    f"Dataset note: {expansion.get('source_note')}",
                    "",
                ]
            )
        lines.extend(
            [
                f"No-fabricated-results policy: {research_matrix.get('no_fabricated_results_policy')}",
                "",
                "| Experiment | Dataset images | Ready | Model | Status | Accuracy | F1 | ROC-AUC |",
                "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for experiment in research_matrix.get("experiments", []):
            dataset_summary = experiment.get("dataset_summary", {})
            performance = experiment.get("performance", {})
            lines.append(
                "| "
                f"{experiment.get('stage')} | "
                f"{_format_metric(dataset_summary.get('total_images'))} | "
                f"`{experiment.get('dataset_ready')}` | "
                f"`{experiment.get('model')}` | "
                f"{performance.get('status')} | "
                f"{_format_metric(performance.get('accuracy'))} | "
                f"{_format_metric(performance.get('f1'))} | "
                f"{_format_metric(performance.get('roc_auc'))} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Grad-CAM and Error Analysis",
            "",
            "Grad-CAM outputs are saved under `reports/gradcam/` when generated. CNN and hybrid models use Grad-CAM where a convolution layer is available. Transformer and hybrid models also expose attention maps when supported by the architecture.",
            "",
            "False-positive and false-negative examples are listed in `reports/evaluation/error_analysis.json` after evaluation.",
            "",
            "## GenAI Explanation Layer",
            "",
            "The GenAI explanation layer runs after prediction and XAI. It summarizes the model prediction, confidence, quality check, and explanation artifacts. It is not used as the MRI classifier and must not introduce unsupported accuracy or clinical claims.",
            "",
            "## Observed Results",
            "",
        ]
    )
    if test_report is None:
        lines.append("No observed model-performance results are available yet because held-out evaluation has not been completed.")
    else:
        lines.append("Observed results are limited to the metrics and artifacts generated from the held-out test split above.")
    limitation_dataset_line = "- Current generated dataset matrix is not available; run the research matrix command before final reporting."
    if research_matrix:
        expansion = research_matrix.get("dataset_expansion", {})
        limitation_dataset_line = (
            "- Current generated dataset matrix reports "
            f"{_format_metric(expansion.get('previous_dataset_images'))} previous images, "
            f"{_format_metric(expansion.get('additional_images_collected'))} additional images, and "
            f"{_format_metric(expansion.get('final_total_images'))} final images after expansion."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Limited dataset size.",
            limitation_dataset_line,
            "- Class imbalance may affect training and interpretation.",
            f"- {SUBJECT_LEVEL_WARNING}",
            "- Lack of external validation.",
            "- Lack of clinical validation.",
            "- Dataset representativeness limitations.",
            "- Grad-CAM is not a clinical biomarker.",
            "- Research prototype status.",
            "",
            "## Potential Future Improvements",
            "",
            "- Larger multi-institution MRI datasets.",
            "- Verified subject-level metadata and external validation.",
            "- Additional CNN and transformer-based image architectures.",
            "- Secure deployment research and hospital integration studies.",
            "- Clinician-in-the-loop decision-support research after appropriate validation.",
            "",
        ]
    )

    destination = resolve_path(output_path or "reports/evaluation/research_report.md")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the research report.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="reports/evaluation/research_report.md")
    args = parser.parse_args()
    config = load_config(args.config)
    path = generate_report(config, args.output)
    print(f"Research report saved to {path}")


if __name__ == "__main__":
    main()
