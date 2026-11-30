"""Generate a detailed technical PDF report for the Parkinson's MRI project."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "parkinsons_project_report.pdf"

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2E6F95")
TEAL = colors.HexColor("#1C8C84")
GREEN = colors.HexColor("#2B8A5B")
AMBER = colors.HexColor("#B9781F")
RED = colors.HexColor("#B34B4B")
INK = colors.HexColor("#17222D")
MUTED = colors.HexColor("#526170")
LIGHT = colors.HexColor("#F2F6F8")
PALE_BLUE = colors.HexColor("#E8F1F6")
PALE_TEAL = colors.HexColor("#E7F4F1")
PALE_AMBER = colors.HexColor("#FFF4DF")
PALE_RED = colors.HexColor("#FBEAEA")
LINE = colors.HexColor("#CBD8E0")


def read_json(path: str) -> dict[str, Any]:
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "Not available"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "Not available"


def num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "Not available"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "Not available"


def text(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class ProjectDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=self._page)])

    @staticmethod
    def _page(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.45)
        canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 9 * mm, "Parkinson's MRI AI Research Prototype | Technical Project Report")
        canvas.drawRightString(width - 18 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()


class ArchitectureDiagram(Flowable):
    def __init__(self, mode: str = "system") -> None:
        super().__init__()
        self.mode = mode
        self.width = 174 * mm
        self.height = 102 * mm if mode == "system" else 80 * mm

    def _box(self, canvas: Any, x: float, y: float, w: float, h: float, label: str, fill: Any, stroke: Any = LINE) -> None:
        canvas.setFillColor(fill)
        canvas.setStrokeColor(stroke)
        canvas.setLineWidth(0.7)
        canvas.roundRect(x, y, w, h, 5, stroke=1, fill=1)
        canvas.setFillColor(INK)
        canvas.setFont("Helvetica-Bold", 8.2)
        lines = label.split("\n")
        start = y + h / 2 + (len(lines) - 1) * 5
        for index, line in enumerate(lines):
            canvas.drawCentredString(x + w / 2, start - index * 10, line)

    def _arrow(self, canvas: Any, x1: float, y1: float, x2: float, y2: float) -> None:
        canvas.setStrokeColor(BLUE)
        canvas.setFillColor(BLUE)
        canvas.setLineWidth(1.1)
        canvas.line(x1, y1, x2, y2)
        angle = math.atan2(y2 - y1, x2 - x1)
        size = 5
        left = (x2 - size * math.cos(angle - 0.45), y2 - size * math.sin(angle - 0.45))
        right = (x2 - size * math.cos(angle + 0.45), y2 - size * math.sin(angle + 0.45))
        canvas.line(x2, y2, left[0], left[1])
        canvas.line(x2, y2, right[0], right[1])

    def draw(self) -> None:
        canvas = self.canv
        w = self.width
        canvas.setFillColor(colors.white)
        canvas.roundRect(0, 0, w, self.height, 7, stroke=0, fill=1)
        if self.mode == "system":
            boxes = [
                (5, 64, 27, 20, "Upload\nMRI", PALE_BLUE),
                (38, 64, 30, 20, "Quality +\nPreprocessing", PALE_TEAL),
                (74, 64, 30, 20, "CNN +\nTransformer", PALE_BLUE),
                (110, 64, 28, 20, "Prediction +\nConfidence", PALE_TEAL),
                (144, 64, 25, 20, "XAI +\nGenAI", PALE_AMBER),
            ]
            for x, y, bw, bh, label, fill in boxes:
                self._box(canvas, x * mm, y * mm, bw * mm, bh * mm, label, fill)
            for first, second in zip(boxes, boxes[1:]):
                self._arrow(canvas, (first[0] + first[2]) * mm, (first[1] + first[3] / 2) * mm, second[0] * mm, (second[1] + second[3] / 2) * mm)
            lower = [
                (10, 25, 42, 20, "Web UI / API", PALE_BLUE),
                (66, 25, 42, 20, "Model Service\nEnsemble or selected model", PALE_TEAL),
                (122, 25, 42, 20, "Report and\nvisual outputs", PALE_AMBER),
            ]
            for x, y, bw, bh, label, fill in lower:
                self._box(canvas, x * mm, y * mm, bw * mm, bh * mm, label, fill)
            self._arrow(canvas, 31 * mm, 64 * mm, 31 * mm, 45 * mm)
            self._arrow(canvas, 87 * mm, 64 * mm, 87 * mm, 45 * mm)
            self._arrow(canvas, 156 * mm, 64 * mm, 143 * mm, 45 * mm)
            canvas.setFillColor(MUTED)
            canvas.setFont("Helvetica", 7.5)
            canvas.drawString(5 * mm, 12 * mm, "The prediction path is modular: quality control and preprocessing run before classification; explanations run after classification.")
        else:
            boxes = [
                (8, 45, 42, 20, "CNN branch\nlocal feature maps", PALE_BLUE),
                (66, 45, 42, 20, "Transformer branch\nglobal token relations", PALE_TEAL),
                (124, 45, 42, 20, "Feature fusion\nclassification head", PALE_AMBER),
            ]
            for x, y, bw, bh, label, fill in boxes:
                self._box(canvas, x * mm, y * mm, bw * mm, bh * mm, label, fill)
            self._arrow(canvas, 50 * mm, 55 * mm, 66 * mm, 55 * mm)
            self._arrow(canvas, 108 * mm, 55 * mm, 124 * mm, 55 * mm)
            self._box(canvas, 49 * mm, 10 * mm, 76 * mm, 20 * mm, "Enhanced grayscale MRI tensor: 1 x 128 x 128", LIGHT)
            self._arrow(canvas, 29 * mm, 45 * mm, 63 * mm, 30 * mm)
            self._arrow(canvas, 87 * mm, 45 * mm, 87 * mm, 30 * mm)
            self._arrow(canvas, 145 * mm, 45 * mm, 112 * mm, 30 * mm)
            canvas.setFillColor(MUTED)
            canvas.setFont("Helvetica", 7.5)
            canvas.drawString(5 * mm, 3 * mm, "Hybrid path: CNN captures local structure; Transformer captures long-range relationships; fusion produces the class score.")


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=27, leading=31, textColor=NAVY, alignment=TA_LEFT, spaceAfter=10),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=12.5, leading=18, textColor=MUTED, spaceAfter=7),
        "section": ParagraphStyle("Section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceBefore=2, spaceAfter=9),
        "subsection": ParagraphStyle("Subsection", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=8, spaceAfter=5),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.2, leading=13.2, textColor=INK, spaceAfter=6),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontName="Helvetica", fontSize=8, leading=10.5, textColor=MUTED, spaceAfter=4),
        "bullet": ParagraphStyle("Bullet", parent=base["BodyText"], fontName="Helvetica", fontSize=9, leading=12.5, leftIndent=13, firstLineIndent=-8, textColor=INK, spaceAfter=3),
        "code": ParagraphStyle("Code", parent=base["Code"], fontName="Courier", fontSize=7.3, leading=9.5, textColor=INK, backColor=LIGHT, borderColor=LINE, borderWidth=0.5, borderPadding=7, spaceBefore=3, spaceAfter=7),
        "callout": ParagraphStyle("Callout", parent=base["BodyText"], fontName="Helvetica", fontSize=9, leading=13, textColor=INK, leftIndent=8, rightIndent=8, spaceBefore=1, spaceAfter=1),
        "cover_meta": ParagraphStyle("CoverMeta", parent=base["Normal"], fontName="Helvetica", fontSize=9.2, leading=14, textColor=MUTED, spaceAfter=4),
        "table": ParagraphStyle("Table", parent=base["Normal"], fontName="Helvetica", fontSize=7.7, leading=9.5, textColor=INK),
        "table_head": ParagraphStyle("TableHead", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.5, leading=9.2, textColor=colors.white),
        "metric": ParagraphStyle("Metric", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9, leading=11, textColor=NAVY, alignment=TA_CENTER),
    }


def P(value: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(value, style)


def bullets(items: Iterable[str], s: dict[str, ParagraphStyle]) -> list[Paragraph]:
    return [P(f"- {text(item)}", s["bullet"]) for item in items]


def callout(content: str, s: dict[str, ParagraphStyle], fill: Any = PALE_BLUE, border: Any = BLUE) -> Table:
    table = Table([[P(content, s["callout"])]], colWidths=[174 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fill),
        ("BOX", (0, 0), (-1, -1), 0.8, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return table


def table(data: list[list[Any]], widths: list[float], s: dict[str, ParagraphStyle], header: bool = True, zebra: bool = True) -> Table:
    converted: list[list[Any]] = []
    for row_index, row in enumerate(data):
        converted.append([cell if isinstance(cell, Flowable) else P(text(cell), s["table_head"] if header and row_index == 0 else s["table"]) for cell in row])
    result = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands: list[tuple[Any, ...]] = [
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands.extend([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)])
    if zebra:
        start = 1 if header else 0
        for row_index in range(start, len(data)):
            if (row_index - start) % 2 == 1:
                commands.append(("BACKGROUND", (0, row_index), (-1, row_index), LIGHT))
    result.setStyle(TableStyle(commands))
    return result


def metric_cards(items: list[tuple[str, str]], s: dict[str, ParagraphStyle]) -> Table:
    cells = []
    for label, value in items:
        cells.append([P(value, s["metric"]), P(label, s["small"])])
    result = Table([cells], colWidths=[174 * mm / len(cells)] * len(cells), hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def section_title(title: str, number: str, s: dict[str, ParagraphStyle]) -> list[Flowable]:
    return [P(f"{number}  {text(title)}", s["section"]), HRFlowable(width="100%", thickness=0.8, color=TEAL, spaceAfter=9)]


def build_story() -> list[Flowable]:
    s = styles()
    matrix = read_json("experiments/research_matrix.json")
    ensemble = read_json("reports/evaluation/ensemble_test_metrics.json")
    best = read_json("reports/evaluation/best_model_test_metrics.json")
    final = read_json("reports/evaluation/final_model_test_metrics.json")
    attention = read_json("reports/evaluation/proposed_attention_cnn_test_metrics.json")
    original = matrix["dataset_summaries"]["original"]
    expansion = matrix["dataset_expansion"]
    metrics = ensemble["metrics"]
    story: list[Flowable] = []

    story.append(Spacer(1, 19 * mm))
    story.append(P("Parkinson's Disease MRI Detection System", s["title"]))
    story.append(P("Detailed Technical Project Report", s["subtitle"]))
    story.append(Spacer(1, 5 * mm))
    story.append(ArchitectureDiagram("system"))
    story.append(Spacer(1, 8 * mm))
    story.append(P("A research-oriented binary MRI image classification platform with enhanced preprocessing, image-quality checks, CNN and Transformer model paths, explainable AI, a grounded GenAI reporting layer, and a lightweight browser interface.", s["subtitle"]))
    story.append(Spacer(1, 6 * mm))
    story.append(callout("<b>Responsible-use status:</b> This is an AI research prototype for MRI image classification. It is not a clinically validated diagnostic tool and must not be used to diagnose, treat, or make medical decisions about Parkinson's disease.", s, PALE_RED, RED))
    story.append(Spacer(1, 10 * mm))
    story.append(P(f"Report date: {date.today().isoformat()}", s["cover_meta"]))
    story.append(P("Project version: 0.1.0", s["cover_meta"]))
    story.append(P("Active demo path: custom_cnn_ensemble", s["cover_meta"]))
    story.append(P("Source of metrics: generated project evaluation artifacts", s["cover_meta"]))
    story.append(PageBreak())

    story.extend(section_title("Executive Summary", "1", s))
    story.append(P("This project is a complete research prototype for classifying grayscale brain MRI images into Normal and Parkinson classes. It is designed as more than a simple upload-and-predict demo: the system validates the dataset, measures image quality, enhances low-quality inputs, runs a reproducible model pipeline, exposes visual explanations, and produces a grounded post-classification explanation.", s["body"]))
    story.append(P("The active deployable path uses an ensemble of two trained CustomCNN checkpoints. On the recorded held-out test split of 124 images, the ensemble achieved 99.19% accuracy, 100.00% precision, 96.97% sensitivity, 100.00% specificity, 98.46% F1-score, and 99.53% ROC-AUC. These are research-prototype measurements from an image-level split, not clinical performance claims.", s["body"]))
    story.append(metric_cards([
        ("Held-out accuracy", pct(metrics["accuracy"])),
        ("Sensitivity", pct(metrics["sensitivity"])),
        ("Specificity", pct(metrics["specificity"])),
        ("ROC-AUC", pct(metrics["roc_auc"])),
    ], s))
    story.append(Spacer(1, 8))
    story.append(callout("<b>Contribution in one sentence:</b> The project proposes an explainable and quality-aware MRI classification workflow that combines enhanced preprocessing, ensemble CNN inference, Transformer and hybrid experiment paths, XAI visualizations, uncertainty reporting, and a post-classification GenAI explanation layer.", s, PALE_TEAL, TEAL))

    story.extend(section_title("Objectives and Research Contribution", "2", s))
    story.append(P("The project was shaped to address the limitations of a standard CNN-only demo. Its objectives are to make the complete decision path visible, measure more than accuracy, support low-quality MRI inputs, and create a reproducible experimental structure for comparing model families.", s["body"]))
    story.extend(bullets([
        "Build a binary Normal versus Parkinson MRI classifier for research and demonstration.",
        "Expose preprocessing, image-quality checks, model choice, confidence, and visual evidence to the user.",
        "Add a proposed architecture path through attention-CNN, ViT-style Transformer, and hybrid CNN plus Transformer models.",
        "Track original, additional, and expanded dataset counts without fabricating results.",
        "Report accuracy, precision, recall or sensitivity, specificity, F1-score, ROC-AUC, confusion matrix, and error counts.",
        "Use Grad-CAM, Transformer attention, and a grounded GenAI explanation after classification.",
    ], s))
    story.append(P("The research gap addressed is practical and methodological: small medical-image projects often hide preprocessing, do not warn about leakage or subject-level limitations, rely on accuracy alone, and provide little interpretability. This project makes those parts explicit and operational.", s["body"]))

    story.extend(section_title("End-to-End Workflow", "3", s))
    story.append(P("The runtime workflow follows the pipeline below. The browser interface presents the results as an image preview, classification verdict, confidence information, quality assessment, preprocessing preview, explanation images, and a downloadable text report.", s["body"]))
    story.append(ArchitectureDiagram("system"))
    story.append(Spacer(1, 6))
    story.append(table([
        ["Stage", "Operation", "Output"],
        ["1. Input", "Upload JPG, JPEG, PNG, BMP, TIF, or TIFF MRI image; validate size and readability.", "Safe in-memory request plus image preview."],
        ["2. Quality", "Estimate blur, contrast, brightness, dimensions, and quality warnings.", "Quality score, warnings, and suggestions."],
        ["3. Preprocess", "Orient, grayscale, crop borders, denoise, enhance contrast, optionally gamma-correct, sharpen, resize, normalize.", "1 x 128 x 128 tensor and preview."],
        ["4. Analyze", "Run active ensemble or selected model; threshold Parkinson probability; estimate confidence and uncertainty.", "Normal, Parkinson, or uncertain result."],
        ["5. Explain", "Generate Grad-CAM, Transformer attention where available, and grounded GenAI summary.", "Heatmaps, overlays, explanation, notice."],
        ["6. Present", "Render UI cards, probability bars, quality panel, disclaimer, and downloadable report.", "Human-readable research result."],
    ], [25 * mm, 84 * mm, 65 * mm], s))

    story.extend(section_title("System Architecture", "4", s))
    story.append(P("The application is organized as a modular Python project. The web layer is intentionally lightweight and works with the FastAPI service. The API validates requests and delegates model inference to the configured environment so the same project can run on a laptop with the bundled or configured PyTorch runtime.", s["body"]))
    story.append(table([
        ["Layer", "Module or location", "Responsibility"],
        ["Presentation", "app/simple_web.py", "Browser UI, upload, preview, prediction result, dark mode, XAI panels, report download."],
        ["HTTP API", "api/main.py", "FastAPI routes for root redirect, health, model information, and POST prediction."],
        ["Inference", "src/inference/predictor.py", "Load model bundle, preprocess image, infer probabilities, confidence, XAI, and GenAI output."],
        ["Preprocessing", "src/preprocessing/image.py", "Image loading, quality scoring, enhancement pipeline, tensor conversion, preview generation."],
        ["Models", "src/models/cnn.py", "CustomCNN, attention-CNN, ViT-style Transformer, and hybrid CNN plus Transformer."],
        ["XAI", "src/explainability/gradcam.py and transformer_attention.py", "CNN Grad-CAM heatmaps and Transformer token-attention visualizations."],
        ["Reporting", "src/reports/genai.py and src/reports/generate.py", "Grounded explanation layer and structured experiment/report artifacts."],
        ["Data and experiments", "src/data, src/experiments, src/evaluation, src/training", "Validation, split generation, leakage checks, training, evaluation, and matrix comparison."],
    ], [29 * mm, 58 * mm, 87 * mm], s))
    story.append(Spacer(1, 8))
    story.append(P("Hybrid architecture detail", s["subsection"]))
    story.append(ArchitectureDiagram("hybrid"))
    story.append(Spacer(1, 3))
    story.append(P("The hybrid path is implemented as an experiment-ready architecture. A CNN branch extracts local visual structure, patch or feature tokens are processed through Transformer blocks to model global relationships, and the resulting features are fused before the binary classification head. The active web demo currently uses the validated CNN ensemble because the expanded Transformer and hybrid experiments have not yet been trained on a populated expanded dataset.", s["body"]))

    story.extend(section_title("Feature Inventory and Operations", "5", s))
    story.append(P("The following capabilities are implemented in the project and can be demonstrated during a review.", s["body"]))
    feature_rows = [
        ["Feature", "How it works", "User or research value"],
        ["MRI upload and preview", "Accepts supported image formats, previews the selected file before prediction, and validates readability.", "Makes the input visible and reduces invalid-request confusion."],
        ["Human-readable result", "Shows Normal, Parkinson's, or an uncertain state with probability bars and confidence level.", "Avoids exposing raw JSON as the main user experience."],
        ["Dark mode toggle", "Persists light or dark theme preference in browser local storage.", "Improves usability during demonstrations and extended review."],
        ["Image-quality analysis", "Computes blur, contrast, brightness, size, score, warnings, and suggestions before inference.", "Flags poor inputs and makes quality limitations explicit."],
        ["Enhanced preprocessing", "Performs orientation correction, grayscale conversion, foreground crop, median denoise, auto-contrast, optional gamma correction, sharpening, resize, and normalization.", "Improves consistency for unclear or low-quality images."],
        ["Model ensemble", "Combines best and final CNN checkpoints using configured weights.", "Reduces dependence on one checkpoint and is the active demo path."],
        ["Uncertainty reporting", "Uses a configurable probability threshold and uncertainty margin instead of only raw argmax.", "Encourages review when model probabilities are close."],
        ["Grad-CAM", "Backpropagates class evidence to a CNN convolution layer and renders heatmap plus original-image overlay.", "Shows regions that influenced the model output."],
        ["Transformer attention", "Projects token attention to a spatial heatmap when the selected architecture exposes attention.", "Adds an interpretability path for Transformer-based experiments."],
        ["GenAI explanation", "Builds a grounded post-classification summary from prediction, confidence, quality, preprocessing, and XAI fields.", "Explains the result without acting as the classifier."],
        ["Dataset diagnostics", "Counts classes, checks corrupted or unsupported files, detects exact duplicates and near-duplicate candidates, and warns about missing subject IDs.", "Supports more credible training and evaluation."],
        ["Performance reporting", "Stores metrics and confusion/error counts for each completed experiment.", "Supports transparent comparison and review defense."],
        ["One-command launcher", "run_project.bat and scripts/run_project.ps1 start the local services and provide the web URL.", "Makes handoff to another laptop easier."],
    ]
    story.append(table(feature_rows, [34 * mm, 86 * mm, 54 * mm], s))

    story.extend(section_title("Image Preprocessing and Quality Handling", "6", s))
    story.append(P("Preprocessing is configurable in configs/config.yaml and is applied before model inference. The pipeline is designed for grayscale MRI images and keeps the same 128 x 128 input contract used during training.", s["body"]))
    story.append(table([
        ["Order", "Technique", "Purpose"],
        ["1", "EXIF orientation correction", "Prevents camera or file metadata from rotating the image unexpectedly."],
        ["2", "Grayscale conversion", "Matches the single-channel MRI model input and removes irrelevant color channels."],
        ["3", "Foreground/background crop", "Reduces black borders and background pixels using a configurable intensity threshold and padding."],
        ["4", "Median denoising", "Reduces small speckle noise while retaining major structural edges."],
        ["5", "Auto-contrast", "Improves low-contrast images using a configurable cutoff."],
        ["6", "Optional gamma correction", "Supports brightness imbalance when enabled in configuration."],
        ["7", "Unsharp-mask sharpening", "Strengthens edges for mildly blurred images; quality scoring remains available to flag severe blur."],
        ["8", "Resize to 128 x 128", "Enforces the fixed spatial input expected by the trained models."],
        ["9", "Min-max normalization and CHW conversion", "Maps intensities to a consistent numeric range and converts to PyTorch channel-first layout."],
    ], [14 * mm, 52 * mm, 108 * mm], s))
    story.append(Spacer(1, 7))
    story.append(callout("For very poor images, the system can identify quality warnings and suggest review. The implemented pipeline supports cautious denoising, contrast enhancement, gamma correction, sharpening, and border cleanup. It does not claim to reconstruct missing clinical information or turn a poor scan into a clinically reliable scan.", s, PALE_AMBER, AMBER))
    story.append(P("The UI also compares quality estimates before and after preprocessing and shows a CNN input preview. This makes the effect of preprocessing inspectable rather than hidden.", s["body"]))

    story.extend(section_title("Model Architecture", "7", s))
    story.append(P("The project includes multiple architecture paths so the contribution can be evaluated experimentally. The active model and the proposed architectures are deliberately described separately from their measured performance.", s["body"]))
    story.append(table([
        ["Architecture", "Core design", "Status"],
        ["CustomCNN", "Three convolution blocks with 32, 64, and 128 channels; two Conv2D layers per block; batch normalization, max pooling, spatial dropout, and dense classifier.", "Trained and evaluated. Main baseline."],
        ["custom_cnn_ensemble", "Weighted average of the best and final CustomCNN checkpoints.", "Active demo model; trained and evaluated."],
        ["ProposedAttentionCNN", "Residual convolution path with squeeze-and-excitation channel attention and adaptive pooling.", "Implemented and evaluated; current checkpoint is weak and not presented as an improvement."],
        ["VisionTransformerClassifier", "Patch embedding, positional representation, Transformer encoder blocks, and classification head.", "Implemented; smoke-tested; expanded training result not available."],
        ["HybridCNNTransformer", "CNN local feature extractor plus Transformer global feature learning with feature fusion before classification.", "Implemented; smoke-tested; expanded training result not available."],
    ], [34 * mm, 91 * mm, 49 * mm], s))
    story.append(Spacer(1, 7))
    story.append(P("Baseline CNN layer count", s["subsection"]))
    story.append(P("The baseline CustomCNN contains six convolution layers, six batch-normalization layers, three max-pooling layers, three spatial-dropout layers, and two fully connected layers. If the main learnable architecture depth is counted as convolution plus dense layers, it contains eight primary learned layers: six convolution layers and two dense layers.", s["body"]))
    story.append(P("Transformer configuration", s["subsection"]))
    story.append(P("The default Transformer configuration uses 16 x 16 patches, 128-dimensional embeddings, four encoder blocks, four attention heads, and an MLP ratio of 2.0. The hybrid configuration uses 32, 64, and 128 CNN channels, 128-dimensional embeddings, three Transformer blocks, four heads, and the same MLP ratio.", s["body"]))

    story.extend(section_title("Training, Splitting, and Evaluation", "8", s))
    story.append(table([
        ["Setting", "Configured value"],
        ["Input", "Grayscale 128 x 128 images; channel-first tensor."],
        ["Split", "70% train, 15% validation, 15% test; random seed 42."],
        ["Training", "20 epochs, batch size 32, Adam optimizer, learning rate 0.001, class-weighted cross-entropy."],
        ["Augmentation", "Small rotations, translations, zoom, brightness and contrast changes; horizontal flip disabled."],
        ["Checkpointing", "Monitor validation accuracy with early stopping patience 8 and learning-rate scheduler patience 2."],
        ["Decision threshold", "0.63 for active inference ensemble; uncertainty margin 0.10."],
        ["Evaluation", "Accuracy, precision, recall or sensitivity, specificity, F1-score, ROC-AUC, average precision, confusion matrix, and error counts."],
    ], [43 * mm, 131 * mm], s))
    story.append(Spacer(1, 7))
    story.append(P("Dataset and split status", s["subsection"]))
    story.append(table([
        ["Item", "Recorded value"],
        ["Original validated images", text(original["total_images"])],
        ["Normal / Parkinson", f"{original['class_counts'].get('Normal', 0)} / {original['class_counts'].get('Parkinson', 0)}"],
        ["Class balance", f"Normal {original['class_counts'].get('Normal', 0) / original['total_images'] * 100:.2f}%; Parkinson {original['class_counts'].get('Parkinson', 0) / original['total_images'] * 100:.2f}%"],
        ["Train / validation / test", "582 / 125 / 124 images"],
        ["Validation scope", original["validation_scope"]],
        ["Subject metadata", "Unavailable; subject-level independence could not be verified."],
        ["Near-duplicate candidates", text(original["near_duplicate_candidate_count"])],
    ], [57 * mm, 117 * mm], s))
    story.append(Spacer(1, 7))
    story.append(callout("The split report records 100 near-duplicate overlap candidates across splits. This is a serious dataset-integrity warning: the current accuracy should be interpreted cautiously until those candidates are reviewed and subject-level separation is verified.", s, PALE_RED, RED))

    story.extend(section_title("Explainable AI and GenAI", "9", s))
    story.append(P("Explainability is a post-classification stage. It does not replace the classifier and does not convert a heatmap into a clinical biomarker.", s["body"]))
    story.append(table([
        ["Component", "Operation", "Boundary"],
        ["Grad-CAM", "Uses the selected CNN convolution layer to calculate class activation evidence and renders a heatmap plus overlay on the MRI.", "Shows model attention, not a validated disease marker."],
        ["Transformer attention", "Aggregates attention information from Transformer tokens and projects it into a spatial visualization where supported.", "Interpretability aid; may not be available for every model bundle."],
        ["Local GenAI layer", "Summarizes the prediction, probabilities, confidence, quality assessment, preprocessing, and XAI availability into a grounded explanation and report.", "Runs after classification; not used to classify MRI; no external API is enabled by default."],
    ], [35 * mm, 86 * mm, 53 * mm], s))
    story.append(Spacer(1, 7))
    story.append(P("The GenAI module is intentionally grounded in structured outputs. It must not invent accuracy, dataset counts, medical advice, or unsupported causal interpretations. The UI presents a confidence notice and the full medical disclaimer with every result.", s["body"]))

    story.extend(section_title("User Interface and API Operations", "10", s))
    story.append(P("The browser UI is designed for a straightforward review demonstration while still exposing the technical pipeline.", s["body"]))
    story.extend(bullets([
        "Open the web app and select an MRI file.",
        "Preview the uploaded original image.",
        "Click Run Prediction.",
        "Review the result: Normal, Parkinson's, or uncertain.",
        "Inspect probability bars, confidence level, quality score, warnings, and preprocessing suggestions.",
        "Inspect the preprocessed CNN input preview.",
        "Inspect Grad-CAM heatmap and overlay; inspect Transformer attention when returned.",
        "Read the grounded AI result explanation and disclaimer.",
        "Download a text prediction report from the page.",
        "Switch between light and dark mode; the preference is retained in the browser.",
    ], s))
    story.append(P("API endpoints", s["subsection"]))
    story.append(table([
        ["Method and path", "Purpose"],
        ["GET /", "Redirects browser users to the web application."],
        ["GET /health", "Returns service status, model availability, PyTorch availability, and disclaimer."],
        ["GET /model-info", "Returns available model metadata and model status."],
        ["GET /predict", "Returns help text for browser users who open the POST route directly."],
        ["POST /predict?filename=image.png", "Accepts image bytes, validates upload, runs prediction, and returns structured results for the UI."],
        ["GET /docs", "FastAPI interactive API documentation."],
    ], [67 * mm, 107 * mm], s))
    story.append(P("Single-command run", s["subsection"]))
    story.append(P("From the project folder on Windows, run:", s["body"]))
    story.append(P(".\\run_project.bat", s["code"]))
    story.append(P("The launcher starts the local API and browser UI and prints the web address. The default UI is http://127.0.0.1:8501 and the API documentation is http://127.0.0.1:8000/docs.", s["body"]))

    story.extend(section_title("Measured Results and Experiment Matrix", "11", s))
    story.append(P("All numeric results below are copied from generated evaluation artifacts. Missing metrics are marked not run. The project does not claim that adding images automatically increases accuracy.", s["body"]))
    story.append(P("Held-out test comparison", s["subsection"]))
    held_out = [
        ["Method", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "ROC-AUC"],
        ["Single CNN final checkpoint", pct(final["metrics"]["accuracy"]), pct(final["metrics"]["precision"]), pct(final["metrics"]["sensitivity"]), pct(final["metrics"]["specificity"]), pct(final["metrics"]["f1"]), pct(final["metrics"]["roc_auc"])],
        ["Single CNN best checkpoint", pct(best["metrics"]["accuracy"]), pct(best["metrics"]["precision"]), pct(best["metrics"]["sensitivity"]), pct(best["metrics"]["specificity"]), pct(best["metrics"]["f1"]), pct(best["metrics"]["roc_auc"])],
        ["Active CNN ensemble", pct(metrics["accuracy"]), pct(metrics["precision"]), pct(metrics["sensitivity"]), pct(metrics["specificity"]), pct(metrics["f1"]), pct(metrics["roc_auc"])],
        ["Attention-CNN checkpoint", pct(attention["metrics"]["accuracy"]), pct(attention["metrics"]["precision"]), pct(attention["metrics"]["sensitivity"]), pct(attention["metrics"]["specificity"]), pct(attention["metrics"]["f1"]), pct(attention["metrics"]["roc_auc"])],
    ]
    story.append(table(held_out, [40 * mm, 21 * mm, 21 * mm, 23 * mm, 23 * mm, 20 * mm, 26 * mm], s))
    story.append(Spacer(1, 6))
    story.append(P("The attention-CNN row is included for transparency. Its current checkpoint predicted every test image as Parkinson, producing 0.00% specificity and 26.61% accuracy; it is an implemented research path, not a claimed improvement. The active ensemble remains the validated demo model.", s["small"]))
    story.append(P("Dataset expansion and planned comparisons", s["subsection"]))
    expansion_table = [
        ["Experiment", "Dataset images", "Ready", "Status", "Accuracy", "F1", "ROC-AUC"],
    ]
    for item in matrix["experiments"]:
        perf = item.get("performance", {})
        if perf.get("status") == "completed":
            expansion_table.append([
                item["stage"], str(item.get("dataset_summary", {}).get("total_images", "Not available")), "Yes", "completed", pct(perf.get("accuracy")), pct(perf.get("f1")), pct(perf.get("roc_auc"))
            ])
        else:
            expansion_table.append([item["stage"], str(item.get("dataset_summary", {}).get("total_images", "Not available")), "No", "not_run", "Not available", "Not available", "Not available"])
    story.append(table(expansion_table, [46 * mm, 22 * mm, 17 * mm, 23 * mm, 22 * mm, 20 * mm, 24 * mm], s))
    story.append(Spacer(1, 6))
    story.append(table([
        ["Expansion accounting", "Count"],
        ["Previous/original dataset", text(expansion["previous_dataset_images"])],
        ["Additional/new images collected", text(expansion["additional_images_collected"])],
        ["Final total after expansion", text(expansion["final_total_images"])],
        ["Expanded training dataset images", text(expansion["expanded_training_dataset_images"])],
        ["Expanded training dataset ready", "No"],
    ], [82 * mm, 92 * mm], s))
    story.append(Spacer(1, 6))
    story.append(callout("The current project records 831 original images, 0 additional images, and 831 final images after expansion accounting. The expanded training folder is empty, so the expanded CNN, Transformer, and hybrid results are correctly marked not_run. Populate and validate that folder before making an expanded-dataset performance claim.", s, PALE_AMBER, AMBER))

    story.extend(section_title("Limitations, Risks, and Review Guidance", "12", s))
    story.extend(bullets([
        "The dataset is small and class-imbalanced: 610 Normal images and 221 Parkinson images.",
        "Subject identifiers are unavailable, so subject-level independence cannot be verified.",
        "The split report contains near-duplicate candidates across splits; those candidates require review before treating the held-out score as a strong generalization estimate.",
        "There is no external multi-institution validation and no clinical validation.",
        "Grad-CAM and Transformer attention show model behavior, not clinical biomarkers.",
        "Confidence is a model probability estimate, not clinical certainty.",
        "The GenAI explanation is grounded reporting, not medical reasoning or diagnosis.",
        "The attention-CNN experiment has a weak current checkpoint and should not be presented as an improvement without retraining and evaluation.",
        "The Transformer and hybrid models are implemented and smoke-tested, but their expanded-dataset metrics are not available until training is completed on a populated expanded dataset.",
    ], s))
    story.append(P("Recommended review presentation", s["subsection"]))
    story.extend(bullets([
        "Demonstrate the UI using the active ensemble and show the uploaded image, preprocessing preview, quality panel, Grad-CAM, and confidence notice.",
        "Explain the contribution as a quality-aware, explainable, reproducible pipeline rather than only an upload screen.",
        "Show the experiment matrix and explicitly distinguish completed results from not_run experiments.",
        "Discuss the near-duplicate and missing-subject metadata warnings as responsible evaluation limitations.",
        "Describe the Transformer and hybrid paths as implemented architecture extensions that require completed training before performance comparison.",
    ], s))

    story.extend(section_title("Reproducibility and Project Map", "13", s))
    story.append(P("Key commands used by the project are listed below. They should be run from the repository root in an environment with the project dependencies available.", s["body"]))
    story.append(P("# Start the application\n.\\run_project.bat\n\n# Regenerate dataset and experiment accounting\npython -m src.experiments.research_matrix --config configs/config.yaml\n\n# Generate the Markdown research report\npython -m src.reports.generate --config configs/config.yaml\n\n# Train and evaluate a selected architecture\npython -m src.training.train --config configs/proposed_method.yaml\npython -m src.evaluation.evaluate --config configs/proposed_method.yaml --model models/proposed_attention_cnn_best_model.pt --output-prefix proposed_attention_cnn_", s["code"]))
    story.append(table([
        ["Directory", "Important contents"],
        ["app/", "Dependency-light browser UI and user-facing result rendering."],
        ["api/", "FastAPI application and upload/prediction routes."],
        ["configs/", "Baseline, proposed, Transformer, hybrid, and expanded experiment settings."],
        ["src/data/", "Dataset discovery, validation, split generation, and leakage checks."],
        ["src/preprocessing/", "Quality assessment, enhancement pipeline, and tensor conversion."],
        ["src/models/", "CNN, attention-CNN, ViT-style Transformer, hybrid model, and model factory."],
        ["src/inference/", "Model loading, probability prediction, ensemble logic, and output assembly."],
        ["src/explainability/", "Grad-CAM and Transformer attention visualizations."],
        ["src/reports/", "GenAI explanation layer and report generation."],
        ["reports/evaluation/", "Metrics, predictions, error analysis, and research report artifacts."],
        ["experiments/", "Research experiment matrix in JSON and CSV formats."],
        ["tests/", "Automated coverage for API, preprocessing, dataset analysis, reporting, and model behavior."],
    ], [43 * mm, 131 * mm], s))

    story.extend(section_title("Conclusion", "14", s))
    story.append(P("The Parkinson's MRI Detection System is a modular research prototype that combines an operational CNN classifier with a broader, review-ready methodology: image-quality analysis, enhanced preprocessing, reproducible evaluation, model comparison, XAI, and post-classification GenAI reporting. The active ensemble demonstrates strong held-out performance on the recorded image-level test split, while the report keeps the expanded Transformer and hybrid experiment results open until the required data and training runs exist.", s["body"]))
    story.append(P("The strongest and most defensible project contribution is therefore the complete, inspectable pipeline and experiment structure. Future work should prioritize subject-level metadata, near-duplicate review, expanded and externally validated data, completed Transformer and hybrid training, calibration analysis, and clinical collaboration before any real-world use.", s["body"]))
    story.append(Spacer(1, 8))
    story.append(callout("Final disclaimer: This system is an AI research prototype for MRI image classification. It is not a clinically validated diagnostic tool and must not be used to diagnose, treat, or make medical decisions about Parkinson's disease.", s, PALE_RED, RED))
    story.append(Spacer(1, 9))
    story.extend(section_title("Evidence Appendix", "15", s))
    story.append(P("The report is grounded in the following project artifacts. These files remain the source of truth for future retraining, comparison, or review updates.", s["body"]))
    story.append(table([
        ["Artifact", "Role in this report"],
        ["experiments/research_matrix.json", "Dataset counts, expansion accounting, experiment readiness, and no-fabricated-results status."],
        ["reports/evaluation/ensemble_test_metrics.json", "Active ensemble held-out metrics, threshold, confusion matrix, and error counts."],
        ["reports/evaluation/best_model_test_metrics.json", "Single best-checkpoint comparison metrics."],
        ["reports/evaluation/final_model_test_metrics.json", "Single final-checkpoint comparison metrics."],
        ["reports/evaluation/proposed_attention_cnn_test_metrics.json", "Transparent result for the current attention-CNN checkpoint."],
        ["configs/config.yaml", "Input size, preprocessing, augmentation, model, training, inference, XAI, and GenAI settings."],
        ["src/models/cnn.py", "Implemented CNN, attention-CNN, Transformer, hybrid model, and factory definitions."],
        ["src/preprocessing/image.py", "Quality checks, preprocessing operations, and image preview logic."],
        ["docs/review_response.md", "Technical review answers, research contribution framing, and reproducibility commands."],
    ], [72 * mm, 102 * mm], s))
    story.append(Spacer(1, 7))
    story.append(P("Metric definitions", s["subsection"]))
    story.append(P("Accuracy is the proportion of correct predictions. Precision measures the proportion of predicted Parkinson cases that were correct. Sensitivity or recall measures the proportion of Parkinson cases detected. Specificity measures the proportion of Normal cases correctly rejected as not Parkinson. F1-score is the harmonic mean of precision and recall. ROC-AUC summarizes ranking performance across thresholds. None of these metrics alone establishes clinical validity.", s["small"]))

    return story


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = ProjectDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=19 * mm,
        title="Parkinson's Disease MRI Detection System - Technical Project Report",
        author="Codex",
        subject="Detailed architecture and feature report",
    )
    document.build(build_story())
    print(OUTPUT)


if __name__ == "__main__":
    main()
