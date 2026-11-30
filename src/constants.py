"""Shared constants for the Parkinson's MRI research platform."""

from __future__ import annotations

DISCLAIMER = (
    "This system is an AI research prototype for MRI image classification. "
    "It is not a clinically validated diagnostic tool and must not be used to "
    "diagnose, treat, or make medical decisions about Parkinson's disease."
)

GRADCAM_NOTICE = (
    "Grad-CAM highlights regions that contributed to the model's prediction. "
    "These regions represent model attention and are not independently validated "
    "clinical biomarkers."
)

CONFIDENCE_NOTICE = (
    "This confidence represents the model's estimated probability, not clinical "
    "certainty."
)

TRANSFORMER_ATTENTION_NOTICE = (
    "Transformer attention maps show token relationships used by the model. "
    "They are interpretability aids and must not be treated as clinical evidence."
)

GENAI_NOTICE = (
    "The AI explanation is generated after classification from model outputs, "
    "quality checks, and XAI artifacts. It is not used as the MRI classifier."
)

SUBJECT_LEVEL_WARNING = (
    "Subject-level independence could not be verified because patient/subject "
    "identifiers are unavailable."
)

CLASS_NORMAL = "Normal"
CLASS_PARKINSON = "Parkinson"
CLASS_NAMES = [CLASS_NORMAL, CLASS_PARKINSON]
CLASS_TO_INDEX = {CLASS_NORMAL: 0, CLASS_PARKINSON: 1}
INDEX_TO_CLASS = {index: name for name, index in CLASS_TO_INDEX.items()}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
