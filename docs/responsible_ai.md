# Responsible AI and Medical Safety

This system is an AI research prototype for MRI image classification. It is not a clinically validated diagnostic tool and must not be used to diagnose, treat, or make medical decisions about Parkinson's disease.

## Intended Use

The intended use is academic and software research into MRI image classification workflows, reproducibility, explainability, and model evaluation.

## Prohibited Use

Do not use this project for clinical diagnosis, treatment selection, patient triage, medical decision-making, or replacement of clinician judgment.

## Confidence

Model confidence represents the model's estimated probability, not clinical certainty.

## Grad-CAM

Grad-CAM highlights regions that contributed to the model's prediction. These regions represent model attention and are not independently validated clinical biomarkers.

## Privacy

The platform does not require patient names, addresses, or personal identifiers. Uploaded images are validated and should be handled according to the user's institutional privacy requirements.

## Known Limitations

- Limited dataset size.
- Current project context reports approximately 831 MRI images: 610 Normal and 221 Parkinson.
- Class imbalance may bias model behavior.
- Subject-level independence cannot be verified unless subject identifiers are configured.
- External validation has not been performed by this codebase.
- The system is not clinically validated.
- Dataset representativeness is unknown.
