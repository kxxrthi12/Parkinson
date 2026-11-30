"""PyTorch training pipeline for the MRI classifier."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from src.constants import CLASS_TO_INDEX, DISCLAIMER
from src.data.dataset import analyze_dataset, save_dataset_report
from src.data.split import build_splits, load_split_csv, save_splits
from src.evaluation.metrics import classification_metrics
from src.evaluation.plots import save_training_curves
from src.models.cnn import build_model, count_parameters, save_model_metadata
from src.preprocessing.image import load_pil_image, preprocess_pil_image, save_preprocessing_config
from src.utils.config import ensure_directories, load_config, resolve_path, save_config
from src.utils.dependencies import require_dependency
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def set_reproducible_seeds(seed: int) -> None:
    """Set random seeds for reproducible research runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch = require_dependency("torch", "seed configuration")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _safe_fill_color(image: Image.Image) -> int | tuple[int, int, int]:
    if image.mode in {"L", "I", "F"}:
        return 0
    return (0, 0, 0)


def _zoom_image(image: Image.Image, zoom: float) -> Image.Image:
    if abs(zoom - 1.0) < 1e-6:
        return image
    width, height = image.size
    if zoom > 1.0:
        crop_width = max(1, int(width / zoom))
        crop_height = max(1, int(height / zoom))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        return image.crop((left, top, left + crop_width, top + crop_height)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    new_width = max(1, int(width * zoom))
    new_height = max(1, int(height * zoom))
    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new(image.mode, (width, height), color=_safe_fill_color(image))
    canvas.paste(resized, ((width - new_width) // 2, (height - new_height) // 2))
    return canvas


def augment_image(image: Image.Image, config: dict[str, Any], rng: random.Random) -> Image.Image:
    """Apply conservative MRI augmentations for training only."""
    augmentation = config.get("augmentation", {})
    if not augmentation.get("enabled", True):
        return image

    augmented = ImageOps.exif_transpose(image)
    rotation = float(augmentation.get("rotation_degrees", 0))
    if rotation > 0:
        augmented = augmented.rotate(
            rng.uniform(-rotation, rotation),
            resample=Image.Resampling.BILINEAR,
            fillcolor=_safe_fill_color(augmented),
        )

    translate_fraction = float(augmentation.get("translate_fraction", 0))
    if translate_fraction > 0:
        width, height = augmented.size
        dx = rng.uniform(-translate_fraction, translate_fraction) * width
        dy = rng.uniform(-translate_fraction, translate_fraction) * height
        augmented = augmented.transform(
            augmented.size,
            Image.Transform.AFFINE,
            (1, 0, dx, 0, 1, dy),
            resample=Image.Resampling.BILINEAR,
            fillcolor=_safe_fill_color(augmented),
        )

    zoom_low, zoom_high = augmentation.get("zoom_range", [1.0, 1.0])
    augmented = _zoom_image(augmented, rng.uniform(float(zoom_low), float(zoom_high)))

    brightness_low, brightness_high = augmentation.get("brightness_range", [1.0, 1.0])
    augmented = ImageEnhance.Brightness(augmented).enhance(
        rng.uniform(float(brightness_low), float(brightness_high))
    )

    contrast_low, contrast_high = augmentation.get("contrast_range", [1.0, 1.0])
    augmented = ImageEnhance.Contrast(augmented).enhance(
        rng.uniform(float(contrast_low), float(contrast_high))
    )

    if augmentation.get("horizontal_flip", False) and rng.random() < 0.5:
        augmented = ImageOps.mirror(augmented)

    return augmented


class MRIDataset:
    """Torch-compatible dataset backed by split CSV records."""

    def __init__(self, rows: list[dict[str, str]], config: dict[str, Any], training: bool = False) -> None:
        self.rows = rows
        self.config = config
        self.training = training
        self.rng = random.Random(int(config["split"].get("random_seed", 42)))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):  # type: ignore[no-untyped-def]
        torch = require_dependency("torch", "dataset tensor conversion")
        row = self.rows[index]
        image = load_pil_image(row["path"])
        if self.training:
            image = augment_image(image, self.config, self.rng)
        array = preprocess_pil_image(image, self.config)
        label = int(row["label"])
        return torch.from_numpy(array), torch.tensor(label, dtype=torch.long)


def _ensure_splits(config: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    split_paths = {
        "train": resolve_path("data/splits/train.csv"),
        "validation": resolve_path("data/splits/validation.csv"),
        "test": resolve_path("data/splits/test.csv"),
    }
    if not all(path.exists() for path in split_paths.values()):
        dataset_report = analyze_dataset(config)
        save_dataset_report(dataset_report, "reports/evaluation/dataset_report.json")
        splits, split_report = build_splits(config, dataset_report)
        save_splits(splits, split_report, "data/splits")
    return {name: load_split_csv(path) for name, path in split_paths.items()}


def _select_device(config: dict[str, Any]) -> Any:
    torch = require_dependency("torch", "device selection")
    requested = str(config["training"].get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _make_dataloaders(config: dict[str, Any], splits: dict[str, list[dict[str, str]]]) -> dict[str, Any]:
    torch = require_dependency("torch", "data loading")
    batch_size = int(config["training"].get("batch_size", 32))
    num_workers = int(config["training"].get("num_workers", 0))
    train_dataset = MRIDataset(splits["train"], config, training=True)
    validation_dataset = MRIDataset(splits["validation"], config, training=False)
    test_dataset = MRIDataset(splits["test"], config, training=False)

    sampler = None
    shuffle = True
    if config["training"].get("balanced_sampling", False):
        labels = [int(row["label"]) for row in splits["train"]]
        label_counts = Counter(labels)
        sample_weights = [1.0 / max(1, label_counts[label]) for label in labels]
        sampler = torch.utils.data.WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
        shuffle = False

    return {
        "train": torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
        ),
        "validation": torch.utils.data.DataLoader(
            validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }


def _class_weights(rows: list[dict[str, str]], device: Any) -> Any:
    torch = require_dependency("torch", "class weight calculation")
    counts = Counter(int(row["label"]) for row in rows)
    total = sum(counts.values())
    weights = [total / max(1, 2 * counts.get(index, 0)) for index in [0, 1]]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    optimizer: Any | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    torch = require_dependency("torch", "training")
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    all_labels: list[int] = []
    all_scores: list[float] = []

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if is_training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if is_training:
                loss.backward()
                optimizer.step()

            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((predictions == labels).sum().item())
            total_items += int(batch_size)
            all_labels.extend(labels.detach().cpu().numpy().astype(int).tolist())
            all_scores.extend(probabilities[:, 1].detach().cpu().numpy().astype(float).tolist())

    avg_loss = total_loss / max(1, total_items)
    accuracy = total_correct / max(1, total_items)
    return avg_loss, accuracy, np.asarray(all_labels), np.asarray(all_scores)


def _optimizer_for(config: dict[str, Any], model: Any) -> Any:
    torch = require_dependency("torch", "optimizer construction")
    optimizer_name = str(config["training"].get("optimizer", "adam")).lower()
    learning_rate = float(config["training"].get("learning_rate", 0.001))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if optimizer_name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate)
    if optimizer_name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def _save_checkpoint(
    path: Path,
    model: Any,
    optimizer: Any,
    config: dict[str, Any],
    history: dict[str, list[float]],
    metadata: dict[str, Any],
) -> None:
    torch = require_dependency("torch", "model checkpoint saving")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "history": history,
            "metadata": metadata,
            "class_mapping": CLASS_TO_INDEX,
            "preprocessing": config.get("preprocessing", {}),
            "disclaimer": DISCLAIMER,
        },
        path,
    )


def _monitor_value(
    monitor_name: str,
    train_loss: float,
    train_accuracy: float,
    validation_loss: float,
    validation_accuracy: float,
    validation_metrics: dict[str, Any],
) -> float | None:
    """Return a scalar model-selection value for the configured monitor."""
    monitor_map = {
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_f1": validation_metrics.get("f1"),
        "validation_precision": validation_metrics.get("precision"),
        "validation_recall": validation_metrics.get("recall"),
        "validation_roc_auc": validation_metrics.get("roc_auc"),
        "validation_specificity": validation_metrics.get("specificity"),
        "validation_sensitivity": validation_metrics.get("sensitivity"),
    }
    value = monitor_map.get(monitor_name)
    return None if value is None else float(value)


def _checkpoint_name(prefix: str, filename: str) -> str:
    clean_prefix = "".join(character for character in prefix if character.isalnum() or character in {"_", "-"})
    return f"{clean_prefix}{filename}" if clean_prefix else filename


def train_model(config: dict[str, Any]) -> dict[str, Any]:
    """Run the full configured training workflow."""
    ensure_directories(config)
    seed = int(config["split"].get("random_seed", 42))
    set_reproducible_seeds(seed)
    LOGGER.info("Training started")

    splits = _ensure_splits(config)
    if not splits["train"]:
        raise ValueError("No training images were found. Place data under the configured dataset path.")

    torch = require_dependency("torch", "training")
    device = _select_device(config)
    dataloaders = _make_dataloaders(config, splits)
    model = build_model(config).to(device)

    weight_tensor = _class_weights(splits["train"], device) if config["training"].get("use_class_weights", True) else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = _optimizer_for(config, model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(config["training"].get("lr_scheduler_patience", 2)),
        factor=0.5,
    )

    model_dir = resolve_path(config["training"].get("model_dir", "models"))
    checkpoint_prefix = str(config["training"].get("checkpoint_prefix", "")).strip()
    best_path = model_dir / _checkpoint_name(checkpoint_prefix, "best_model.pt")
    final_path = model_dir / _checkpoint_name(checkpoint_prefix, "final_model.pt")
    start_time = time.perf_counter()
    best_validation_loss = float("inf")
    patience = int(config["training"].get("early_stopping_patience", 5))
    epochs_without_improvement = 0
    monitor_name = str(config["training"].get("checkpoint_monitor", "validation_f1"))
    monitor_mode = str(config["training"].get("checkpoint_mode", "max")).lower()
    if monitor_mode not in {"min", "max"}:
        raise ValueError("training.checkpoint_mode must be either 'min' or 'max'.")
    best_monitor_value = float("inf") if monitor_mode == "min" else float("-inf")
    history: dict[str, list[float]] = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
        "learning_rate": [],
    }

    metadata = {
        "model_name": config["model"].get("name", "custom_cnn"),
        "model_version": config["project"].get("version", "0.1.0"),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "parameter_count": count_parameters(model),
        "dataset_sizes": {name: len(rows) for name, rows in splits.items()},
        "class_distribution": {
            name: dict(Counter(int(row["label"]) for row in rows))
            for name, rows in splits.items()
        },
        "class_weights": weight_tensor.detach().cpu().numpy().tolist() if weight_tensor is not None else None,
        "disclaimer": DISCLAIMER,
    }

    epochs = int(config["training"].get("epochs", 18))
    for epoch_index in range(epochs):
        train_loss, train_accuracy, _, _ = _epoch(
            model, dataloaders["train"], criterion, device, optimizer=optimizer
        )
        validation_loss, validation_accuracy, validation_labels, validation_scores = _epoch(
            model, dataloaders["validation"], criterion, device
        )
        scheduler.step(validation_loss)

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_accuracy"].append(validation_accuracy)
        history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))

        validation_metrics = classification_metrics(
            validation_labels,
            validation_scores,
            threshold=float(config["inference"].get("threshold", 0.5)),
        )
        metadata["last_validation_metrics"] = validation_metrics
        LOGGER.info(
            "Epoch %s/%s - train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f lr=%.6f",
            epoch_index + 1,
            epochs,
            train_loss,
            train_accuracy,
            validation_loss,
            validation_accuracy,
            float(optimizer.param_groups[0]["lr"]),
        )

        current_monitor_value = _monitor_value(
            monitor_name,
            train_loss,
            train_accuracy,
            validation_loss,
            validation_accuracy,
            validation_metrics,
        )
        if current_monitor_value is None:
            raise ValueError(f"Unsupported or unavailable checkpoint monitor: {monitor_name}")
        monitor_improved = (
            current_monitor_value < best_monitor_value
            if monitor_mode == "min"
            else current_monitor_value > best_monitor_value
        )
        if monitor_improved:
            best_monitor_value = current_monitor_value
            metadata["best_epoch"] = epoch_index + 1
            metadata["best_checkpoint_monitor"] = monitor_name
            metadata["best_checkpoint_mode"] = monitor_mode
            metadata["best_monitor_value"] = current_monitor_value
            metadata["best_validation_loss_at_checkpoint"] = validation_loss
            _save_checkpoint(best_path, model, optimizer, config, history, metadata)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            metadata["best_validation_loss"] = validation_loss
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                LOGGER.info("Early stopping at epoch %s", epoch_index + 1)
                break

    duration = time.perf_counter() - start_time
    metadata["training_duration_seconds"] = duration
    metadata["completed_epochs"] = len(history["train_loss"])
    _save_checkpoint(final_path, model, optimizer, config, history, metadata)
    save_model_metadata(metadata, model_dir / "model_metadata.json")
    save_config(config, model_dir / "training_config.yaml")
    save_preprocessing_config(config, model_dir / "preprocessing_config.yaml")
    figure_paths = save_training_curves(history, config["reports"].get("figures_dir", "reports/figures"))

    experiment_record = {
        "timestamp": metadata["training_date"],
        "model": metadata["model_name"],
        "dataset_sizes": metadata["dataset_sizes"],
        "epochs": metadata["completed_epochs"],
        "batch_size": config["training"].get("batch_size"),
        "learning_rate": config["training"].get("learning_rate"),
        "optimizer": config["training"].get("optimizer"),
        "best_validation_loss": metadata.get("best_validation_loss"),
        "best_epoch": metadata.get("best_epoch"),
        "training_duration_seconds": duration,
        "parameter_count": metadata["parameter_count"],
    }
    experiments_dir = resolve_path(config["reports"].get("experiments_dir", "experiments"))
    experiments_dir.mkdir(parents=True, exist_ok=True)
    with (experiments_dir / "training_log.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(experiment_record.keys()))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(experiment_record)
    with (experiments_dir / f"training_{int(time.time())}.json").open("w", encoding="utf-8") as handle:
        json.dump({**experiment_record, "history": history}, handle, indent=2)

    LOGGER.info("Training complete")
    return {
        "best_model": str(best_path),
        "final_model": str(final_path),
        "metadata": metadata,
        "history": history,
        "figures": [str(path) for path in figure_paths],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Parkinson's MRI classifier.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    result = train_model(config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
