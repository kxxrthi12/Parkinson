"""CNN architectures for MRI classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.config import resolve_path
from src.utils.dependencies import optional_import, require_dependency

torch = optional_import("torch")
nn = torch.nn if torch is not None else None


if nn is not None:

    class CustomCNN(nn.Module):
        """Compact CNN for small grayscale MRI datasets."""

        def __init__(
            self,
            input_channels: int = 1,
            conv_channels: list[int] | None = None,
            dense_units: int = 128,
            dropout: float = 0.35,
            num_classes: int = 2,
            image_size: tuple[int, int] = (128, 128),
            pooling: str = "adaptive",
        ) -> None:
            super().__init__()
            channels = conv_channels or [32, 64, 128]
            blocks = []
            in_channels = input_channels
            for out_channels in channels:
                blocks.extend(
                    [
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.MaxPool2d(kernel_size=2),
                        nn.Dropout2d(dropout * 0.5),
                    ]
                )
                in_channels = out_channels
            self.features = nn.Sequential(*blocks)
            if pooling == "adaptive":
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                classifier_features = channels[-1]
            elif pooling == "flatten":
                self.pool = nn.Identity()
                width, height = image_size
                for _ in channels:
                    width //= 2
                    height //= 2
                classifier_features = channels[-1] * max(1, width) * max(1, height)
            else:
                raise ValueError("CustomCNN pooling must be either 'adaptive' or 'flatten'.")
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(classifier_features, dense_units),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(dense_units, num_classes),
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            x = self.features(x)
            x = self.pool(x)
            return self.classifier(x)


    class SqueezeExcitation(nn.Module):
        """Channel attention block for emphasizing informative feature maps."""

        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            hidden_units = max(4, channels // max(1, reduction))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.attention = nn.Sequential(
                nn.Flatten(),
                nn.Linear(channels, hidden_units),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_units, channels),
                nn.Sigmoid(),
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            weights = self.attention(self.pool(x)).view(x.size(0), x.size(1), 1, 1)
            return x * weights


    class ResidualAttentionBlock(nn.Module):
        """Residual CNN block with batch normalization and channel attention."""

        def __init__(self, in_channels: int, out_channels: int, dropout: float, se_reduction: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.shortcut = (
                nn.Identity()
                if in_channels == out_channels
                else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            )
            self.attention = SqueezeExcitation(out_channels, reduction=se_reduction)
            self.activation = nn.ReLU(inplace=True)
            self.pool = nn.MaxPool2d(kernel_size=2)
            self.dropout = nn.Dropout2d(dropout * 0.5)

        def forward(self, x):  # type: ignore[no-untyped-def]
            features = self.conv(x)
            features = self.attention(features)
            features = self.activation(features + self.shortcut(x))
            features = self.pool(features)
            return self.dropout(features)


    class ProposedAttentionCNN(nn.Module):
        """Enhanced lightweight CNN with residual paths and SE attention."""

        def __init__(
            self,
            input_channels: int = 1,
            conv_channels: list[int] | None = None,
            dense_units: int = 160,
            dropout: float = 0.40,
            num_classes: int = 2,
            image_size: tuple[int, int] = (128, 128),
            pooling: str = "adaptive",
            se_reduction: int = 8,
        ) -> None:
            super().__init__()
            channels = conv_channels or [32, 64, 128, 192]
            self.stem = nn.Sequential(
                nn.Conv2d(input_channels, channels[0], kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels[0]),
                nn.ReLU(inplace=True),
            )
            blocks = []
            in_channels = channels[0]
            for out_channels in channels:
                blocks.append(
                    ResidualAttentionBlock(
                        in_channels,
                        out_channels,
                        dropout=dropout,
                        se_reduction=se_reduction,
                    )
                )
                in_channels = out_channels
            self.features = nn.Sequential(*blocks)
            if pooling == "adaptive":
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                classifier_features = channels[-1]
            elif pooling == "flatten":
                self.pool = nn.Identity()
                width, height = image_size
                for _ in channels:
                    width //= 2
                    height //= 2
                classifier_features = channels[-1] * max(1, width) * max(1, height)
            else:
                raise ValueError("ProposedAttentionCNN pooling must be either 'adaptive' or 'flatten'.")
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(classifier_features, dense_units),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(dense_units, num_classes),
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            x = self.stem(x)
            x = self.features(x)
            x = self.pool(x)
            return self.classifier(x)


    class TransformerEncoderBlock(nn.Module):
        """Transformer block that keeps attention weights for XAI."""

        def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
            super().__init__()
            hidden_dim = int(embed_dim * mlp_ratio)
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim,
                num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
                nn.Dropout(dropout),
            )
            self.last_attention_weights = None

        def forward(self, x):  # type: ignore[no-untyped-def]
            normalized = self.norm1(x)
            attention_output, attention_weights = self.attention(
                normalized,
                normalized,
                normalized,
                need_weights=True,
                average_attn_weights=False,
            )
            self.last_attention_weights = attention_weights.detach()
            x = x + self.dropout(attention_output)
            return x + self.mlp(self.norm2(x))


    class PatchEmbedding(nn.Module):
        """Split an image into patch tokens for ViT-style learning."""

        def __init__(
            self,
            input_channels: int,
            embed_dim: int,
            image_size: tuple[int, int],
            patch_size: int,
        ) -> None:
            super().__init__()
            width, height = image_size
            self.grid_size = (max(1, int(height) // patch_size), max(1, int(width) // patch_size))
            self.num_patches = self.grid_size[0] * self.grid_size[1]
            self.projection = nn.Conv2d(
                input_channels,
                embed_dim,
                kernel_size=patch_size,
                stride=patch_size,
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            x = self.projection(x)
            return x.flatten(2).transpose(1, 2)


    class VisionTransformerClassifier(nn.Module):
        """Small ViT-style Transformer for MRI image classification."""

        def __init__(
            self,
            input_channels: int = 1,
            image_size: tuple[int, int] = (128, 128),
            patch_size: int = 16,
            embed_dim: int = 128,
            depth: int = 4,
            num_heads: int = 4,
            mlp_ratio: float = 2.0,
            dropout: float = 0.20,
            num_classes: int = 2,
        ) -> None:
            super().__init__()
            self.patch_embed = PatchEmbedding(input_channels, embed_dim, image_size, patch_size)
            self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.position_embedding = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
            self.blocks = nn.ModuleList(
                [
                    TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
                    for _ in range(depth)
                ]
            )
            self.norm = nn.LayerNorm(embed_dim)
            self.classifier = nn.Linear(embed_dim, num_classes)
            nn.init.trunc_normal_(self.position_embedding, std=0.02)
            nn.init.trunc_normal_(self.class_token, std=0.02)

        def forward(self, x):  # type: ignore[no-untyped-def]
            tokens = self.patch_embed(x)
            class_tokens = self.class_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat((class_tokens, tokens), dim=1)
            tokens = tokens + self.position_embedding
            for block in self.blocks:
                tokens = block(tokens)
            tokens = self.norm(tokens)
            return self.classifier(tokens[:, 0])

        def attention_map(self):  # type: ignore[no-untyped-def]
            if not self.blocks:
                return None
            weights = self.blocks[-1].last_attention_weights
            if weights is None:
                return None
            class_attention = weights[0].mean(dim=0)[0, 1:]
            return class_attention.reshape(self.patch_embed.grid_size)


    class HybridCNNTransformer(nn.Module):
        """CNN local feature extractor fused with Transformer global reasoning."""

        def __init__(
            self,
            input_channels: int = 1,
            image_size: tuple[int, int] = (128, 128),
            conv_channels: list[int] | None = None,
            embed_dim: int = 128,
            depth: int = 3,
            num_heads: int = 4,
            mlp_ratio: float = 2.0,
            dropout: float = 0.30,
            num_classes: int = 2,
        ) -> None:
            super().__init__()
            channels = conv_channels or [32, 64, 128]
            blocks = []
            in_channels = input_channels
            for out_channels in channels:
                blocks.extend(
                    [
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        nn.MaxPool2d(kernel_size=2),
                    ]
                )
                in_channels = out_channels
            self.cnn_features = nn.Sequential(*blocks)
            self.local_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.token_projection = nn.Conv2d(channels[-1], embed_dim, kernel_size=1)
            width, height = image_size
            feature_grid = (max(1, int(height) // (2 ** len(channels))), max(1, int(width) // (2 ** len(channels))))
            self.feature_grid = feature_grid
            self.class_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.position_embedding = nn.Parameter(torch.zeros(1, feature_grid[0] * feature_grid[1] + 1, embed_dim))
            self.transformer_blocks = nn.ModuleList(
                [
                    TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
                    for _ in range(depth)
                ]
            )
            self.transformer_norm = nn.LayerNorm(embed_dim)
            self.classifier = nn.Sequential(
                nn.Linear(channels[-1] + embed_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, num_classes),
            )
            nn.init.trunc_normal_(self.position_embedding, std=0.02)
            nn.init.trunc_normal_(self.class_token, std=0.02)

        def forward(self, x):  # type: ignore[no-untyped-def]
            feature_map = self.cnn_features(x)
            local_vector = self.local_pool(feature_map).flatten(1)
            tokens = self.token_projection(feature_map).flatten(2).transpose(1, 2)
            class_tokens = self.class_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat((class_tokens, tokens), dim=1)
            tokens = tokens + self.position_embedding
            for block in self.transformer_blocks:
                tokens = block(tokens)
            global_vector = self.transformer_norm(tokens)[:, 0]
            fused = torch.cat((local_vector, global_vector), dim=1)
            return self.classifier(fused)

        def attention_map(self):  # type: ignore[no-untyped-def]
            if not self.transformer_blocks:
                return None
            weights = self.transformer_blocks[-1].last_attention_weights
            if weights is None:
                return None
            class_attention = weights[0].mean(dim=0)[0, 1:]
            return class_attention.reshape(self.feature_grid)

else:
    CustomCNN = None  # type: ignore[assignment]
    ProposedAttentionCNN = None  # type: ignore[assignment]
    VisionTransformerClassifier = None  # type: ignore[assignment]
    HybridCNNTransformer = None  # type: ignore[assignment]


def _adapt_first_conv(model: Any, input_channels: int) -> Any:
    """Adapt common torchvision models to grayscale input."""
    if input_channels == 3:
        return model
    torch_module = require_dependency("torch", "model construction")
    nn_module = torch_module.nn

    first_conv_parent = None
    first_conv_name = None
    first_conv = None
    for module_name, module in model.named_modules():
        if isinstance(module, nn_module.Conv2d):
            parent_path = module_name.split(".")[:-1]
            first_conv_name = module_name.split(".")[-1]
            first_conv_parent = model
            for part in parent_path:
                first_conv_parent = getattr(first_conv_parent, part)
            first_conv = module
            break

    if first_conv is None or first_conv_parent is None or first_conv_name is None:
        return model

    replacement = nn_module.Conv2d(
        input_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        dilation=first_conv.dilation,
        groups=first_conv.groups,
        bias=first_conv.bias is not None,
        padding_mode=first_conv.padding_mode,
    )
    with torch_module.no_grad():
        replacement.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        if first_conv.bias is not None and replacement.bias is not None:
            replacement.bias.copy_(first_conv.bias)
    setattr(first_conv_parent, first_conv_name, replacement)
    return model


def build_model(config: dict[str, Any], model_name: str | None = None) -> Any:
    """Build a configured model."""
    torch_module = require_dependency("torch", "model construction")
    nn_module = torch_module.nn

    model_config = config.get("model", {})
    name = model_name or model_config.get("name", "custom_cnn")
    input_channels = int(model_config.get("input_channels", 1))
    num_classes = int(model_config.get("num_classes", 2))
    dropout = float(model_config.get("dropout", 0.35))

    if name == "custom_cnn":
        if CustomCNN is None:
            raise RuntimeError("CustomCNN is unavailable because torch could not be imported.")
        architecture = model_config.get("architecture", {})
        image_width, image_height = config.get("preprocessing", {}).get("image_size", [128, 128])
        return CustomCNN(
            input_channels=input_channels,
            conv_channels=list(architecture.get("conv_channels", [32, 64, 128])),
            dense_units=int(architecture.get("dense_units", 128)),
            dropout=dropout,
            num_classes=num_classes,
            image_size=(int(image_width), int(image_height)),
            pooling=str(architecture.get("pooling", "adaptive")),
        )

    if name in {"proposed_attention_cnn", "attention_cnn"}:
        if ProposedAttentionCNN is None:
            raise RuntimeError("ProposedAttentionCNN is unavailable because torch could not be imported.")
        architecture = model_config.get("proposed_architecture", model_config.get("architecture", {}))
        image_width, image_height = config.get("preprocessing", {}).get("image_size", [128, 128])
        return ProposedAttentionCNN(
            input_channels=input_channels,
            conv_channels=list(architecture.get("conv_channels", [32, 64, 128, 192])),
            dense_units=int(architecture.get("dense_units", 160)),
            dropout=dropout,
            num_classes=num_classes,
            image_size=(int(image_width), int(image_height)),
            pooling=str(architecture.get("pooling", "adaptive")),
            se_reduction=int(architecture.get("se_reduction", 8)),
        )

    if name in {"vit_transformer", "vision_transformer", "tiny_vit"}:
        if VisionTransformerClassifier is None:
            raise RuntimeError("VisionTransformerClassifier is unavailable because torch could not be imported.")
        transformer_config = model_config.get("transformer", {})
        image_width, image_height = config.get("preprocessing", {}).get("image_size", [128, 128])
        return VisionTransformerClassifier(
            input_channels=input_channels,
            image_size=(int(image_width), int(image_height)),
            patch_size=int(transformer_config.get("patch_size", 16)),
            embed_dim=int(transformer_config.get("embed_dim", 128)),
            depth=int(transformer_config.get("depth", 4)),
            num_heads=int(transformer_config.get("num_heads", 4)),
            mlp_ratio=float(transformer_config.get("mlp_ratio", 2.0)),
            dropout=dropout,
            num_classes=num_classes,
        )

    if name in {"hybrid_cnn_transformer", "cnn_transformer_hybrid"}:
        if HybridCNNTransformer is None:
            raise RuntimeError("HybridCNNTransformer is unavailable because torch could not be imported.")
        hybrid_config = model_config.get("hybrid", {})
        image_width, image_height = config.get("preprocessing", {}).get("image_size", [128, 128])
        return HybridCNNTransformer(
            input_channels=input_channels,
            image_size=(int(image_width), int(image_height)),
            conv_channels=list(hybrid_config.get("conv_channels", [32, 64, 128])),
            embed_dim=int(hybrid_config.get("embed_dim", 128)),
            depth=int(hybrid_config.get("depth", 3)),
            num_heads=int(hybrid_config.get("num_heads", 4)),
            mlp_ratio=float(hybrid_config.get("mlp_ratio", 2.0)),
            dropout=dropout,
            num_classes=num_classes,
        )

    torchvision = require_dependency("torchvision", f"building transfer model '{name}'")
    models = torchvision.models
    transfer_config = model_config.get("transfer_learning", {})
    pretrained = bool(transfer_config.get("pretrained", True))
    freeze_backbone = bool(transfer_config.get("freeze_backbone", True))

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model = _adapt_first_conv(model, input_channels)
        in_features = model.fc.in_features
        model.fc = nn_module.Linear(in_features, num_classes)
        head_names = {"fc.weight", "fc.bias"}
    elif name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model = _adapt_first_conv(model, input_channels)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn_module.Linear(in_features, num_classes)
        head_names = {"classifier.1.weight", "classifier.1.bias"}
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model = _adapt_first_conv(model, input_channels)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn_module.Linear(in_features, num_classes)
        head_names = {"classifier.1.weight", "classifier.1.bias"}
    else:
        raise ValueError(f"Unsupported model architecture: {name}")

    if freeze_backbone:
        for parameter_name, parameter in model.named_parameters():
            parameter.requires_grad = parameter_name in head_names
    return model


def count_parameters(model: Any) -> int:
    """Count trainable model parameters."""
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def find_last_conv_layer(model: Any) -> tuple[str, Any]:
    """Return the name and module for the final Conv2d layer."""
    torch_module = require_dependency("torch", "finding a Grad-CAM layer")
    nn_module = torch_module.nn
    fallback_name = None
    fallback_module = None
    last_name = None
    last_module = None
    for name, module in model.named_modules():
        if isinstance(module, nn_module.Conv2d):
            fallback_name = name
            fallback_module = module
            if "shortcut" not in name and tuple(module.kernel_size) != (1, 1):
                last_name = name
                last_module = module
    if last_name is None or last_module is None:
        last_name = fallback_name
        last_module = fallback_module
    if last_name is None or last_module is None:
        raise ValueError("No convolutional layer was found for Grad-CAM.")
    return last_name, last_module


def get_module_by_name(model: Any, layer_name: str) -> Any:
    """Resolve a named model module."""
    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise ValueError(f"Layer '{layer_name}' was not found in the model.")
    return modules[layer_name]


def save_model_metadata(metadata: dict[str, Any], output_path: str | Path) -> Path:
    """Persist model metadata as JSON."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)
    return path
