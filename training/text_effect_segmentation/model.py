"""A compact U-Net that preserves the thin structures of comic lettering."""

from __future__ import annotations

import torch
from torch import nn


def compose_hierarchical_logits(
    foreground_margin: torch.Tensor,
    conditional_logits: torch.Tensor,
) -> torch.Tensor:
    """Compose five-class logits with an exact foreground-margin contract."""
    if foreground_margin.ndim != 4 or foreground_margin.shape[1] != 1:
        raise ValueError("foreground_margin must have shape [B, 1, H, W]")
    if conditional_logits.ndim != 4 or conditional_logits.shape[0] != foreground_margin.shape[0]:
        raise ValueError("conditional_logits must have shape [B, C, H, W]")
    if conditional_logits.shape[-2:] != foreground_margin.shape[-2:]:
        raise ValueError("foreground and conditional logits must share spatial shape")
    normalized = conditional_logits - conditional_logits.amax(dim=1, keepdim=True)
    return torch.cat((torch.zeros_like(foreground_margin), foreground_margin + normalized), dim=1)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.SiLU(inplace=True),
        )


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvNormAct(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.block = ConvNormAct(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((x, skip), dim=1))


class ResizeUp(nn.Module):
    """Decoder block that avoids checkerboard artifacts on narrow rings."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.block = ConvNormAct(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        return self.block(torch.cat((x, skip), dim=1))


class TextEffectsUNet(nn.Module):
    """5-class full-resolution semantic segmentation model.

    Unlike instance YOLO segmentation, all effect rings are predicted in one
    raster.  This avoids a separate instance-mask resizing step destroying
    narrow strokes at normal comic page scale.
    """

    def __init__(self, num_classes: int = 5, width: int = 32, in_channels: int = 3) -> None:
        super().__init__()
        self.config = {"architecture": "compact_unet", "num_classes": num_classes, "width": width, "in_channels": in_channels}
        self.stem = ConvNormAct(in_channels, width)
        self.down1 = Down(width, width * 2)
        self.down2 = Down(width * 2, width * 4)
        self.down3 = Down(width * 4, width * 8)
        self.bottleneck = Down(width * 8, width * 16)
        self.up3 = Up(width * 16, width * 8, width * 8)
        self.up2 = Up(width * 8, width * 4, width * 4)
        self.up1 = Up(width * 4, width * 2, width * 2)
        self.up0 = Up(width * 2, width, width)
        self.head = nn.Conv2d(width, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        x = self.bottleneck(s3)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        x = self.up0(x, s0)
        return self.head(x)


class ResNet34EffectsUNet(nn.Module):
    """ImageNet-initialized encoder with a native-resolution detail skip.

    The stock ResNet stem reduces the image by 4x before its first residual
    stage.  A one- or two-pixel Photoshop outline is easily destroyed there,
    so conv1 runs at stride 1 and is exposed to the final decoder block.  The
    remaining encoder still reaches a 1/16 receptive-field scale.
    """

    def __init__(self, num_classes: int = 5, *, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        encoder = resnet34(weights=weights)
        encoder.conv1.stride = (1, 1)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.up3 = ResizeUp(512, 256, 256)
        self.up2 = ResizeUp(256, 128, 128)
        self.up1 = ResizeUp(128, 64, 64)
        self.up0 = ResizeUp(64, 64, 64)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)
        self.config = {"architecture": "resnet34_unet", "num_classes": num_classes}
        # Callers keep the established [-1, 1] BGR input contract.  Convert to
        # ImageNet RGB normalization inside the model so old and new adapters
        # share exactly the same preprocessing code.
        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x + 1.0) * 0.5
        x = x[:, (2, 1, 0)]  # application BGR -> pretrained RGB
        x = (x - self.imagenet_mean) / self.imagenet_std
        s0 = self.relu(self.bn1(self.conv1(x)))
        s1 = self.layer1(self.maxpool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        x = self.up0(x, s0)
        return self.head(x)


class ConvNeXtTinyForegroundGate(nn.Module):
    """Pretrained global context fused with native-resolution base evidence."""

    def __init__(self, input_channels: int, *, pretrained: bool = False, detail_width: int = 32) -> None:
        super().__init__()
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        encoder = convnext_tiny(weights=weights)
        original_stem = encoder.features[0]
        original_conv = original_stem[0]
        expanded_conv = nn.Conv2d(
            input_channels, original_conv.out_channels,
            kernel_size=original_conv.kernel_size, stride=original_conv.stride,
            padding=original_conv.padding, bias=original_conv.bias is not None,
        )
        nn.init.zeros_(expanded_conv.weight)
        with torch.no_grad():
            expanded_conv.weight[:, :3].copy_(original_conv.weight)
            if expanded_conv.bias is not None and original_conv.bias is not None:
                expanded_conv.bias.copy_(original_conv.bias)
        self.stem = nn.Sequential(expanded_conv, original_stem[1])
        self.stage0, self.down1, self.stage1 = encoder.features[1:4]
        self.down2, self.stage2, self.down3, self.stage3 = encoder.features[4:8]
        self.up2 = ResizeUp(768, 384, 256)
        self.up1 = ResizeUp(256, 192, 128)
        self.up0 = ResizeUp(128, 96, 64)
        self.detail = ConvNormAct(input_channels, detail_width)
        self.fusion = ConvNormAct(64 + detail_width, detail_width)
        self.head = nn.Conv2d(detail_width, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406))[None, :, None, None], persistent=False)
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225))[None, :, None, None], persistent=False)

    def forward(self, gate_input: torch.Tensor) -> torch.Tensor:
        image = (gate_input[:, :3] + 1.0) * 0.5
        image = image[:, (2, 1, 0)]  # application BGR -> pretrained RGB
        image = (image - self.imagenet_mean) / self.imagenet_std
        encoder_input = torch.cat((image, gate_input[:, 3:]), dim=1)
        s0 = self.stage0(self.stem(encoder_input))
        s1 = self.stage1(self.down1(s0))
        s2 = self.stage2(self.down2(s1))
        encoded = self.stage3(self.down3(s2))
        decoded = self.up2(encoded, s2)
        decoded = self.up1(decoded, s1)
        decoded = self.up0(decoded, s0)
        detail = self.detail(gate_input)
        decoded = nn.functional.interpolate(decoded, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.fusion(torch.cat((decoded, detail), dim=1)))


class HierarchicalConvNeXtEffects(nn.Module):
    """One coherent multiscale segmenter with an exact binary margin head."""

    def __init__(
        self,
        num_classes: int = 5,
        *,
        fpn_width: int = 96,
        detail_width: int = 32,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        if num_classes < 3:
            raise ValueError("Hierarchical segmentation requires at least two foreground classes")
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.encoder = convnext_tiny(weights=weights).features
        self.lateral0 = nn.Conv2d(96, fpn_width, kernel_size=1)
        self.lateral1 = nn.Conv2d(192, fpn_width, kernel_size=1)
        self.lateral2 = nn.Conv2d(384, fpn_width, kernel_size=1)
        self.lateral3 = nn.Conv2d(768, fpn_width, kernel_size=1)
        self.fpn_out = nn.Sequential(
            ConvNormAct(fpn_width, fpn_width),
            nn.Conv2d(fpn_width, detail_width, kernel_size=1, bias=False),
        )
        self.detail = ConvNormAct(3, detail_width)
        self.fusion = ConvNormAct(detail_width * 2, detail_width)
        self.foreground_head = nn.Conv2d(detail_width, 1, kernel_size=1)
        self.conditional_head = nn.Conv2d(detail_width, num_classes - 1, kernel_size=1)
        self.config = {
            "architecture": "hierarchical_convnext_fpn",
            "num_classes": num_classes,
            "fpn_width": fpn_width,
            "detail_width": detail_width,
        }
        self.register_buffer(
            "imagenet_mean",
            torch.tensor((0.485, 0.456, 0.406))[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor((0.229, 0.224, 0.225))[None, :, None, None],
            persistent=False,
        )

    @staticmethod
    def _add_upsampled(lateral: torch.Tensor, top_down: torch.Tensor) -> torch.Tensor:
        return lateral + nn.functional.interpolate(
            top_down,
            size=lateral.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image = (x + 1.0) * 0.5
        image = image[:, (2, 1, 0)]  # application BGR -> pretrained RGB
        image = (image - self.imagenet_mean) / self.imagenet_std

        s0 = self.encoder[1](self.encoder[0](image))
        s1 = self.encoder[3](self.encoder[2](s0))
        s2 = self.encoder[5](self.encoder[4](s1))
        s3 = self.encoder[7](self.encoder[6](s2))

        pyramid = self.lateral3(s3)
        pyramid = self._add_upsampled(self.lateral2(s2), pyramid)
        pyramid = self._add_upsampled(self.lateral1(s1), pyramid)
        pyramid = self._add_upsampled(self.lateral0(s0), pyramid)
        pyramid = self.fpn_out(pyramid)
        pyramid = nn.functional.interpolate(
            pyramid,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        detail = self.detail(x)
        features = self.fusion(torch.cat((pyramid, detail), dim=1))
        return compose_hierarchical_logits(
            self.foreground_head(features),
            self.conditional_head(features),
        )


class ResidualRefinedEffectsUNet(nn.Module):
    """A v10-compatible full-resolution residual correction stage.

    The base U-Net supplies its already strong masks.  The refiner sees the
    source pixels, base probabilities and a wider dilated context, then only
    predicts a logit correction.  Its final layer is zero-initialized, making
    the initial network exactly equivalent to the supplied base checkpoint.
    """

    def __init__(self, num_classes: int = 5, *, base_width: int = 16, refine_width: int = 32) -> None:
        super().__init__()
        self.base = TextEffectsUNet(num_classes=num_classes, width=base_width)
        in_channels = 3 + num_classes
        self.detail = ConvNormAct(in_channels, refine_width)
        self.context = nn.Sequential(
            nn.Conv2d(refine_width, refine_width, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(min(8, refine_width), refine_width),
            nn.SiLU(inplace=True),
            nn.Conv2d(refine_width, refine_width, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(min(8, refine_width), refine_width),
            nn.SiLU(inplace=True),
            nn.Conv2d(refine_width, refine_width, 3, padding=8, dilation=8, bias=False),
            nn.GroupNorm(min(8, refine_width), refine_width),
            nn.SiLU(inplace=True),
        )
        self.residual_head = nn.Conv2d(refine_width, num_classes, kernel_size=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        self.config = {
            "architecture": "residual_refined_unet",
            "num_classes": num_classes,
            "base_width": base_width,
            "refine_width": refine_width,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_logits = self.base(x)
        features = self.detail(torch.cat((x, torch.softmax(base_logits, dim=1)), dim=1))
        correction = self.residual_head(self.context(features) + features)
        return base_logits + correction


class ForegroundGatedEffectsUNet(nn.Module):
    """Decouple foreground detection from conditional effect classification.

    The base network keeps deciding *which* visible surface a foreground
    pixel belongs to.  A scalar full-resolution head independently corrects
    the foreground-vs-background log odds.  With its zero-initialized output,
    argmax labels are exactly equal to the supplied base model.
    """

    def __init__(
        self,
        base_config: dict,
        *,
        num_classes: int = 5,
        gate_width: int = 32,
        gate_kind: str = "local",
        pretrained_gate: bool = False,
    ) -> None:
        super().__init__()
        self.base = build_text_effects_model(base_config)
        self.gate_kind = gate_kind
        if gate_kind == "local":
            self.gate_detail = ConvNormAct(3 + num_classes, gate_width)
            self.gate_context = nn.Sequential(
                nn.Conv2d(gate_width, gate_width, 3, padding=2, dilation=2, bias=False),
                nn.GroupNorm(min(8, gate_width), gate_width), nn.SiLU(inplace=True),
                nn.Conv2d(gate_width, gate_width, 3, padding=4, dilation=4, bias=False),
                nn.GroupNorm(min(8, gate_width), gate_width), nn.SiLU(inplace=True),
                nn.Conv2d(gate_width, gate_width, 3, padding=8, dilation=8, bias=False),
                nn.GroupNorm(min(8, gate_width), gate_width), nn.SiLU(inplace=True),
            )
            self.gate_head = nn.Conv2d(gate_width, 1, kernel_size=1)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
        elif gate_kind == "unet":
            self.gate_unet = TextEffectsUNet(num_classes=1, width=gate_width, in_channels=3 + num_classes)
            nn.init.zeros_(self.gate_unet.head.weight)
            nn.init.zeros_(self.gate_unet.head.bias)
        elif gate_kind == "resnet34":
            self.gate_resnet = ResNet34EffectsUNet(num_classes=1, pretrained=pretrained_gate)
            nn.init.zeros_(self.gate_resnet.head.weight)
            nn.init.zeros_(self.gate_resnet.head.bias)
        elif gate_kind == "convnext_tiny":
            self.gate_convnext = ConvNeXtTinyForegroundGate(
                input_channels=3 + num_classes,
                pretrained=pretrained_gate,
                detail_width=gate_width,
            )
        else:
            raise ValueError(f"Unknown foreground gate kind: {gate_kind}")
        self.config = {
            "architecture": "foreground_gated_unet", "num_classes": num_classes,
            "base_config": dict(base_config), "gate_width": gate_width, "gate_kind": gate_kind,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_logits = self.base(x)
        base_probabilities = torch.softmax(base_logits, dim=1)
        base_odds = torch.logsumexp(base_logits[:, 1:], dim=1, keepdim=True) - base_logits[:, :1]
        gate_input = torch.cat((x, base_probabilities), dim=1)
        if self.gate_kind == "local":
            gate_features = self.gate_detail(gate_input)
            correction = self.gate_head(self.gate_context(gate_features) + gate_features)
        elif self.gate_kind == "unet":
            correction = self.gate_unet(gate_input)
        elif self.gate_kind == "resnet34":
            correction = self.gate_resnet(x)
        else:
            correction = self.gate_convnext(gate_input)
        corrected_odds = base_odds + correction
        conditional_foreground = torch.log_softmax(base_logits[:, 1:], dim=1)
        # logsumexp(foreground) - background is exactly corrected_odds.
        return torch.cat((torch.zeros_like(corrected_odds), conditional_foreground + corrected_odds), dim=1)

class ConditionalEffectsRefiner(nn.Module):
    """Refine effect classes while preserving the deployed foreground mask.

    The binary decision used by deployment is ``max(foreground logits) >
    background logit``.  Merely preserving foreground log-sum-exp is not
    enough: redistributing conditional probabilities can move their maximum
    and therefore change the union mask.  This wrapper stores the base
    max-margin and normalizes refined conditional logits so their maximum is
    exactly zero.  Consequently every foreground/background argmax decision
    (and its margin) is mathematically identical to the supplied base model.
    """

    def __init__(
        self,
        base_config: dict,
        *,
        num_classes: int = 5,
        refine_width: int = 16,
        refine_kind: str = "unet",
    ) -> None:
        super().__init__()
        if num_classes < 3:
            raise ValueError("Conditional effect refinement requires at least two foreground classes")
        self.base = build_text_effects_model(base_config)
        self.refine_kind = refine_kind
        input_channels = 3 + num_classes
        foreground_classes = num_classes - 1
        if refine_kind == "unet":
            self.effect_unet = TextEffectsUNet(
                num_classes=foreground_classes,
                width=refine_width,
                in_channels=input_channels,
            )
            nn.init.zeros_(self.effect_unet.head.weight)
            nn.init.zeros_(self.effect_unet.head.bias)
        elif refine_kind == "local":
            self.effect_detail = ConvNormAct(input_channels, refine_width)
            self.effect_context = nn.Sequential(
                nn.Conv2d(refine_width, refine_width, 3, padding=2, dilation=2, bias=False),
                nn.GroupNorm(min(8, refine_width), refine_width), nn.SiLU(inplace=True),
                nn.Conv2d(refine_width, refine_width, 3, padding=4, dilation=4, bias=False),
                nn.GroupNorm(min(8, refine_width), refine_width), nn.SiLU(inplace=True),
                nn.Conv2d(refine_width, refine_width, 3, padding=8, dilation=8, bias=False),
                nn.GroupNorm(min(8, refine_width), refine_width), nn.SiLU(inplace=True),
            )
            self.effect_head = nn.Conv2d(refine_width, foreground_classes, kernel_size=1)
            nn.init.zeros_(self.effect_head.weight)
            nn.init.zeros_(self.effect_head.bias)
        else:
            raise ValueError(f"Unknown conditional refiner kind: {refine_kind}")
        self.config = {
            "architecture": "conditional_effects_refiner",
            "num_classes": num_classes,
            "base_config": dict(base_config),
            "refine_width": refine_width,
            "refine_kind": refine_kind,
        }

    def _refine(self, x: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        base_probabilities = torch.softmax(base_logits, dim=1)
        refinement_input = torch.cat((x, base_probabilities), dim=1)
        if self.refine_kind == "unet":
            correction = self.effect_unet(refinement_input)
        else:
            features = self.effect_detail(refinement_input)
            correction = self.effect_head(self.effect_context(features) + features)
        refined_foreground = base_logits[:, 1:] + correction
        refined_foreground = refined_foreground - refined_foreground.amax(dim=1, keepdim=True)
        base_margin = base_logits[:, 1:].amax(dim=1, keepdim=True) - base_logits[:, :1]
        return torch.cat((torch.zeros_like(base_margin), refined_foreground + base_margin), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._refine(x, self.base(x))

    def forward_with_base(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return refined and frozen-base logits for invariant tiled fusion."""
        base_logits = self.base(x)
        return self._refine(x, base_logits), base_logits


def build_text_effects_model(config: dict, *, pretrained: bool = False) -> nn.Module:
    """Build new architectures while keeping legacy checkpoints loadable."""
    architecture = str(config.get("architecture", "compact_unet"))
    if architecture == "compact_unet":
        return TextEffectsUNet(
            num_classes=int(config.get("num_classes", 5)),
            width=int(config.get("width", 32)),
            in_channels=int(config.get("in_channels", 3)),
        )
    if architecture == "resnet34_unet":
        return ResNet34EffectsUNet(num_classes=int(config.get("num_classes", 5)), pretrained=pretrained)
    if architecture == "hierarchical_convnext_fpn":
        return HierarchicalConvNeXtEffects(
            num_classes=int(config.get("num_classes", 5)),
            fpn_width=int(config.get("fpn_width", 96)),
            detail_width=int(config.get("detail_width", 32)),
            pretrained=pretrained,
        )
    if architecture == "residual_refined_unet":
        return ResidualRefinedEffectsUNet(
            num_classes=int(config.get("num_classes", 5)),
            base_width=int(config.get("base_width", 16)),
            refine_width=int(config.get("refine_width", 32)),
        )
    if architecture == "foreground_gated_unet":
        return ForegroundGatedEffectsUNet(
            base_config=dict(config["base_config"]),
            num_classes=int(config.get("num_classes", 5)),
            gate_width=int(config.get("gate_width", 32)),
            gate_kind=str(config.get("gate_kind", "local")),
            pretrained_gate=pretrained,
        )
    if architecture == "conditional_effects_refiner":
        return ConditionalEffectsRefiner(
            base_config=dict(config["base_config"]),
            num_classes=int(config.get("num_classes", 5)),
            refine_width=int(config.get("refine_width", 16)),
            refine_kind=str(config.get("refine_kind", "unet")),
        )
    raise ValueError(f"Unknown text-effects architecture: {architecture}")
