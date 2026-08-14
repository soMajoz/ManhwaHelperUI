"""Train the text-effect segmentation network on generated raster labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .labels import IGNORE, NUM_CLASSES
from .infer import predict as tiled_predict
from .model import build_text_effects_model

IGNORE_INDEX = IGNORE


def fit_training_tile(image: np.ndarray, mask: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit a PSD crop into an inference-sized tile without enlarging it.

    Inference pads a crop smaller than the model tile and never stretches it.
    Keeping the same native pixel scale is particularly important for narrow
    stroke rings.  Pixels introduced only for batching are ignored by both
    the loss and metrics.
    """
    if not side:
        return image, mask
    height, width = image.shape[:2]
    scale = min(1.0, side / max(height, width))
    resized_height = max(1, round(height * scale))
    resized_width = max(1, round(width * scale))
    if (resized_height, resized_width) != (height, width):
        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)
    bottom, right = side - resized_height, side - resized_width
    if bottom or right:
        border = cv2.BORDER_REFLECT_101 if min(resized_height, resized_width) > 1 else cv2.BORDER_REPLICATE
        image = cv2.copyMakeBorder(image, 0, bottom, 0, right, border)
        mask = cv2.copyMakeBorder(mask, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=IGNORE_INDEX)
    return image, mask


def fit_native_random_tile(image: np.ndarray, mask: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Crop an oversized PSD sample at inference scale instead of shrinking it.

    Forty-three percent of the exact dataset's supervised pixels live in
    crops larger than 768 px.  Shrinking those crops for training while tiled
    inference keeps their native scale teaches the boundary head the wrong
    glyph/effect widths.  A random supervised pixel anchors each native crop;
    positive samples strongly prefer foreground anchors, while trusted
    negatives sample their known-clean region.
    """
    if not side:
        return image, mask
    height, width = image.shape[:2]
    if height <= side and width <= side:
        return fit_training_tile(image, mask, side)

    valid = mask != IGNORE_INDEX
    foreground = (mask > 0) & valid
    anchor_mask = foreground if np.any(foreground) and random.random() < 0.9 else valid
    anchor_y, anchor_x = height // 2, width // 2
    if np.any(anchor_mask):
        ys, xs = np.nonzero(anchor_mask)
        anchor_index = random.randrange(len(ys))
        anchor_y, anchor_x = int(ys[anchor_index]), int(xs[anchor_index])

    crop_height, crop_width = min(side, height), min(side, width)
    minimum_y, maximum_y = max(0, anchor_y - crop_height + 1), min(anchor_y, height - crop_height)
    minimum_x, maximum_x = max(0, anchor_x - crop_width + 1), min(anchor_x, width - crop_width)
    top = random.randint(minimum_y, maximum_y) if maximum_y >= minimum_y else max(0, min(anchor_y, height - crop_height))
    left = random.randint(minimum_x, maximum_x) if maximum_x >= minimum_x else max(0, min(anchor_x, width - crop_width))
    image = image[top:top + crop_height, left:left + crop_width]
    mask = mask[top:top + crop_height, left:left + crop_width]
    return fit_training_tile(image, mask, side)


def scale_exact_foreground_delta(
    image: np.ndarray,
    background: np.ndarray,
    factor: float,
) -> np.ndarray:
    """Scale only the rasterized Photoshop layer over its exact background.

    The PSD export keeps a render made before the target text layer is shown.
    Scaling ``full - background`` therefore changes text, strokes and glow
    together while leaving the underlying manga artwork bit-exact.  This is a
    safer opacity/contrast augmentation than recolouring pixels selected by a
    hard label mask: antialiased and translucent effect pixels remain soft.
    """
    if image.shape != background.shape:
        raise ValueError("Exact foreground background must match the rendered image shape")
    mixed = background.astype(np.float32) + float(factor) * (
        image.astype(np.float32) - background.astype(np.float32)
    )
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def remove_invisible_scaled_labels(
    image: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    factor: float,
    threshold: float = 10.0,
) -> np.ndarray:
    """Drop labels whose scaled Photoshop delta is no longer visible.

    Exact PSD support is originally defined by a per-pixel colour delta above
    ten.  Opacity augmentation can move a formerly visible antialiased/glow
    pixel below that physical threshold, so retaining its label would create
    synthetic false supervision.
    """
    strength = np.max(
        np.abs(image.astype(np.float32) - background.astype(np.float32)),
        axis=2,
    ) * float(factor)
    adjusted = mask.copy()
    foreground = (adjusted > 0) & (adjusted != IGNORE_INDEX)
    adjusted[foreground & (strength <= threshold)] = 0
    return adjusted


class EffectsDataset(Dataset):
    def __init__(
        self,
        root: Path,
        ids: list[str],
        augment: bool,
        train_side: int,
        *,
        brightness_probability: float = 0.5,
        blur_probability: float = 0.2,
        oversize_mode: str = "downscale",
        foreground_delta_probability: float = 0.0,
        foreground_delta_min: float = 0.55,
        foreground_delta_max: float = 1.0,
    ) -> None:
        self.root, self.ids, self.augment, self.train_side = root, ids, augment, train_side
        self.brightness_probability = brightness_probability
        self.blur_probability = blur_probability
        self.oversize_mode = oversize_mode
        self.foreground_delta_probability = foreground_delta_probability
        self.foreground_delta_min = foreground_delta_min
        self.foreground_delta_max = foreground_delta_max
        self.background_by_id: dict[str, Path] = {}
        manifest_path = root / "manifest.json"
        if foreground_delta_probability and manifest_path.exists():
            rows = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in rows:
                sample = row.get("sample")
                if not sample:
                    continue
                sample_path = Path(str(sample))
                if not sample_path.is_absolute():
                    sample_path = Path.cwd() / sample_path
                background_path = sample_path / "render" / "background.png"
                if background_path.exists():
                    self.background_by_id[str(row.get("id"))] = background_path

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        stem = self.ids[index]
        image = cv2.imread(str(self.root / "images" / f"{stem}.png"), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.root / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(stem)
        # ``getattr`` also keeps already-spawned persistent workers compatible
        # when this optional augmentation is introduced during an experiment.
        foreground_delta_probability = getattr(self, "foreground_delta_probability", 0.0)
        if self.augment and random.random() < foreground_delta_probability:
            background_path = getattr(self, "background_by_id", {}).get(stem)
            if background_path is not None:
                background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
                if background is not None and background.shape == image.shape:
                    factor = random.uniform(
                        getattr(self, "foreground_delta_min", 0.55),
                        getattr(self, "foreground_delta_max", 1.0),
                    )
                    mask = remove_invisible_scaled_labels(image, background, mask, factor)
                    image = scale_exact_foreground_delta(
                        image,
                        background,
                        factor,
                    )
        image, mask = (
            fit_native_random_tile(image, mask, self.train_side)
            if self.augment and self.oversize_mode == "native_crop"
            else fit_training_tile(image, mask, self.train_side)
        )
        if self.augment:
            if random.random() < 0.5:
                image, mask = cv2.flip(image, 1), cv2.flip(mask, 1)
            if random.random() < self.brightness_probability:
                image = cv2.convertScaleAbs(image, alpha=random.uniform(0.75, 1.25), beta=random.randint(-24, 24))
            if random.random() < self.blur_probability:
                image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.1, 1.2))
        # The generated imagery is BGR, matching OpenCV application images.
        image_t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255.0)
        image_t = (image_t - 0.5) / 0.5
        return image_t, torch.from_numpy(np.ascontiguousarray(mask)).long()


def binary_lovasz_hinge(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Lovasz hinge surrogate for binary intersection-over-union."""
    losses = []
    for sample_logits, sample_target, sample_valid in zip(logits, target, valid):
        sample_logits = sample_logits[sample_valid].float()
        sample_target = sample_target[sample_valid].float()
        if not sample_logits.numel():
            continue
        signs = 2.0 * sample_target - 1.0
        errors = 1.0 - sample_logits * signs
        errors_sorted, permutation = torch.sort(errors, descending=True)
        truth_sorted = sample_target[permutation]
        foreground = truth_sorted.sum()
        intersection = foreground - truth_sorted.cumsum(0)
        union = foreground + (1.0 - truth_sorted).cumsum(0)
        gradient = 1.0 - intersection / union.clamp_min(1.0)
        if gradient.numel() > 1:
            gradient = torch.cat((gradient[:1], gradient[1:] - gradient[:-1]))
        losses.append(torch.dot(torch.relu(errors_sorted), gradient))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


class CrossEntropyDiceLoss(nn.Module):
    """Balances common text pixels with the much thinner effect rings."""

    def __init__(
        self,
        weights: torch.Tensor,
        dice_weight: float = 0.35,
        binary_weight: float = 0.0,
        binary_kind: str = "bce_dice",
        binary_logit_kind: str = "union",
        binary_dice_reduction: str = "batch",
    ) -> None:
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.015, ignore_index=IGNORE_INDEX)
        self.dice_weight = dice_weight
        self.binary_weight = binary_weight
        self.binary_kind = binary_kind
        self.binary_logit_kind = binary_logit_kind
        self.binary_dice_reduction = binary_dice_reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.cross_entropy(logits, target)
        probabilities = torch.softmax(logits, dim=1)
        valid = (target != IGNORE_INDEX).unsqueeze(1)
        safe_target = target.masked_fill(~valid.squeeze(1), 0)
        target_1h = torch.nn.functional.one_hot(safe_target, NUM_CLASSES).permute(0, 3, 1, 2).float()
        target_1h = target_1h * valid
        valid_probabilities = probabilities * valid
        intersection = (valid_probabilities * target_1h).sum(dim=(0, 2, 3))
        denominator = (valid_probabilities + target_1h).sum(dim=(0, 2, 3))
        # Background is deliberately excluded; it otherwise hides bad halos.
        dice = (2.0 * intersection[1:] + 1.0) / (denominator[1:] + 1.0)
        multiclass = (1.0 - self.dice_weight) * ce + self.dice_weight * (1.0 - dice.mean())
        if not self.binary_weight:
            return multiclass
        if self.binary_logit_kind == "union":
            foreground_logit = torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]
        elif self.binary_logit_kind == "argmax_margin":
            # Deployment labels a pixel foreground only when one foreground
            # class beats background.  Optimizing the sum of all foreground
            # probabilities is a different decision rule and was a material
            # train/inference mismatch for the four conditional classes.
            foreground_logit = logits[:, 1:].amax(dim=1) - logits[:, 0]
        else:
            raise ValueError(f"Unknown binary logit kind: {self.binary_logit_kind}")
        foreground_target = (target > 0).float()
        valid_binary = target != IGNORE_INDEX
        binary_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            foreground_logit[valid_binary], foreground_target[valid_binary]
        )
        if self.binary_kind == "bce_lovasz":
            lovasz = binary_lovasz_hinge(foreground_logit, foreground_target, valid_binary)
            binary = 0.25 * binary_bce + 0.75 * lovasz
        elif self.binary_kind == "bce_dice":
            foreground_probability = torch.sigmoid(foreground_logit) * valid_binary
            foreground_truth = foreground_target * valid_binary
            if self.binary_dice_reduction == "sample":
                binary_intersection = (foreground_probability * foreground_truth).sum(dim=(1, 2))
                binary_denominator = foreground_probability.sum(dim=(1, 2)) + foreground_truth.sum(dim=(1, 2))
                binary_dice_loss = (
                    1.0 - (2.0 * binary_intersection + 1.0) / (binary_denominator + 1.0)
                ).mean()
            elif self.binary_dice_reduction == "batch":
                binary_intersection = (foreground_probability * foreground_truth).sum()
                binary_denominator = foreground_probability.sum() + foreground_truth.sum()
                binary_dice_loss = 1.0 - (2.0 * binary_intersection + 1.0) / (binary_denominator + 1.0)
            else:
                raise ValueError(f"Unknown binary Dice reduction: {self.binary_dice_reduction}")
            binary = 0.5 * binary_bce + 0.5 * binary_dice_loss
        else:
            raise ValueError(f"Unknown binary loss kind: {self.binary_kind}")
        return (1.0 - self.binary_weight) * multiclass + self.binary_weight * binary


def class_weights(root: Path, ids: list[str]) -> torch.Tensor:
    counts = np.ones(NUM_CLASSES, dtype=np.float64)
    for stem in ids:
        mask = cv2.imread(str(root / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        counts += np.bincount(mask.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
    # Background needs to be downweighted but rings cannot dominate training.
    weights = np.sqrt(counts.sum() / counts)
    weights /= weights.mean()
    weights[0] *= 0.35
    return torch.tensor(weights, dtype=torch.float32)


def page_balanced_weights(root: Path, ids: list[str], power: float = 1.0) -> torch.Tensor:
    """Temper page-frequency skew; power=1 is fully balanced, .5 is softer."""
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    page_by_id = {str(row.get("id")): str(row.get("psd", row.get("id"))) for row in rows}
    counts: dict[str, int] = {}
    for sample_id in ids:
        page = page_by_id.get(sample_id, sample_id)
        counts[page] = counts.get(page, 0) + 1
    return torch.tensor([1.0 / counts[page_by_id.get(sample_id, sample_id)] ** power for sample_id in ids], dtype=torch.double)


def variant_boost_weights(root: Path, ids: list[str], plain_boost: float) -> torch.Tensor:
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    variant_by_id = {str(row.get("id")): str(row.get("variant", "")) for row in rows}
    return torch.tensor([
        plain_boost if variant_by_id.get(sample_id, "").startswith("plain_") else 1.0
        for sample_id in ids
    ], dtype=torch.double)


def hard_example_weights(ids: list[str], scores_path: Path, hard_boost: float) -> torch.Tensor:
    """Weight samples by measured argmax error without touching holdout data.

    Positive examples use one minus IoU.  All-background samples use a scaled
    false-positive rate, since their mathematically empty IoU would otherwise
    make every clean negative look maximally difficult.  A base weight of one
    keeps easy examples represented and prevents catastrophic specialization.
    """
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    rows = {str(row["id"]): row for row in payload.get("rows", [])}
    missing = [sample_id for sample_id in ids if sample_id not in rows]
    if missing:
        raise ValueError(f"Hard-score file is missing {len(missing)} training samples, e.g. {missing[0]}")
    weights = []
    for sample_id in ids:
        row = rows[sample_id]
        if int(row.get("actual", 0)) > 0:
            difficulty = 1.0 - float(row.get("iou", 0.0))
        else:
            supervised = max(1, int(row.get("supervised", 0)))
            difficulty = min(1.0, 20.0 * int(row.get("false_positive", 0)) / supervised)
        weights.append(1.0 + hard_boost * max(0.0, min(1.0, difficulty)))
    return torch.tensor(weights, dtype=torch.double)


def mean_iou(logits: torch.Tensor, target: torch.Tensor) -> float:
    prediction = logits.argmax(dim=1)
    scores = []
    valid = target != IGNORE_INDEX
    for class_id in range(1, NUM_CLASSES):
        predicted = (prediction == class_id) & valid
        actual = (target == class_id) & valid
        union = (predicted | actual).sum().item()
        if union:
            scores.append((predicted & actual).sum().item() / union)
    return float(np.mean(scores)) if scores else 0.0


def choose_validation_groups(groups: list[list[str]], target: int, seed: int) -> list[list[str]]:
    """Pick page/layer groups close to a sample target without leaking groups.

    A page can contain hundreds of augmented samples.  The previous "keep
    adding until target" scheme could therefore turn a nominal 10% validation
    split into 40%+ of the whole dataset.  We keep complete groups but only
    accept a group when it moves the selected count closer to the target; an
    oversized group is retained for training when smaller held-out pages can
    form a representative validation set.
    """
    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    selected: list[list[str]] = []
    selected_count = 0
    for group in ordered:
        if selected_count >= target:
            break
        current_error = abs(target - selected_count)
        candidate_error = abs(target - (selected_count + len(group)))
        if candidate_error <= current_error:
            selected.append(group)
            selected_count += len(group)
    if not selected and ordered:
        # A dataset made solely of large groups still needs one held-out page.
        selected.append(min(ordered, key=lambda group: (abs(target - len(group)), len(group))))
    return selected


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> tuple[float, float, float]:
    model.eval()
    total_loss, total = 0.0, 0
    intersection = np.zeros(NUM_CLASSES, dtype=np.int64)
    union = np.zeros(NUM_CLASSES, dtype=np.int64)
    binary_intersection = 0
    binary_union = 0
    with torch.inference_mode():
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            logits = model(image)
            batch = image.shape[0]
            total_loss += criterion(logits, target).item() * batch
            prediction = logits.argmax(dim=1)
            valid = target != IGNORE_INDEX
            predicted_foreground = (prediction > 0) & valid
            actual_foreground = (target > 0) & valid
            binary_intersection += (predicted_foreground & actual_foreground).sum().item()
            binary_union += (predicted_foreground | actual_foreground).sum().item()
            for class_id in range(1, NUM_CLASSES):
                predicted = (prediction == class_id) & valid
                actual = (target == class_id) & valid
                intersection[class_id] += (predicted & actual).sum().item()
                union[class_id] += (predicted | actual).sum().item()
            total += batch
    scores = [intersection[class_id] / union[class_id] for class_id in range(1, NUM_CLASSES) if union[class_id]]
    return total_loss / max(total, 1), float(np.mean(scores)) if scores else 0.0, binary_intersection / max(binary_union, 1)


def evaluate_tiled(
    model: nn.Module,
    root: Path,
    ids: list[str],
    device: torch.device,
    *,
    tile: int,
    overlap: int,
) -> tuple[float, float]:
    """Evaluate with the exact native-scale tiled deployment path."""
    model.eval()
    intersection = np.zeros(NUM_CLASSES, dtype=np.int64)
    union = np.zeros(NUM_CLASSES, dtype=np.int64)
    binary_intersection = binary_union = 0
    for sample_id in ids:
        image = cv2.imread(str(root / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = cv2.imread(str(root / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or target is None:
            raise FileNotFoundError(sample_id)
        prediction, _ = tiled_predict(image, model, tile=tile, overlap=overlap, device=device)
        valid = target != IGNORE_INDEX
        predicted_foreground = (prediction > 0) & valid
        actual_foreground = (target > 0) & valid
        binary_intersection += int(np.count_nonzero(predicted_foreground & actual_foreground))
        binary_union += int(np.count_nonzero(predicted_foreground | actual_foreground))
        for class_id in range(1, NUM_CLASSES):
            predicted = (prediction == class_id) & valid
            actual = (target == class_id) & valid
            intersection[class_id] += int(np.count_nonzero(predicted & actual))
            union[class_id] += int(np.count_nonzero(predicted | actual))
    scores = [intersection[class_id] / union[class_id] for class_id in range(1, NUM_CLASSES) if union[class_id]]
    return float(np.mean(scores)) if scores else 0.0, binary_intersection / max(binary_union, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--architecture", choices=("compact_unet", "resnet34_unet", "residual_refined_unet", "foreground_gated_unet", "conditional_effects_refiner"), default="compact_unet")
    parser.add_argument("--base-checkpoint", type=Path, default=None, help="Initialize the base branch of residual_refined_unet.")
    parser.add_argument("--refine-width", type=int, default=32)
    parser.add_argument("--gate-width", type=int, default=32)
    parser.add_argument("--gate-kind", choices=("local", "unet", "resnet34", "convnext_tiny"), default="local")
    parser.add_argument("--effect-kind", choices=("local", "unet"), default="unet")
    parser.add_argument("--freeze-base", action="store_true", help="Freeze residual_refined_unet.base to prevent catastrophic forgetting.")
    parser.add_argument("--binary-loss-weight", type=float, default=0.0, help="Directly optimize the union of all foreground classes.")
    parser.add_argument("--binary-loss-kind", choices=("bce_dice", "bce_lovasz"), default="bce_dice")
    parser.add_argument("--binary-logit-kind", choices=("union", "argmax_margin"), default="union")
    parser.add_argument("--binary-dice-reduction", choices=("batch", "sample"), default="batch")
    parser.add_argument("--selection-metric", choices=("mean_iou", "binary_iou"), default="mean_iou")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True, help="Use ImageNet encoder weights for a new pretrained architecture.")
    parser.add_argument("--train-side", type=int, default=256, help="Training crop resolution; inference remains full-resolution.")
    parser.add_argument("--brightness-prob", type=float, default=0.5)
    parser.add_argument("--blur-prob", type=float, default=0.2, help="Use zero for exact Photoshop boundary training.")
    parser.add_argument("--oversize-mode", choices=("downscale", "native_crop"), default="downscale")
    parser.add_argument("--foreground-delta-prob", type=float, default=0.0, help="Scale the exact rasterized PSD text/effect delta over its saved clean background.")
    parser.add_argument("--foreground-delta-min", type=float, default=0.55)
    parser.add_argument("--foreground-delta-max", type=float, default=1.0)
    parser.add_argument("--tiled-validation", action="store_true", help="Select checkpoints with native-scale tiled validation metrics.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to fine-tune.")
    parser.add_argument("--group-manifest", type=Path, default=None, help="Manifest that keeps language/style variants of one PSD layer together.")
    parser.add_argument("--holdout-pages-json", type=Path, default=None, help="JSON list of source PSD/PSB paths to reserve for validation.")
    parser.add_argument("--group-by", choices=("layer", "page"), default="layer", help="Hold out whole layers (default) or complete PSD/PSB pages.")
    parser.add_argument("--sampling", choices=("shuffle", "page_balanced", "page_sqrt", "plain_boost", "hard"), default="shuffle")
    parser.add_argument("--plain-boost", type=float, default=3.0)
    parser.add_argument("--hard-scores", type=Path, default=None, help="Training-only score JSON from score_hard_examples.")
    parser.add_argument("--hard-boost", type=float, default=4.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    ids = sorted(path.stem for path in (args.data / "images").glob("*.png"))
    if len(ids) < 20:
        raise RuntimeError("Dataset must contain at least 20 samples.")
    manifest_path = args.group_manifest or (args.data / "manifest.json")
    if manifest_path.exists():
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
        row_by_id = {str(row.get("id")): row for row in rows}
        groups: dict[tuple[str, str], list[str]] = {}
        for sample_id in ids:
            row = row_by_id.get(sample_id, {})
            page = str(row.get("psd", sample_id))
            key = (page, "__page__" if args.group_by == "page" else str(row.get("layer_id", sample_id)))
            groups.setdefault(key, []).append(sample_id)
        group_items = list(groups.values())
        if args.holdout_pages_json:
            holdout_pages = {str(page) for page in json.loads(args.holdout_pages_json.read_text(encoding="utf-8"))}
            val_groups = [group for key, group in groups.items() if key[0] in holdout_pages]
            if not val_groups:
                raise RuntimeError("--holdout-pages-json did not match any dataset pages")
        else:
            wanted = max(1, round(len(ids) * 0.1))
            val_groups = choose_validation_groups(group_items, wanted, args.seed)
        val_set = {sample_id for group in val_groups for sample_id in group}
        val_ids = [sample_id for sample_id in ids if sample_id in val_set]
        train_ids = [sample_id for sample_id in ids if sample_id not in val_set]
    else:
        rng = random.Random(args.seed)
        rng.shuffle(ids); split = max(1, round(len(ids) * 0.1)); train_ids, val_ids = ids[split:], ids[:split]
    print(json.dumps({"train_samples": len(train_ids), "validation_samples": len(val_ids), "group_by": args.group_by}), flush=True)
    device = torch.device(args.device)
    for probability_name, probability in (
        ("--brightness-prob", args.brightness_prob),
        ("--blur-prob", args.blur_prob),
        ("--foreground-delta-prob", args.foreground_delta_prob),
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{probability_name} must satisfy 0 <= probability <= 1")
    if not 0.0 <= args.foreground_delta_min <= args.foreground_delta_max:
        raise ValueError("foreground delta range must satisfy 0 <= min <= max")
    train_dataset = EffectsDataset(
        args.data, train_ids, augment=True, train_side=args.train_side,
        brightness_probability=args.brightness_prob, blur_probability=args.blur_prob,
        oversize_mode=args.oversize_mode,
        foreground_delta_probability=args.foreground_delta_prob,
        foreground_delta_min=args.foreground_delta_min,
        foreground_delta_max=args.foreground_delta_max,
    )
    sampler = None
    if args.sampling != "shuffle":
        generator = torch.Generator().manual_seed(args.seed)
        if args.sampling == "plain_boost":
            sampling_weights = variant_boost_weights(args.data, train_ids, args.plain_boost)
        elif args.sampling == "hard":
            if args.hard_scores is None:
                raise ValueError("--hard-scores is required for --sampling hard")
            sampling_weights = hard_example_weights(train_ids, args.hard_scores, args.hard_boost)
        else:
            sampling_weights = page_balanced_weights(args.data, train_ids, power=1.0 if args.sampling == "page_balanced" else 0.5)
        sampler = WeightedRandomSampler(
            sampling_weights, num_samples=len(train_ids),
            replacement=True, generator=generator,
        )
    train_loader = DataLoader(
        train_dataset, args.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(EffectsDataset(args.data, val_ids, augment=False, train_side=args.train_side), args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    if args.resume:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        model = build_text_effects_model(payload["config"])
    else:
        config = {"architecture": args.architecture, "num_classes": NUM_CLASSES}
        if args.architecture == "compact_unet":
            config["width"] = args.width
        elif args.architecture == "residual_refined_unet":
            config.update({"base_width": args.width, "refine_width": args.refine_width})
        elif args.architecture == "foreground_gated_unet":
            if args.base_checkpoint is None:
                raise ValueError("--base-checkpoint is required for foreground_gated_unet")
            base_payload = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
            config.update({"base_config": dict(base_payload["config"]), "gate_width": args.gate_width, "gate_kind": args.gate_kind})
        elif args.architecture == "conditional_effects_refiner":
            if args.base_checkpoint is None:
                raise ValueError("--base-checkpoint is required for conditional_effects_refiner")
            base_payload = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
            config.update({
                "base_config": dict(base_payload["config"]),
                "refine_width": args.refine_width,
                "refine_kind": args.effect_kind,
            })
        model = build_text_effects_model(config, pretrained=args.pretrained)
        if args.architecture == "residual_refined_unet":
            if args.base_checkpoint is None:
                raise ValueError("--base-checkpoint is required for residual_refined_unet")
            base_payload = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
            base_config = base_payload.get("config", {})
            if str(base_config.get("architecture", "compact_unet")) != "compact_unet":
                raise ValueError("The residual base checkpoint must use compact_unet")
            if int(base_config.get("width", args.width)) != args.width:
                raise ValueError(f"--width must match base checkpoint width {base_config.get('width')}")
            model.base.load_state_dict(base_payload["model"])
        elif args.architecture == "foreground_gated_unet":
            model.base.load_state_dict(base_payload["model"])
        elif args.architecture == "conditional_effects_refiner":
            model.base.load_state_dict(base_payload["model"])
    model = model.to(device)
    if args.resume:
        model.load_state_dict(payload["model"])
    if args.freeze_base:
        if not hasattr(model, "base"):
            raise ValueError("--freeze-base requires a model with a base branch")
        for parameter in model.base.parameters():
            parameter.requires_grad_(False)
    if not 0.0 <= args.binary_loss_weight < 1.0:
        raise ValueError("--binary-loss-weight must satisfy 0 <= weight < 1")
    criterion = CrossEntropyDiceLoss(
        class_weights(args.data, train_ids).to(device),
        binary_weight=args.binary_loss_weight,
        binary_kind=args.binary_loss_kind,
        binary_logit_kind=args.binary_logit_kind,
        binary_dice_reduction=args.binary_dice_reduction,
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable parameters")
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    best_iou, best_effect_iou, history = -1.0, -1.0, []

    def checkpoint(epoch: int, val_iou: float, val_binary_iou: float) -> dict:
        return {
            "model": model.state_dict(),
            "config": model.config,
            "classes": NUM_CLASSES,
            "epoch": epoch,
            "val_mean_iou": val_iou,
            "val_binary_iou": val_binary_iou,
            "selection_metric": args.selection_metric,
            "training": {
                "binary_loss_weight": args.binary_loss_weight,
                "binary_loss_kind": args.binary_loss_kind,
                "binary_logit_kind": args.binary_logit_kind,
                "binary_dice_reduction": args.binary_dice_reduction,
                "brightness_probability": args.brightness_prob,
                "blur_probability": args.blur_prob,
                "foreground_delta_probability": args.foreground_delta_prob,
                "foreground_delta_min": args.foreground_delta_min,
                "foreground_delta_max": args.foreground_delta_max,
                "sampling": args.sampling,
                "plain_boost": args.plain_boost,
                "hard_scores": str(args.hard_scores) if args.hard_scores else None,
                "hard_boost": args.hard_boost,
                "oversize_mode": args.oversize_mode,
                "tiled_validation": args.tiled_validation,
            },
            "inference": {
                "tile": args.train_side or 512,
                "overlap": 128 if (args.train_side or 0) >= 768 else 96,
                "preprocessing": "native_scale_pad_ignore_v1",
            },
        }
    for epoch in range(1, args.epochs + 1):
        model.train()
        # ``requires_grad_(False)`` does not freeze BatchNorm running buffers.
        # Keep the complete supplied checkpoint in evaluation mode while its
        # newly attached head remains trainable; otherwise the supposedly
        # invariant foreground base drifts merely from seeing training crops.
        if args.freeze_base:
            model.base.eval()
        total_loss, total = 0.0, 0
        for image, target in train_loader:
            image, target = image.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(image)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            total_loss += loss.item() * image.shape[0]; total += image.shape[0]
        val_loss, val_iou, val_binary_iou = evaluate(model, val_loader, device, criterion)
        padded_val_iou, padded_val_binary_iou = val_iou, val_binary_iou
        if args.tiled_validation:
            val_iou, val_binary_iou = evaluate_tiled(
                model, args.data, val_ids, device,
                tile=args.train_side or 512,
                overlap=128 if (args.train_side or 0) >= 768 else 96,
            )
        scheduler.step()
        row = {
            "epoch": epoch, "train_loss": total_loss / total, "val_loss": val_loss,
            "val_mean_iou": val_iou, "val_binary_iou": val_binary_iou,
            "padded_val_mean_iou": padded_val_iou, "padded_val_binary_iou": padded_val_binary_iou,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        selection_score = val_binary_iou if args.selection_metric == "binary_iou" else val_iou
        if selection_score > best_iou:
            best_iou = selection_score
            torch.save(checkpoint(epoch, val_iou, val_binary_iou), args.output / "best.pt")
        if val_iou > best_effect_iou:
            best_effect_iou = val_iou
            torch.save(checkpoint(epoch, val_iou, val_binary_iou), args.output / "best_effects.pt")
        torch.save(checkpoint(epoch, val_iou, val_binary_iou), args.output / "last.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best val mean IoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
