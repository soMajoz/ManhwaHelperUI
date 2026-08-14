# Hierarchical Text-Effects Segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and evaluate one coherent, fully trainable ConvNeXt-FPN text-effects segmenter whose binary foreground decision is mathematically identical to its deployed five-class argmax decision.

**Architecture:** A torchvision ConvNeXt-Tiny encoder supplies stride-4/8/16/32 features to a compact top-down FPN. A native-resolution detail stem restores thin Photoshop rings. Separate scalar foreground-margin and four-channel conditional-effect heads are composed into the existing five-logit interface.

**Tech Stack:** Python 3.10, PyTorch 2.7.1, torchvision 0.22.1, OpenCV, NumPy, pytest, CUDA on RTX 4070 SUPER.

## Global Constraints

- Preserve the existing BGR `[-1, 1]` input and five-logit output contracts.
- Preserve loading and inference behavior for every legacy checkpoint architecture.
- Fixed acceptance baseline: binary IoU `0.793132`, native foreground IoU `0.657884`, trusted-negative FP rate at most `0.0045`.
- True unseen plain-text acceptance baseline: binary IoU `0.917698` on `dataset_updates/psd_plain_external_v2`.
- Never train on chapter 159 or on the fixed 84-sample/16-page holdout.
- Use `dataset_updates/psd_exact_supervision_v19` for the first clean architecture comparison.
- Do not add boundary, OCR, topology, query-matching, or new data-generation losses in this plan.
- Follow strict Red-Green-Refactor for every production-code change.
- The repository is dirty; stage and commit only files named by the current task.

---

## File Structure

- Modify `training/text_effect_segmentation/model.py`: hierarchical-logit composition and the new ConvNeXt-FPN model.
- Modify `training/text_effect_segmentation/train.py`: architecture CLI/config and differential optimizer groups.
- Create `training/text_effect_segmentation/overfit_gate.py`: deterministic eight-sample correctness gate.
- Create `tests/unit/test_hierarchical_text_effects_model.py`: focused model and optimizer contract tests.
- Create `tests/unit/test_text_effect_overfit_gate.py`: sample-selection and overfit-report tests.
- Modify `tests/unit/test_text_effects_segmenter_adapter.py`: checkpoint loading through the production adapter.

### Public interfaces

```python
def compose_hierarchical_logits(
    foreground_margin: torch.Tensor,
    conditional_logits: torch.Tensor,
) -> torch.Tensor: ...

class HierarchicalConvNeXtEffects(nn.Module):
    def __init__(
        self,
        num_classes: int = 5,
        *,
        fpn_width: int = 96,
        detail_width: int = 32,
        pretrained: bool = False,
    ) -> None: ...

    def forward(self, image: torch.Tensor) -> torch.Tensor: ...

def optimizer_parameter_groups(
    model: nn.Module,
    learning_rate: float,
    encoder_lr_scale: float,
) -> list[dict[str, object]]: ...

def select_overfit_ids(root: Path, count: int = 8) -> list[str]: ...
```

---

### Task 1: Hierarchical-logit contract

**Files:**
- Modify: `training/text_effect_segmentation/model.py`
- Create: `tests/unit/test_hierarchical_text_effects_model.py`

**Interfaces:**
- Produces: `compose_hierarchical_logits(foreground_margin, conditional_logits) -> Tensor[B, 5, H, W]`.
- Invariant: `output.argmax(1) > 0` is exactly `foreground_margin[:, 0] > 0`.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from training.text_effect_segmentation.model import compose_hierarchical_logits


def test_hierarchical_logits_make_binary_argmax_equal_to_margin_sign():
    margin = torch.tensor([[[[-2.0, -0.1, 0.1, 3.0]]]])
    conditional = torch.tensor([
        [
            [[8.0, -4.0, 2.0, 1.0]],
            [[-3.0, 7.0, 1.0, 2.0]],
            [[2.0, 0.0, 9.0, 3.0]],
            [[1.0, 1.0, -5.0, 12.0]],
        ]
    ])

    logits = compose_hierarchical_logits(margin, conditional)

    assert logits.shape == (1, 5, 1, 4)
    assert torch.equal(logits.argmax(1) > 0, margin[:, 0] > 0)
    assert torch.equal(logits[:, 1:].amax(1) - logits[:, 0], margin[:, 0])


def test_hierarchical_logits_preserve_conditional_class_argmax():
    margin = torch.ones((2, 1, 3, 5))
    conditional = torch.randn((2, 4, 3, 5), generator=torch.Generator().manual_seed(9))
    logits = compose_hierarchical_logits(margin, conditional)
    assert torch.equal(logits[:, 1:].argmax(1), conditional.argmax(1))
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py -q
```

Expected: collection fails because `compose_hierarchical_logits` does not exist.

- [ ] **Step 3: Implement the minimal composition function**

Add to `training/text_effect_segmentation/model.py`:

```python
def compose_hierarchical_logits(
    foreground_margin: torch.Tensor,
    conditional_logits: torch.Tensor,
) -> torch.Tensor:
    if foreground_margin.ndim != 4 or foreground_margin.shape[1] != 1:
        raise ValueError("foreground_margin must have shape [B, 1, H, W]")
    if conditional_logits.ndim != 4 or conditional_logits.shape[0] != foreground_margin.shape[0]:
        raise ValueError("conditional_logits must have shape [B, C, H, W]")
    if conditional_logits.shape[-2:] != foreground_margin.shape[-2:]:
        raise ValueError("foreground and conditional logits must share spatial shape")
    normalized = conditional_logits - conditional_logits.amax(dim=1, keepdim=True)
    return torch.cat((torch.zeros_like(foreground_margin), foreground_margin + normalized), dim=1)
```

- [ ] **Step 4: Run the focused and legacy model tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py tests\unit\test_text_effect_segmentation.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit only Task 1 files**

```powershell
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI add -- training/text_effect_segmentation/model.py tests/unit/test_hierarchical_text_effects_model.py
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI -c user.name=Codex -c user.email=codex@local commit -m "feat: add hierarchical segmentation logits"
```

---

### Task 2: Coherent ConvNeXt-FPN segmenter

**Files:**
- Modify: `training/text_effect_segmentation/model.py`
- Modify: `tests/unit/test_hierarchical_text_effects_model.py`

**Interfaces:**
- Consumes: `compose_hierarchical_logits` from Task 1.
- Produces: `HierarchicalConvNeXtEffects` and builder architecture key `hierarchical_convnext_fpn`.
- Config keys: `architecture`, `num_classes`, `fpn_width`, `detail_width`.

- [ ] **Step 1: Add failing shape, builder, and parameter-boundary tests**

```python
from training.text_effect_segmentation.model import (
    HierarchicalConvNeXtEffects,
    build_text_effects_model,
)


def test_hierarchical_convnext_preserves_odd_spatial_shape():
    model = HierarchicalConvNeXtEffects(
        num_classes=5, fpn_width=16, detail_width=8, pretrained=False,
    ).eval()
    image = torch.randn(1, 3, 97, 113)
    with torch.inference_mode():
        output = model(image)
    assert output.shape == (1, 5, 97, 113)


def test_hierarchical_convnext_builder_round_trips_config():
    config = {
        "architecture": "hierarchical_convnext_fpn",
        "num_classes": 5,
        "fpn_width": 16,
        "detail_width": 8,
    }
    model = build_text_effects_model(config, pretrained=False)
    assert model.config == config
    assert hasattr(model, "encoder")
    assert hasattr(model, "foreground_head")
    assert hasattr(model, "conditional_head")
```

- [ ] **Step 2: Run and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py -q
```

Expected: import fails because `HierarchicalConvNeXtEffects` does not exist.

- [ ] **Step 3: Implement the minimal model**

In `training/text_effect_segmentation/model.py`:

1. Instantiate `torchvision.models.convnext_tiny` with
   `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` only when `pretrained=True`.
2. Keep encoder modules under one `self.encoder = nn.ModuleList(...)` boundary
   so optimizer grouping is explicit and testable.
3. Expose the four stage outputs with channel counts `96, 192, 384, 768`.
4. Project them to `fpn_width` with 1x1 convolutions and add top-down bilinear
   upsampling from stride 32 to stride 4.
5. Upsample the stride-4 FPN output directly to the input spatial shape.
6. Fuse it with `ConvNormAct(3, detail_width)` and a final `ConvNormAct` block.
7. Predict `foreground_head: 1 channel` and
   `conditional_head: num_classes - 1 channels`.
8. Return `compose_hierarchical_logits(foreground, conditional)`.
9. Register ImageNet mean/std buffers and preserve the existing BGR `[-1, 1]`
   preprocessing contract.
10. Add this branch to `build_text_effects_model` without changing legacy
    branches.

- [ ] **Step 4: Run focused tests and legacy checkpoint factory tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py tests\unit\test_text_effect_segmentation.py -q
```

Expected: all tests pass with no download because tests use
`pretrained=False`.

- [ ] **Step 5: Commit only Task 2 files**

```powershell
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI add -- training/text_effect_segmentation/model.py tests/unit/test_hierarchical_text_effects_model.py
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI -c user.name=Codex -c user.email=codex@local commit -m "feat: add ConvNeXt FPN effects segmenter"
```

---

### Task 3: Differential optimizer and training CLI

**Files:**
- Modify: `training/text_effect_segmentation/train.py`
- Modify: `tests/unit/test_hierarchical_text_effects_model.py`

**Interfaces:**
- Produces: `optimizer_parameter_groups(model, learning_rate, encoder_lr_scale)`.
- CLI adds `--fpn-width`, `--detail-width`, and `--encoder-lr-scale`.
- New architecture command key: `--architecture hierarchical_convnext_fpn`.

- [ ] **Step 1: Write failing optimizer-group tests**

```python
from training.text_effect_segmentation.train import optimizer_parameter_groups


def test_optimizer_groups_use_lower_lr_for_hierarchical_encoder():
    model = HierarchicalConvNeXtEffects(
        num_classes=5, fpn_width=16, detail_width=8, pretrained=False,
    )
    groups = optimizer_parameter_groups(model, learning_rate=2e-4, encoder_lr_scale=0.1)
    assert [group["lr"] for group in groups] == [2e-5, 2e-4]
    encoder_ids = {id(parameter) for parameter in model.encoder.parameters() if parameter.requires_grad}
    grouped_encoder_ids = {id(parameter) for parameter in groups[0]["params"]}
    decoder_ids = {id(parameter) for parameter in groups[1]["params"]}
    all_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert grouped_encoder_ids == encoder_ids
    assert grouped_encoder_ids.isdisjoint(decoder_ids)
    assert grouped_encoder_ids | decoder_ids == all_ids


def test_optimizer_groups_keep_legacy_model_in_one_group():
    model = TextEffectsUNet(width=8)
    groups = optimizer_parameter_groups(model, learning_rate=3e-4, encoder_lr_scale=0.1)
    assert len(groups) == 1
    assert groups[0]["lr"] == 3e-4
```

- [ ] **Step 2: Run and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py -q
```

Expected: import fails because `optimizer_parameter_groups` does not exist.

- [ ] **Step 3: Implement optimizer grouping and CLI config**

Add this helper before `main()` in `train.py`:

```python
def optimizer_parameter_groups(
    model: nn.Module,
    learning_rate: float,
    encoder_lr_scale: float,
) -> list[dict[str, object]]:
    if not 0.0 < encoder_lr_scale <= 1.0:
        raise ValueError("encoder_lr_scale must satisfy 0 < scale <= 1")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return [{"params": trainable, "lr": learning_rate}]
    encoder_ids = {id(parameter) for parameter in encoder.parameters() if parameter.requires_grad}
    encoder_parameters = [parameter for parameter in trainable if id(parameter) in encoder_ids]
    decoder_parameters = [parameter for parameter in trainable if id(parameter) not in encoder_ids]
    return [
        {"params": encoder_parameters, "lr": learning_rate * encoder_lr_scale},
        {"params": decoder_parameters, "lr": learning_rate},
    ]
```

Then:

- add `hierarchical_convnext_fpn` to `--architecture` choices;
- add integer CLI options `--fpn-width` default `96` and `--detail-width`
  default `32`;
- add float CLI option `--encoder-lr-scale` default `0.1`;
- add `fpn_width` and `detail_width` to the new model config;
- pass `optimizer_parameter_groups(...)` to `torch.optim.AdamW`;
- save `encoder_lr_scale` in the checkpoint `training` dictionary.

- [ ] **Step 4: Run focused and complete segmentation unit tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_hierarchical_text_effects_model.py tests\unit\test_text_effect_segmentation.py tests\unit\test_text_effects_segmenter_adapter.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit only Task 3 files**

```powershell
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI add -- training/text_effect_segmentation/train.py tests/unit/test_hierarchical_text_effects_model.py
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI -c user.name=Codex -c user.email=codex@local commit -m "feat: train hierarchical segmenter end to end"
```

---

### Task 4: Production checkpoint compatibility

**Files:**
- Modify: `tests/unit/test_text_effects_segmenter_adapter.py`
- Modify only if the RED test proves necessary: `utils/text_effects_segmenter.py`

**Interfaces:**
- Consumes: builder architecture key `hierarchical_convnext_fpn`.
- Produces: a production adapter that loads the new checkpoint with no special
  architecture branch outside the model factory.

- [ ] **Step 1: Write a failing adapter integration test**

Create a temporary checkpoint from a small
`HierarchicalConvNeXtEffects(pretrained=False, fpn_width=16, detail_width=8)`,
load it through the same adapter helper used by existing tests, and assert that
prediction preserves the source image height/width and returns labels in
`0..4`.

Use a literal `64x80` uint8 image and assert the real adapter result; do not
mock the model factory.

- [ ] **Step 2: Run and verify RED or characterize existing compatibility**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_text_effects_segmenter_adapter.py -q
```

Expected: if the adapter is already factory-driven, the new integration test
may pass immediately. In that case, record it as a characterization test and
do not edit production adapter code. If it fails, the failure must identify a
hard-coded legacy architecture assumption.

- [ ] **Step 3: Make the smallest adapter change only if RED proved necessary**

Keep checkpoint loading delegated to `build_text_effects_model(config)` and do
not duplicate ConvNeXt construction in the adapter.

- [ ] **Step 4: Run adapter and inference tests**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_text_effects_segmenter_adapter.py tests\unit\test_hierarchical_text_effects_model.py -q
```

Expected: all tests pass.

- [ ] **Step 5: Commit only the changed Task 4 files**

```powershell
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI add -- tests/unit/test_text_effects_segmenter_adapter.py utils/text_effects_segmenter.py
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI -c user.name=Codex -c user.email=codex@local commit -m "test: cover hierarchical segmenter adapter"
```

Omit `utils/text_effects_segmenter.py` from `git add` when no production change
was needed.

---

### Task 5: Deterministic eight-sample overfit gate

**Files:**
- Create: `training/text_effect_segmentation/overfit_gate.py`
- Create: `tests/unit/test_text_effect_overfit_gate.py`

**Interfaces:**
- Produces: `select_overfit_ids(root, count=8) -> list[str]`.
- CLI writes `overfit_report.json` containing selected IDs, step count, loss,
  binary IoU, per-class IoU, and `passed`.
- Pass condition: binary IoU greater than or equal to `0.98`, at least one
  sample containing each foreground class, and one trusted negative.

- [ ] **Step 1: Write failing selection tests with real temporary masks**

Build eight literal PNG masks in a pytest `tmp_path`: four masks introduce
classes 1, 2, 3, and 4; three contain mixed foreground; one contains only
background. Create matching images and a manifest. Assert:

```python
ids = select_overfit_ids(tmp_path, count=8)
assert len(ids) == 8
selected_masks = [cv2.imread(str(tmp_path / "masks" / f"{sample_id}.png"), 0) for sample_id in ids]
assert {1, 2, 3, 4}.issubset(set(np.unique(np.stack(selected_masks))))
assert any(np.count_nonzero(mask) == 0 for mask in selected_masks)
```

- [ ] **Step 2: Run and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_text_effect_overfit_gate.py -q
```

Expected: import fails because `overfit_gate.py` does not exist.

- [ ] **Step 3: Implement deterministic greedy selection**

Sort IDs, scan mask class presence, greedily take the first sample that adds a
missing foreground class, then take the first all-background sample, then fill
remaining slots in sorted order. Raise `RuntimeError` if all four classes or a
negative cannot be represented.

- [ ] **Step 4: Implement the CLI training loop**

The CLI must:

- accept `--data`, `--output`, `--steps` default `600`, `--side` default `256`,
  `--lr` default `1e-3`, and `--device`;
- select exactly eight IDs with `select_overfit_ids`;
- build `hierarchical_convnext_fpn` with `pretrained=False`, `fpn_width=32`,
  and `detail_width=16`;
- use `EffectsDataset(..., augment=False)` and the existing
  `CrossEntropyDiceLoss` with `binary_weight=0.99`,
  `binary_logit_kind="argmax_margin"`, and batch Dice;
- cycle the deterministic loader until `steps` is reached;
- compute binary and per-class IoU on the same eight samples;
- write `overfit_report.json` and exit non-zero when `passed` is false.

- [ ] **Step 5: Run unit tests, then the real overfit gate**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit\test_text_effect_overfit_gate.py tests\unit\test_hierarchical_text_effects_model.py -q
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.overfit_gate `
  --data dataset_updates\psd_exact_supervision_v19 `
  --output experiments\hierarchical_convnext_overfit_v1 `
  --steps 600 --side 256 --device cuda
```

Expected: tests pass and `overfit_report.json` reports binary IoU at least
`0.98`; otherwise stop and debug before Task 6.

- [ ] **Step 6: Commit only Task 5 files**

```powershell
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI add -- training/text_effect_segmentation/overfit_gate.py tests/unit/test_text_effect_overfit_gate.py
git -c safe.directory=E:/PycharmProjects/ManhwaHelperUI -c user.name=Codex -c user.email=codex@local commit -m "test: add segmenter overfit gate"
```

---

### Task 6: Proxy and full experiment gates

**Files:**
- No production file changes unless a reproducible defect is found and first
  covered by a failing test.
- Outputs: `manhwa_models/` checkpoints and `dataset_updates/` comparison
  reports.

**Interfaces:**
- Consumes: all model/training interfaces from Tasks 1-5.
- Produces: proxy/full checkpoints plus fixed and external reports.

- [ ] **Step 1: Run the 512px proxy**

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.train `
  --data dataset_updates\psd_exact_supervision_v19 `
  --output manhwa_models\text_effects_hierarchical_convnext_proxy_512 `
  --architecture hierarchical_convnext_fpn `
  --fpn-width 96 --detail-width 32 --pretrained `
  --epochs 3 --batch-size 2 --workers 2 `
  --binary-loss-weight 0.99 --binary-loss-kind bce_dice `
  --binary-logit-kind argmax_margin --binary-dice-reduction batch `
  --selection-metric binary_iou --train-side 512 `
  --brightness-prob 0.35 --blur-prob 0 --oversize-mode downscale `
  --tiled-validation --group-by page `
  --holdout-pages-json dataset_updates\holdout_pages_v10_seed417.json `
  --sampling shuffle --lr 0.0002 --encoder-lr-scale 0.1 --seed 417
```

Continue only if all four foreground classes are predicted and binary IoU has
a credible improving trajectory. A lower 512px number than v36 is acceptable
only when the slope is still positive and no class collapsed.

- [ ] **Step 2: Run the full 768px experiment**

Use the same command with:

```text
--output manhwa_models/text_effects_hierarchical_convnext_v1_768
--epochs 10
--batch-size 1
--train-side 768
```

Do not change data, loss, sampling, or seed between proxy and full runs.

- [ ] **Step 3: Produce the exact fixed comparison**

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.compare_production `
  --data dataset_updates\psd_exact_supervision_v19 `
  --semantic-checkpoint manhwa_models\text_effects_hierarchical_convnext_v1_768\best.pt `
  --production-checkpoint manhwa_models\manhwa_segment_v1_large.pt `
  --output dataset_updates\comparison_hierarchical_convnext_v1_exact `
  --group-by page `
  --holdout-pages-json dataset_updates\holdout_pages_v10_seed417.json `
  --device cuda
```

- [ ] **Step 4: Produce the true unseen plain comparison**

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.compare_production `
  --data dataset_updates\psd_plain_external_v2 `
  --semantic-checkpoint manhwa_models\text_effects_hierarchical_convnext_v1_768\best.pt `
  --production-checkpoint manhwa_models\manhwa_segment_v1_large.pt `
  --output dataset_updates\comparison_hierarchical_convnext_v1_plain_external `
  --group-by page `
  --holdout-pages-json dataset_updates\psd_plain_external_v1_pages.json `
  --device cuda
```

- [ ] **Step 5: Apply the acceptance table literally**

Accept the candidate only when:

```text
fixed binary IoU             > 0.793132
fixed native effect mean     >= 0.657884
fixed negative FP rate       <= 0.0045
external plain binary IoU    >= 0.917698
every foreground class IoU   is non-null and non-zero
```

If it fails, record which gate failed and return to root-cause analysis. Do
not stack a residual correction module onto this architecture in the same
experiment.

- [ ] **Step 6: Run the complete relevant test suite**

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\unit\test_hierarchical_text_effects_model.py `
  tests\unit\test_text_effect_overfit_gate.py `
  tests\unit\test_text_effect_segmentation.py `
  tests\unit\test_text_effects_segmenter_adapter.py `
  tests\unit\test_compare_text_effect_models.py -q
```

Expected: all tests pass with no warnings or errors.

---

## Plan Self-Review

- Spec coverage: architecture, hierarchical logits, preprocessing, optimizer,
  overfit gate, proxy/full evaluation, fixed/external/FP gates, and legacy
  compatibility each map to a task.
- Scope: one coherent model experiment; new dataset generation and Photoshop
  access are deliberately excluded.
- Type consistency: `compose_hierarchical_logits`,
  `HierarchicalConvNeXtEffects`, `optimizer_parameter_groups`, and
  `select_overfit_ids` use the same signatures in all tasks.
- Placeholder scan: no deferred implementation placeholders remain.
- Mutation check: tests fail for wrong margin composition, dropped odd-size
  resize, missing encoder parameters, overlapping optimizer groups, omitted
  effect classes, or missing negative samples.
