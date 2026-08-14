# Hierarchical Text-Effects Segmentation Design

## Goal

Replace the accumulated frozen-refiner stack with a fresh, fully trainable
semantic segmentation model that detects the visible union of manga text and
separates that union into `text`, `stroke`, `double_stroke`, and `glow`.

The long-term target is approximately `0.93` binary foreground IoU without
hiding regressions in effect segmentation, false positives, or unseen-page
generalization.

## Current Evidence

The balanced v36 checkpoint is the current baseline:

- fixed exact PSD holdout binary IoU: `0.793132`
- fixed native mean foreground-class IoU: `0.657884`
- fixed trusted-negative pixel FP rate: `0.003927`
- true unseen plain-text holdout binary IoU: `0.917698`
- production YOLO binary IoU on the same fixed holdout: `0.433371`
- production YOLO binary IoU on the unseen plain holdout: `0.689781`

Three controlled continuations failed to improve the balanced result:

- adding a wider U-Net context path and PSD-opacity augmentation;
- changing batch-global Dice to per-sample Dice;
- adding 720 unique legacy exact PSD image/mask pairs.

The current model is not one coherent encoder-decoder. Its checkpoint config
contains a residual U-Net wrapped by multiple foreground gates and a
conditional effect refiner. Most of the inherited base is frozen during later
training. This constrains every new component to correct an old decision
surface instead of learning a better shared representation.

Visual error review shows two dominant failures:

1. Large, bold scream text can be almost completely missed even on a simple
   white background.
2. Small text and broad glow/stroke surfaces on complex backgrounds are the
   hardest fixed-holdout cases.

These require both full-resolution detail and multi-scale context. Another
local residual gate would address only part of the evidence and would extend
the already brittle architecture.

## Approaches Considered

### 1. Fully trainable ConvNeXt-Tiny FPN with a native detail path

Use ImageNet-pretrained ConvNeXt-Tiny stages at strides 4, 8, 16, and 32,
combine them through a compact top-down FPN, then fuse the stride-4 result with
a native-resolution convolutional detail stem.

Advantages:

- pretrained weights are already supported by the installed torchvision;
- multi-scale context addresses busy backgrounds and large effects;
- the native path preserves one- and two-pixel rings;
- lower implementation and training risk than a query-based model;
- the previous ConvNeXt experiment trained only a correction gate, so it does
  not test or invalidate a coherent end-to-end ConvNeXt segmenter.

This is the recommended first architecture.

### 2. SegFormer-B2 plus a native detail path

SegFormer provides a hierarchical multiscale encoder and a lightweight
decoder. It is an appropriate fallback if ConvNeXt fails to generalize.

It is not the first choice because its standard decoder produces stride-4
features and still needs a custom native detail path for Photoshop rings. The
official research implementation also has less convenient licensing and
integration constraints than the torchvision backbone already in use.

### 3. Mask2Former

Mask2Former is strong for instance, panoptic, and semantic segmentation, but
its query masks and matching machinery solve a harder problem than this dense
exclusive-surface task. Nested text effects are not independent instances.
The additional memory, matching losses, and integration complexity are not
justified until a direct dense model has been tested.

## Recommended Architecture

### Encoder and decoder

`HierarchicalConvNeXtEffects` contains:

- an ImageNet-normalized ConvNeXt-Tiny encoder with four output scales;
- 1x1 lateral projections and top-down FPN fusion;
- a small full-resolution detail stem operating on the original BGR image;
- a final full-resolution fusion block;
- one scalar foreground-margin head;
- one four-channel conditional effect head.

The application input contract remains unchanged: BGR tensors in `[-1, 1]`.
Normalization and BGR-to-RGB conversion happen inside the model so existing
training, evaluation, and production adapters remain compatible.

### Hierarchical logits

Let `b` be the scalar foreground margin and `c` the four conditional effect
logits. Compose the public five-class logits as:

```text
conditional = c - max(c)
output = concat(0, b + conditional)
```

The maximum foreground logit is therefore exactly `b`; background is exactly
zero. Consequently:

```text
argmax(output) is foreground if and only if b > 0
```

This makes the binary training target and deployed argmax decision identical
by construction. It removes the mismatch that required the v36
`argmax_margin` workaround while keeping the existing five-logit interface.

### Losses

Start with the smallest loss stack needed to test the architecture:

- binary BCE plus batch Dice on `b` for the complete visible union;
- ordinary five-class cross-entropy on the composed logits;
- class Dice for the four foreground classes.

Do not add boundary, topology, OCR, or query losses in the first experiment.
Those become separate one-variable hypotheses only after the coherent model
establishes a baseline.

### Optimization

Use differential learning rates:

- pretrained encoder: low learning rate;
- FPN, detail path, and heads: ten times the encoder rate.

Do not freeze the encoder. The purpose of this experiment is to replace the
frozen correction stack with one representation that can adapt to manga text.

## Data Plan

The canonical v19 exact dataset is the first clean architecture test. The
fixed 84-sample/16-page holdout remains byte-identical and untouched.

The expanded v40d corpus is not used in the first architecture comparison:
its data-only v39 experiment did not improve v36, and mixing it into the first
run would confound architecture and data quality. It can be revisited later
with source-balanced sampling if the fresh model is data-limited.

Chapter 159 (`psd_plain_external_v2`) remains a true external holdout and is
never used for training or hyperparameter fitting. It specifically guards
plain text and the bold-scream failure mode.

Photoshop-derived external effect validation remains required before final
acceptance. The existing Adobe access modal prevents exact rasterization; no
effect metric derived from psd-tools approximations may be called external
ground truth.

## Execution Gates

### Gate 1: Contract tests

- odd input sizes preserve output height and width;
- builder config round-trips through a checkpoint;
- random logits satisfy the foreground argmax equivalence exactly;
- the BGR/ImageNet preprocessing contract is covered;
- old checkpoints still load unchanged.

### Gate 2: Tiny overfit

Overfit eight representative samples containing plain text, stroke,
double-stroke, glow, and one trusted negative. The training binary IoU must
exceed `0.98`. Failure means the model/loss/data contract is wrong; do not run
a full experiment.

### Gate 3: Short proxy

Train at 512px for a small fixed number of epochs. The candidate must show a
credible trajectory on the fixed holdout and must segment all four foreground
classes. This gate rejects broken architectures cheaply; it is not used as the
final metric.

### Gate 4: Full 768px comparison

Run tiled validation with the exact v36 protocol. A candidate replaces v36
only if it satisfies all of the following:

- fixed binary IoU greater than `0.793132`;
- fixed native mean foreground IoU at least `0.657884`;
- trusted-negative FP rate no worse than `0.0045`;
- unseen plain-text IoU at least `0.917698`;
- no catastrophic class collapse in text, stroke, double-stroke, or glow.

The approximately `0.93` target remains the project completion criterion, not
the threshold for accepting an intermediate research checkpoint.

## Failure Handling

- If tiny overfit fails, trace the model/loss/data boundary before changing
  architecture.
- If the proxy fails while overfit passes, inspect whether the cause is
  optimization, capacity, or distribution shift; change only one factor.
- If fixed improves but external plain regresses, reject the candidate as
  overfit.
- If binary improves while effects regress, keep v36 and test a separate
  conditional-effect decoder rather than hiding the regression in an average.
- If three coherent-architecture hypotheses fail, stop and revisit label
  construction and holdout composition before adding more model complexity.

## Deliverables

- backward-compatible model and checkpoint config;
- unit tests for the hierarchical logits and builder;
- reproducible proxy and full training commands;
- fixed, negative-FP, and true external comparison reports;
- a final diverse 25-sample translucent-mask sheet after the best accepted
  checkpoint and dataset are selected.

## Standing Decision Authority

The user explicitly delegated the dataset process and model-base choice to
Codex. This design therefore records the chosen direction and its safety gates
without requiring repeated approval for each controlled research run.
