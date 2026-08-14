# Text-effect segmentation

This model segments the *visible* flattened surfaces of scanlation text:
`background`, `text`, `stroke`, `double_stroke`, and `glow`.

`psd_exact.py` is the main dataset generator.  It opens an original PSD/PSB
in Photoshop, hides every editable text layer to render the real page
background, renders only the selected text layer, and derives a mask from the
pixel difference between those two composites.  Consequently a white outline
on a white balloon is not labelled when it is not actually visible.  It adds
Russian, English and Korean variants directly in the editable text layer; the
new text is laid out with the application's Alt-drag geometry (fixed bubble
width, ink-tight vertical frame, visually centred in the bubble).

The balanced variants `plain_ru/en/ko`, `stroke_ru/en/ko`, `glow_ru/en/ko`,
and `double_ru/en/ko` deliberately add (or remove) real Photoshop effects.
The double variant contains a first stroke, second outer stroke and glow.
All classes are measured from the final raster, not guessed from layer-style
metadata.

Generate a PSD-ground-truth training set:

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.psd_exact `
  --psd-root 'D:\клин' --output dataset_updates\psd_exact_balanced_v1 `
  --limit-pages 20 --max-samples 720 `
  --variants original,ru,en,ko,double_en,double_ko

.\.venv\Scripts\python.exe -m training.text_effect_segmentation.prepare_psd_dataset `
  --source dataset_updates\psd_exact_balanced_v1 `
  --output dataset_updates\psd_exact_balanced_pack_v1
```

Train with complete PSD-layer groups held out (language/effect variants of the
same source layer never occur in both train and validation):

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.train `
  --data dataset_updates\psd_exact_balanced_pack_v1 `
  --output manhwa_models\text_effects_psd_v1 `
  --epochs 45 --batch-size 8 --train-side 512
```

Run tiled inference (per-class probability maps are also saved as `.npy`):

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.infer `
  --checkpoint manhwa_models\text_effects_psd_v1\best.pt `
  --image page.png --output label_map.png
```

## Texture-heavy pages

For titles such as `Легендарный герой`, `--complex-first` takes one difficult
editable layer from every page before exporting: glow, gradient/colour
overlays, non-dialogue text and unusual aspect ratios are prioritised.  A
first exact-mask pass can then be scored by the rasterised background's edge
density; the selected sample indexes are replayable with `--source-manifest`
and `--manifest-sample-indices`.  The replay still reopens the original PSD,
so every language/effect variant receives a new exact Photoshop mask.

The current texture-specialist checkpoint is
`manhwa_models\text_effects_psd_texture_v10_contrast_sam_768\best.pt`.
It stores its 768-pixel tile and 128-pixel overlap in the checkpoint, so both
the CLI and `TextEffectsSegmenter` select the correct geometry automatically.
It was trained with page-atomic validation that selects groups
closest to 10% of samples (rather than allowing one very large page to become
most of the validation set). Training keeps small crops at native pixel scale
and pads them like tiled inference instead of stretching every crop to a
square. Its hard negatives are Photoshop renders with every editable text
layer hidden. Native PSD strokes are labelled as strokes only when their
nearest visible ring is physically colour-distinct from the glyph body.

Replacement dialogue can be constrained with the same SAM2 bubble service as
the application. `--sam-safe-area` fits the text into the largest rectangle
inside `text_safe_polygon` and rejects the sample if even one body pixel lies
outside the polygon:

```powershell
.\.venv\Scripts\python.exe -m training.text_effect_segmentation.infer `
  --checkpoint manhwa_models\text_effects_psd_texture_v10_contrast_sam_768\best.pt `
  --image page.png --output label_map.png
```
