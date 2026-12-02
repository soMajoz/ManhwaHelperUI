# Exact text-mask constraint adapter

`exact_text_constraint_runtime.py` is the intended integration boundary for
Alt-drag and text-area limits.  It operates only on already promoted,
checksum-validated paragraph atlases.  It does not launch Photoshop, render
fonts, alter a preset, or modify the export path.

Load the runtime through `text_collision_profile_catalog.load_runtime(...)`.
The catalog checks the checksum and current eligibility of every base profile.
At preset initialization or after a save, call
`TextCollisionCalibrationRouter.route(visual_spec)`: a known profile is usable
immediately; an unknown one produces one immutable no-stroke request for the
offline worker.  The router itself never starts Photoshop.

The UI should use the result of `action_for(spec)` before displaying an
interactive drag.  `use_exact_text_mask` allows `collision_mask(spec, phase)`
to supply the Boolean text mask.  For a proposed drag, call
`constrain_alt_drag(...)` with the allowed `TextBounds` and masks of other text
runs as blockers.  Only `accepted` permits committing the move; all other
decisions must leave the text where it is.

Unknown text, an unpromoted artifact, an unknown blocker, a non-lattice X
fraction, and a fractional Y move are deliberately not approximated.  The
caller should request offline calibration for the first two cases.  A changed
vertical subpixel position is a different exact profile and must be calibrated
before it can be moved.

The collision contract is base text ink only.  A visible run with `stroke_px`
is normalized to the otherwise identical `stroke_px = 0` collision profile:
Photoshop stroke never expands the collision mask.  Only that zero-stroke
profile is admitted as a collision source.  Effects and styled outlines neither
expand the mask nor create a fallback.
