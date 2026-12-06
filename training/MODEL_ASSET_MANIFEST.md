# Model Asset Manifest

This is the contract between the two Kaggle-trained models and the Replit web app.
If the browser's feature extraction diverges from this spec in any way, the models
will silently perform badly (not crash) — this document exists to prevent that.

## 1. Deliverable files (produced by the two notebooks, consumed by Replit)

```
/models/
  asl/
    model.json
    group1-shard1of1.bin      (filename(s) exactly as exported by tfjs — do not rename)
    labels.json
  bisindo/
    model.json
    group1-shard1of1.bin
    labels.json
```

Run `BISINDO_train_and_export.ipynb` and `ASL_train_and_export.ipynb` on Kaggle
(each needs its dataset(s) attached — see the notebook's first markdown cell).
Each produces one zip (`bisindo_web_model.zip`, `asl_web_model.zip`) in the
notebook's Output panel. Unzip each into the paths above. These six files
(3 per language — model.json + N .bin shard(s) + labels.json) are everything
Replit needs; no dataset, no training code, no Python should enter the Replit
project.

## 2. Feature vector contract (both languages, identical shape)

Every prediction — training and inference — is a single **86-float vector**:

```
[ left_hand_42, right_hand_42, offset_dx, offset_dy ]
   indices 0-41   indices 42-83    index 84    index 85
```

- **Each hand's 42 numbers** = 21 MediaPipe hand landmarks × (x, y), landmarks
  in index order 0–20 (MediaPipe's standard hand topology — wrist=0, thumb
  tip=4, index tip=8, etc.). Take landmarks in the order MediaPipe returns
  them; do not reorder.
- **Each hand is normalized independently**: subtract that hand's own
  bounding-box min, divide by that hand's own bounding-box span (max−min per
  axis, floor of 1e-6 to avoid divide-by-zero). Result: each hand's own 42
  numbers span exactly [0, 1] regardless of hand size or position in frame.
  (This is why the model doesn't care how close/far the hand is from the
  camera — do not skip this step and feed raw coordinates.)
- **offset_dx, offset_dy** = (right hand center) − (left hand center), using
  RAW (pre-normalization) coordinates. Only meaningful when both hands are
  present.
- **Missing hand → 42 zeros** for that hand's slot (not omitted, not NaN —
  exactly 42 zeros). ASL vectors therefore always have indices 42–83 and
  84–85 as zero, since ASL is single-handed in this dataset. BISINDO vectors
  use both slots when two hands are visible, and zero-pad exactly the same
  way when only one hand is detected.
- **NOTHING class**: an all-zero 86-vector (no hand detected) is itself a
  valid training example, labeled NOTHING. The browser doesn't need to
  special-case "no hand" — feed the model a real all-zero vector when no
  hand is detected and it will correctly say NOTHING with high confidence,
  the same signal used for the idle state.

## 3. Handedness / mirroring — the most likely silent bug

Training images are ordinary (non-mirrored) photos. MediaPipe's left/right
handedness label was assigned against that non-mirrored convention.

**A selfie-view webcam is usually displayed mirrored to the user** (so raising
your right hand appears on the left side of the preview, like a mirror) —
but that's a *display/CSS* concern only. The pixel data actually handed to
MediaPipe for landmark detection must be the **raw, unmirrored camera frame**.
If the app mirrors the frame itself (e.g. draws it to a canvas with a
horizontal flip) before running MediaPipe on it, every left/right handedness
label — and therefore which 42 slot each hand's numbers land in — will be
backwards relative to training data, and BISINDO accuracy in particular will
degrade in a confusing, hard-to-debug way (ASL is unaffected by left/right
slot assignment since it only ever uses one slot, but would still be affected
if hand-shape geometry itself were mirrored without the model ever seeing
mirrored training data — it wasn't, so don't mirror the input pixels).

**Rule: mirror the video element visually with CSS (`transform: scaleX(-1)`)
for user comfort, but always run MediaPipe on the untouched, unmirrored frame
data.** This detail should be called out explicitly in code comments in the
Replit prompt so it isn't silently "fixed" by a well-meaning refactor later.

## 4. Model output

Softmax over the classes listed in that language's `labels.json`, in array
index order. `labels.json` for both languages is `[A-Z sorted, NOTHING]`
(27 classes) — confirm this against the actual generated file, since exact
class presence depends on what the source data contained per class.

## 5. Known accuracy limitations (by design, not bugs)

- **ASL J and Z** are motion letters, approximated here as static held poses
  (matching how the source dataset itself represents them). Expect lower
  confidence/accuracy specifically on these two letters.
- **BISINDO one-hand vs two-hand letters**: the model was trained on a mix of
  both, with single-hand samples zero-padded exactly as described above. No
  hardcoded linguistic map of which letters "should" be one- vs two-handed
  is used anywhere in this pipeline or the app — the model infers it from
  data, and the app's coaching hints should be driven by live confidence
  behavior, not a hardcoded letter list.

## 6. If you need to retrain

Both notebooks are self-contained and mirror each other's structure
intentionally. If model quality needs improvement later (more data, different
architecture, added classes), rerun the relevant notebook and re-export — the
zip format and file names stay the same, so no Replit-side code changes
should be needed, only replacing the three files per language.
