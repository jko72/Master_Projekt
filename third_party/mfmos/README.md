# MF-MOS reference data

Source: https://github.com/SCNU-RISLAB/MF-MOS

Pinned commit: `0c702445a39b978efc107cf7d0a2a33246f857ba`.
`train_split_dynamic_pointnumber.txt` is the unmodified file from `config/`.
Only target IDs in sequences 00–07,09,10 are used (8,379 unique frames).
Other entries in the author file are intentionally retained. The upstream
license is included here. `tests/reference/mfmos_kitti_utils.py` is an
unmodified snapshot of upstream `utils/kitti_utils.py` under that license.

Offset groups follow `common/dataset/kitti/parser.py` and
`utils/auto_gen_residual_images_mp.py`: `1 + stride * i`, i=0..7.
The serial preparation script instead generates `stride * (i+1)`;
that differing offset selection is not used here.

`tests/reference/mfmos_baseblocks.py` snapshots `modules/BaseBlocks.py` at the
same commit (Git blob `c32678616d5e4c600c47663b077adacd7f4185ca`). Tests execute
only the context/residual/upsampling blocks and pixelshuffle, with identical
weights, to check the opt-in `mfmos_motion` backbone numerically. This adopts
the published Motion-path blocks, not an unreleased standalone ablation script.

The switchable Movable extension additionally vendors these unmodified sources
from the same commit and from the frozen source of reference run 10578:

| Local file | Upstream file | SHA256 |
|---|---|---|
| `baseblocks.py` | `modules/BaseBlocks.py` | `e318145f6d3293c78656d318c6cb9f273d694300bd91dcf4c2f0ce5107d61710` |
| `lovasz_softmax.py` | `modules/loss/Lovasz_Softmax.py` | `a4ca34b34da63cdde785e418f99b9c58f41a10be24497251eeab81627a137b08` |
| `reference_mfmos.py` | `modules/MFMOS.py` | `0cf74c061cb708ef750307e6856d1ba90a02171b4a1b808efef067066ad9f0e1` |
| `semantic-kitti-mos.raw.yaml` | `config/labels/semantic-kitti-mos.raw.yaml` | `0869c03599c79b172edc336b331449495c3c605ad3b2bed8abe486559d54ac94` |

`reference_mfmos.py` is used as a test oracle. Runtime code loads BaseBlocks and
Lovasz directly, preserving their upstream licenses and notices. The semantic
branch and MGA wiring are in `src/mos_models/mfmos_movable.py`; the integration
and training protocol are described in `MFMOS_MOVABLE.md` at the project root.

The opt-in three-class residual reference vendors additional unchanged files
under `reference/`, copied from the frozen source of author run 10578.
`reference/sources.json` records each upstream path and SHA256. They include the
original scan/parser classes, training manifest, KNN and official point evaluator.
`src/helper/mfmos_reference.py` isolates imports and supplies NumPy's removed
`float` alias locally; unused Open3D normal-map and rotation imports are omitted.
Supervised projection, augmentation and residual loading execute the original
class bodies. Original folder names are provided by symlinks in the new run,
without modifying the SemanticKITTI directories or converting residual files.

This mode reconstructs the published motion subgraph using our encoder/decoder;
the original repository does not supply a separate complete Table III (i)
ablation implementation. The 100-epoch budget and modern Torch runtime remain
explicit deviations. See the reference section in `MFMOS_RESIDUALS.md`.
