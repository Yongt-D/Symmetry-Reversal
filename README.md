# Symmetry Reversal (`reversal_audit`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25721000.svg)](https://doi.org/10.5281/zenodo.25721000)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](requirements.txt)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](requirements.txt)

Official PyTorch implementation of **Auditing and Certifying Systematic Label Errors by Symmetry Reversal**  
*Yongtao Deng, Dajiang Lei, Liping Zhang, Jiaxin Li, and Weisheng Li*

---

## Overview

Labels transferred from another sensor, map, or timestamp often carry systematic geometric or temporal errors: layers may be shifted, rotated, scaled, sheared, or bent as a whole. Standard networks learn these systematic errors faithfully, and held-out labels from the same source conceal them.

`reversal_audit` detects, corrects, and certifies systematic label errors **without a single clean label, pretrained aligner, or validation split**:

1. Trains a compact symmetry-blind scoring model (1,574 weights) directly on the corrupted labels.
2. Evaluates all candidate shifts efficiently via FFT cross-correlation across units.
3. Runs exact finite-sample randomization tests (block reversals or block exchanges) on the same data without sample splitting or retraining, yielding simultaneous 95% confidence regions and error certificates.
4. Resamples corrected labels and iteratively verifies that no significant systematic error remains.

One audit round on 600 images of $224\times 224$ pixels takes roughly 4 seconds on a 12 GB GPU (excluding confidence region search).

---

## Installation

Requires Python $\ge 3.9$, NumPy, and PyTorch $\ge 2.0$:

```bash
pip install -r requirements.txt
```

---

## Quickstart

```python
import numpy as np
from reversal_audit import audit

# Case 1: identical systematic error repeated within every image
# images: uint8 (N, H, H, 3), masks: binary 0/1 (N, H, H)
res = audit(images, masks)

# Case 2: spatially varying error across a slide or city acquisition
# group: acquisition ID per image, position: (N, 2) spatial coordinates
res = audit(images, masks, group=slide_id, position=xy)

corrected_masks = res["masks"]                    # resampled binary masks
valid_domain    = res["known"]                    # pixels where corrected label is valid (mask out 0 during training)
est_error       = res["rounds"][0][name]["error"] # [shift_x, shift_y, rotation, scale, shear1, shear2] in edge px
detected_modes  = res["rounds"][0][name]["found"] # detected error types
rev_regions     = res["rounds"][0][name]["regions"]   # simultaneous 95% confidence regions (reversal test)
exch_regions    = res["rounds"][0][name]["exchange"]  # simultaneous 95% confidence regions (exchange test, if position given)
```

- Mask out pixels where `known == 0` during downstream training.
- Pixels outside the valid imaging area should be set to black `(0, 0, 0)`.
- Computing simultaneous confidence regions (`regions=True`) performs a multi-start CMA-ES search over nuisance parameters (5–60 s per acquisition); pass `regions=False` for fast detection and correction only.

---

## Handling Directional Scene Asymmetry and Spatial Blocks

- **Symmetric scenes (Reversal test):** Assumes scenes are distributionally invariant to $180^\circ$ rotation (holds for microscopy slides, approximately for aerial imagery, fails for street scenes). Under slight scene asymmetry with large $N$, the reversal test may reject all hypotheses (`regions=None`), in which case the audit returns the maximum-score alignment together with an asymmetry allowance.
- **Directionally asymmetric scenes (Exchange test):** On satellite maps where solar illumination comes from one side, pass `position` to test rotation, scaling, and shear via block exchanges (`exchange=True`). Exchange testing requires no scene symmetry (though it cannot test constant shifts). Set `both=True` to combine reversal and exchange tests during detection.
- **Spatially correlated neighbors (`block`):** Group neighboring tiles into spatial blocks (e.g., $2\times 2$~km tiles on maps or slide sampling locations) to avoid anticonservative tests:

```python
tile = np.floor(xy / 2000).astype(int)
res = audit(images, masks, group=city, position=xy, block=tile[:, 0] * 10000 + tile[:, 1])
```

---

## Custom Error Bases

Arbitrary position-dependent displacement fields can be appended via `further`:

```python
import torch
from reversal_audit import audit, bends

# Built-in quadratic layer bending
res = audit(images, masks, group=slide_id, position=xy, further=bends)

# Custom basis function
wave = lambda places: {"wave": lambda s: torch.stack([torch.sin(6.28 * s[:, :1]), 0 * s[:, :1]], 1)}
res = audit(images, masks, group=slide_id, position=xy, further=wave)
```

---

## Limitations

No method observing only scenes and corrupted labels can identify systematic errors commuting with all available scene symmetries (the centralizer $C(G)$), such as uniform outline dilation/erosion, missing objects, or swapped class names.

---

## Self-Tests

Verify FFT score exactness, numerical reversal invariance of the learned judge, multi-error recovery, exchange testing under asymmetric shadows, and custom error bases:

```bash
python tests.py
```

---

## Repository Structure

- `reversal_audit/`: Core PyTorch package (`judge.py`, `audit.py`, `exchange.py`, `search.py`, `reading.py`).
- `tests.py`: Standalone unit tests on synthetic scenes (no external data required).
- `textbook.py`: Classical regression ($F$-test / $\chi^2$ sandwich) baseline reader over the same judge score maps.
- `check_*.py`, `pop_check.py`, `time_check.py`: Reproducibility scripts for benchmark evaluation (configure `AUDIT_DATA_DIR`, `AUDIT_RUNS_DIR`, and `AUDIT_TOOLS_DIR` for local data paths).

---

## License

Released under the [MIT License](LICENSE).

---

## Citation

If you find this code useful in your research, please cite the paper and/or software archive (permanent Zenodo Concept DOI: [10.5281/zenodo.25721000](https://doi.org/10.5281/zenodo.25721000); v1.0.0 snapshot DOI: [10.5281/zenodo.25721001](https://doi.org/10.5281/zenodo.25721001)):

```bibtex
@article{deng2026symmetry,
  title={Auditing and Certifying Systematic Label Errors by Symmetry Reversal},
  author={Deng, Yongtao and Lei, Dajiang and Zhang, Liping and Li, Jiaxin and Li, Weisheng},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence (under review)},
  year={2026},
  url={https://github.com/Yongt-D/Symmetry-Reversal}
}

@software{deng2026symmetry_code,
  author={Deng, Yongtao and Lei, Dajiang and Zhang, Liping and Li, Jiaxin and Li, Weisheng},
  title={Symmetry-Reversal: Auditing and Certifying Systematic Label Errors by Symmetry Reversal},
  year={2026},
  publisher={Zenodo},
  version={v1.0.0},
  doi={10.5281/zenodo.25721000},
  url={https://doi.org/10.5281/zenodo.25721000}
}
```
