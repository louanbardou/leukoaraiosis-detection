# leukoaraiosis-detection

Weakly supervised detection of white matter lesions in adolescents (ABCD Study): a Swin UNETR encoder trained from image-level labels, Grad-CAM maps, then pseudo-mask refinement.

Code is in `Leuko_abcd/`, numbered by phase (`phase1_2_build_manifest.py` to `phase5_pseudomask.py`).

```bash
pip install -r requirements.txt
```

No participant data is included. ABCD data requires an approved Data Use Certification. Paths are placeholders.
