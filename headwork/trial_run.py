#!/usr/bin/env python3
"""Trial-run verdict for the stop-frame lamp.

Usage:
  python3 trial_run.py install_sheet.json \
      --snap1 photo1.png --anchor1 x,y [--support1 mask1.png] \
      --snap2 photo2.png --anchor2 x,y [--support2 mask2.png]

The two snapshots are real camera photos (a normal full image plus its support
mask when available).  The adopted holes are fixed in the machine, so the two
head readings are taken directly from each snapshot at (gate anchor + hole
offset).  Every plausible transport between the photos — slip in place or one
frame forward, wrapping after the last frame — is reconstructed from the saved
two-head reading table, and the stop-lamp verdict follows the shift rules:

  confirm  - every plausible transport ends on the key frame;
  continue - none of them do;
  watch    - some do and some do not;
  mismatch - no transport explains the two photos.
A missing sub-line photo (support gap) is judged on the main line alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from headwork import heads  # noqa: E402


def load_rgb(path):
    path = Path(path)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_support(path, shape):
    if path is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(Image.open(path).convert("L"))
    if mask.shape != shape:
        raise SystemExit(f"Support mask {path} shape {mask.shape} != photo {shape}")
    return mask >= 128


def parse_anchor(text):
    x, y = text.split(",")
    return int(x.strip()), int(y.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("finding")
    ap.add_argument("--snap1", required=True)
    ap.add_argument("--anchor1", required=True)
    ap.add_argument("--support1")
    ap.add_argument("--snap2", required=True)
    ap.add_argument("--anchor2", required=True)
    ap.add_argument("--support2")
    args = ap.parse_args()

    finding = heads.load_finding(args.finding)
    rgb1 = load_rgb(args.snap1)
    rgb2 = load_rgb(args.snap2)
    snap1 = {"rgb": rgb1, "valid": load_support(args.support1, rgb1.shape[:2]),
             "gate_anchor": parse_anchor(args.anchor1)}
    snap2 = {"rgb": rgb2, "valid": load_support(args.support2, rgb2.shape[:2]),
             "gate_anchor": parse_anchor(args.anchor2)}

    verdict = heads.trial_verdict(snap1, snap2, finding)
    print(json.dumps(verdict, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
