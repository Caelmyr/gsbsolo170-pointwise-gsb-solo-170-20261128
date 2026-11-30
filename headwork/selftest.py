#!/usr/bin/env python3
"""Self-tests for the head planning and trial-verdict logic.

Run: python3 -I headwork/selftest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from headwork import heads  # noqa: E402


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print(f"  ok - {label}")


def main():
    rgb = np.load("/tmp/analyze/n6_original.npy")
    valid = np.ones(rgb.shape[:2], dtype=bool)
    g = heads.green(rgb)

    print("geometry")
    frames = heads.detect_frames(g, expected=3)
    check([f["x0"] for f in frames] == [46, 175, 303], "frame left edges")
    check([f["x1"] for f in frames] == [156, 285, 413], "frame right edges")
    check([f["y0"] for f in frames] == [73, 73, 73], "frame tops")
    check([f["y1"] for f in frames] == [218, 218, 218], "frame bottoms")
    check([f["anchor"] for f in frames] == [(101, 146), (230, 146), (358, 146)],
          "frame anchors")
    top_x, bot_x, top_y, bot_y = heads.detect_perforations(g)
    check(len(top_x) == 15 and len(bot_x) == 15, "15 perforation columns per band")
    check(top_y == 43 and bot_y == 245, "perforation band centres")

    print("planning")
    holes = [
        heads.Hole("main", "M-A", 0, 0, False),
        heads.Hole("main", "M-B", -30, 11, False),
        heads.Hole("main", "M-C", 15, -11, True),
        heads.Hole("main", "M-D", 0, -11, True),
        heads.Hole("sub", "S-A", -45, 11, False),
        heads.Hole("sub", "S-B", 0, 0, False),
        heads.Hole("sub", "S-C", 45, -11, True),
        heads.Hole("sub", "S-D", 0, -11, True),
    ]
    scenario = heads.Scenario(
        "N-6", [f["anchor"] for f in frames],
        [[f["x0"], f["y0"], f["x1"], f["y1"]] for f in frames],
        [-8, 0, 8], holes, key_frame=0)
    plan = heads.plan_install(rgb, valid, scenario)
    check(plan.recognised_frames == [0, 1, 2], "all three frames single-recognisable")
    check(plan.drill_count == 1, "only one new hole drilled")
    check(plan.main.hole.hole_id == "M-A", "main line uses existing hole M-A")
    check(plan.sub.hole.hole_id == "S-C", "secondary line uses new hole S-C")
    check(plan.key_survives_sub_loss is True, "key frame identifiable from main alone")
    expected_codes = [{(1, 0)}, {(0, 0)}, {(0, 1)}]
    check([set(p) for p in plan.patterns] == expected_codes, "unique two-lamp codes")
    # zero-drill combos must not beat the one-drill full-recognition choice
    zero_drill = [t for t in plan.ranking_trace if t["drills"] == 0]
    check(all(len(t["recognised"]) < 3 for t in zero_drill),
          "zero-drill combos recognise fewer frames")

    print("thresholds are measured, not assumed")
    for ev in (plan.main, plan.sub):
        for levels in ev.levels_by_frame:
            check(all(0 <= v <= 255 for v in levels), "green values in 8-bit range")
        low_max = max(max(ev.levels_by_frame[f]) for f in ev.low_frames)
        high_min = min(min(ev.levels_by_frame[f]) for f in ev.high_frames)
        check(low_max < ev.threshold <= high_min, "threshold separates lamp groups")

    print("trial verdicts")
    anchors = scenario.frame_anchors

    def snap(frame, shift=0, sub_gap=False):
        anchor = (anchors[frame][0], anchors[frame][1] + shift)
        mask = np.ones(rgb.shape[:2], bool)
        if sub_gap:
            mask[anchor[1] + plan.sub.hole.dy, anchor[0] + plan.sub.hole.dx] = False
        return {"rgb": rgb, "valid": mask, "gate_anchor": anchor}

    finding = {"scenario": {
        "frame_anchors": anchors, "key_frame": 0,
        "gate_shifts": scenario.gate_shifts,
        "holes": [h.to_dict() for h in holes]},
        "plan": plan.to_dict()}
    check(heads.trial_verdict(snap(0), snap(0, 8), finding)["verdict"] == "confirm",
          "key frame over jitter confirms")
    check(heads.trial_verdict(snap(2), snap(0), finding)["verdict"] == "confirm",
          "wrap-around onto key frame confirms")
    check(heads.trial_verdict(snap(1), snap(2), finding)["verdict"] == "continue",
          "non-key transport continues")
    check(heads.trial_verdict(snap(0), snap(2), finding)["verdict"] == "mismatch",
          "impossible two-photo sequence is a mismatch")
    gap = heads.trial_verdict(snap(1, sub_gap=True), snap(2, 8, sub_gap=True), finding)
    check(gap["verdict"] == "continue" and gap["sub_missing"] is True,
          "sub-line gap judged on main line alone")

    print("support wildcard")
    ev_main = plan.main
    codes = heads.hole_frame_codes(rgb, valid, scenario, plan.sub.hole, plan.sub.threshold)
    check(all(not c["unknown"] for c in codes), "full mask means no unknown lamps")
    gap_mask = np.ones(rgb.shape[:2], bool)
    a = anchors[0]
    gap_mask[a[1] + plan.sub.hole.dy, a[0] + plan.sub.hole.dx] = False
    codes_gap = heads.hole_frame_codes(rgb, gap_mask, scenario, plan.sub.hole,
                                       plan.sub.threshold)
    check(codes_gap[0]["unknown"] is True, "gapped support marks lamp unknown")

    print("\nAll self-tests passed.")


if __name__ == "__main__":
    main()
