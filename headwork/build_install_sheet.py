#!/usr/bin/env python3
"""Build the machine-ready photoelectric-head install sheet.

Usage:
  python3 build_install_sheet.py <reference.npy|reference.png> \
      [--scenario scenario.json] [--support mask.png] \
      [--out install_sheet.json] [--sheet-md install_sheet.md]

The reference image is the existing whole-strip negative on the SilverStrip
native detector grid.  Frame windows, registration anchors and perforation
geometry are detected from the raster; candidate mounting holes, gate jitter
positions and the key frame come from the scenario JSON (a documented default
for the N-6 strip is used when none is supplied).  Every lamp threshold is
derived from measured green-channel pixels, never assumed.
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


# Default machine scenario for the N-6 loop projector.
# Offsets are (dx, dy) pixels relative to each frame's detected anchor.
# drill=False marks an existing body hole; drill=True a new hole to make.
DEFAULT_SCENARIO = {
    "name": "N-6 loop projector",
    "key_frame": 0,
    "gate_shifts": [-8, 0, 8],
    "holes": [
        {"line": "main", "hole_id": "M-A", "dx": 0, "dy": 0, "drill": False},
        {"line": "main", "hole_id": "M-B", "dx": -30, "dy": 11, "drill": False},
        {"line": "main", "hole_id": "M-C", "dx": 15, "dy": -11, "drill": True},
        {"line": "main", "hole_id": "M-D", "dx": 0, "dy": -11, "drill": True},
        {"line": "sub", "hole_id": "S-A", "dx": -45, "dy": 11, "drill": False},
        {"line": "sub", "hole_id": "S-B", "dx": 0, "dy": 0, "drill": False},
        {"line": "sub", "hole_id": "S-C", "dx": 45, "dy": -11, "drill": True},
        {"line": "sub", "hole_id": "S-D", "dx": 0, "dy": -11, "drill": True},
    ],
}


def load_rgb(path):
    path = Path(path)
    if path.suffix == ".npy":
        rgb = np.load(path)
    else:
        rgb = np.asarray(Image.open(path).convert("RGB"))
    return np.asarray(rgb, dtype=np.uint8)


def load_support(path, shape):
    if path is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(Image.open(path).convert("L"))
    if mask.shape != shape:
        raise SystemExit(f"Support mask shape {mask.shape} != image shape {shape}")
    return mask >= 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--scenario")
    parser.add_argument("--support")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--out", default="/tmp/headwork/install_sheet.json")
    parser.add_argument("--sheet-md", default="/tmp/headwork/install_sheet.md")
    args = parser.parse_args()

    rgb = load_rgb(args.reference)
    valid = load_support(args.support, rgb.shape[:2])
    spec = DEFAULT_SCENARIO
    if args.scenario:
        with open(args.scenario, encoding="utf-8") as stream:
            spec = json.load(stream)

    g = heads.green(rgb)
    frames = heads.detect_frames(g, expected=args.frames)
    if len(frames) != args.frames:
        raise SystemExit(f"Detected {len(frames)} frames, expected {args.frames}.")
    top_x, bot_x, top_y, bot_y = heads.detect_perforations(g)

    holes = [heads.Hole(**item) for item in spec["holes"]]
    scenario = heads.Scenario(
        name=spec["name"],
        frame_anchors=[tuple(f["anchor"]) for f in frames],
        frame_boxes=[[f["x0"], f["y0"], f["x1"], f["y1"]] for f in frames],
        gate_shifts=list(spec["gate_shifts"]),
        holes=holes,
        key_frame=int(spec["key_frame"]),
    )

    # Full per-hole engineering table for the sheet.
    hole_table = []
    for hole in holes:
        ev = heads.evaluate_hole(rgb, valid, scenario, hole)
        hole_table.append({
            "hole": hole.to_dict(),
            "feasible": ev.feasible,
            "threshold": ev.threshold,
            "margin_green": ev.margin,
            "lamp_low_frames": ev.low_frames,
            "lamp_high_frames": ev.high_frames,
            "green_by_frame_by_gate": [
                frame_readings(rgb, valid, scenario, hole, f)
                for f in range(scenario.n_frames)
            ],
        })

    plan = heads.plan_install(rgb, valid, scenario)
    payload = heads.save_finding(args.out, scenario, plan, meta={
        "detected_perforations": {
            "top_x_centres": top_x, "bottom_x_centres": bot_x,
            "top_y_centre": top_y, "bottom_y_centre": bot_y,
        },
        "hole_evaluations": hole_table,
        "reference": str(args.reference),
    })

    render_markdown(args.sheet_md, scenario, plan, hole_table, payload)
    print(json.dumps({
        "sheet": args.out, "markdown": args.sheet_md,
        "main": plan.main.hole.hole_id, "sub": plan.sub.hole.hole_id,
        "recognised_frames": plan.recognised_frames,
        "drill_count": plan.drill_count,
        "key_survives_sub_loss": plan.key_survives_sub_loss,
    }, ensure_ascii=False, indent=2))


def frame_readings(rgb, valid, scenario, hole, frame):
    return [
        {"gate_shift": r["shift"], "green": r["green"], "supported": r["supported"]}
        for r in heads.frame_samples(rgb, valid, scenario, hole, frame)
    ]


def render_markdown(path, scenario, plan, hole_table, payload):
    lines = []
    lines.append(f"# 光电头装机单 — {scenario.name}")
    lines.append("")
    lines.append("读数规则：用探测器原图中心像素的绿通道 8-bit 值，达到该孔门限即亮灯（1），否则灭（0）；"
                 "支持罩缺读的一路亮灭均可能。")
    lines.append("")
    lines.append("## 画格与原图定位点")
    lines.append("")
    lines.append("| 画格序号 | 定位点 (x, y) | 画面窗口 (x0,y0,x1,y1) |")
    lines.append("|---|---|---|")
    for i, (anchor, box) in enumerate(zip(scenario.frame_anchors, scenario.frame_boxes)):
        tag = "（重点格）" if i == scenario.key_frame else ""
        lines.append(f"| {i}{tag} | {anchor[0]}, {anchor[1]} | {box[0]},{box[1]},{box[2]},{box[3]} |")
    lines.append("")
    lines.append(f"片门上下窜动离散位置（纵向像素位移）：{scenario.gate_shifts}；"
                 "每个位置两个光电头随同一画格一起窜。")
    lines.append("")
    lines.append("## 可装孔位评估（每线只装一处）")
    lines.append("")
    lines.append("| 线 | 孔号 | 横偏移 dx | 纵偏移 dy | 绿通道门限 | 门限裕量 | 灭灯画格 | 亮灯画格 | 是否新钻孔 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in hole_table:
        h = row["hole"]
        if not row["feasible"]:
            lines.append(f"| {h['line']} | {h['hole_id']} | {h['dx']} | {h['dy']} | 不可行 | - | - | - | "
                         f"{'是' if h['drill'] else '否'} |")
            continue
        lines.append(
            f"| {h['line']} | {h['hole_id']} | {h['dx']} | {h['dy']} | {row['threshold']:g} | "
            f"{row['margin_green']} | {row['lamp_low_frames']} | {row['lamp_high_frames']} | "
            f"{'是' if h['drill'] else '否'} |")
    lines.append("")
    lines.append("## 当班裁定：实际安装的两个孔")
    lines.append("")
    for label, ev in (("主线", plan.main), ("副线", plan.sub)):
        h = ev.hole
        lines.append(f"- **{label} {h.hole_id}**：相对定位点偏移 (dx={h.dx}, dy={h.dy})，"
                     f"绿通道门限 G ≥ {ev.threshold:g} 亮灯，"
                     f"{'需要新钻孔' if h.drill else '利用现成孔位，不钻孔'}，"
                     f"门限裕量 {ev.margin} 个绿阶。")
    lines.append("")
    lines.append(f"- 新钻孔总数：**{plan.drill_count}**")
    lines.append(f"- 双头能单独认出的画格：**{plan.recognised_frames}**（全部 {scenario.n_frames} 格的双灯读法见下）")
    lines.append(f"- 副线断掉时，主线单独认出重点格 {scenario.key_frame}："
                 f"**{'能' if plan.key_survives_sub_loss else '不能'}**")
    lines.append("")
    lines.append("## 各画格双头读法（原图原码，门限判定）")
    lines.append("")
    lines.append("| 画格 | 主线灯 | 副线灯 | 双灯码 (主,副) |")
    lines.append("|---|---|---|---|")
    for i, pattern in enumerate(plan.patterns):
        codes = sorted(pattern)
        main_states = sorted({m for m, s in codes})
        sub_states = sorted({s for m, s in codes})
        tag = "（重点格）" if i == scenario.key_frame else ""
        lines.append(f"| {i}{tag} | {main_states} | {sub_states} | {codes} |")
    lines.append("")
    lines.append("> 双灯码在所有允许片门位置上对每格唯一，且与其它格互不相同，故这些格可由双头单独认出。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
