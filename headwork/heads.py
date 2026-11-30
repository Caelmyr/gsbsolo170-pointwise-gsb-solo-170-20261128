"""Photoelectric stop-frame head planner / reader for a looped film strip.

The module works entirely on the SilverStrip native detector raster (the
recorded original negative and its independent support mask).  It is used for
two jobs:

1. ``plan_install`` chooses one mounting hole on the main line and one on the
   secondary line from the candidate holes supplied for the machine, deriving
   each head's green-channel lamp threshold from the strip itself.

2. ``trial_verdict`` reads the two adopted holes directly from two real camera
   snapshots (using each snapshot's own gate anchor), reconstructs every
   plausible film transport between the snapshots, and decides whether the
   stop lamp may light.

Nothing in here invents readings: every pixel value comes from a recorded
image through its support mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json

import numpy as np


# --------------------------------------------------------------------------- #
# Geometry detection on the native raster
# --------------------------------------------------------------------------- #

def green(rgb):
    """Native detector green channel (8-bit, unchanged from the recorded PNG)."""
    return np.asarray(rgb)[..., 1].astype(np.int16)


def _runs(indices, gap=1):
    indices = list(indices)
    if not indices:
        return []
    runs = []
    start = prev = indices[0]
    for value in indices[1:]:
        if value > prev + gap:
            runs.append((start, prev))
            start = value
        prev = value
    runs.append((start, prev))
    return runs


def detect_perforations(g):
    """Return (top_centres_x, bottom_centres_x, top_y_centre, bottom_y_centre)."""
    dark = g < 90
    film_rows = np.where(dark.mean(axis=1) > 0.5)[0]
    film_cols = np.where(dark.mean(axis=0) > 0.35)[0]
    x0, x1 = int(film_cols.min()), int(film_cols.max())
    bright_fraction = (g[:, x0:x1 + 1] > 200).mean(axis=1)
    bands = [run for run in _runs(np.where(bright_fraction > 0.25)[0]) if run[1] - run[0] >= 8]
    if len(bands) < 2:
        raise ValueError("Could not locate the two perforation bands on the film body.")
    top_band, bottom_band = bands[0], bands[-1]

    def band_holes(yrun):
        y0, y1 = yrun
        band = g[y0:y1 + 1, :]
        bright_cols = np.where((band > 200).sum(axis=0) > 5)[0]
        centres = [round((a + b) / 2, 1) for a, b in _runs(bright_cols)]
        y_centre = round((y0 + y1) / 2, 1)
        return centres, int(y_centre)

    top_x, top_y = band_holes(top_band)
    bot_x, bot_y = band_holes(bottom_band)
    return top_x, bot_x, top_y, bot_y


def detect_frames(g, expected=None):
    """Detect picture-window rectangles ordered along the film.

    Each item is ``{x0, x1, y0, y1, anchor}``.  The anchor is the window
    centre; head offsets in the install sheet are expressed from it so the
    same relative point is read on every frame even though each frame's
    internal features differ.
    """
    dark = g < 90
    film_cols = np.where(dark.mean(axis=0) > 0.35)[0]
    fx0, fx1 = int(film_cols.min()), int(film_cols.max())

    row_mean = g[:, fx0:fx1 + 1].mean(axis=1)
    bright_rows = np.where(row_mean > 120)[0]
    row_runs = [(a, b) for a, b in _runs(bright_rows) if b - a > 80]
    core_y0, core_y1 = row_runs[0]

    # Matte joints (and the two outer margins) are vertically flat columns;
    # the textured blocks between consecutive flat runs are picture windows.
    core = g[core_y0:core_y1 + 1, fx0:fx1 + 1].astype(float)
    col_std = core.std(axis=0)
    flat_runs = [run for run in _runs(np.where(col_std < 2.0)[0]) if run[1] - run[0] >= 4]
    boundaries = [fx0 - 1] + [fx0 + round((a + b) / 2) for a, b in flat_runs] + [fx1 + 1]
    # Flat-run bounds give the window extents directly: flat matte columns are
    # outside every picture window, so the first/last textured column of each
    # block is the window edge (internal low-texture columns stay inside the
    # block and never reach the flat-run boundary).
    spans = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        block = [x for x in range(left + 1, right) if 0 <= x - fx0 < len(col_std)]
        textured = [x for x in block if col_std[x - fx0] >= 2.0]
        if len(textured) < 60:
            continue
        spans.append((textured[0], textured[-1]))
    if expected is not None:
        spans = spans[:expected]

    # Horizontal picture edges: row gradients restricted to window columns.
    row_score = np.abs(np.diff(g.astype(float), axis=0)).mean(axis=1)
    h_edges = _edge_peaks(row_score, 0, min_distance=80, count_hint=2)
    h_edges = [y for y in h_edges if core_y0 < y < core_y1]
    if len(h_edges) >= 2:
        win_y0, win_y1 = int(h_edges[0]), int(h_edges[-1])
    else:
        win_y0, win_y1 = int(core_y0 + 15), int(core_y1 - 13)

    frames = []
    for left, right in spans:
        x0, x1 = int(left), int(right)
        anchor = (int(round((x0 + x1) / 2)), int(round((win_y0 + win_y1) / 2)))
        frames.append({"x0": x0, "x1": x1, "y0": win_y0, "y1": win_y1,
                       "anchor": anchor})
    return frames


def _edge_peaks(score, offset, min_distance, count_hint):
    """Prominent gradient edges, strongest first, returned in position order."""
    threshold = np.percentile(score, 85)
    peaks = []
    for i in range(1, len(score) - 1):
        if score[i] >= threshold and score[i] >= score[i - 1] and score[i] >= score[i + 1]:
            peaks.append((float(score[i]), i + offset))
    peaks.sort(reverse=True)
    chosen = []
    for _, pos in peaks:
        if all(abs(pos - other) >= min_distance for other in chosen):
            chosen.append(int(pos))
        if len(chosen) >= max(count_hint, 2):
            break
    return sorted(chosen)

# --------------------------------------------------------------------------- #
# Scenario description
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Hole:
    """One mountable hole on one head line, in frame-anchor-relative pixels."""
    line: str                 # "main" or "sub"
    hole_id: str
    dx: int                   # horizontal offset from the frame anchor
    dy: int                   # vertical offset from the frame anchor
    drill: bool               # True = new hole must be drilled in the body

    def to_dict(self):
        return {"line": self.line, "hole_id": self.hole_id, "dx": self.dx,
                "dy": self.dy, "drill": bool(self.drill)}


@dataclass
class Scenario:
    name: str
    frame_anchors: list                     # [(x, y), ...] in the reference image
    frame_boxes: list                       # [[x0, y0, x1, y1], ...]
    gate_shifts: list                       # discrete vertical gate jumps (px)
    holes: list                             # list[Hole]
    key_frame: int                          # frame index that must survive sub loss
    support_missing_means_unknown: bool = True

    @property
    def n_frames(self):
        return len(self.frame_anchors)

    def holes_of(self, line):
        return [h for h in self.holes if h.line == line]


# --------------------------------------------------------------------------- #
# Reading a head across frames and gate positions
# --------------------------------------------------------------------------- #

def read_hole(rgb, valid, anchor, hole, gate_shift):
    """Read the native green value at one hole for one frame/gate position.

    Returns ``(green_or_None, supported)``.  An unsupported detector pixel
    (support mask gap) yields ``None`` — the lamp state is then unknown.
    """
    ax, ay = anchor
    x, y = ax + hole.dx, ay + hole.dy + gate_shift
    height, width = valid.shape
    if not (0 <= x < width and 0 <= y < height) or not bool(valid[y, x]):
        return None, False
    return int(green(rgb)[y, x]), True


def frame_samples(rgb, valid, scenario, hole, frame_index):
    """All supported green readings of one hole on one frame over gate shifts."""
    anchor = scenario.frame_anchors[frame_index]
    readings = []
    for shift in scenario.gate_shifts:
        value, supported = read_hole(rgb, valid, anchor, hole, shift)
        readings.append({"shift": shift, "green": value, "supported": supported})
    return readings


def supported_levels(readings):
    return [r["green"] for r in readings if r["supported"]]


def derive_threshold(levels_by_frame):
    """Single green lamp threshold separating the supplied frame level sets.

    ``levels_by_frame`` is a list (one entry per frame) of supported green
    values across every gate position.  The threshold is the midpoint of the
    widest empty gap that partitions the frames into a low and a high group;
    the returned margin is the raw 8-bit green clearance on either side.
    """
    points = []  # (green, frame)
    for frame, levels in enumerate(levels_by_frame):
        for value in levels:
            points.append((value, frame))
    points.sort()
    best = None
    for k in range(1, len(points)):
        low_value, low_frame = points[k - 1]
        high_value, high_frame = points[k]
        if high_value <= low_value:
            continue
        low_frames = {f for _, f in points[:k]}
        high_frames = {f for _, f in points[k:]}
        if low_frames & high_frames:
            continue  # a frame sits on both sides of this cut -> not valid
        threshold = (low_value + high_value) / 2
        margin = high_value - low_value
        if best is None or margin > best[0]:
            best = (margin, threshold, sorted(low_frames), sorted(high_frames))
    if best is None:
        return None
    margin, threshold, low_frames, high_frames = best
    return {"threshold": threshold, "margin": int(margin),
            "low_frames": low_frames, "high_frames": high_frames}


# --------------------------------------------------------------------------- #
# Lamp codes and single-recognition
# --------------------------------------------------------------------------- #

def lamp_state(value, threshold):
    if value is None:
        return None             # support gap -> lamp may be on OR off
    return 1 if value >= threshold else 0


def hole_frame_codes(rgb, valid, scenario, hole, threshold):
    """Per-frame lamp states across every gate position.

    Returns a list (per frame) of dicts:
      ``states``  - set of lamp states observed at supported pixels;
      ``unknown`` - a gate position lands on a support-mask gap, so at that
                    position the lamp could legitimately be on or off.
    """
    codes = []
    for frame in range(scenario.n_frames):
        states = set()
        unknown = False
        for reading in frame_samples(rgb, valid, scenario, hole, frame):
            if not reading["supported"]:
                unknown = True
            else:
                states.add(lamp_state(reading["green"], threshold))
        codes.append({"states": states, "unknown": unknown})
    return codes


def _possible_states(code):
    """All lamp states a frame can show, expanding support-gap wildcards."""
    out = set(code["states"])
    if code["unknown"]:
        out.update((0, 1))
    return out


def recognizable_frames(rgb, valid, scenario, main_hole, sub_hole,
                        main_threshold, sub_threshold):
    """Frames the full two-head pair can identify on its own.

    Frame ``f`` is single-recognisable only if, for **every** allowed gate
    position, the resulting two-lamp pattern (with support-mask wildcards
    expanded) can never also be produced by another frame at any gate
    position.
    """
    main_codes = hole_frame_codes(rgb, valid, scenario, main_hole, main_threshold)
    sub_codes = hole_frame_codes(rgb, valid, scenario, sub_hole, sub_threshold)

    def patterns_of(frame):
        return {m * 2 + s for m in _possible_states(main_codes[frame])
                for s in _possible_states(sub_codes[frame])}

    patterns = [patterns_of(f) for f in range(scenario.n_frames)]
    recognised = []
    collisions = {}
    for f in range(scenario.n_frames):
        others = set().union(*[patterns[o] for o in range(scenario.n_frames) if o != f])
        clash = sorted(patterns[f] & others)
        if not clash:
            recognised.append(f)
        else:
            collisions[f] = clash
    # Store explicit two-tuple patterns for the record.
    tuple_patterns = [
        {(code // 2, code % 2) for code in patterns[f]}
        for f in range(scenario.n_frames)
    ]
    return recognised, tuple_patterns, collisions


def main_only_recognises_key(rgb, valid, scenario, main_hole, main_threshold):
    """Can the main line alone identify the key frame if the sub line is dead?

    The main-lamp states of the key frame across every gate position (with
    support-gap wildcards expanded) must never overlap another frame's states.
    """
    codes = hole_frame_codes(rgb, valid, scenario, main_hole, main_threshold)
    key = scenario.key_frame

    def states_of(frame):
        out = set(codes[frame]["states"])
        if codes[frame]["unknown"]:
            out.update((0, 1))
        return out

    key_states = states_of(key)
    for other in range(scenario.n_frames):
        if other == key:
            continue
        if key_states & states_of(other):
            return False
    return True


# --------------------------------------------------------------------------- #
# Installation planning
# --------------------------------------------------------------------------- #

@dataclass
class HoleEvaluation:
    hole: Hole
    threshold: float
    margin: int
    low_frames: list
    high_frames: list
    levels_by_frame: list
    feasible: bool


def evaluate_hole(rgb, valid, scenario, hole):
    levels = []
    for frame in range(scenario.n_frames):
        levels.append(supported_levels(frame_samples(rgb, valid, scenario, hole, frame)))
    if any(len(v) == 0 for v in levels):
        return HoleEvaluation(hole, None, 0, [], [], levels, False)
    decision = derive_threshold(levels)
    if decision is None:
        return HoleEvaluation(hole, None, 0, [], [], levels, False)
    return HoleEvaluation(hole, decision["threshold"], decision["margin"],
                          decision["low_frames"], decision["high_frames"], levels, True)


@dataclass
class InstallPlan:
    main: HoleEvaluation
    sub: HoleEvaluation
    recognised_frames: list
    drill_count: int
    key_survives_sub_loss: bool
    patterns: list
    collisions: dict
    ranking_trace: list = field(default_factory=list)

    def to_dict(self):
        return {
            "main": _eval_dict(self.main),
            "sub": _eval_dict(self.sub),
            "recognised_frames": self.recognised_frames,
            "drill_count": self.drill_count,
            "key_survives_sub_loss": self.key_survives_sub_loss,
            "patterns": [sorted(list(p)) for p in self.patterns],
            "collisions": {str(k): v for k, v in self.collisions.items()},
            "ranking_trace": self.ranking_trace,
        }


def _eval_dict(ev):
    return {"hole": ev.hole.to_dict(), "threshold": ev.threshold, "margin": ev.margin,
            "low_frames": ev.low_frames, "high_frames": ev.high_frames,
            "levels_by_frame": ev.levels_by_frame, "feasible": ev.feasible}


def plan_install(rgb, valid, scenario):
    """Choose one main-line and one sub-line hole under the shift's priorities.

    Ranking (lexicographic):
      1. more frames the full two-head pair can single-recognise;
      2. fewer newly drilled holes;
      3. the key frame stays identifiable from the main line alone;
      4. larger worst-case green threshold margin (robustness tie-break).
    """
    main_evals = [evaluate_hole(rgb, valid, scenario, h) for h in scenario.holes_of("main")]
    sub_evals = [evaluate_hole(rgb, valid, scenario, h) for h in scenario.holes_of("sub")]
    main_evals = [e for e in main_evals if e.feasible]
    sub_evals = [e for e in sub_evals if e.feasible]
    if not main_evals or not sub_evals:
        raise ValueError("No feasible main/secondary hole with a separating threshold exists.")

    trace = []
    best = None
    for me in main_evals:
        for se in sub_evals:
            recognised, patterns, collisions = recognizable_frames(
                rgb, valid, scenario, me.hole, se.hole, me.threshold, se.threshold)
            drills = int(me.hole.drill) + int(se.hole.drill)
            key_ok = main_only_recognises_key(rgb, valid, scenario, me.hole, me.threshold)
            worst_margin = min(me.margin, se.margin)
            rank = (-len(recognised), drills, 0 if key_ok else 1, -worst_margin)
            trace.append({"main": me.hole.hole_id, "sub": se.hole.hole_id,
                          "recognised": recognised, "drills": drills,
                          "key_main_only": key_ok, "worst_margin": worst_margin,
                          "rank": list(rank)})
            if best is None or rank < best[0]:
                best = (rank, me, se, recognised, patterns, collisions, key_ok, drills)

    _, me, se, recognised, patterns, collisions, key_ok, drills = best
    return InstallPlan(me, se, recognised, drills, key_ok, patterns, collisions,
                       sorted(trace, key=lambda r: r["rank"]))


# --------------------------------------------------------------------------- #
# Persistence (the "Save finding" record the next shift reloads)
# --------------------------------------------------------------------------- #

def save_finding(path, scenario, plan, meta=None):
    payload = {
        "schema": "silverstrip-head-install-v1",
        "scenario": {
            "name": scenario.name,
            "frame_anchors": scenario.frame_anchors,
            "frame_boxes": scenario.frame_boxes,
            "gate_shifts": scenario.gate_shifts,
            "key_frame": scenario.key_frame,
            "holes": [h.to_dict() for h in scenario.holes],
        },
        "plan": plan.to_dict(),
        "meta": meta or {},
    }
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
    return payload


def load_finding(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


# --------------------------------------------------------------------------- #
# Trial run between two real snapshots
# --------------------------------------------------------------------------- #

def _snapshot_read(rgb, valid, gate_anchor, hole):
    """Read one adopted hole in a snapshot; (green_or_None, supported)."""
    x = gate_anchor[0] + hole.dx
    y = gate_anchor[1] + hole.dy
    height, width = valid.shape
    if not (0 <= x < width and 0 <= y < height) or not bool(valid[y, x]):
        return None, False
    return int(green(rgb)[y, x]), True


def _state_matches_frame(value, supported, levels, threshold):
    """Does one real head reading match a reference frame's green level set?

    ``levels`` are the supported reference greens of that frame across every
    allowed gate position.  An unsupported real reading (support-mask gap on
    the sub line) matches anything, exactly as the lamp could be on or off.
    """
    if not supported or value is None:
        return True
    observed = lamp_state(value, threshold)
    return any(lamp_state(level, threshold) == observed for level in levels)


def trial_verdict(snap1, snap2, finding, key_frame=None, advance_frames=(0, 1)):
    """Decide whether the second snapshot may light the stop lamp.

    ``snap1`` / ``snap2`` are dicts ``{rgb, valid, gate_anchor}``.  The film
    either slips in place (advance 0) or moves one frame along the loop
    (advance 1, wrapping from the last frame back to the first).  For every
    plausible starting frame consistent with both snapshots' real readings,
    we check whether the second frame is the key frame.

    Verdict:
      * ``confirm``  - every plausible transport ends on the key frame;
      * ``continue`` - no plausible transport ends on the key frame;
      * ``watch``    - some do and some do not;
      * ``mismatch`` - no transport explains the two snapshots at all.
    """
    spec = finding["scenario"]
    plan = finding["plan"]
    key = spec["key_frame"] if key_frame is None else key_frame
    n = len(spec["frame_anchors"])
    main_hole = Hole(**plan["main"]["hole"])
    sub_hole = Hole(**plan["sub"]["hole"])
    mt = plan["main"]["threshold"]
    st = plan["sub"]["threshold"]
    main_levels = plan["main"]["levels_by_frame"]
    sub_levels = plan["sub"]["levels_by_frame"]

    def observed(snap, hole):
        value, supported = _snapshot_read(snap["rgb"], snap["valid"],
                                          snap["gate_anchor"], hole)
        return value, supported

    m1 = observed(snap1, main_hole)
    s1 = observed(snap1, sub_hole)
    m2 = observed(snap2, main_hole)
    s2 = observed(snap2, sub_hole)

    def frame_matches(frame, m_read, s_read):
        return (_state_matches_frame(*m_read, main_levels[frame], mt)
                and _state_matches_frame(*s_read, sub_levels[frame], st))

    plausible = []       # (start_frame, advance, end_frame)
    for start in range(n):
        if not frame_matches(start, m1, s1):
            continue
        for advance in advance_frames:
            end = (start + advance) % n
            if not frame_matches(end, m2, s2):
                continue
            plausible.append((start, advance, end))

    obs_states = [
        [lamp_state(v, t) if sup else None
         for (v, sup), t in (((m1, mt), (s1, st)))],
        [lamp_state(v, t) if sup else None
         for (v, sup), t in (((m2, mt), (s2, st)))],
    ]
    if not plausible:
        return {"verdict": "mismatch", "observed": obs_states,
                "plausible_transports": [], "key_frame": key,
                "sub_missing": (not s1[1]) or (not s2[1])}
    ends = {item[2] for item in plausible}
    if ends == {key}:
        verdict = "confirm"
    elif key not in ends:
        verdict = "continue"
    else:
        verdict = "watch"
    return {"verdict": verdict, "observed": obs_states,
            "plausible_transports": plausible, "possible_second_frames": sorted(ends),
            "key_frame": key,
            "sub_missing": (not s1[1]) or (not s2[1])}
