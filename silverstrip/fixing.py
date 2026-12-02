"""Reusable SilverStrip fixing-bath (定影小浴) order, joint kinetics and return review.

The bench runs one small fixing bath with a single measured activity ``k``.
Three marked gray cells are read on every 144x64 program teaching card:

* ``U`` - the background whose challenge flash was blocked (本底);
* ``C`` - the same-material cell that received the standard challenge flash;
* ``S`` - the unchallenged image-tone step (画影阶).

Densities use the SAME photo's real U (linear detector gray codes, never a
different capture's reference):

    H = ln(U / C)  (challenged residual fog 残雾)
    V = ln(U / S)  (image density 画影)

The one-activity bench model is

    H(t) = H0 * exp(-k t)
    V(t) = V0 * exp(-k t / 2)

so the zero-time and the practical trial reading must jointly support ONE
triple (H0, V0, k); no branch-specific exit time is allowed.  Gray codes are
usable only inside 1..254 and each code carries a half-code allowance; cells
without original support or outside the range stay pending (待补).

The formal order is one 0.5..5 minute bath; the actual exit may sit 0.5 minute
before or after the order time while remaining inside the trip range.  The
two goals are V >= 0.64 for display and H <= 0.25 for research-archive intake;
when they cannot both be guaranteed the order records one adopted time and
one commitment plus the use that is lost.
"""

from collections.abc import Mapping
import math

import numpy as np
from scipy.optimize import least_squares

from .contact import match_native
from .values import InputError, integer, member, rounded, text_value, value_range


ORDER_SCHEMA = "silverstrip.fixing-order/v1"

# ---- Program teaching-card geometry (144 columns x 64 rows) ---------------
CARD_WIDTH = 144
CARD_HEIGHT = 64
CELL_ROW = 28
CELL_COLUMNS = (("U", 22), ("C", 43), ("S", 65))
# Pixel pairs are [x (column), y (row)] in the app's coordinate convention.
CELL_POINTS = {role: [column, CELL_ROW] for role, column in CELL_COLUMNS}
STRIP_NUMBER_POINT = [24, 49]      # 同批条号 anchor
FLASH_SIGNATURE_POINT = [102, 49]  # 挑战闪光实证签 anchor
WITNESS_POINTS = {
    "strip_number": STRIP_NUMBER_POINT,
    "flash_signature": FLASH_SIGNATURE_POINT,
}
MARK_ROLES = ("U", "C", "S", "strip_number", "flash_signature")
MARK_POINTS = {**CELL_POINTS, **WITNESS_POINTS}

# Standard real-flash witness sample RGB supplied with this exercise.
STANDARD_FLASH_RGB = (211, 146, 38)
# Archived ink RGB of the same-batch strip-number anchor painted by the card
# generator.  The engine never assumes it: it is the actually read value that
# gets archived in the order and compared on the return strip.
STRIP_NUMBER_RGB = (46, 40, 34)

# ---- Bench rules (fixed by the work brief) --------------------------------
CODE_MIN = 1
CODE_MAX = 254
CODE_HALF = 0.5
K_MIN = 0.20
K_MAX = 0.55
BATH_MIN = 0.5
BATH_MAX = 5.0
EXIT_JITTER = 0.5
V_DISPLAY_MIN = 0.64
H_ARCHIVE_MAX = 0.25
RGB_TOLERANCE_DEFAULT = 10.0
TIME_TOLERANCE_DEFAULT = 0.25

COMMITMENTS = {
    "display_V": {
        "key": "display_V",
        "label": "Display commitment: image density V >= 0.64",
        "metric": "V",
        "target": V_DISPLAY_MIN,
        "requirement": "V >= 0.64",
        "worst_direction": "min",
        "lost_use": "The research-archive route is chosen; the strip cannot serve the display grade (V >= 0.64).",
    },
    "archive_H": {
        "key": "archive_H",
        "label": "Research-archive commitment: challenged residual fog H <= 0.25",
        "metric": "H",
        "target": H_ARCHIVE_MAX,
        "requirement": "H <= 0.25",
        "worst_direction": "max",
        "lost_use": "The display use (image density V >= 0.64 for presentation) is lost; the strip is admitted to the research archive only.",
    },
}


# ---------------------------------------------------------------------------
# Small geometry / colour helpers
# ---------------------------------------------------------------------------

def parse_rgb(value, label="Standard flash signature RGB"):
    """Accept [r, g, b], (r, g, b) or 'r,g,b'; return three ints in 0..255."""
    if value is None:
        return [int(c) for c in STANDARD_FLASH_RGB]
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",")]
        if len(parts) != 3:
            raise InputError(f"{label} must be three R,G,B values.")
        raw = parts
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        raw = value
    else:
        raise InputError(f"{label} must be three R,G,B values.")
    channels = []
    for item in raw:
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{label} must contain numeric channels.") from exc
        channel = int(round(number))
        if not 0 <= channel <= 255 or abs(number - channel) > 1e-6:
            raise InputError(f"{label} channels must be whole codes from 0 to 255.")
        channels.append(channel)
    return channels


def as_xy(point, shape, label):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise InputError(f"{label} must be an [x, y] pixel pair.")
    x = integer(point[0], f"{label} x (column)", 0, shape[1] - 1)
    y = integer(point[1], f"{label} y (row)", 0, shape[0] - 1)
    return x, y


def resolve_role_points(payload, roles, defaults, shape, label):
    """Map role names to [x, y]; unspecified roles fall back to card geometry."""
    source = payload if isinstance(payload, Mapping) else {}
    resolved = {}
    for role in roles:
        candidate = source.get(role) if hasattr(source, "get") else None
        if candidate is None:
            candidate = defaults[role]
        resolved[role] = as_xy(candidate, shape, f"{label} '{role}'")
    return resolved


def window_mask(shape, x, y, radius):
    """Circular sampling window centred on (x, y), clipped to the image."""
    height, width = shape
    radius = max(0, int(radius))
    mask = np.zeros(shape, dtype=bool)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    rows, cols = np.mgrid[y0:y1, x0:x1]
    mask[y0:y1, x0:x1] = (rows - y) ** 2 + (cols - x) ** 2 <= radius ** 2
    return mask


def _window_pixels(frame, x, y, radius):
    mask = window_mask(frame.shape, x, y, radius) & np.asarray(frame.valid, dtype=bool)
    return frame.rgb[mask], mask


def read_gray_cell(frame, xy, radius):
    """Read one neutral gray cell: median linear detector gray code + status."""
    x, y = xy
    pixels, _ = _window_pixels(frame, x, y, radius)
    centre_supported = bool(frame.valid[y, x])
    centre_rgb = [int(v) for v in frame.rgb[y, x]] if centre_supported else None
    centre_code = float(frame.rgb[y, x].mean()) if centre_supported else None
    if pixels.shape[0] == 0:
        return {
            "x": x, "y": y, "supported": False, "window_pixels": 0,
            "centre_rgb": centre_rgb, "median_rgb": None,
            "centre_code": None, "code": None,
            "status": "pending_no_support",
            "status_text": "No original detector support at this cell; re-shoot or supply the mask.",
        }
    median_rgb = np.median(pixels, axis=0)
    code = float(np.median(pixels.mean(axis=1)))
    if centre_code is None or not (CODE_MIN <= centre_code <= CODE_MAX):
        status = "pending_out_of_range"
        text = f"Gray code {centre_code:g} is outside the usable {CODE_MIN}..{CODE_MAX} interval; the cell is待补."
    else:
        status = "measured"
        text = "Measured within the usable linear code interval."
    return {
        "x": x, "y": y, "supported": True, "window_pixels": int(pixels.shape[0]),
        "centre_rgb": centre_rgb,
        "median_rgb": [rounded(float(v), 2) for v in median_rgb],
        "centre_code": rounded(centre_code, 3), "code": rounded(code, 4),
        "status": status, "status_text": text,
    }


def read_rgb_mark(frame, xy, radius):
    """Read a coloured witness mark (strip number or flash signature)."""
    x, y = xy
    pixels, _ = _window_pixels(frame, x, y, radius)
    centre_supported = bool(frame.valid[y, x])
    centre_rgb = [int(v) for v in frame.rgb[y, x]] if centre_supported else None
    if pixels.shape[0] == 0:
        return {
            "x": x, "y": y, "supported": False, "window_pixels": 0,
            "centre_rgb": centre_rgb, "median_rgb": None, "channel_spread": None,
        }
    median_rgb = [int(round(float(v))) for v in np.median(pixels, axis=0)]
    return {
        "x": x, "y": y, "supported": True, "window_pixels": int(pixels.shape[0]),
        "centre_rgb": centre_rgb, "median_rgb": median_rgb,
        "channel_spread": int(max(median_rgb) - min(median_rgb)),
    }


def code_band(code, half=CODE_HALF):
    """Half-code tolerance interval clipped to the usable detector range."""
    value = float(code)
    return (max(float(CODE_MIN), value - half), min(float(CODE_MAX), value + half))


def density_from_codes(u_code, other_code):
    """H = ln(U/C) or V = ln(U/S) from one photo's own codes."""
    if u_code is None or other_code is None:
        return None
    u, other = float(u_code), float(other_code)
    if u <= 0 or other <= 0:
        return None
    return math.log(u / other)


def density_band(u_code, other_code):
    """Extrema of ln(U/other) when each integer code may move by half a code."""
    u_lo, u_hi = code_band(u_code)
    o_lo, o_hi = code_band(other_code)
    return (math.log(u_lo / o_hi), math.log(u_hi / o_lo))


def _round(value, digits=6):
    """rounded() that passes missing reads through as JSON null."""
    return rounded(value, digits) if value is not None else None


def photo_densities(cells):
    """Build H/V and their half-code bands from a photo's U/C/S reads."""
    u = cells["U"]["code"]
    h = density_from_codes(u, cells["C"]["code"])
    v = density_from_codes(u, cells["S"]["code"])
    return {
        "H": h, "V": v,
        "H_band": density_band(u, cells["C"]["code"]) if h is not None else None,
        "V_band": density_band(u, cells["S"]["code"]) if v is not None else None,
    }


def rgb_distance(observed, reference):
    if not observed or not reference or len(observed) != 3 or len(reference) != 3:
        return None
    return max(abs(int(observed[i]) - int(reference[i])) for i in range(3))


def evaluate_flash_mark(mark, standard_rgb, tolerance):
    """The flash witness must actually photograph the standard sample RGB.

    A blank/low-chroma signature never proves the challenge flash fired.
    """
    observed = mark.get("median_rgb")
    distance = rgb_distance(observed, standard_rgb)
    spread = mark.get("channel_spread")
    target_spread = max(standard_rgb) - min(standard_rgb)
    blank = bool(
        mark.get("supported")
        and observed is not None
        and (
            (spread is not None and spread <= 18)
            or (distance is not None and distance > max(2.0 * tolerance, 60.0)
                and (spread is None or spread < max(24, int(0.25 * target_spread))))
        )
    )
    match = bool(mark.get("supported") and distance is not None and distance <= tolerance)
    return {
        "observed_rgb": observed, "standard_rgb": [int(c) for c in standard_rgb],
        "max_channel_diff": distance, "tolerance": tolerance,
        "channel_spread": spread, "blank_signature": blank,
        "flash_proven": bool(match and not blank),
        "match": match,
    }


# ---------------------------------------------------------------------------
# Joint kinetics
# ---------------------------------------------------------------------------

def joint_fit(h0_obs, v0_obs, ht_obs, vt_obs, t_test):
    """Fit ONE shared (H0, V0, k) to the zero and trial density observations."""
    def residuals(parameters):
        h0, v0, k = parameters
        return np.array([
            h0 - h0_obs,
            v0 - v0_obs,
            h0 * math.exp(-k * t_test) - ht_obs,
            v0 * math.exp(-k * t_test / 2.0) - vt_obs,
        ])

    solution = least_squares(
        residuals,
        [h0_obs, v0_obs, 0.345],
        bounds=([1e-4, 1e-4, K_MIN], [12.0, 12.0, K_MAX]),
        xtol=1e-12, ftol=1e-12, gtol=1e-12,
    )
    h0, v0, k = (float(value) for value in solution.x)
    return {
        "method": "joint least squares of H and V at t=0 and the practical trial time",
        "H0": h0, "V0": v0, "k": k,
        "branch_k_H": math.log(h0_obs / ht_obs) / t_test,
        "branch_k_V": 2.0 * math.log(v0_obs / vt_obs) / t_test,
        "optimizer_cost": float(solution.cost),
        "verified_k_range": [K_MIN, K_MAX],
    }


def joint_k_band(h0_band, ht_band, v0_band, vt_band, t_test):
    """Interval of common k compatible with every half-code density band."""
    h0_lo, h0_hi = h0_band
    ht_lo, ht_hi = ht_band
    v0_lo, v0_hi = v0_band
    vt_lo, vt_hi = vt_band
    k_h_low = math.log(h0_lo / ht_hi) / t_test
    k_h_high = math.log(h0_hi / ht_lo) / t_test
    k_v_low = 2.0 * math.log(v0_lo / vt_hi) / t_test
    k_v_high = 2.0 * math.log(v0_hi / vt_lo) / t_test
    low = max(K_MIN, k_h_low, k_v_low)
    high = min(K_MAX, k_h_high, k_v_high)
    if low > high + 1e-9:
        return None
    return [rounded(low, 6), rounded(high, 6)]


def basis_code_residuals(fit, zero_cells, test_cells, t_test):
    """Reconstruct C/S codes from the shared triple and each photo's own U."""
    h0, v0, k = fit["H0"], fit["V0"], fit["k"]
    rows = []
    max_abs = 0.0
    for photo, t, cells in (("zero", 0.0, zero_cells), ("trial", float(t_test), test_cells)):
        u = float(cells["U"]["code"])
        h_pred = h0 * math.exp(-k * t)
        v_pred = v0 * math.exp(-k * t / 2.0)
        c_pred = u * math.exp(-h_pred)
        s_pred = u * math.exp(-v_pred)
        for role, observed, predicted in (
            ("C", float(cells["C"]["code"]), c_pred),
            ("S", float(cells["S"]["code"]), s_pred),
        ):
            difference = observed - predicted
            max_abs = max(max_abs, abs(difference))
            rows.append({
                "photo": photo, "t_minutes": rounded(t, 4), "cell": role,
                "observed_code": observed, "predicted_code": rounded(predicted, 3),
                "code_difference": rounded(difference, 3),
                "half_code_limit": CODE_HALF,
                "within_half_code": bool(abs(difference) <= CODE_HALF + 1e-6),
            })
    return rounded(max_abs, 4), rows


def order_actual_window(order_minutes):
    """Order time plus the permitted +/-0.5 min exit jitter, clipped to trip."""
    order = value_range(order_minutes, "Formal order time", BATH_MIN, BATH_MAX)
    low = max(BATH_MIN, order - EXIT_JITTER)
    high = min(BATH_MAX, order + EXIT_JITTER)
    return order, [rounded(low, 4), rounded(high, 4)]


def envelope_extremes(t_test, h0_band, ht_band, v0_band, vt_band, k_band, t_low, t_high, fit):
    """Correlated worst cases over the supported (H0,k)/(V0,k) parameter set.

    Independent corner combinations would pair an intercept extreme with a k
    that the same trial observation forbids; instead we sweep k and keep the
    feasible intercept interval implied by the trial reading.
    """
    k_lo, k_hi = k_band if k_band else [K_MIN, K_MAX]
    k_values = np.linspace(k_lo, k_hi, 241)

    h_worst = -math.inf
    h_pair = None
    for k in k_values:
        h0_low = max(h0_band[0], ht_band[0] * math.exp(float(k) * t_test))
        h0_high = min(h0_band[1], ht_band[1] * math.exp(float(k) * t_test))
        if h0_low <= h0_high + 1e-12:
            value = h0_high * math.exp(-float(k) * t_low)  # H is largest at earliest exit
            if value > h_worst:
                h_worst, h_pair = value, (h0_high, float(k))

    v_worst = math.inf
    v_pair = None
    for k in k_values:
        v0_low = max(v0_band[0], vt_band[0] * math.exp(float(k) * t_test / 2.0))
        v0_high = min(v0_band[1], vt_band[1] * math.exp(float(k) * t_test / 2.0))
        if v0_low <= v0_high + 1e-12:
            value = v0_low * math.exp(-float(k) * t_high / 2.0)  # V is smallest at latest exit
            if value < v_worst:
                v_worst, v_pair = value, (v0_low, float(k))

    return {
        "H_nominal_worst": fit["H0"] * math.exp(-fit["k"] * t_low),
        "V_nominal_worst": fit["V0"] * math.exp(-fit["k"] * t_high / 2.0),
        "H_envelope_worst": h_worst if math.isfinite(h_worst) else None,
        "V_envelope_worst": v_worst if math.isfinite(v_worst) else None,
        "H_worst_parameter_pair": [rounded(h_pair[0], 5), rounded(h_pair[1], 5)] if h_pair else None,
        "V_worst_parameter_pair": [rounded(v_pair[0], 5), rounded(v_pair[1], 5)] if v_pair else None,
    }


def commitment_row(key, order_minutes, window, extremes, fit):
    spec = COMMITMENTS[key]
    target = spec["target"]
    if key == "archive_H":
        nominal_worst = extremes["H_nominal_worst"]
        envelope_worst = extremes["H_envelope_worst"]
        nominal_ok = nominal_worst <= target + 1e-9
        envelope_ok = envelope_worst is not None and envelope_worst <= target + 1e-9
        margin_nominal = target - nominal_worst
        margin_envelope = (target - envelope_worst) if envelope_worst is not None else None
        crossing = math.log(fit["H0"] / target) / fit["k"] if fit["H0"] > target else 0.0
    else:
        nominal_worst = extremes["V_nominal_worst"]
        envelope_worst = extremes["V_envelope_worst"]
        nominal_ok = nominal_worst >= target - 1e-9
        envelope_ok = envelope_worst is not None and envelope_worst >= target - 1e-9
        margin_nominal = nominal_worst - target
        margin_envelope = (envelope_worst - target) if envelope_worst is not None else None
        crossing = 2.0 * math.log(fit["V0"] / target) / fit["k"] if fit["V0"] > target else 0.0
    return {
        "commitment": key,
        "requirement": spec["requirement"],
        "target": target,
        "nominal_crossing_time_min": rounded(crossing, 4),
        "order_minutes": rounded(order_minutes, 3),
        "actual_window_minutes": window,
        "nominal_worst_value": rounded(nominal_worst, 6),
        "envelope_worst_value": rounded(envelope_worst, 6) if envelope_worst is not None else None,
        "guaranteed_nominal": bool(nominal_ok),
        "guaranteed_envelope": bool(envelope_ok),
        "margin_nominal": rounded(margin_nominal, 5),
        "margin_envelope": rounded(margin_envelope, 5) if margin_envelope is not None else None,
    }


def guaranteed_order_ranges(t_test, bands, k_band, fit):
    """Scan order times and return contiguous ranges that guarantee each goal."""
    h0b, htb = bands["H0"], bands["Ht"]
    v0b, vtb = bands["V0"], bands["Vt"]
    grid = np.linspace(BATH_MIN, BATH_MAX, 451)  # 0.01 min steps with exact endpoints
    ranges = {"display_V": [], "archive_H": []}
    current = {key: None for key in ranges}
    for order in grid:
        _, window = order_actual_window(float(order))
        extremes = envelope_extremes(
            t_test, h0b, htb, v0b, vtb, k_band, window[0], window[1], fit,
        )
        flags = {
            "display_V": extremes["V_envelope_worst"] is not None
            and extremes["V_envelope_worst"] >= V_DISPLAY_MIN - 1e-9,
            "archive_H": extremes["H_envelope_worst"] is not None
            and extremes["H_envelope_worst"] <= H_ARCHIVE_MAX + 1e-9,
        }
        for key, ok in flags.items():
            if ok and current[key] is None:
                current[key] = [float(order), float(order)]
            elif ok:
                current[key][1] = float(order)
            elif not ok and current[key] is not None:
                ranges[key].append([rounded(current[key][0], 2), rounded(current[key][1], 2)])
                current[key] = None
    for key, open_range in current.items():
        if open_range is not None:
            ranges[key].append([rounded(open_range[0], 2), rounded(open_range[1], 2)])
    return ranges


def time_interval_for_density_band(intercept, density_band, k, branch):
    """Propagate a half-code density band to an implied exit-time interval."""
    d_low, d_high = density_band
    if branch == "H":  # H = H0 exp(-k t) -> t = ln(H0/H)/k
        t_low = math.log(intercept / d_high) / k
        t_high = math.log(intercept / d_low) / k
    else:              # V = V0 exp(-k t/2) -> t = 2 ln(V0/V)/k
        t_low = 2.0 * math.log(intercept / d_high) / k
        t_high = 2.0 * math.log(intercept / d_low) / k
    return [rounded(t_low, 4), rounded(t_high, 4)]


# ---------------------------------------------------------------------------
# Evidence planes shared by the two operations
# ---------------------------------------------------------------------------

def evidence_arrays(frame, points, radius, bad_roles=()):
    height, width = frame.shape
    gray = frame.rgb.mean(axis=2).astype(np.float32)
    selection = np.zeros((height, width), dtype=bool)
    uncertain = np.zeros((height, width), dtype=bool)
    highlight = max(3, int(radius) + 2)
    for role, xy in points.items():
        mask = window_mask(frame.shape, xy[0], xy[1], highlight)
        selection |= mask
        if role in bad_roles:
            uncertain |= mask
    return {
        "main": gray,
        "support": np.asarray(frame.valid, dtype=bool),
        "selection": selection,
        "uncertain": uncertain,
    }


def _cell_table(photo, t_minutes, cells, densities):
    rows = []
    for role in ("U", "C", "S"):
        read = cells[role]
        row = {
            "photo": photo, "t_minutes": t_minutes, "role": role,
            "x": read["x"], "y": read["y"],
            "gray_code": read["code"], "centre_rgb": read["centre_rgb"],
            "median_rgb": read["median_rgb"], "window_pixels": read["window_pixels"],
            "status": read["status"], "status_text": read["status_text"],
        }
        if role == "U":
            row["density_H"] = _round(densities["H"])
            row["density_V"] = _round(densities["V"])
            row["H_band_low"] = _round(densities["H_band"][0], 6) if densities["H_band"] else None
            row["H_band_high"] = _round(densities["H_band"][1], 6) if densities["H_band"] else None
            row["V_band_low"] = _round(densities["V_band"][0], 6) if densities["V_band"] else None
            row["V_band_high"] = _round(densities["V_band"][1], 6) if densities["V_band"] else None
        rows.append(row)
    return rows


def _witness_table(photo, marks, reference_rgb=None, standard_rgb=None, tolerance=None, flash=None):
    rows = []
    for role in ("strip_number", "flash_signature"):
        mark = marks[role]
        row = {
            "photo": photo, "mark": role, "x": mark["x"], "y": mark["y"],
            "supported": bool(mark["supported"]),
            "observed_rgb": mark["median_rgb"], "centre_rgb": mark["centre_rgb"],
            "channel_spread": mark["channel_spread"],
        }
        if role == "strip_number":
            row["archived_rgb"] = reference_rgb
            row["max_channel_diff"] = rgb_distance(mark["median_rgb"], reference_rgb)
            row["match"] = bool(mark["supported"] and row["max_channel_diff"] is not None
                                and row["max_channel_diff"] <= (tolerance or RGB_TOLERANCE_DEFAULT))
        else:
            row["standard_rgb"] = [int(c) for c in (standard_rgb or STANDARD_FLASH_RGB)]
            row["max_channel_diff"] = flash["max_channel_diff"] if flash else rgb_distance(
                mark["median_rgb"], row["standard_rgb"])
            row["match"] = bool(flash["match"]) if flash else None
            row["blank_signature"] = bool(flash["blank_signature"]) if flash else None
            row["challenge_flash_proven"] = bool(flash["flash_proven"]) if flash else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Operation 1: reusable fixing order from the zero photo + practical trial
# ---------------------------------------------------------------------------

def fixing_trial(first, second, params):
    if first.shape != second.shape:
        raise InputError("The zero-time and trial photos must be on the same detector grid.")
    order_no = text_value(params.get("order_no") or "FX-170-20-01", "Fixing order number", 60)
    batch = text_value(params.get("batch") or "SB-170-20", "Same-batch strip number", 60)
    t_test = value_range(params.get("test_minutes", 2), "Trial bath practical minutes", 0.05, 20)
    order_minutes = value_range(params.get("order_minutes", 4.0), "Formal order minutes", BATH_MIN, BATH_MAX)
    chosen = member(params.get("commitment", "archive_H"), tuple(COMMITMENTS), "Adopted commitment")
    cell_radius = integer(params.get("cell_radius_px", 2), "Gray-cell sampling radius", 0, 30)
    mark_radius = integer(params.get("mark_radius_px", 2), "Witness-mark sampling radius", 0, 30)
    colour_tolerance = value_range(params.get("colour_tolerance", RGB_TOLERANCE_DEFAULT),
                                  "RGB match tolerance", 0, 120)
    standard_rgb = parse_rgb(params.get("standard_flash_rgb", STANDARD_FLASH_RGB))

    cell_points = resolve_role_points(params.get("cell_points"), ("U", "C", "S"),
                                       CELL_POINTS, first.shape, "Gray cell")
    witness_payload = params.get("witness_points")
    if witness_payload is None:
        witness_payload = params.get("mark_points")
    witness_points = resolve_role_points(witness_payload, ("strip_number", "flash_signature"),
                                         WITNESS_POINTS, first.shape, "Witness mark")

    zero_cells = {role: read_gray_cell(first, cell_points[role], cell_radius) for role in ("U", "C", "S")}
    test_cells = {role: read_gray_cell(second, cell_points[role], cell_radius) for role in ("U", "C", "S")}
    zero_marks = {role: read_rgb_mark(first, witness_points[role], mark_radius) for role in WITNESS_POINTS}
    test_marks = {role: read_rgb_mark(second, witness_points[role], mark_radius) for role in WITNESS_POINTS}
    zero_den = photo_densities(zero_cells)
    test_den = photo_densities(test_cells)

    cell_rows = _cell_table("zero", 0.0, zero_cells, zero_den)
    cell_rows += _cell_table("trial", rounded(t_test, 4), test_cells, test_den)

    zero_flash = evaluate_flash_mark(zero_marks["flash_signature"], standard_rgb, colour_tolerance)
    test_flash = evaluate_flash_mark(test_marks["flash_signature"], standard_rgb, colour_tolerance)
    archived_strip_rgb = zero_marks["strip_number"]["median_rgb"]
    witness_rows = _witness_table("zero", zero_marks, archived_strip_rgb, standard_rgb,
                                  colour_tolerance, zero_flash)
    witness_rows += _witness_table("trial", test_marks, archived_strip_rgb, standard_rgb,
                                   colour_tolerance, test_flash)

    pending = [
        f"{photo}:{role}({read['status']})"
        for photo, cells in (("zero", zero_cells), ("trial", test_cells))
        for role, read in cells.items() if read["status"] != "measured"
    ]
    basis_complete = not pending and zero_den["H"] is not None and test_den["H"] is not None

    fit = k_band = None
    code_max_residual = None
    residual_rows = []
    k_band = None
    planning_rows = []
    ranges = {"display_V": [], "archive_H": []}
    chosen_row = None
    joint_consistent = False
    if basis_complete:
        fit = joint_fit(zero_den["H"], zero_den["V"], test_den["H"], test_den["V"], t_test)
        k_band = joint_k_band(zero_den["H_band"], test_den["H_band"],
                              zero_den["V_band"], test_den["V_band"], t_test)
        code_max_residual, residual_rows = basis_code_residuals(fit, zero_cells, test_cells, t_test)
        branch_in_range = (
            K_MIN <= fit["branch_k_H"] <= K_MAX and K_MIN <= fit["branch_k_V"] <= K_MAX
            and K_MIN <= fit["k"] <= K_MAX
        )
        joint_consistent = (
            code_max_residual <= CODE_HALF + 1e-6 and k_band is not None and branch_in_range
            and abs(fit["branch_k_H"] - fit["branch_k_V"]) <= 0.05
        )
        bands = {
            "H0": zero_den["H_band"], "Ht": test_den["H_band"],
            "V0": zero_den["V_band"], "Vt": test_den["V_band"],
        }
        order, window = order_actual_window(order_minutes)
        extremes = envelope_extremes(
            t_test, bands["H0"], bands["Ht"], bands["V0"], bands["Vt"],
            k_band or [K_MIN, K_MAX], window[0], window[1], fit,
        )
        planning_rows = [
            commitment_row("display_V", order, window, extremes, fit),
            commitment_row("archive_H", order, window, extremes, fit),
        ]
        chosen_row = next(row for row in planning_rows if row["commitment"] == chosen)
        ranges = guaranteed_order_ranges(t_test, bands, k_band or [K_MIN, K_MAX], fit)

    # The two guarantee ranges are disjoint for this bench; check segment overlap
    # explicitly so the report states whether any order satisfies both goals.
    overlap = False
    for d_lo, d_hi in ranges["display_V"]:
        for a_lo, a_hi in ranges["archive_H"]:
            if max(d_lo, a_lo) <= min(d_hi, a_hi) + 1e-9:
                overlap = True
    both_possible = overlap

    adoption = {
        "order_no": order_no,
        "batch": batch,
        "adopted_minutes": rounded(order_minutes, 3),
        "actual_window_minutes": order_actual_window(order_minutes)[1],
        "exit_jitter_minutes": EXIT_JITTER,
        "trip_range_minutes": [BATH_MIN, BATH_MAX],
        "chosen_commitment": chosen,
        "chosen_commitment_label": COMMITMENTS[chosen]["label"],
        "commitment_requirement": COMMITMENTS[chosen]["requirement"],
        "guaranteed_at_order_envelope": bool(chosen_row and chosen_row["guaranteed_envelope"]),
        "guaranteed_at_order_nominal": bool(chosen_row and chosen_row["guaranteed_nominal"]),
        "lost_use": COMMITMENTS[chosen]["lost_use"],
        "other_commitment": "display_V" if chosen == "archive_H" else "archive_H",
        "both_commitments_possible": bool(both_possible),
        "guaranteed_order_ranges": ranges,
    }

    order_record = {
        "schema": ORDER_SCHEMA,
        "order_no": order_no,
        "batch": batch,
        "created_by": "fixing-trial",
        "card": {
            "width": CARD_WIDTH, "height": CARD_HEIGHT,
            "cell_row": CELL_ROW, "cell_columns": dict(CELL_COLUMNS),
            "cell_points": cell_points,
            "strip_number_point": WITNESS_POINTS["strip_number"],
            "flash_signature_point": WITNESS_POINTS["flash_signature"],
            "standard_flash_rgb": [int(c) for c in standard_rgb],
        },
        "grid": list(first.shape),
        "scale_mm": first.metadata.mm_per_pixel,
        "orientation": first.metadata.orientation,
        "zero_capture": {"name": first.metadata.name, "captured_at": first.metadata.captured_at},
        "trial_capture": {"name": second.metadata.name, "captured_at": second.metadata.captured_at},
        "trial_minutes": rounded(t_test, 4),
        "basis_cells": {"zero": zero_cells, "trial": test_cells},
        "basis_witness_reads": {"zero": zero_marks, "trial": test_marks},
        "archived_strip_rgb": archived_strip_rgb,
        "trial_strip_rgb": test_marks["strip_number"]["median_rgb"],
        "basis_flash_rgb": zero_marks["flash_signature"]["median_rgb"],
        "trial_flash_rgb": test_marks["flash_signature"]["median_rgb"],
        "standard_flash_rgb": [int(c) for c in standard_rgb],
        "densities": {"zero": zero_den, "trial": test_den},
        "fit": fit,
        "k_supported_band": k_band,
        "basis_code_max_residual": code_max_residual,
        "joint_consistent": bool(joint_consistent),
        "rules": {
            "code_range": [CODE_MIN, CODE_MAX], "code_half": CODE_HALF,
            "k_range": [K_MIN, K_MAX], "bath_range": [BATH_MIN, BATH_MAX],
            "exit_jitter": EXIT_JITTER,
            "V_display_min": V_DISPLAY_MIN, "H_archive_max": H_ARCHIVE_MAX,
        },
        "planning": planning_rows,
        "decision": adoption,
        "status": "planned",
    }

    if not basis_complete:
        gate = {
            "usable": False, "status": "pending",
            "reason": "Required gray cells lack original support or lie outside codes 1..254: "
                       + "; ".join(pending) + ". Re-read or supplement the missing cells (待补).",
        }
    elif not joint_consistent:
        gate = {
            "usable": False, "status": "pending",
            "reason": "The zero and trial readings do not jointly support one H0, V0 and k within "
                      "the half-code allowance and k in 0.20..0.55; do not piece together branches.",
        }
    else:
        gate = {
            "usable": True, "status": "ready",
            "reason": f"One shared triple H0={fit['H0']:.4f}, V0={fit['V0']:.4f}, k={fit['k']:.4f}/min "
                      f"explains the zero and {t_test:g}-minute trial codes within half a code. "
                      f"Order {order_minutes:g} min adopts {COMMITMENTS[chosen]['requirement']}; "
                      f"the lost use is recorded.",
        }

    statistics = {
        "order_no": order_no,
        "zero_U_code": zero_cells["U"]["code"], "zero_C_code": zero_cells["C"]["code"],
        "zero_S_code": zero_cells["S"]["code"],
        "trial_U_code": test_cells["U"]["code"], "trial_C_code": test_cells["C"]["code"],
        "trial_S_code": test_cells["S"]["code"],
        "H0": rounded(fit["H0"], 6) if fit else None,
        "V0": rounded(fit["V0"], 6) if fit else None,
        "k_per_min": rounded(fit["k"], 6) if fit else None,
        "k_supported_low": k_band[0] if k_band else None,
        "k_supported_high": k_band[1] if k_band else None,
        "branch_k_from_H": rounded(fit["branch_k_H"], 6) if fit else None,
        "branch_k_from_V": rounded(fit["branch_k_V"], 6) if fit else None,
        "basis_max_code_residual": code_max_residual,
        "joint_consistent": bool(joint_consistent),
        "trial_minutes": rounded(t_test, 4),
        "adopted_order_minutes": rounded(order_minutes, 3),
        "chosen_commitment": chosen,
        "order_archive_envelope_worst_H": chosen_row["envelope_worst_value"] if chosen_row else None,
        "order_archive_guaranteed": bool(chosen_row["guaranteed_envelope"]) if chosen_row else False,
        "order_display_envelope_worst_V": next(
            (row["envelope_worst_value"] for row in planning_rows if row["commitment"] == "display_V"), None),
        "order_display_guaranteed": next(
            (row["guaranteed_envelope"] for row in planning_rows if row["commitment"] == "display_V"), False),
        "both_commitments_possible": bool(both_possible),
        "basis_status": "complete" if basis_complete else "pending",
    }

    report = {
        "title": f"Fixing bath order {order_no} · zero + {t_test:g} min trial",
        "legend": "Reusable Density-page fixing order: H=ln(U/C) and V=ln(U/S) use each photo's own U; "
                  "one joint H0,V0,k must explain zero and trial; unsupported/out-of-range cells stay 待补.",
        "statistics": statistics,
        "cell_readings": cell_rows,
        "witness_readings": witness_rows,
        "code_residuals": residual_rows,
        "guarantees": planning_rows,
        "guaranteed_order_ranges": [
            {"commitment": key, "order_ranges_minutes": json_safe(ranges[key])} for key in ("display_V", "archive_H")
        ],
        "order": order_record,
        "decision": gate,
    }
    points_for_plane = {**cell_points, **witness_points}
    arrays = evidence_arrays(first, points_for_plane, max(cell_radius, mark_radius))
    return report, arrays


def json_safe(value):
    """Small helper keeping nested range lists plain JSON types."""
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


# ---------------------------------------------------------------------------
# Operation 2: post-bath return verification against the saved order
# ---------------------------------------------------------------------------

def evaluate_return_joint(cells, densities, fit, t_actual, time_tolerance):
    """Check the SAME triple explains the return at one recorded exit time."""
    u = float(cells["U"]["code"])
    h_obs = densities["H"]
    v_obs = densities["V"]
    h0, v0, k = fit["H0"], fit["V0"], fit["k"]

    h_pred = h0 * math.exp(-k * t_actual)
    v_pred = v0 * math.exp(-k * t_actual / 2.0)
    c_pred = u * math.exp(-h_pred)
    s_pred = u * math.exp(-v_pred)
    c_observed = float(cells["C"]["code"])
    s_observed = float(cells["S"]["code"])
    c_diff = c_observed - c_pred
    s_diff = s_observed - s_pred
    code_ok = abs(c_diff) <= CODE_HALF + 1e-6 and abs(s_diff) <= CODE_HALF + 1e-6

    t_h = math.log(h0 / h_obs) / k if h_obs and h_obs > 0 else None
    t_v = 2.0 * math.log(v0 / v_obs) / k if v_obs and v_obs > 0 else None
    branch_rows = []
    branch_ok = t_h is not None and t_v is not None
    if branch_ok:
        branch_rows = [
            {"branch": "H=ln(U/C)", "implied_minutes": rounded(t_h, 4),
             "vs_recorded_min": rounded(t_h - t_actual, 4), "pass": bool(abs(t_h - t_actual) <= time_tolerance)},
            {"branch": "V=ln(U/S)", "implied_minutes": rounded(t_v, 4),
             "vs_recorded_min": rounded(t_v - t_actual, 4), "pass": bool(abs(t_v - t_actual) <= time_tolerance)},
        ]
        branch_ok = (
            abs(t_h - t_actual) <= time_tolerance
            and abs(t_v - t_actual) <= time_tolerance
            and abs(t_h - t_v) <= time_tolerance
        )

    h_interval = time_interval_for_density_band(h0, densities["H_band"], k, "H")
    v_interval = time_interval_for_density_band(v0, densities["V_band"], k, "V")
    interval_overlap = max(h_interval[0], v_interval[0]) <= min(h_interval[1], v_interval[1]) + 1e-9
    actual_in_both = (
        h_interval[0] - 1e-9 <= t_actual <= h_interval[1] + 1e-9
        and v_interval[0] - 1e-9 <= t_actual <= v_interval[1] + 1e-9
    )
    consistent = bool(code_ok and branch_ok and interval_overlap and actual_in_both)
    return {
        "H_observed": h_obs, "V_observed": v_obs,
        "H_predicted": h_pred, "V_predicted": v_pred,
        "C_predicted_code": rounded(c_pred, 3), "S_predicted_code": rounded(s_pred, 3),
        "C_code_difference": rounded(c_diff, 3), "S_code_difference": rounded(s_diff, 3),
        "code_within_half": bool(code_ok),
        "branch_time_H": rounded(t_h, 4) if t_h is not None else None,
        "branch_time_V": rounded(t_v, 4) if t_v is not None else None,
        "branch_checks": branch_rows,
        "H_time_interval_min": h_interval, "V_time_interval_min": v_interval,
        "branch_intervals_overlap": bool(interval_overlap),
        "recorded_time_in_both_intervals": bool(actual_in_both),
        "single_time_consistent": consistent,
    }


def evaluate_adopted_commitment(chosen, densities):
    spec = COMMITMENTS[chosen]
    h_band = densities["H_band"]
    v_band = densities["V_band"]
    if chosen == "archive_H":
        conservative = h_band[1]
        met = conservative <= H_ARCHIVE_MAX + 1e-9
        return {
            "chosen_commitment": chosen, "requirement": spec["requirement"],
            "observed_H": rounded(densities["H"], 6),
            "conservative_H_upper_half_code": rounded(conservative, 6),
            "limit": H_ARCHIVE_MAX, "commitment_met": bool(met),
            "observed_V": rounded(densities["V"], 6),
            "V_band": [rounded(v_band[0], 6), rounded(v_band[1], 6)],
            "display_goal_met": bool(v_band[0] >= V_DISPLAY_MIN - 1e-9),
            "note": "The adopted archive commitment is judged on the conservative half-code H upper bound; "
                    "the display goal is expected to be the lost use at this bath time.",
        }
    conservative = v_band[0]
    met = conservative >= V_DISPLAY_MIN - 1e-9
    return {
        "chosen_commitment": chosen, "requirement": spec["requirement"],
        "observed_V": rounded(densities["V"], 6),
        "conservative_V_lower_half_code": rounded(conservative, 6),
        "limit": V_DISPLAY_MIN, "commitment_met": bool(met),
        "observed_H": rounded(densities["H"], 6),
        "H_band": [rounded(h_band[0], 6), rounded(h_band[1], 6)],
        "archive_goal_met": bool(h_band[1] <= H_ARCHIVE_MAX + 1e-9),
        "note": "The adopted display commitment is judged on the conservative half-code V lower bound.",
    }


def fixing_verify(frame, params):
    order = params.get("fixing_order")
    if not isinstance(order, Mapping):
        raise InputError("Choose the saved fixing order (定影单) in the saved-order selector first.")
    if order.get("schema") != ORDER_SCHEMA:
        raise InputError("The selected saved record is not a SilverStrip fixing order.")
    match_native(frame, order)  # same detector grid, spacing and orientation

    fit = order.get("fit")
    if not isinstance(fit, Mapping) or not all(key in fit for key in ("H0", "V0", "k")):
        raise InputError("The saved fixing order has no jointly fitted H0, V0 and k.")
    adoption = order.get("decision") if isinstance(order.get("decision"), Mapping) else {}
    chosen = member(adoption.get("chosen_commitment", "archive_H"), tuple(COMMITMENTS),
                    "Adopted commitment in the saved order")

    order_minutes = value_range(adoption.get("adopted_minutes", 4.0), "Adopted order minutes",
                                BATH_MIN, BATH_MAX)
    recorded_actual = value_range(
        params.get("actual_minutes", adoption.get("adopted_minutes", order_minutes)),
        "Recorded actual exit minutes", BATH_MIN, BATH_MAX,
    )
    cell_radius = integer(params.get("cell_radius_px", 2), "Gray-cell sampling radius", 0, 30)
    mark_radius = integer(params.get("mark_radius_px", 2), "Witness-mark sampling radius", 0, 30)
    colour_tolerance = value_range(params.get("colour_tolerance", RGB_TOLERANCE_DEFAULT),
                                   "RGB match tolerance", 0, 120)
    time_tolerance = value_range(params.get("time_tolerance_min", TIME_TOLERANCE_DEFAULT),
                                 "Branch time consistency tolerance", 0, 5)
    standard_rgb = parse_rgb(params.get("standard_flash_rgb", order.get("standard_flash_rgb",
                                                                          STANDARD_FLASH_RGB)))

    points = resolve_role_points(params.get("mark_points"), MARK_ROLES, MARK_POINTS,
                                  frame.shape, "Return verification mark")
    cells = {role: read_gray_cell(frame, points[role], cell_radius) for role in ("U", "C", "S")}
    strip_mark = read_rgb_mark(frame, points["strip_number"], mark_radius)
    flash_mark = read_rgb_mark(frame, points["flash_signature"], mark_radius)
    densities = photo_densities(cells)

    strip_diff = rgb_distance(strip_mark["median_rgb"], order.get("archived_strip_rgb"))
    strip_match = bool(
        strip_mark["supported"] and order.get("archived_strip_rgb")
        and strip_diff is not None and strip_diff <= colour_tolerance
    )
    flash_check = evaluate_flash_mark(flash_mark, standard_rgb, colour_tolerance)

    order_time, window = order_actual_window(order_minutes)
    window_ok = window[0] - 1e-9 <= recorded_actual <= window[1] + 1e-9

    joint = None
    commitment_check = None
    original_ok = all(cells[role]["status"] == "measured" for role in ("U", "C", "S")) \
        and densities["H"] is not None
    if original_ok:
        joint = evaluate_return_joint(cells, densities, fit, recorded_actual, time_tolerance)
        commitment_check = evaluate_adopted_commitment(chosen, densities)

    order_provenance_ok = bool(
        adoption.get("adopted_minutes") is not None
        and adoption.get("chosen_commitment") in COMMITMENTS
        and adoption.get("lost_use")
        and order.get("order_no")
    )

    pillars = [
        {"pillar": "original", "name": "Original U/C/S cells on the stored return photo",
         "passed": bool(original_ok),
         "evidence": "All three gray cells have original support and codes in 1..254."
                     if original_ok else "One or more required cells are unsupported or out of range (待补)."},
        {"pillar": "challenge", "name": "Actual standard challenge flash witnessed in situ",
         "passed": bool(flash_check["flash_proven"]),
         "evidence": (
             f"Flash signature at ({points['flash_signature'][0]},{points['flash_signature'][1]}) "
             f"reads RGB {flash_check['observed_rgb']} vs standard {standard_rgb} "
             f"(max channel diff {flash_check['max_channel_diff']}, blank={flash_check['blank_signature']}); "
             f"strip number at ({points['strip_number'][0]},{points['strip_number'][1]}) reads "
             f"RGB {strip_mark['median_rgb']} vs archived {order.get('archived_strip_rgb')} "
             f"(max channel diff {strip_diff})."
         )},
        {"pillar": "joint", "name": "One shared H0,V0,k explains every return reading at one exit time",
         "passed": bool(joint and joint["single_time_consistent"] and window_ok),
         "evidence": (
             f"Recorded actual t={recorded_actual:g} min within order window {window}; "
             + (f"code residuals C={joint['C_code_difference']}, S={joint['S_code_difference']} "
                f"(half-code limit {CODE_HALF}); branch times H={joint['branch_time_H']}, "
                f"V={joint['branch_time_V']}." if joint else "Densities could not be computed.")
         )},
        {"pillar": "commitment", "name": "The originally adopted commitment is met by this return",
         "passed": bool(commitment_check and commitment_check["commitment_met"] and order_provenance_ok),
         "evidence": (
             f"Order {order.get('order_no')} adopted {COMMITMENTS[chosen]['requirement']} at "
             f"{order_minutes:g} min and recorded the lost use; return check: "
             + (f"met={commitment_check['commitment_met']}." if commitment_check else "no density check.")
         )},
    ]
    pillars_passed = sum(1 for pillar in pillars if pillar["passed"])

    pending_roles = [role for role in ("U", "C", "S") if cells[role]["status"] != "measured"]
    if pending_roles:
        gate = {
            "usable": False, "status": "pending",
            "reason": "Required original gray cells are missing reads or outside codes 1..254 for "
                      + ", ".join(pending_roles) + "; the finding stays 待补 until the cells are re-read.",
        }
        overall = "pending"
    elif pillars_passed == 4:
        gate = {
            "usable": True, "status": "verify",
            "reason": "All four evidence pillars pass: original cells, actual challenge signature, "
                      "single-time joint explanation with the saved H0/V0/k, and the adopted commitment.",
        }
        overall = "verify"
    else:
        failed = [pillar["pillar"] for pillar in pillars if not pillar["passed"]]
        reasons = []
        if "challenge" in failed:
            if flash_check["blank_signature"]:
                reasons.append("the flash signature is blank and does not prove the challenge flash")
            else:
                reasons.append(
                    f"flash signature RGB {flash_check['observed_rgb']} does not match the filled standard "
                    f"sample RGB {standard_rgb} (max diff {flash_check['max_channel_diff']} > {colour_tolerance:g})")
            if not strip_match:
                reasons.append(
                    f"strip number RGB {strip_mark['median_rgb']} does not match the archived read "
                    f"{order.get('archived_strip_rgb')} (diff {strip_diff})")
        if "joint" in failed:
            if not window_ok:
                reasons.append(f"recorded actual {recorded_actual:g} min is outside the order's permitted "
                               f"window {window}")
            elif joint is not None and not joint["single_time_consistent"]:
                reasons.append(
                    f"the saved triple cannot explain all return codes at one exit time "
                    f"(C residual {joint['C_code_difference']}, S residual {joint['S_code_difference']}; "
                    f"branch times H={joint['branch_time_H']}, V={joint['branch_time_V']})")
        if "commitment" in failed:
            reasons.append("the originally adopted commitment is not supported by the return readings")
        gate = {
            "usable": False, "status": "reject",
            "reason": "Empirical inconsistency (" + "; ".join(reasons) + "). Return the strip for retake (退).",
        }
        overall = "reject"

    cell_rows = _cell_table("return", recorded_actual, cells, densities)
    witness_rows = _witness_table("return", {
        "strip_number": strip_mark, "flash_signature": flash_mark,
    }, order.get("archived_strip_rgb"), standard_rgb, colour_tolerance, flash_check)
    joint_rows = joint["branch_checks"] if joint else []
    residual_rows = []
    if joint:
        residual_rows = [
            {"check": "C code under shared triple at recorded time", "observed": cells["C"]["code"],
             "predicted": joint["C_predicted_code"], "difference": joint["C_code_difference"],
             "half_code_limit": CODE_HALF, "pass": joint["code_within_half"]},
            {"check": "S code under shared triple at recorded time", "observed": cells["S"]["code"],
             "predicted": joint["S_predicted_code"], "difference": joint["S_code_difference"],
             "half_code_limit": CODE_HALF, "pass": joint["code_within_half"]},
            {"check": "one exit time for H and V branches", "observed": recorded_actual,
             "predicted": None, "difference": None, "half_code_limit": time_tolerance,
             "pass": bool(joint["single_time_consistent"])},
        ]

    statistics = {
        "order_no": order.get("order_no"),
        "return_U_code": cells["U"]["code"], "return_C_code": cells["C"]["code"],
        "return_S_code": cells["S"]["code"],
        "H_return": _round(densities["H"]), "V_return": _round(densities["V"]),
        "H_conservative_upper": _round(densities["H_band"][1]) if densities["H_band"] else None,
        "V_conservative_lower": _round(densities["V_band"][0]) if densities["V_band"] else None,
        "adopted_order_minutes": rounded(order_minutes, 3),
        "recorded_actual_minutes": rounded(recorded_actual, 3),
        "order_window_low": window[0], "order_window_high": window[1],
        "time_window_ok": bool(window_ok),
        "shared_H0": rounded(fit["H0"], 6), "shared_V0": rounded(fit["V0"], 6), "shared_k": rounded(fit["k"], 6),
        "branch_time_H": joint["branch_time_H"] if joint else None,
        "branch_time_V": joint["branch_time_V"] if joint else None,
        "C_code_difference": joint["C_code_difference"] if joint else None,
        "S_code_difference": joint["S_code_difference"] if joint else None,
        "strip_rgb_observed": strip_mark["median_rgb"],
        "strip_rgb_archived": order.get("archived_strip_rgb"),
        "strip_rgb_max_diff": strip_diff, "strip_match": bool(strip_match),
        "flash_rgb_observed": flash_mark["median_rgb"],
        "flash_rgb_standard": [int(c) for c in standard_rgb],
        "flash_rgb_max_diff": flash_check["max_channel_diff"],
        "flash_blank": bool(flash_check["blank_signature"]),
        "challenge_flash_proven": bool(flash_check["flash_proven"]),
        "commitment": chosen,
        "commitment_met": bool(commitment_check["commitment_met"]) if commitment_check else False,
        "display_goal_met_on_return": bool(commitment_check and commitment_check.get("display_goal_met")),
        "pillars_passed": pillars_passed,
        "overall": overall,
    }

    report = {
        "title": f"Fixing bath return verification · {order.get('order_no', 'order')} · t={recorded_actual:g} min",
        "legend": "Verifies the new strip's in-situ U/C/S and the same-batch strip-number and challenge-flash "
                  "witnesses against the saved order's single H0,V0,k and one permitted actual exit time.",
        "statistics": statistics,
        "cell_readings": cell_rows,
        "witness_readings": witness_rows,
        "joint_checks": joint_rows,
        "code_residuals": residual_rows,
        "pillar_checks": pillars,
        "commitment_check": commitment_check,
        "order_ref": {
            "schema": ORDER_SCHEMA, "order_no": order.get("order_no"),
            "order_result_id": params.get("fixing_order_id"),
            "adopted_minutes": rounded(order_minutes, 3),
            "chosen_commitment": chosen,
        },
        "decision": gate,
    }
    bad_roles = tuple(role for role in MARK_ROLES if not (
        role in ("U", "C", "S") and cells[role]["status"] == "measured"
    ) and not (role == "strip_number" and strip_match) and not (role == "flash_signature" and flash_check["flash_proven"]))
    arrays = evidence_arrays(frame, points, max(cell_radius, mark_radius), bad_roles=bad_roles)
    return report, arrays
