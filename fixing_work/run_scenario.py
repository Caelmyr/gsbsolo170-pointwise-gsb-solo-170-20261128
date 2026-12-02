#!/usr/bin/env python3
"""Drive the SilverStrip fixing-bath scenario through the real HTTP API.

Creates the 144x64 teaching-card survey, saves the reusable fixing order from
the zero + 2-minute trial readings, runs the post-bath joint verification on
the correct return (215/172/141) and the S=148 cross-check plus blank and
missing-cell variants, records the review decisions, and reuses the old
transmission density frame (density ledger -> density repeat).

Writes scenario_summary.json next to this script with all record ids.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("SILVERSTRIP_BASE", "http://127.0.0.1:8080").rstrip("/")
HERE = Path(__file__).resolve().parent

CELL_POINTS = {"U": [22, 28], "C": [43, 28], "S": [65, 28]}
WITNESS_POINTS = {"strip_number": [24, 49], "flash_signature": [102, 49]}
MARK_POINTS = {**CELL_POINTS, **WITNESS_POINTS}
STANDARD_RGB = "211,146,38"


def request(method, path, body=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            raw = response.read()
            return response.status, json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> {exc.code}: {detail}") from exc


def wait_health(attempts=60):
    for _ in range(attempts):
        try:
            status, data = request("GET", "/health")
            if status == 200 and data.get("status") == "ready":
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become ready")


def measure(workspace_id, operation, captures, params, save=True):
    status, data = request("POST", f"/api/workspaces/{workspace_id}/measure", {
        "operation": operation, "captures": captures, "params": params, "save": save,
    })
    assert status in (200, 201), (status, data)
    return data


def review(result_id, status, reviewer, note, revision=0):
    code, data = request("POST", f"/api/results/{result_id}/review", {
        "status": status, "revision": revision, "reviewer": reviewer, "note": note,
    })
    assert code == 201, (code, data)
    return data


def main():
    wait_health()
    summary = {"base": BASE, "steps": {}}

    code, demo = request("POST", "/api/workspaces/fixing-demo", {})
    assert code == 200, demo
    workspace_id = demo["id"]
    summary["workspace_id"] = workspace_id
    print("workspace", workspace_id, demo.get("title"))

    _, ws = request("GET", f"/api/workspaces/{workspace_id}")
    captures = ws["captures"]
    by_key = {}
    for cap in captures:
        name = cap["measurement"]["name"]
        if "初照零时" in name:
            by_key["zero"] = cap["id"]
        elif "试浴实用2分钟" in name:
            by_key["trial"] = cap["id"]
        elif "正式小浴回照" in name and "148" not in name:
            by_key["return141"] = cap["id"]
        elif "核对版仅画影码换148" in name:
            by_key["return148"] = cap["id"]
        elif "空白闪光签版" in name:
            by_key["blank"] = cap["id"]
        elif "S格缺原支持" in name:
            by_key["pending_support"] = cap["id"]
        elif "S码255越界" in name:
            by_key["pending_range"] = cap["id"]
    assert len(by_key) == 7, by_key
    summary["captures"] = by_key
    print("captures:", json.dumps(by_key, indent=1))

    # ---- Step 1: reusable fixing order from zero + 2-min trial -------------
    trial_params = {
        "order_no": "FX-SB170-20-01",
        "batch": "SB-170-20",
        "test_minutes": 2,
        "order_minutes": 4.0,
        "commitment": "archive_H",
        "cell_radius_px": 2,
        "mark_radius_px": 2,
        "colour_tolerance": 10,
        "standard_flash_rgb": STANDARD_RGB,
        "cell_points": CELL_POINTS,
        "witness_points": WITNESS_POINTS,
    }
    trial_result = measure(workspace_id, "fixing-trial",
                           [by_key["zero"], by_key["trial"]], trial_params)
    trial_id = trial_result["id"]
    order = trial_result["report"]["order"]
    assert trial_result["report"]["decision"]["usable"] is True
    fit = order["fit"]
    print(f"trial order saved {trial_id}: H0={fit['H0']:.6f} V0={fit['V0']:.6f} k={fit['k']:.6f}")
    print("  adopted:", order["decision"]["adopted_minutes"],
          order["decision"]["chosen_commitment"],
          "window", order["decision"]["actual_window_minutes"],
          "guaranteed envelope:", order["decision"]["guaranteed_at_order_envelope"])
    summary["steps"]["trial_order"] = {
        "result_id": trial_id,
        "H0": fit["H0"], "V0": fit["V0"], "k": fit["k"],
        "k_band": order["k_supported_band"],
        "adopted_minutes": order["decision"]["adopted_minutes"],
        "chosen_commitment": order["decision"]["chosen_commitment"],
        "lost_use": order["decision"]["lost_use"],
        "guarantees": trial_result["report"]["guarantees"],
    }

    # ---- Step 2: correct formal return (215/172/141) -> Verify ------------
    verify_params = {
        "fixing_order": order,
        "fixing_order_id": trial_id,
        "actual_minutes": 3.7,
        "cell_radius_px": 2,
        "mark_radius_px": 2,
        "colour_tolerance": 10,
        "time_tolerance_min": 0.25,
        "standard_flash_rgb": STANDARD_RGB,
        "mark_points": MARK_POINTS,
    }
    ok_result = measure(workspace_id, "fixing-verify", [by_key["return141"]], verify_params)
    ok_id = ok_result["id"]
    ok_report = ok_result["report"]
    assert ok_report["decision"]["usable"] is True, ok_report["decision"]
    assert all(p["passed"] for p in ok_report["pillar_checks"]), ok_report["pillar_checks"]
    rev = review(ok_id, "verified", "GSB-170-20",
                 "Four pillars evidenced on the stored 144x64 card: exact U/C/S reads at row 28 "
                 "cols 22/43/65; strip RGB matches archived (46,40,34); flash sign reads standard "
                 "RGB (211,146,38); shared H0=0.79849 V0=0.79854 k=0.34481 explains the 3.7 min return "
                 "within half a code; adopted archive commitment H<=0.25 met (H=0.2231). Display V>=0.64 "
                 "was the recorded lost use (V=0.4219).")
    print("verified return", ok_id, "review revision", rev["record"]["revision"], rev["record"]["status"])
    summary["steps"]["verify_return_141"] = {
        "result_id": ok_id, "review": rev["record"]["status"],
        "statistics": ok_report["statistics"],
        "pillars": ok_report["pillar_checks"],
    }

    # ---- Step 3: S=148 cross-check variant -> empirical mismatch -> retake --
    bad_params = dict(verify_params)
    bad_result = measure(workspace_id, "fixing-verify", [by_key["return148"]], bad_params)
    bad_id = bad_result["id"]
    assert bad_result["report"]["decision"]["usable"] is False
    assert bad_result["report"]["decision"]["status"] == "reject"
    review(bad_id, "retake", "GSB-170-20",
           "S code 148 cannot be explained by the saved joint triple at the single permitted exit "
           "time: predicted S=141.0 (residual +7.0 codes >> half code); H branch implies ~3.70 min "
           "while V branch implies ~4.41 min, i.e. two different exit times. Empirically inconsistent; "
           "return the strip for retake (退).")
    print("retake 148 variant", bad_id)
    summary["steps"]["verify_return_148"] = {
        "result_id": bad_id, "review": "retake",
        "decision": bad_result["report"]["decision"], "statistics": bad_result["report"]["statistics"],
    }

    # ---- Step 4: blank flash signature -> challenge pillar fails -> retake -
    blank_result = measure(workspace_id, "fixing-verify", [by_key["blank"]], dict(verify_params))
    blank_id = blank_result["id"]
    assert blank_result["report"]["decision"]["status"] == "reject"
    review(blank_id, "retake", "GSB-170-20",
           "The (102,49) challenge-flash signature is blank RGB (246,243,234) and does not match the "
           "filled standard sample RGB (211,146,38); a blank sign does not prove the standard flash. "
           "Request a re-photographed strip with a real challenge witness.")
    print("retake blank-sign variant", blank_id)
    summary["steps"]["verify_blank_sign"] = {
        "result_id": blank_id, "review": "retake",
        "decision": blank_result["report"]["decision"],
    }

    # ---- Step 5/6: missing support and out-of-range cells -> stay pending --
    for key, label in (("pending_support", "pending_support"), ("pending_range", "pending_range")):
        pend_result = measure(workspace_id, "fixing-verify", [by_key[key]], dict(verify_params))
        pend_id = pend_result["id"]
        assert pend_result["report"]["decision"]["status"] == "pending"
        print("pending", label, pend_id, pend_result["report"]["decision"]["reason"][:120])
        summary["steps"][label] = {
            "result_id": pend_id, "review": None,
            "decision": pend_result["report"]["decision"],
        }

    # ---- Step 7: reuse the old transmission density frame ------------------
    box_points = [[14, 22], [72, 34]]  # window covering the row-28 U/C/S cells
    ledger = measure(workspace_id, "density-ledger", [by_key["zero"]], {
        "points": box_points, "clear_light": 0.80, "density_minimum": 0.35,
    })
    ledger_id = ledger["id"]
    guidance = ledger["report"]["guidance"]
    assert guidance["bounds_xyxy"] == [14, 22, 72, 34], guidance["bounds_xyxy"]
    repeat = measure(workspace_id, "density-repeat", [by_key["trial"]], {
        "density_finding": guidance, "clear_light": 0.80, "density_minimum": 0.35,
    })
    repeat_id = repeat["id"]
    print("density ledger", ledger_id, "-> repeat", repeat_id)
    summary["steps"]["density_frame_reuse"] = {
        "ledger_result_id": ledger_id, "repeat_result_id": repeat_id,
        "bounds_xyxy": guidance["bounds_xyxy"],
        "ledger_statistics": ledger["report"]["statistics"],
        "repeat_statistics": repeat["report"]["statistics"],
    }

    out = HERE / "scenario_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote", out)
    print("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("SCENARIO FAILED:", exc, file=sys.stderr)
        raise
