#!/usr/bin/env python3
"""Independent acceptance check for the SilverStrip fixing scenario.

Opens the canonical data store directly (no HTTP), verifies the teaching-card
pixels bound to the stored captures, the saved order/verify findings, the
review trail, and deterministic reproduction of every saved result.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/workspace")

from silverstrip.store import WorkspaceStore
from silverstrip.operations import reproduce
from silverstrip.reviews import review_directory

DATA = Path(os.environ.get("SILVERSTRIP_DATA", "/workspace/data"))
store = WorkspaceStore(str(DATA))

failures = []
def check(cond, label, detail=""):
    print(("PASS" if cond else "FAIL"), "-", label, ("| " + str(detail) if detail else ""))
    if not cond:
        failures.append(label)

workspaces = store.workspaces()
fix_ws = next((w for w in workspaces if w["source"] == "silverstrip-fixing-bath-170-20-v1"), None)
check(fix_ws is not None, "fixing workspace exists", fix_ws["id"] if fix_ws else None)
wid = fix_ws["id"]

captures = store.list_captures(wid)
check(len(captures) == 7, "seven teaching-card captures", len(captures))
by_name = {c.measurement.name: c for c in captures}

# --- exact stored pixels at the prescribed coordinates ---------------------
expect = {
    "定影教学卡0": {(28, 22): 220, (28, 43): 99, (28, 65): 99, (49, 24): (46, 40, 34), (49, 102): (211, 146, 38)},
    "定影教学卡1": {(28, 22): 206, (28, 43): 138, (28, 65): 117, (49, 24): (46, 40, 34), (49, 102): (211, 146, 38)},
    "定影教学卡2": {(28, 22): 215, (28, 43): 172, (28, 65): 141, (49, 24): (46, 40, 34), (49, 102): (211, 146, 38)},
    "定影教学卡3": {(28, 22): 215, (28, 43): 172, (28, 65): 148},
    "定影教学卡4": {(49, 102): (246, 243, 234)},
    "定影教学卡6": {(28, 65): 255},
}
for prefix, points in expect.items():
    cap = next(c for n, c in by_name.items() if n.startswith(prefix))
    frame = store.load_frame(cap)
    for (y, x), wanted in points.items():
        rgb = tuple(int(v) for v in frame.rgb[y, x])
        if isinstance(wanted, int):
            ok = rgb[0] == wanted and rgb[1] == wanted and rgb[2] == wanted
        else:
            ok = rgb == wanted
        check(ok, f"{prefix} pixel (row {y}, col {x})", f"got {rgb} want {wanted}")
hole_cap = next(c for n, c in by_name.items() if n.startswith("定影教学卡5"))
hole_frame = store.load_frame(hole_cap)
check(not bool(hole_frame.valid[28, 65]), "card 5 S cell center has no support mask")

# --- results and reviews ----------------------------------------------------
results = store.list_results(wid)
by_op = {}
for r in results:
    by_op.setdefault(r["operation"], []).append(r)
print("\nresults:", [(r["operation"], r["id"][:8], r["review"]["status"] if r.get("review") else "unreviewed") for r in results])
trial = next(r for r in results if r["operation"] == "fixing-trial")
verify_results = [r for r in results if r["operation"] == "fixing-verify"]
ledger = next(r for r in results if r["operation"] == "density-ledger")
repeat = next(r for r in results if r["operation"] == "density-repeat")
check(len(verify_results) == 5, "five verify findings (141/148/blank/2 pending)", len(verify_results))
check(trial["report"]["order"]["schema"] == "silverstrip.fixing-order/v1", "trial report carries saved order")

order = trial["report"]["order"]
fit = order["fit"]
check(0.79 < fit["H0"] < 0.81 and 0.79 < fit["V0"] < 0.81 and 0.33 < fit["k"] < 0.36,
      "joint triple near H0=V0=0.7985 k=0.3448", f"H0={fit['H0']:.5f} V0={fit['V0']:.5f} k={fit['k']:.5f}")
check(0.20 <= fit["k"] <= 0.55, "k inside verified bath range 0.20-0.55")
check(order["decision"]["adopted_minutes"] == 4.0, "adopted order time 4.0 min")
check(order["decision"]["chosen_commitment"] == "archive_H", "adopted commitment archive H<=0.25")
check("V >= 0.64" in order["decision"]["lost_use"] or "display" in order["decision"]["lost_use"].lower(),
      "lost display use documented")
check(order["decision"]["guaranteed_at_order_envelope"] is True, "archive commitment guaranteed across +-0.5 window")
check(trial["review"] is None or trial["review"]["status"] in (None, "note", "verified", "retake"), "trial order saved")

v141 = next(r for r in verify_results if r["report"]["statistics"].get("overall") == "verify")
v148 = next(r for r in verify_results if r["report"]["statistics"].get("return_S_code") == 148)
vblank = next(r for r in verify_results if r["report"]["statistics"].get("flash_blank") is True)
vpending = [r for r in verify_results if r["report"]["decision"]["status"] == "pending"]
check(v141["review"] and v141["review"]["status"] == "verified", "correct 141 return is Verify finding",
      v141["review"]["reviewer"] if v141.get("review") else None)
check(v141["report"]["decision"]["usable"] is True
      and all(p["passed"] for p in v141["report"]["pillar_checks"]), "141 four pillars pass")
check(abs(v141["report"]["statistics"]["H_return"] - 0.223144) < 1e-4, "141 H=ln(215/172)=0.2231")
check(abs(v141["report"]["statistics"]["V_return"] - 0.421878) < 1e-4, "141 V=ln(215/141)=0.4219")
check(v148["review"] and v148["review"]["status"] == "retake", "148 variant recorded retake")
check(v148["report"]["decision"]["usable"] is False and v148["report"]["decision"]["status"] == "reject",
      "148 variant empirically rejected")
check(vblank["review"] and vblank["review"]["status"] == "retake", "blank signature recorded retake")
check(len(vpending) == 2 and all(r.get("review") is None for r in vpending), "two pending findings left unreviewed")
check(ledger["report"]["guidance"]["bounds_xyxy"] == [14, 22, 72, 34], "old density frame saved")
check(repeat["report"]["captures"][0]["id"] == by_name[[n for n in by_name if n.startswith("定影教学卡1")][0]].id,
      "density repeat reopened the saved frame on the trial card")

# --- review directory eligibility gate mirrors the API ----------------------
detail = review_directory(store, store.find_result(v141["id"]))
check(detail["eligibility"]["eligible"] is True, "verified finding eligible")
for r in (v148, vblank, *vpending):
    state = review_directory(store, store.find_result(r["id"]))
    check(state["eligibility"]["eligible"] is False, f"non-verifiable finding blocked: {r['operation']} {r['id'][:8]}",
          state["eligibility"]["reason"][:80])

# --- deterministic reproduction from stored captures/params ---------------
for r in results:
    result = store.find_result(r["id"])
    repro = reproduce(store, result)
    check(repro["match"], f"reproduce matches saved {r['operation']} {r['id'][:8]}",
          f"report_match={repro['report_match']} planes={[(p['plane'],p['match']) for p in repro['compared_planes']]}")

print("\n" + ("ALL ACCEPTANCE CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
sys.exit(1 if failures else 0)
