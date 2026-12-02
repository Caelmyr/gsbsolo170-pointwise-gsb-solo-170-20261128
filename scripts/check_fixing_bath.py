#!/usr/bin/env python3
"""In-process contract check for the SilverStrip reusable fixing-bath workflow.

Builds the procedural 144x64 teaching cards, runs the Density-page
``fixing-trial`` and ``fixing-verify`` operations directly, and asserts the
work brief's numerical and evidence rules:

* zero codes 220/99/99 and the 2-minute trial codes 206/138/117 jointly
  support one H0 ~= V0 ~= ln(220/99) and k ~= 0.345 min^-1 in 0.20..0.55;
* order 4.0 min adopts the archive commitment H <= 0.25 (guaranteed across the
  +-0.5 min exit window and the half-code envelope); V >= 0.64 is the lost use;
* the correct return 215/172/141 at 3.7 min passes all four evidence
  pillars (H = ln(215/172) = 0.2231, V = ln(215/141) = 0.4219);
* the S=148 variant, the blank flash signature and the missing/out-of-range
  cells are rejected or left pending.

Run: python3 scripts/check_fixing_bath.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from silverstrip.fixing import fixing_trial, fixing_verify  # noqa: E402
from silverstrip.fixing_cards import fixing_frames  # noqa: E402


def main():
    frames = fixing_frames()
    by_name = {frame.metadata.name: frame for frame in frames}
    zero = next(f for n, f in by_name.items() if n.startswith("定影教学卡0"))
    trial = next(f for n, f in by_name.items() if n.startswith("定影教学卡1"))
    ret141 = next(f for n, f in by_name.items() if n.startswith("定影教学卡2"))
    ret148 = next(f for n, f in by_name.items() if n.startswith("定影教学卡3"))
    blank = next(f for n, f in by_name.items() if n.startswith("定影教学卡4"))
    no_support = next(f for n, f in by_name.items() if n.startswith("定影教学卡5"))
    out_of_range = next(f for n, f in by_name.items() if n.startswith("定影教学卡6"))

    failures = []

    def expect(condition, label, detail=""):
        print(("PASS" if condition else "FAIL"), "-", label, ("| " + detail if detail else ""))
        if not condition:
            failures.append(label)

    report, _arrays = fixing_trial(zero, trial, {})
    stats = report["statistics"]
    order = report["order"]
    fit = order["fit"]

    expect(report["decision"]["usable"] is True, "trial basis is jointly complete")
    expect(abs(stats["H0"] - 0.798508) < 2e-4 and abs(stats["V0"] - 0.798508) < 2e-4,
           "joint H0/V0 near ln(220/99)=0.798508", f"H0={stats['H0']} V0={stats['V0']}")
    expect(abs(stats["k_per_min"] - 0.3448) < 5e-4, "single joint k ~= 0.3448/min", f"k={stats['k_per_min']}")
    expect(0.20 <= fit["k"] <= 0.55 and order["k_supported_band"][0] >= 0.20
           and order["k_supported_band"][1] <= 0.55, "k and its support lie in verified 0.20..0.55")
    expect(stats["joint_consistent"] is True and stats["basis_max_code_residual"] <= 0.5,
           "zero+trial codes explained within half a code", f"max residual {stats['basis_max_code_residual']}")
    expect(order["decision"]["adopted_minutes"] == 4.0, "adopted order time is 4.0 min")
    expect(order["decision"]["chosen_commitment"] == "archive_H", "adopted commitment is archive H<=0.25")
    expect(order["decision"]["guaranteed_at_order_envelope"] is True,
           "archive H commitment guaranteed over [3.5,4.5] actual window with code tolerance",
           f"worst H={next(r['envelope_worst_value'] for r in report['guarantees'] if r['commitment']=='archive_H')}")
    expect(order["decision"]["both_commitments_possible"] is False, "both goals cannot be guaranteed together")
    expect("V >= 0.64" in order["decision"]["lost_use"], "lost display use is documented")

    verify_params = {"fixing_order": order, "actual_minutes": 3.7}
    ok, _ = fixing_verify(ret141, dict(verify_params))
    expect(ok["decision"]["usable"] is True and ok["decision"]["status"] == "verify",
           "215/172/141 return verifies", ok["decision"]["reason"][:120])
    expect(all(p["passed"] for p in ok["pillar_checks"]), "all four evidence pillars pass")
    s = ok["statistics"]
    expect(abs(s["H_return"] - 0.223144) < 1e-5 and abs(s["V_return"] - 0.421878) < 1e-5,
           "return densities H=0.22314 V=0.42188", f"H={s['H_return']} V={s['V_return']}")
    expect(s["strip_match"] is True and s["strip_rgb_max_diff"] == 0,
           "strip RGB matches archived read (46,40,34)")
    expect(s["challenge_flash_proven"] is True and s["flash_rgb_max_diff"] == 0,
           "flash sign matches standard RGB (211,146,38)")
    expect(s["time_window_ok"] is True
           and abs(s["C_code_difference"]) <= 0.5 and abs(s["S_code_difference"]) <= 0.5
           and abs(s["branch_time_H"] - 3.7) < 0.05 and abs(s["branch_time_V"] - 3.7) < 0.05,
           "shared triple explains return codes at t=3.7 within half code",
           f"C d={s['C_code_difference']} S d={s['S_code_difference']} "
           f"tH={s['branch_time_H']} tV={s['branch_time_V']}")
    expect(s["commitment_met"] is True and s["display_goal_met_on_return"] is False,
           "archive commitment met; display goal correctly recorded as lost")

    bad148, _ = fixing_verify(ret148, dict(verify_params))
    expect(bad148["decision"]["status"] == "reject" and bad148["decision"]["usable"] is False,
           "S=148 variant rejected (no single exit time)", bad148["decision"]["reason"][:160])

    blank_rep, _ = fixing_verify(blank, dict(verify_params))
    expect(blank_rep["decision"]["status"] == "reject"
           and blank_rep["statistics"]["flash_blank"] is True
           and blank_rep["statistics"]["challenge_flash_proven"] is False,
           "blank flash signature does not prove the challenge")

    support_rep, _ = fixing_verify(no_support, dict(verify_params))
    expect(support_rep["decision"]["status"] == "pending" and support_rep["decision"]["usable"] is False,
           "missing S support stays pending")

    range_rep, _ = fixing_verify(out_of_range, dict(verify_params))
    expect(range_rep["decision"]["status"] == "pending" and range_rep["decision"]["usable"] is False,
           "S code 255 outside 1..254 stays pending")

    print()
    if failures:
        print(f"{len(failures)} CONTRACT CHECK(S) FAILED: {failures}")
        return 1
    print("FIXING BATH CONTRACT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
