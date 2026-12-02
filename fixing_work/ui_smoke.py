#!/usr/bin/env python3
"""Playwright smoke test for the reusable fixing operation in the Density page.

Drives the real served UI against the canonical /workspace/data state:
opens the fixing survey via the new teaching-card button, exercises the
three-click U/C/S marking path with Preview, selects the saved order and the
return strip, loads the five prescribed marks, previews the joint verification,
opens the verified finding and reruns reproduction.  Saves screenshots.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

HERE = Path(__file__).resolve().parent
summary = json.loads((HERE / "scenario_summary.json").read_text(encoding="utf-8"))
WS = summary["workspace_id"]
TRIAL_ID = summary["steps"]["trial_order"]["result_id"]
VERIFIED_ID = summary["steps"]["verify_return_141"]["result_id"]
BASE = "http://127.0.0.1:8080"

errors = []
console_errors = []


def frac(native, extent):
    return (native + 0.5) / extent


def click_native(page, selector, x, y, width, height):
    box = page.locator(selector).bounding_box()
    page.mouse.click(box["x"] + frac(x, width) * box["width"],
                     box["y"] + frac(y, height) * box["height"])


def preview_measure(page):
    with page.expect_response(
        lambda response: response.url.endswith("/measure") and response.request.method == "POST",
        timeout=60000,
    ) as response_info:
        page.click("#preview")
    response = response_info.value
    try:
        body = response.json()
    except Exception:
        body = None
    if response.status not in (200, 201):
        raise AssertionError(f"measure failed HTTP {response.status}: {body}")
    return body


def main():
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except Exception as exc:  # revision mismatch fallback to bundled chrome
            print("default launch failed:", exc)
            browser = p.chromium.launch(
                headless=True,
                executable_path="/opt/pointwise-env/browsers/chromium-1255/chrome-linux64/chrome",
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
        page = browser.new_page(viewport={"width": 1500, "height": 1000})
        page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

        page.goto(BASE + "/", wait_until="networkidle")
        expect(page.locator("#survey-select option")).to_have_count(2, timeout=15000)
        page.select_option("#survey-select", WS)
        expect(page.locator(".capture-button")).to_have_count(7, timeout=20000)
        print("survey loaded, capture buttons:", page.locator(".capture-button").count())

        # New teaching-card entry button (endpoint is idempotent by source).
        page.click("#open-fixing-demo")
        expect(page.locator(".capture-button")).to_have_count(7, timeout=20000)
        print("fixing-demo button ok; title:", page.locator("#survey-title").inner_text())

        # --- Trial operation with real canvas clicks at the prescribed cells -
        page.select_option("#operation", "fixing-trial")
        page.wait_for_selector('input[data-parameter="test_minutes"]')
        print("trial fields:", page.locator('[data-parameter="order_minutes"]').input_value(),
              page.locator('[data-parameter="commitment"]').input_value())
        # The trial tool needs the zero card (current) plus the 2-minute trial card.
        page.select_option("#secondary", summary["captures"]["trial"])
        # The advanced JSON box starts empty (its placeholder holds the example);
        # the raw canvas clicks below must supply the three cell coordinates.
        page.wait_for_timeout(200)
        # current capture is the first (zero) card; canvas backing is 144x64
        for x, y in ((22, 28), (43, 28), (65, 28)):
            click_native(page, "#overlay", x, y, 144, 64)
            page.wait_for_timeout(150)
        status = page.locator("#marks-status").inner_text()
        print("marks status:", status)
        assert "3/3" in status, status
        body = preview_measure(page)
        page.wait_for_selector("#analysis-result:not([hidden])", timeout=15000)
        title = page.locator("#analysis-title").inner_text()
        stats = page.locator("#analysis-stats").inner_text()
        print("trial preview title:", title)
        assert "Fixing bath order" in title
        assert body["report"]["decision"]["usable"] is True
        assert "0.3448" in stats or "0.344808" in stats
        page.screenshot(path=str(HERE / "ui-trial-click-preview.png"), full_page=False)

        # --- Verify operation: saved order selector + return card + marks -----
        page.select_option("#operation", "fixing-verify")
        page.wait_for_selector("#saved-original-field:not([hidden])")
        options = page.locator("#saved-original option").all_inner_texts()
        print("saved order options:", options)
        assert any("FX-SB170-20-01" in opt for opt in options)
        page.select_option("#saved-original", TRIAL_ID)
        # select the correct return strip (card 2, S=141) by its rail button text
        return_btn = page.locator(".capture-button", has_text="正式小浴回照 U215 C172 S141")
        return_btn.click()
        page.wait_for_timeout(800)
        page.wait_for_selector("#control-patches button")
        page.click("#control-patches button")  # Load exercise positions (5 marks)
        page.wait_for_timeout(300)
        advanced = page.locator("#advanced").input_value()
        print("advanced loaded:", advanced[:120].replace("\n", " "))
        loaded_advanced = json.loads(advanced)
        assert loaded_advanced["mark_points"]["flash_signature"] == [102, 49]
        assert loaded_advanced["mark_points"]["strip_number"] == [24, 49]
        assert loaded_advanced["mark_points"]["U"] == [22, 28]
        vbody = preview_measure(page)
        page.wait_for_selector("#analysis-result:not([hidden])", timeout=15000)
        vtitle = page.locator("#analysis-title").inner_text()
        vstats = page.locator("#analysis-stats").inner_text()
        print("verify preview title:", vtitle)
        assert "Fixing bath return verification" in vtitle
        assert vbody["report"]["decision"]["usable"] is True
        assert all(p["passed"] for p in vbody["report"]["pillar_checks"])
        assert "verify" in vstats.lower() or "True" in vstats
        assert "0.2231" in vstats
        page.screenshot(path=str(HERE / "ui-verify-preview.png"), full_page=False)

        # --- Saved findings: open the verified finding and reproduce ---------
        page.click("#results-tab")
        page.wait_for_selector("#saved-list button")
        buttons = page.locator("#saved-list button").all_inner_texts()
        print("finding buttons:", [b[:70] for b in buttons])
        verified_btn = page.locator("#saved-list button", has_text="verified")
        assert verified_btn.count() >= 1
        verified_btn.first.click()
        page.wait_for_selector("#saved-detail:not([hidden])", timeout=15000)
        expect(page.locator("#status-history")).to_contain_text("verified", timeout=15000)
        history = page.locator("#status-history").inner_text()
        eligible = page.locator("#eligible").inner_text()
        verify_disabled = page.locator("#verify-result").is_disabled()
        print("eligible box:", eligible)
        print("history:", history[:200])
        print("verify button disabled:", verify_disabled)
        assert "GSB-170-20" in history and "verified" in history
        page.click("#reproduce-result")
        expect(page.locator("#notice")).to_contain_text("matches", timeout=30000)
        print("reproduce notice:", page.locator("#notice").inner_text())
        page.screenshot(path=str(HERE / "ui-verified-finding.png"), full_page=True)

        browser.close()

    real_errors = [e for e in errors if "favicon" not in e]
    print("page errors:", real_errors)
    print("console errors:", [c for c in console_errors if "favicon" not in c][:5])
    if real_errors:
        sys.exit(2)
    print("PLAYWRIGHT UI SMOKE OK")


if __name__ == "__main__":
    main()
