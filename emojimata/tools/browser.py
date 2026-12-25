"""Exercise the actual site in a clean browser profile, with no CDN access."""

import argparse
import functools
import http.server
import threading
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check_layout(page, inspector=False):
    issues = page.evaluate("""() => {
        const buttons = Array.from(document.querySelectorAll('main button')).filter(b=>b.offsetWidth);
        const issues = [];
        const name = b => b.id || b.dataset.shape;
        const panel = document.querySelector('#inspector');
        if (!panel.hidden) {
            const bounds = panel.getBoundingClientRect();
            const dock = document.querySelector('.shapes').getBoundingClientRect();
            if (bounds.bottom>dock.top && bounds.right>dock.left) issues.push('inspector overlaps shapes');
        }
        buttons.forEach((b,i)=>{
            const a = b.getBoundingClientRect();
            if (a.x<0 || a.y<0 || a.right>innerWidth+.1 || a.bottom>innerHeight+.1) issues.push('clipped '+name(b));
            for (const other of buttons.slice(i+1)) {
                const c = other.getBoundingClientRect();
                if (Math.min(a.right,c.right)>Math.max(a.left,c.left)+1 &&
                    Math.min(a.bottom,c.bottom)>Math.max(a.top,c.top)+1) {
                    issues.push(name(b)+' overlaps '+name(other));
                }
            }
        });
        return issues;
    }""")
    assert not issues, (page.viewport_size, inspector, issues)


def open_demo(page, url):
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    page.on("console", lambda msg: failures.append(msg.text) if msg.type == "error" else None)
    page.on("response", lambda res: failures.append(res.url) if res.status >= 400 else None)
    page.route(
        "**/*", lambda route: route.continue_() if route.request.url.startswith(url) else route.abort()
    )
    page.goto(url + "emojimata/")
    page.wait_for_selector("#loading", state="hidden")
    active = page.locator("#active")
    expect(active).to_have_text("192 / 192 active", timeout=10000)
    return failures, active


def touch_test(page, url):
    failures, active = open_demo(page, url)
    expect(page.locator("#hint")).to_contain_text("Pinch")
    page.touchscreen.tap(195, 330)
    expect(page.locator("#feedback")).to_contain_text("Gust")
    expect(active).to_have_text("192 / 192 active")
    page.tap("#toggle")
    session = page.context.new_cdp_session(page)
    # A two-finger pinch should zoom without releasing a gust on pointerup.
    for kind, span in [("touchStart", 55), ("touchMove", 92), ("touchEnd", 0)]:
        points = (
            [{"x": 195 + x, "y": 310, "id": i} for i, x in enumerate([-span, span])] if span else []
        )
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})
    expect(page.locator("#home")).to_be_visible()
    expect(active).to_have_text("Paused")
    page.tap("#home")
    page.tap("#inspect")
    check_layout(page, True)
    page.tap("#isolate")
    expect(active).to_have_text("191 / 192 active")
    page.tap("#close-inspector")
    expect(active).to_have_text("192 / 192 active")
    assert not failures, failures
    print("PASS  mobile tap, pinch zoom, camera reset, isolation and automatic rejoin")


def test(page, url, output):
    failures, active = open_demo(page, url)
    page.keyboard.press("Space")
    expect(active).to_have_text("Paused")
    page.keyboard.press("Space")
    expect(active).to_have_text("192 / 192 active")

    def capture(name):
        if output:
            page.screenshot(path=output / (name + ".png"))

    page.click("#rate")
    expect(page.locator("#rate")).to_have_text("2×")
    page.wait_for_timeout(5500)
    capture("sphere")
    page.click("#toggle")
    expect(active).to_have_text("Paused")
    page.click("#restart")
    expect(active).to_have_text("192 / 192 active")
    page.click("#inspect")
    expect(page.locator("#channels i")).to_have_count(16)
    expect(page.locator("#readings")).to_contain_text("24 links")
    page.click("#isolate")
    expect(page.locator("#readings")).to_contain_text("0 links")
    expect(active).to_have_text("191 / 192 active")
    page.wait_for_timeout(900)
    expect(active).to_have_text("191 / 192 active")
    page.click("#isolate")
    expect(active).to_have_text("192 / 192 active")
    page.click("#erase")
    expect(active).to_have_text("191 / 192 active")
    expect(active).to_have_text("192 / 192 active")
    capture("links")
    page.click("#follow")
    expect(page.locator("#follow")).to_have_attribute("aria-pressed", "true")
    page.wait_for_timeout(1200)
    capture("follow")
    page.click("#close-inspector")
    page.click("#blast")
    expect(active).not_to_have_text("192 / 192 active")
    expect(active).to_have_text("192 / 192 active")
    page.click("#sound")
    expect(page.locator("#sound")).to_have_attribute("aria-pressed", "true")
    page.click("#sound")
    page.mouse.move(645, 380)
    page.mouse.down()
    page.mouse.move(790, 445, steps=6)
    page.mouse.up()
    page.mouse.wheel(0, 140)
    page.click("#home")
    page.click("#about")
    expect(page.locator("#guide")).to_be_visible()
    page.keyboard.press("Escape")
    for name in ("torus", "heart", "cube", "sphere"):
        b = page.locator("[data-shape=" + name + "]")
        b.click()
        expect(b).to_have_attribute("aria-pressed", "true")
        expect(active).to_have_text("192 / 192 active")
        page.wait_for_timeout(5800 if output else 900)
        capture("switch-" + name)
    for w, h in [
        (1440, 900),
        (1280, 720),
        (1024, 768),
        (820, 1180),
        (768, 1024),
        (430, 932),
        (390, 844),
        (375, 667),
        (360, 640),
        (320, 568),
        (320, 480),
        (375, 510),
        (844, 390),
        (667, 375),
        (568, 320),
    ]:
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(180)
        check_layout(page)
        if w == 390:
            page.wait_for_timeout(900)
            capture("phone")
        page.click("#inspect")
        check_layout(page, True)
        if w in (320, 390, 568, 768):
            page.wait_for_timeout(940)
            capture("inspector-" + str(w))
        page.click("#close-inspector")
    assert not failures, failures
    print(
        "PASS  seed, radio, erase, follow, gust, sound toggle, camera, guide, all shapes and 15 layouts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--channel", default="chrome")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
    root = Path(__file__).resolve().parents[2]
    handler = functools.partial(Quiet, directory=str(root))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel=args.channel)
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            phone = browser.new_page(
                viewport={"width": 390, "height": 844},
                has_touch=True,
                is_mobile=True,
                device_scale_factor=2,
            )
            touch_test(phone, url)
            phone.close()
            test(browser.new_page(viewport={"width": 1440, "height": 900}), url, args.output)
        finally:
            browser.close()
            server.shutdown()
