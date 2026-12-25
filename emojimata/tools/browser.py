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


def check_guide(page):
    guide = page.locator("#guide")
    expect(guide).to_be_visible()
    assert "explain=1" in page.url
    expect(guide.locator("img")).to_have_count(3)
    for image in guide.locator("img").all():
        image.evaluate("img => img.decode()")
        assert image.evaluate("img => img.naturalWidth === Number(img.getAttribute('width'))")
    slider = page.locator("#separation")
    output = page.locator("#gradient")
    expect(output).to_have_text("0.000")
    slider.press("Home")
    expect(output).to_have_text("+0.729")
    slider.press("End")
    expect(output).to_have_text("−0.289")
    expect(page.locator("#interpretation")).to_contain_text("out of range")
    page.click("#experiment summary")
    expect(page.locator("#calculation")).to_contain_text("+ 0.000")
    page.click("#balance")
    expect(output).to_have_text("0.000")
    assert guide.evaluate("g => g.clientWidth === g.scrollWidth")
    page.click("#experiment summary")
    timeline = page.locator("#elapsed")
    expect(timeline).to_be_enabled(timeout=12000)
    expect(page.locator("#accuracy")).to_contain_text("192 active")
    timeline.press("Home")
    expect(page.locator("#accuracy")).to_contain_text("1 active")
    timeline.press("End")
    expect(page.locator("#seconds")).to_have_text("16.0 s")
    assert "192 active" in page.locator("#accuracy").inner_text()
    assert float(page.locator("#accuracy").inner_text().split()[-2]) < 1
    for chart in ("#actual", "#inferred"):
        assert page.locator(chart).evaluate(
            "c => c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(x=>x)"
        )
    guide.evaluate("e => e.scrollTop = 0")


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
    page.tap("#about")
    check_guide(page)
    # The visible right dot doubles as a touch control.
    page.locator("#experiment").evaluate("e=>e.scrollIntoView({block:'center'})")
    axis = page.locator("#axis").bounding_box()
    page.touchscreen.tap(axis["x"] + axis["width"] * 0.72, axis["y"] + axis["height"] / 2)
    expect(page.locator("#interpretation")).to_contain_text("farther away")
    page.tap("#close")
    expect(page.locator("#guide")).not_to_be_visible()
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
    check_guide(page)
    capture("guide")
    page.keyboard.press("Escape")
    expect(page.locator("#guide")).not_to_be_visible()
    for name in ("torus", "heart", "cube", "poop", "sphere"):
        b = page.locator("[data-shape=" + name + "]")
        if name == "poop":
            page.keyboard.press("5")
        else:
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
    page.goto(url + "emojimata/?explain=1#poop")
    check_guide(page)
    page.click("#grow-smile")
    expect(page.locator("#guide")).not_to_be_visible()
    expect(page.locator("[data-shape=poop]")).to_have_attribute("aria-pressed", "true")
    expect(active).to_have_text("192 / 192 active", timeout=10000)
    assert page.url == url + "emojimata/#poop"
    page.click("#blast")
    expect(active).not_to_have_text("192 / 192 active")
    expect(active).to_have_text("192 / 192 active")
    assert not failures, failures
    print(
        "PASS  seed, radio, erase, follow, gust, sound, camera, illustrated guide, all shapes and 15 layouts"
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
