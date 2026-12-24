"""Regression check for the engine continuing after 'Watch the AI' finishes.

Serve the site from the repo root with python3 -m http.server 8000.
Run uv run --with playwright grand-prix/tools/check_audio.py with Chrome installed.
"""
from playwright.sync_api import sync_playwright


def check(page):
    # Count real Web Audio sources, including effects still playing at the flag.
    page.add_init_script("""
        const start = AudioBufferSourceNode.prototype.start;
        window.audio = { active: 0, started: 0 };
        AudioBufferSourceNode.prototype.start = function (...args) {
            start.apply(this, args);
            audio.ctx = this.context;
            audio.active++;
            audio.started++;
            this.addEventListener('ended', () => audio.active--);
        };
    """)
    page.goto("http://127.0.0.1:8000/grand-prix/", wait_until="domcontentloaded")
    page.locator("#watch").click(timeout=90000)
    assert page.evaluate("audio.started === 0")
    page.locator("#sound").click()
    page.wait_for_function("audio.active > 0 && audio.ctx.state === 'running'")

    # Fast-forward to the line. Let Race.step and the normal results UI
    # handle the finish so the test exercises the watch-only return path.
    page.evaluate("""() => {
        const s = grandPrix.state;
        s.lightsAt -= 10000;
        s.race.ai.progress = s.race.track.length - 0.01;
    }""")
    page.locator("#results").wait_for()
    page.wait_for_function("audio.active === 0 && audio.ctx.state === 'suspended'", timeout=3000)
    started = page.evaluate("audio.started")
    page.locator("#sound").click()
    page.locator("#sound").click()
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert page.evaluate("audio.started") == started

    page.locator("#again").click()
    page.wait_for_function("audio.active > 0 && audio.ctx.state === 'running'")
    page.locator("#quit").click()
    page.wait_for_function("audio.active === 0 && audio.ctx.state === 'suspended'", timeout=3000)


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--mute-audio", "--enable-unsafe-swiftshader"])
        try:
            check(browser.new_page())
        finally:
            browser.close()
    print("PASS — AI finish, replay and return to Tracks")
