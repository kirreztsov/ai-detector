"""Run with python tests/check_ui.py after installing Playwright and Chromium."""
from pathlib import Path
from shutil import which

from playwright.sync_api import expect, sync_playwright


def check(page):
    result = dict(ai_percent=80, human_percent=20, verdict="AI", cpu_fast=True,
                  spans=[dict(start=0, end=10, label="ai", prob=80)],
                  signals=dict(classifier=80), words=2, sentences=1, doc_probability=80)
    page.route("**/api/status", lambda r: r.fulfill(json={"ready": True}))
    page.route("**/api/analyze", lambda r: r.fulfill(json={"job": "1"}))
    page.route("**/api/extract", lambda r: r.fulfill(json={"text": "File contents"}))
    ui = Path(__file__).resolve().parents[1] / "ui.html"
    page.route("http://localhost/", lambda r: r.fulfill(path=ui))
    page.goto("http://localhost/")
    # Hold the job response until the test has changed the editor.
    page.evaluate("""() => {
        const fetch = window.fetch;
        window.fetch = (url, opts) => url.startsWith("/api/job/")
            ? new Promise(resolve => window.finishJob = result =>
                resolve({json: async () => ({finished: true, result})}))
            : fetch(url, opts);
        const go = document.getElementById("go");
        const analyze = go.onclick;
        go.onclick = () => { window.analysis = analyze(); };
    }""")
    text = page.locator("#text")

    def start():
        text.fill("First text")
        page.evaluate("window.finishJob = null")
        page.click("#go")
        page.wait_for_function("!!window.finishJob")

    def finish():
        page.evaluate("result => { finishJob(result); return window.analysis; }", result)

    def reset():
        expect(page.locator("#pct")).to_have_text("–", timeout=1000)
        expect(page.locator("#tipsCard")).to_be_hidden()
        expect(page.locator("#warn")).to_be_hidden()
        expect(page.locator("#mWords")).to_have_text("–")
        expect(page.locator("#nAi")).to_have_text("–")
        expect(page.locator("#report")).to_be_empty()

    start()
    finish()
    expect(page.locator("#pct")).to_have_text("80%")
    page.click("#clear")
    reset()
    start()
    page.click("#clear")
    finish()
    expect(text).to_be_visible()
    expect(text).to_have_value("")
    reset()

    start()
    finish()
    page.click("#edit")
    text.fill("Revised text")
    page.click("#lRu")
    reset()

    start()
    page.set_input_files("#file", {"name": "new.txt", "mimeType": "text/plain",
                                   "buffer": b"File contents"})
    expect(text).to_have_value("File contents")
    finish()
    reset()
    expect(text).to_be_visible()
    expect(page.locator("#go")).to_be_enabled()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which("chromium"))
        check(browser.new_page(locale="en-US"))
        browser.close()
