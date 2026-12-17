"""Run against a local workspace containing papers. Install Playwright separately."""

import argparse
from pathlib import Path


def smoke(base, channel):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel=channel, headless=True)
        try:
            page = browser.new_page(
                viewport={"width": 1280, "height": 900}, accept_downloads=True
            )
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_default_timeout(180000)
            page.goto(base)
            page.get_by_role("heading", name="Core concepts").wait_for()
            page.locator(".trend").first.wait_for()
            page.locator(".trend").first.click()
            page.get_by_role("heading", name="Recent papers", exact=False).wait_for()
            page.get_by_role("button", name="Back", exact=True).click()
            page.get_by_role("button", name="View all 15").click()
            assert page.locator(".concept").count() == 15
            page.locator(".concept").first.click()
            page.get_by_role("heading", name="Attention Is All You Need").wait_for()
            page.locator(".quiz summary").click()
            assert page.locator(".quiz p").is_visible()
            page.locator(".synthesis .cite").first.click()
            page.locator(".passage:target").get_by_role(
                "button", name="Verify passage"
            ).click()
            page.locator(".passage:target").get_by_text(
                "Exact passage verified"
            ).wait_for()
            page.get_by_role("button", name="Research", exact=True).click()
            page.get_by_role("heading", name="Latest in the library").wait_for()
            page.get_by_label("Research question").fill(
                "retrieval augmented generation"
            )
            page.get_by_role("button", name="Search", exact=True).click()
            page.get_by_role("button", name="Write survey").wait_for()
            page.locator("article").first.wait_for()
            page.locator("article summary").first.click()
            page.get_by_role("button", name="Verify passage").first.click()
            page.get_by_text("Exact passage verified").first.wait_for()
            page.get_by_role("button", name="Save", exact=True).first.click()
            page.get_by_role("button", name="Reading list (1)").click()
            assert page.locator("article").count() == 1
            title = page.locator("article h3").first.inner_text().strip()
            page.get_by_role("button", name="Research potential", exact=True).click()
            page.locator(".proposal blockquote").first.wait_for()
            assert page.locator(".synthesis h2").inner_text().strip() == title
            assert page.locator("article").count() == 1
            page.get_by_role("button", name="Check for related work").first.wait_for(
                timeout=330000
            )
            page.get_by_role("button", name="Check for related work").first.click()
            page.get_by_role("button", name="Write survey").wait_for()
            page.reload()
            page.get_by_role("button", name="Reading list (1)").wait_for()
            page.get_by_role("button", name="Research", exact=True).click()
            page.get_by_label("Research question").fill(
                "retrieval augmented generation evaluation"
            )
            page.get_by_role("button", name="Search", exact=True).click()
            page.get_by_role("button", name="Write survey").click()
            page.get_by_role("heading", name="Review notes").wait_for()
            page.get_by_text("FLAN-T5 Small", exact=False).first.wait_for()
            page.locator(".synthesis .cite").first.click()
            page.locator(".passage:target").get_by_role(
                "button", name="Verify passage"
            ).click()
            page.locator(".passage:target").get_by_text(
                "Exact passage verified"
            ).wait_for()
            with page.expect_download() as download:
                page.get_by_role("button", name="Export Markdown").click()
            report = Path(download.value.path()).read_text(encoding="utf-8")
            assert (
                "## [1]" in report and "> " in report and "## Cited synthesis" in report
            )
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            print(
                "Browser passed: trends, study, quiz, citations, paper projects, related work, saved papers, survey export, mobile width"
            )
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--channel", default=None)
    opts = parser.parse_args()
    smoke(opts.url, opts.channel)
