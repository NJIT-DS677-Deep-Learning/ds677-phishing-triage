"""Render the revised report after the experiment results are available."""
from pathlib import Path
from playwright.sync_api import sync_playwright

directory = Path(__file__).resolve().parent
source = directory / "report.html"
if not source.exists():
    raise FileNotFoundError("Revised report.html is not ready yet.")

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(source.as_uri())
    page.wait_for_load_state("load")
    page.pdf(path=str(directory / "DS677_Milestone3_Report_Tanguturi.pdf"),
             format="Letter", print_background=True)
    browser.close()
