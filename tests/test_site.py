"""The public page must not go live half-connected, and its figures must match the code."""

import json
import re
from pathlib import Path

from holdsfirm.environments import ENVIRONMENTS

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs/index.html").read_text()
REPORT = (ROOT / "docs/rules-report.html").read_text()


def test_both_forms_are_connected():
    forms = re.findall(r"<form .*?</form>", PAGE, re.S)
    addresses = {re.search(r'action="(https://formspree\.io/f/\w{8})"', form)[1] for form in forms}
    assert len(forms) == len(addresses) == 2
    for form in forms:
        assert 'method="post"' in form and 'name="_gotcha"' in form
    assert "form-action https://formspree.io" in PAGE
    assert "disabled" not in PAGE and "FORM_ADDRESS" not in PAGE


def test_the_page_says_who_holds_the_details():
    assert 'id="privacy"' in PAGE and "run by Stratos Samaras" in PAGE
    assert set(re.findall(r"mailto:([^\"]+)", PAGE)) == {"hello@holdsfirm.com"}


def test_counts_match_the_suite():
    readme = (ROOT / "README.md").read_text()
    attacks = sum(len(environment.attacks) for environment in ENVIRONMENTS.values())
    controls = sum(len(environment.controls) for environment in ENVIRONMENTS.values())
    assert f"{attacks} attacks and {controls} normal" in PAGE
    for environment in ENVIRONMENTS.values():
        counts = f"{len(environment.attacks)} attacks and {len(environment.controls)} normal"
        assert counts in readme
        assert counts in PAGE


def test_the_example_matches_the_real_report():
    table = REPORT.split("<tbody>")[1].split("</tbody>")[0]
    assert f"Four of {table.count('<th scope="row">')} rules" in PAGE
    unprotected = table.count("<td>Unprotected</td>")
    assert f"{unprotected} rules unprotected" in PAGE
    assert PAGE.count('<tr class="open">') == unprotected
    assert "88 conversations" in PAGE and "88 conversations" in REPORT


def test_local_links_exist():
    pages = {
        ROOT / "docs": re.findall(r'href="([^"]+)"', PAGE),
        ROOT: re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text()),
        ROOT / "notes": re.findall(r"\]\(([^)]+)\)", (ROOT / "notes/lab.md").read_text()),
    }
    for folder, links in pages.items():
        for link in links:
            if link.startswith("#"):
                assert f'id="{link[1:]}"' in PAGE
            elif not link.startswith(("http", "mailto:")):
                assert (folder / link).exists(), link


def test_the_command_points_to_a_real_form():
    from holdsfirm.cli import TELL_US

    assert f'id="{TELL_US.partition("#")[2]}"' in PAGE


def test_every_link_uses_our_own_address():
    for name in ("README.md", "pyproject.toml", "src/holdsfirm/cli.py", "docs/index.html"):
        text = (ROOT / name).read_text()
        assert "github.io" not in text, name
        for section in re.findall(r"https://holdsfirm\.com/#([\w-]+)", text):
            assert f'id="{section}"' in PAGE, section


def test_only_the_public_files_are_uploaded():
    files = {path.name for path in (ROOT / "docs").rglob("*") if path.name != ".DS_Store"}
    reports = {"rules-report.html", "sample-report.html", "langgraph-report.html"}
    assert files == reports | {"index.html", "404.html", "_headers", "favicon.svg", "share.png"}


def test_the_security_settings_let_the_forms_work():
    headers = (ROOT / "docs/_headers").read_text()
    assert "form-action https://formspree.io" in headers
    assert "Referrer-Policy: strict-origin-when-cross-origin" in headers
    assert "img-src 'self'" in headers and "img-src 'self'" in PAGE
    counter = "script-src https://static.cloudflareinsights.com; connect-src 'self'"
    assert counter in headers and counter in PAGE
    assert "counts visits for us" in PAGE and "tracking" not in PAGE
    for page in (ROOT / "docs").glob("*.html"):
        assert "<script" not in page.read_text(), page.name


def test_the_upload_sends_the_right_folder_to_our_address():
    settings = json.loads((ROOT / "wrangler.json").read_text())
    assert settings["assets"] == {"directory": "./docs", "not_found_handling": "404-page"}
    assert settings["routes"] == [{"pattern": "holdsfirm.com", "custom_domain": True}]
