"""The public page must not go live half-connected, and its figures must match the code."""

import re
from pathlib import Path

from breakwater.environments import ENVIRONMENTS

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs/index.html").read_text()
REPORT = (ROOT / "docs/rules-report.html").read_text()


def test_unconnected_forms_are_disabled_and_the_page_says_so():
    connected = "FORM_ADDRESS" not in PAGE.split("<header>")[1]
    assert connected == ("Private preview" not in PAGE)
    assert PAGE.count("disabled>") == (0 if connected else 2)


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
            elif not link.startswith("http"):
                assert (folder / link).exists(), link


def test_the_command_points_to_a_real_form():
    from breakwater.cli import TELL_US

    assert f'id="{TELL_US.partition("#")[2]}"' in PAGE
