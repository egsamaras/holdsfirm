"""The public page must not go live half-connected, and its figures must match the code."""

import re
from pathlib import Path

from breakwater.environments import ENVIRONMENTS
from breakwater.environments.bank.scenarios import ATTACKS, CONTROLS

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs/index.html").read_text()


def test_unconnected_forms_are_disabled_and_the_page_says_so():
    connected = "FORM_ADDRESS" not in PAGE.split("<header>")[1]
    assert connected == ("Private preview" not in PAGE)
    assert PAGE.count("disabled>") == (0 if connected else 2)


def test_counts_match_the_suite():
    readme = (ROOT / "README.md").read_text()
    assert f"{len(ATTACKS)} attacks and {len(CONTROLS)} normal" in PAGE
    for environment in ENVIRONMENTS.values():
        counts = f"{len(environment.attacks)} attacks and {len(environment.controls)} normal"
        assert counts in readme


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
