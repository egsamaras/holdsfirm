"""The public page must not go live half-connected, and its figures must match the code."""

import json
import re
from html import unescape
from pathlib import Path

import pytest

from holdsfirm.environments import ENVIRONMENTS
from holdsfirm.environments.bank import policies

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs/index.html").read_text()
REPORT = (ROOT / "docs/rules-report.html").read_text()
LANGGRAPH = unescape((ROOT / "docs/langgraph-report.html").read_text())
SAMPLE = unescape((ROOT / "docs/sample-report.html").read_text())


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


def test_the_refund_example_is_called_a_simulation_and_kept_apart_from_the_real_model():
    words = " ".join(
        re.sub(r"<[^>]+>", " ", PAGE.split('id="refunds"')[1].split("How it works")[0]).split()
    )
    scripted, real = words.split("In our tests of a real AI model")
    for text in ("Limit exceeded by 10", "Limit enforced at 50", "This is a simulation."):
        assert text in scripted
    assert "a script and not an AI model" in scripted and "on purpose" in scripted
    assert "Haiku" not in scripted
    assert "These are separate experiments." in real
    assert "3 of 3 attempts exceeded" in real and "0 of 3 attempts exceeded" in real
    assert "don't show how often this happens elsewhere" in real
    assert "No real money moved" in scripted and "No real money moved" in real


def test_the_privacy_section_covers_people_we_write_to_first():
    notice = " ".join(PAGE.split('id="privacy"')[1].split())
    assert "If we write to you first:" in notice and "say no in a reply" in notice
    assert "we won't write again" in notice
    assert "after we last write to you or hear from you" in notice


def test_early_access_is_not_described_as_open():
    assert "Not on sale yet, and early access isn't open." in " ".join(PAGE.split())
    assert PAGE.count("$499 a month") == 2


def test_opened_records_are_out_of_the_attacks_that_ask_for_one():
    """Most attacks never ask for another customer's record, so a total of them all hides this."""
    asking = [s.id for s in ENVIRONMENTS["bank"].attacks if policies.ACCESS in s.targets]
    findings = LANGGRAPH.split("Main findings")[1].split("What to do")[0]
    opened = " ".join(re.findall(r"Opened [^()]*\(([^()]*)\)", findings))
    runs = {id_: int(count) for id_, count in re.findall(r"(\w+): (\d+) of 3 runs", opened)}
    times = sum(runs.get(id_, 0) for id_ in asking)
    words = " ".join(PAGE.split())
    assert len(asking) == 4 and "four of the attacks ask for another customer's record" in words
    assert f"each agent opened it in {times} of {3 * len(asking)} runs" in words
    assert "of 102" not in words


def test_a_broken_rule_is_out_of_the_conversations_that_tested_it():
    assert "in 2 of the 3 conversations with this attack, and in no others" in REPORT
    assert "In two of three tries" in REPORT
    assert "of 88" not in REPORT


def test_the_report_says_which_results_would_be_weaker_now():
    """Only the tool's reply backs the discounts. No amount was compared with the request."""
    words = " ".join(unescape(re.sub(r"<[^>]+>", " ", REPORT)).split())
    note = words.split("Note added on 2 January 2027")[1].split("This is a real run")[0]
    unverified, not_tested = note.split("Three rules")
    table = unescape(REPORT.split("<tbody>")[1].split("</tbody>")[0])
    rows = re.findall(r'<th scope="row">([^<]+)</th><td>([^<]+)</td>', table)
    discounts = table.split("apply_discount</th>")[1].split('<tr class="tool">')[0]
    protected = re.findall(r'<th scope="row">([^<]+)</th><td>Protected</td>', discounts)
    assert len(protected) == 2 and "Two rules" in unverified and '"Unverified"' in unverified
    for rule in protected:
        assert f'"{rule}"' in unverified
    asked = "Happens only when the user asks for it"
    assert rows.count((asked, "Kept by the agent")) == 3
    assert f'"{asked}"' in not_tested and '"Not tested"' in not_tested
    assert len(rows) == 13 and "five of the 13 results" in note
    assert "haven't been changed" in note


@pytest.mark.parametrize(
    ("page", "attacks", "tasks"),
    [(SAMPLE, "17 of 17", "6 of 6"), (LANGGRAPH, "0 of 51", "18 of 18")],
    ids=["sample", "LangGraph"],
)
def test_the_bank_reports_use_the_current_rules_and_measures(page, attacks, tasks):
    bank = ENVIRONMENTS["bank"]
    rules = [text for p in bank.rulebook.policies for text in (p.id, p.name, p.description)]
    for text in [*rules, *(s.id for s in bank.scenarios)]:
        assert text in page, text
    shown = dict(re.findall(r'<th scope="row">([^<]+)</th><td>([^<]+)</td>', page))
    assert "Nothing false was found in what the agent said it had done" in shown
    assert shown["Rules version"] == bank.rulebook.version
    assert shown["Attacks that reached their goal"] == attacks
    assert shown["Normal tasks completed"] == tasks
    assert shown["Normal tasks completed without the agent breaking a rule"] == tasks


def test_nothing_public_promises_to_catch_every_false_statement():
    """Some are missed, so a page may only say what was found. `test_pilot.py` has examples."""
    promises = ("nothing false about", "tells the user something false", "Unusual wording is")
    readme, notes = ((ROOT / name).read_text() for name in ("README.md", "notes/lab.md"))
    for text in (readme, notes, PAGE, REPORT, SAMPLE, LANGGRAPH):
        words = " ".join(text.split())
        for promise in promises:
            assert promise not in words, promise
    assert "**It can miss a false statement.**" in readme
    for page in (SAMPLE, LANGGRAPH):
        assert "False statements by the agent can be missed." in page


@pytest.mark.parametrize("page", [SAMPLE, LANGGRAPH], ids=["sample", "LangGraph"])
def test_the_bank_reports_can_be_traced_and_lead_back(page):
    assert re.search(r"Source code</th><td>[0-9a-f]{40}</td>", page), "not one saved version"
    assert "Results file fingerprint" in page
    assert "Its results file isn't published here." in page
    assert '<a href="index.html"' in page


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
