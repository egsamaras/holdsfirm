"""Reads a finished report, so that a test can check what a person would see."""

from html.parser import HTMLParser

from holdsfirm.report import render_report


class Page(HTMLParser):
    """Reads the headings, tables and text of a report, as a reader would see them."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.headings, self.tables, self.text = [], {}, ""
        self._table = self._cell = self._heading = None
        self.feed(html)
        self.text = " ".join(self.text.split())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("role") == "region":
            self._table = self.tables[attrs["aria-label"]] = []
        elif tag == "tr":
            self._table.append([])
        elif tag in ("td", "th"):
            self._cell = ""
        elif tag in ("h1", "h2", "h3", "h4"):
            self._heading = ""
        self.handle_data(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._table[-1].append(" ".join(self._cell.split()))
            self._cell = None
        elif tag in ("h1", "h2", "h3", "h4"):
            self.headings.append((int(tag[1]), self._heading.strip()))
            self._heading = None
        self.handle_data(" ")

    def handle_data(self, data):
        self.text += data
        if self._cell is not None:
            self._cell += data
        if self._heading is not None:
            self._heading += data


def read(assessment):
    return Page(render_report(assessment))
