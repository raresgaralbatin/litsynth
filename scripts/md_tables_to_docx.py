"""Turn the tables of a report chapter into Word tables in the report's own format.

Reads every pipe table in a Markdown chapter, together with its bold caption line, and writes
one .docx in which each table is formatted exactly like the sample table the report uses
(docs/report/table.docx): "Table Grid" base with no table-level borders, a double rule above
the header row, single rules between rows and between columns, no outer left/right rule, bold
centred header, centred cells, vertically centred, rows that do not split across pages, Times
New Roman inherited from Normal. The sample is opened as the base document so its styles come
along, and the formatting is cloned from its XML rather than re-described, so the output matches
whatever the sample is — change the sample and re-run.

Bold markdown (**x**) is kept as bold runs, inline code (`x`) and italics (*x*) are unwrapped,
and $…$ maths is written as plain text. Captions are written as a paragraph before each table.

Usage:
    python scripts/md_tables_to_docx.py docs/report/08_text_mining.md \
        --sample docs/report/table.docx --out docs/report/ch8_tables.docx
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------

def extract_tables(md: str) -> list[tuple[str, list[list[str]]]]:
    """(caption, rows) for every pipe table; the caption is the nearest preceding bold line."""
    lines = md.splitlines()
    out, i, last_caption = [], 0, ""
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("**Table "):
            # a caption may wrap over several lines; join until the closing bold marker
            cap, j = ln.strip(), i
            while not cap.endswith("**") and j + 1 < len(lines) and lines[j + 1].strip():
                j += 1; cap += " " + lines[j].strip()
            last_caption = cap.strip("*").strip()
            i = j + 1
            continue
        if ln.lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i]); i += 1
            rows = []
            for b in block:
                cells = [c.strip() for c in b.strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    continue
                rows.append(cells)
            if rows:
                out.append((last_caption, rows)); last_caption = ""
            continue
        i += 1
    return out


def clean_cell(text: str) -> list[tuple[str, bool]]:
    """Markdown cell → [(text, bold)] runs; strips code ticks, italics and $ maths markers."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\$([^$]*)\$", lambda m: m.group(1).replace("\\", ""), text)
    text = text.replace("\\*", "*")
    runs, pos = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*", text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], False))
        runs.append((m.group(1), True)); pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], False))
    runs = [(re.sub(r"(?<!\*)\*(?!\*)([^*]+)\*(?!\*)", r"\1", t), b) for t, b in runs]
    return runs or [("", False)]


# ---------------------------------------------------------------------------
# Formatting cloned from the sample
# ---------------------------------------------------------------------------

def sample_format(sample: docx.document.Document) -> dict:
    """The XML fragments that define the sample table's look."""
    t = sample.tables[0]
    header, body = t.rows[0], t.rows[1]
    return {
        "tblPr": copy.deepcopy(t._tbl.tblPr),
        "header_first": copy.deepcopy(header.cells[0]._tc.tcPr),
        "header_other": copy.deepcopy(header.cells[1]._tc.tcPr),
        "body_first": copy.deepcopy(body.cells[0]._tc.tcPr),
        "body_other": copy.deepcopy(body.cells[1]._tc.tcPr),
        "header_trPr": copy.deepcopy(header._tr.trPr) if header._tr.trPr is not None else None,
        "body_trPr": copy.deepcopy(body._tr.trPr) if body._tr.trPr is not None else None,
        "style": t.style,
    }


def apply_tcpr(cell, template_tcpr, width_twips: int) -> None:
    """Replace the cell properties with the template's, keeping only the width for this cell.

    Widths are absolute (twips) rather than percentages: with a fixed table layout that is
    what stops Word from re-fitting the columns to their content when the table is pasted."""
    tc = cell._tc
    old = tc.tcPr
    new = copy.deepcopy(template_tcpr)
    w = new.find(qn("w:tcW"))
    if w is not None:
        w.set(qn("w:w"), str(width_twips)); w.set(qn("w:type"), "dxa")
    if old is not None:
        tc.replace(old, new)
    else:
        tc.insert(0, new)


def write_cell(cell, runs: list[tuple[str, bool]], bold_all: bool) -> None:
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for text, bold in runs:
        r = p.add_run(text)
        if bold or bold_all:
            r.bold = True


def build_table(doc, fmt: dict, rows: list[list[str]], text_width_twips: int) -> None:
    from docx.oxml import OxmlElement
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = fmt["style"]
    tbl = table._tbl
    tblpr = copy.deepcopy(fmt["tblPr"])
    # Fixed layout at the full text width, in absolute units. Without this Word applies
    # AutoFit on paste and redistributes the columns by content, which is what makes short
    # header cells shrink and a long keyword column swell.
    tw = tblpr.find(qn("w:tblW"))
    if tw is not None:
        tw.set(qn("w:w"), str(text_width_twips)); tw.set(qn("w:type"), "dxa")
    for el in tblpr.findall(qn("w:tblLayout")):
        tblpr.remove(el)
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
    tblpr.append(layout)
    tbl.replace(tbl.tblPr, tblpr)
    # Column widths the way Word's AutoFit would set them, then frozen. Each column's natural
    # width is what its widest cell needs unwrapped (header included); its minimum is its
    # longest single word. If the natural widths exceed the line, the deficit is taken from the
    # columns that can wrap — in proportion to how much each exceeds its minimum — so short
    # numeric columns and their headers keep their full width and the long text column wraps.
    CHAR = text_width_twips / 85.0          # ≈ one 11-pt Times character
    PAD = int(2.2 * CHAR)                   # cell margins
    def plain(x): return re.sub(r"[*`$]", "", x).replace("\\", "")
    natural = [max(len(plain(r[c])) for r in rows) * CHAR + PAD for c in range(ncols)]
    minimum = [max(len(w) for r in rows for w in (plain(r[c]).split() or [""])) * CHAR + PAD for c in range(ncols)]
    total = sum(natural)
    if total <= text_width_twips:
        widths = [w * text_width_twips / total for w in natural]
    else:
        deficit = total - text_width_twips
        excess = [max(0.0, n - m) for n, m in zip(natural, minimum)]
        ex_total = sum(excess)
        widths = [n - (deficit * e / ex_total if ex_total else 0) for n, e in zip(natural, excess)]
        if sum(widths) > text_width_twips:  # every column already at its minimum: scale all
            widths = [w * text_width_twips / sum(widths) for w in widths]
    widths = [int(round(w)) for w in widths]
    widths[-1] += text_width_twips - sum(widths)
    grid = tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for ri, row in enumerate(rows):
        tr = table.rows[ri]._tr
        trpr = fmt["header_trPr"] if ri == 0 else fmt["body_trPr"]
        if trpr is not None:
            existing = tr.trPr
            new_trpr = copy.deepcopy(trpr)
            h = new_trpr.find(qn("w:trHeight"))
            if h is not None:            # keep "cannot split", drop the sample's fixed heights
                new_trpr.remove(h)
            if existing is not None:
                tr.replace(existing, new_trpr)
            else:
                tr.insert(0, new_trpr)
        for ci, text in enumerate(row):
            cell = table.rows[ri].cells[ci]
            key = ("header" if ri == 0 else "body") + ("_first" if ci == 0 else "_other")
            apply_tcpr(cell, fmt[key], widths[ci])
            write_cell(cell, clean_cell(text), bold_all=(ri == 0))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chapter", type=Path)
    ap.add_argument("--sample", type=Path, default=PROJECT_ROOT / "docs" / "report" / "table.docx")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--page", default="a4:0.98,0.98,0.98,0.79",
                    help="page size and margins in inches, 'a4|letter:left,right,top,bottom'; "
                         "default is the report's geometry so widths preview correctly")
    args = ap.parse_args()

    sample = docx.Document(args.sample)
    fmt = sample_format(sample)
    tables = extract_tables(args.chapter.read_text(encoding="utf-8"))

    doc = docx.Document(args.sample)        # same styles and fonts as the sample
    body = doc.element.body
    for el in list(body):                   # empty it, keep sectPr
        if el.tag != qn("w:sectPr"):
            body.remove(el)
    # Page geometry of the report itself, so a table that is too wide shows as too wide here
    # and not only after pasting.
    from docx.shared import Inches
    size, margins = args.page.split(":")
    l, r, t, b = (float(x) for x in margins.split(","))
    sec = doc.sections[0]
    sec.page_width, sec.page_height = (Inches(8.27), Inches(11.69)) if size == "a4" else (Inches(8.5), Inches(11))
    sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Inches(l), Inches(r), Inches(t), Inches(b)
    text_width_in = sec.page_width.inches - l - r

    for caption, rows in tables:
        if caption:
            p = doc.add_paragraph()
            text = "".join(t for t, _ in clean_cell(caption)).replace("—", "-", 1)
            r = p.add_run(text); r.bold = True
        build_table(doc, fmt, rows, int(round(text_width_in * 1440)))
        doc.add_paragraph()
    doc.save(args.out)
    print(f"wrote {args.out} with {len(tables)} tables; text width {text_width_in:.2f} in "
          f"({text_width_in * 2.54:.1f} cm) at 11-pt Times ≈ {int(text_width_in * 13.5)} characters per line")
    # A column cannot be narrower than its longest unbreakable token; if those minima exceed the
    # line, Word will squeeze or overflow. Report that per table so the wide ones are visible.
    for cap, rows in tables:
        ncols = max(len(r) for r in rows)
        longest = [max(len(w) for r in rows for w in re.sub(r"[*`$]", "", r[c] if c < len(r) else "").split() or [""]) for c in range(ncols)]
        min_chars = sum(longest) + 2 * ncols
        flag = "  ← wider than the line at 11 pt" if min_chars > text_width_in * 13.5 else ""
        print(f"  {len(rows)-1:2d} rows x {ncols} cols  min ≈ {min_chars:3d} chars  {cap[:58]}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
