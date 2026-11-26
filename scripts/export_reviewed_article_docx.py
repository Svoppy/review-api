#!/Users/diaskazikhanov/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
"""Export the reviewed LaTeX article to an editable Word document.

Pandoc handles prose, citations, and native Word math. Longtables are extracted
from their TeX source and rebuilt with python-docx so numeric cells survive
Pandoc's LaTeX table reader without losing leading digits.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


DEFAULT_TEX = Path("docs/article_improved_en_meirmanova_reviewed.tex")
DEFAULT_CSL = Path(__file__).resolve().parents[1] / "docs/reviewguard_numeric.csl"
TABLE_MARKER_PREFIX = "NIRM_REVIEWED_TABLE_"
BODY_FONT = "Times New Roman"
TABLE_FONT_PT = 9.25


@dataclass
class SourceTable:
    caption: str
    label: str
    headers: list[str]
    rows: list[list[str]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, default=DEFAULT_TEX, help="LaTeX source")
    parser.add_argument("--bib", type=Path, help="BibTeX file (defaults to the TeX basename)")
    parser.add_argument("--output", type=Path, help="Output DOCX (defaults to *_word.docx beside the TeX file)")
    parser.add_argument("--csl", type=Path, help="Optional CSL style; defaults to the local numeric style when present")
    return parser.parse_args()


def extract_braced(text: str, start: int) -> tuple[str, int]:
    """Return the balanced brace group beginning at start and its end offset."""
    if start >= len(text) or text[start] != "{":
        raise ValueError("Expected a braced TeX group")
    depth = 0
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : index], index + 1
    raise ValueError("Unclosed TeX brace group")


def parse_caption(block: str) -> str:
    match = re.search(r"\\caption(?:\[[^\]]*\])?\s*\{", block)
    if not match:
        return ""
    caption, _ = extract_braced(block, match.end() - 1)
    return clean_tex_text(caption)


def split_top_level(text: str, delimiter: str) -> list[str]:
    """Split TeX text at delimiter occurrences outside braces and escapes."""
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if depth == 0 and delimiter and text.startswith(delimiter, index):
            parts.append(text[start:index])
            index += len(delimiter)
            start = index
            continue
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}" and depth:
            depth -= 1
        index += 1
    parts.append(text[start:])
    return parts


def clean_tex_text(value: str) -> str:
    """Convert the simple text markup used inside the article's tables."""
    value = re.sub(r"\\begin\{minipage\}(?:\[[^]]*\])?\{[^}]*\}", "", value)
    value = value.replace(r"\end{minipage}", "")
    value = re.sub(r"\\begin\{(?:tabular|makecell)\}(?:\[[^]]*\])?(?:\{[^}]*\})?", "", value)
    value = re.sub(r"\\end\{(?:tabular|makecell)\}", "", value)
    value = re.sub(r"\\(?:textbf|textit|emph|texttt|textrm|textnormal|repo|path|url|makecell)\s*\{", "{", value)

    # Remove table rules, alignment directives, and row annotations.
    value = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|centering)\b", "", value)
    value = re.sub(r"\\noalign\s*\{[^{}]*\}", "", value)
    value = re.sub(r"\\addlinespace(?:\[[^]]*\])?", "", value)
    value = re.sub(r"\\label\s*\{[^{}]*\}", "", value)
    value = re.sub(r"\\(?:small|footnotesize|scriptsize|normalsize)\b", "", value)

    # Unwrap simple groups left by formatting commands, retaining nested text.
    previous = None
    while previous != value:
        previous = value
        value = re.sub(r"\{([^{}]*)\}", r"\1", value)

    replacements = {
        r"\%": "%",
        r"\_": "_",
        r"\&": "&",
        r"\#": "#",
        r"\$": "$",
        r"\{": "{",
        r"\}": "}",
        r"\pm": "±",
        "~": " ",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = re.sub(r"\\(?:,|;|:|!|quad\b|qquad\b)", " ", value)
    value = value.replace("$", "")
    value = value.replace("+/-", "±")
    value = re.sub(r"\\[A-Za-z]+\*?(?:\[[^]]*\])?", "", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def split_row_cells(row: str) -> list[str]:
    row = re.sub(r"\\(?:toprule|midrule|bottomrule)\b", "", row)
    row = re.sub(r"\\noalign\s*\{[^{}]*\}", "", row)
    cells = split_top_level(row, "&")
    return [clean_tex_text(cell) for cell in cells]


def rows_from_section(section: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw_row in split_top_level(section, r"\\"):
        raw_row = raw_row.strip()
        raw_row = re.sub(r"\\(?:toprule|midrule|bottomrule)\b", "", raw_row).strip()
        raw_row = re.sub(r"\\noalign\s*\{[^{}]*\}", "", raw_row).strip()
        if not raw_row or raw_row in {r"\endfirsthead", r"\endhead", r"\endlastfoot"}:
            continue
        row = split_row_cells(raw_row)
        if len(row) > 1 and any(cell for cell in row):
            rows.append(row)
    return rows


def parse_longtable(block: str) -> SourceTable:
    caption = parse_caption(block)
    label_match = re.search(r"\\label\s*\{([^{}]+)\}", block)
    label = label_match.group(1).strip() if label_match else ""
    endhead = block.find(r"\endhead")
    if endhead < 0:
        raise ValueError("A longtable is missing \\endhead")
    head_area = block[:endhead]
    # The last top rule before endhead starts the active header, also handling
    # the common repeated-header form with an endfirsthead section.
    top_rule = head_area.rfind(r"\toprule")
    if top_rule < 0:
        raise ValueError("A longtable header is missing \\toprule")
    header_area = head_area[top_rule + len(r"\toprule") :]
    header_rows = rows_from_section(header_area)
    if not header_rows:
        raise ValueError("Could not extract longtable header cells")
    headers = header_rows[-1]

    endlastfoot = block.find(r"\endlastfoot")
    body_start = endlastfoot + len(r"\endlastfoot") if endlastfoot >= 0 else endhead + len(r"\endhead")
    body_area = block[body_start:]
    rows = rows_from_section(body_area)
    if not rows:
        raise ValueError("Could not extract longtable body rows")
    for row in rows:
        if len(row) < len(headers):
            row.extend([""] * (len(headers) - len(row)))
        elif len(row) > len(headers):
            raise ValueError(f"Table row has {len(row)} cells but header has {len(headers)}")
    return SourceTable(caption=caption, label=label, headers=headers, rows=rows)


def replace_longtables(source: str) -> tuple[str, list[SourceTable]]:
    pattern = re.compile(r"\\begin\{longtable\}(.*?)\\end\{longtable\}", re.DOTALL)
    tables: list[SourceTable] = []

    def replacement(match: re.Match[str]) -> str:
        index = len(tables)
        tables.append(parse_longtable(match.group(1)))
        return f"\n\n{TABLE_MARKER_PREFIX}{index:03d}\n\n"

    converted = pattern.sub(replacement, source)
    label_to_number = {
        table.label: str(index + 1)
        for index, table in enumerate(tables)
        if table.label
    }
    if label_to_number:
        converted = re.sub(
            r"\\ref\{([^{}]+)\}",
            lambda match: label_to_number.get(match.group(1), match.group(0)),
            converted,
        )
    return converted, tables


def prepare_source(tex: str) -> str:
    """Place the abstract after the author/title block and let citeproc run."""
    # Pandoc does not retain the custom repo macro's path expansion. Preserve
    # every digest and artifact path explicitly rather than silently dropping it.
    tex = re.sub(
        r"\\repo\{([^{}]+)\}",
        lambda match: r"\texttt{" + match.group(1).replace("_", r"\_") + "}",
        tex,
    )
    abstract_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL)
    if abstract_match:
        abstract_body = abstract_match.group(1).strip()
        tex = tex[: abstract_match.start()] + tex[abstract_match.end() :]
        center_end = tex.find(r"\end{center}")
        if center_end < 0:
            raise ValueError("Could not place abstract: missing \\end{center}")
        center_end += len(r"\end{center}")
        insertion = "\n\n\\section*{Abstract}\n\n" + abstract_body + "\n"
        tex = tex[:center_end] + insertion + tex[center_end:]

    # Citation processing on the BibTeX file is handled by Pandoc. Keeping the
    # source bibliography commands as well would create a duplicate block.
    tex = re.sub(r"\\bibliographystyle\s*\{[^{}]*\}\s*", "", tex)
    tex = re.sub(r"\\bibliography\s*\{[^{}]*\}\s*", "", tex)
    return tex


def set_font(run, size: float = 11, bold: bool | None = None, italic: bool | None = None) -> None:
    run.font.name = BODY_FONT
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), BODY_FONT)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), BODY_FONT)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), BODY_FONT)
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_borders(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        item = borders.find(tag)
        if item is None:
            item = OxmlElement(f"w:{edge}")
            borders.append(item)
        item.set(qn("w:val"), "single")
        item.set(qn("w:sz"), "4")
        item.set(qn("w:space"), "0")
        item.set(qn("w:color"), "D9D9D9")


def set_cell_margins(cell, top: int = 75, start: int = 85, bottom: int = 75, end: int = 85) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    marker = OxmlElement("w:tblHeader")
    marker.set(qn("w:val"), "true")
    tr_pr.append(marker)


def set_cell_paragraph(cell, text: str, header: bool, column_index: int, column_count: int) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = (
        WD_ALIGN_PARAGRAPH.CENTER
        if header or (column_index > 0 and (column_count <= 4 or len(text) < 24))
        else WD_ALIGN_PARAGRAPH.LEFT
    )
    paragraph.paragraph_format.first_line_indent = Inches(0)
    paragraph.paragraph_format.left_indent = Inches(0)
    paragraph.paragraph_format.right_indent = Inches(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.clear()
    run = paragraph.add_run(text)
    set_font(run, size=TABLE_FONT_PT, bold=header)


def column_widths(table_data: SourceTable, page_width: float) -> list[float]:
    column_count = len(table_data.headers)
    weights = []
    for column in range(column_count):
        max_chars = max(
            len(table_data.headers[column]),
            *(len(row[column]) for row in table_data.rows),
        )
        weights.append(max(0.75, min(3.1, max_chars ** 0.55)))
    total_weight = sum(weights)
    return [page_width * weight / total_weight for weight in weights]


def build_table(doc: Document, data: SourceTable, usable_width: float):
    table = doc.add_table(rows=1, cols=len(data.headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = column_widths(data, usable_width)
    for column_index, (cell, text) in enumerate(zip(table.rows[0].cells, data.headers)):
        cell.width = Inches(widths[column_index])
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_borders(cell)
        set_cell_margins(cell)
        set_cell_paragraph(cell, text, True, column_index, len(data.headers))
        shading = OxmlElement("w:shd")
        shading.set(qn("w:fill"), "DCE6F1")
        cell._tc.get_or_add_tcPr().append(shading)
    set_repeat_header(table.rows[0])

    for row_index, values in enumerate(data.rows):
        cells = table.add_row().cells
        for column_index, (cell, text) in enumerate(zip(cells, values)):
            cell.width = Inches(widths[column_index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_borders(cell)
            set_cell_margins(cell)
            set_cell_paragraph(cell, text, False, column_index, len(data.headers))
            if row_index % 2:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "F7F7F7")
                cell._tc.get_or_add_tcPr().append(shading)
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    return table


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    for attribute in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attribute, Inches(0.79))

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), BODY_FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), BODY_FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.first_line_indent = Inches(0.5)

    for style_name, size in (("Heading 1", 13), ("Heading 2", 11), ("Heading 3", 11)):
        style = doc.styles[style_name]
        style.font.name = BODY_FONT
        style._element.rPr.rFonts.set(qn("w:ascii"), BODY_FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), BODY_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.first_line_indent = Inches(0)
        style.paragraph_format.left_indent = Inches(0)
        style.paragraph_format.right_indent = Inches(0)
        style.paragraph_format.keep_with_next = True

    for paragraph in doc.paragraphs:
        if paragraph.text.strip().isupper() and len(paragraph.text.strip()) > 50:
            paragraph.style = doc.styles["Title"]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Inches(0)
            paragraph.paragraph_format.left_indent = Inches(0)
            paragraph.paragraph_format.right_indent = Inches(0)
            paragraph.paragraph_format.keep_with_next = True
            for run in paragraph.runs:
                set_font(run, size=14, bold=True)
            continue
        if paragraph.style.name.startswith("Heading"):
            paragraph.paragraph_format.first_line_indent = Inches(0)
            paragraph.paragraph_format.left_indent = Inches(0)
            paragraph.paragraph_format.right_indent = Inches(0)
            for run in paragraph.runs:
                set_font(run, size=13 if paragraph.style.name == "Heading 1" else 11, bold=True)
        else:
            for run in paragraph.runs:
                set_font(run)


def insert_table_at_marker(doc: Document, marker: str, data: SourceTable, usable_width: float) -> None:
    paragraph = next((p for p in doc.paragraphs if marker in p.text), None)
    if paragraph is None:
        raise ValueError(f"Pandoc output lost table marker {marker}")
    caption = doc.add_paragraph()
    caption.paragraph_format.first_line_indent = Inches(0)
    caption.paragraph_format.left_indent = Inches(0)
    caption.paragraph_format.right_indent = Inches(0)
    caption.paragraph_format.space_before = Pt(6)
    caption.paragraph_format.space_after = Pt(3)
    caption.paragraph_format.keep_with_next = True
    set_font(caption.add_run(f"Table {int(marker.rsplit('_', 1)[-1]) + 1}. {data.caption}"), size=9.5, bold=True)
    table = build_table(doc, data, usable_width)
    paragraph._p.addprevious(caption._p)
    paragraph._p.addprevious(table._tbl)
    paragraph._element.getparent().remove(paragraph._element)


def move_author_information_after_references(doc: Document) -> None:
    body = doc._element.body
    children = list(body)
    start_index = None
    references_index = None
    for index, child in enumerate(children):
        if child.tag != qn("w:p"):
            continue
        text = "".join(node.text or "" for node in child.iter(qn("w:t"))).strip()
        if text == "References":
            references_index = index
        elif text == "Information about Authors":
            start_index = index
    if start_index is None:
        return
    if references_index is not None and references_index < start_index:
        return

    # Pandoc's citeproc appends its bibliography after the source body. Move
    # only the author-information section, leaving the references in place.
    end_index = references_index if references_index is not None else len(children)
    moved = [child for child in children[start_index:end_index] if child.tag != qn("w:sectPr")]
    for child in moved:
        body.remove(child)
    sect_pr = body.find(qn("w:sectPr"))
    for child in moved:
        if sect_pr is None:
            body.append(child)
        else:
            body.insert(body.index(sect_pr), child)


def pandoc_convert(tex_path: Path, bib_path: Path, output_path: Path, csl_path: Path | None) -> None:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise RuntimeError("Pandoc is required but was not found on PATH")
    command = [
        pandoc,
        str(tex_path),
        "--from=latex",
        "--to=docx",
        "--standalone",
        "--number-sections",
        "--citeproc",
        "--metadata=reference-section-title:References",
        f"--bibliography={bib_path}",
        f"--output={output_path}",
    ]
    if csl_path is not None:
        command.append(f"--csl={csl_path}")
    subprocess.run(command, check=True, cwd=tex_path.parent)


def export(tex_path: Path, bib_path: Path, output_path: Path, csl_path: Path | None) -> None:
    tex_path = tex_path.resolve()
    bib_path = bib_path.resolve()
    output_path = output_path.resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"LaTeX source not found: {tex_path}")
    if not bib_path.is_file():
        raise FileNotFoundError(f"BibTeX file not found: {bib_path}")
    if csl_path is not None and not csl_path.is_file():
        raise FileNotFoundError(f"CSL file not found: {csl_path}")

    tables: list[SourceTable]
    source, tables = replace_longtables(tex_path.read_text(encoding="utf-8"))
    source = prepare_source(source)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reviewed-article-export-") as temp_dir:
        temp_root = Path(temp_dir)
        prepared_tex = temp_root / tex_path.name
        prepared_tex.write_text(source, encoding="utf-8")
        pandoc_docx = temp_root / "pandoc.docx"
        pandoc_convert(prepared_tex, bib_path, pandoc_docx, csl_path)

        doc = Document(pandoc_docx)
        style_document(doc)
        section = doc.sections[0]
        usable_width = (section.page_width - section.left_margin - section.right_margin) / 914400
        for index, data in enumerate(tables):
            marker = f"{TABLE_MARKER_PREFIX}{index:03d}"
            insert_table_at_marker(doc, marker, data, usable_width)
        move_author_information_after_references(doc)
        doc.save(output_path)


def main() -> int:
    args = parse_args()
    tex_path = args.tex
    bib_path = args.bib or tex_path.with_suffix(".bib")
    output_path = args.output or tex_path.with_name(f"{tex_path.stem}_word.docx")
    csl_path = args.csl or (DEFAULT_CSL if DEFAULT_CSL.is_file() else None)
    try:
        export(tex_path, bib_path, output_path, csl_path)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    print(output_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
