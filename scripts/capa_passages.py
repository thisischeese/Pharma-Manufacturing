"""kordoc이 읽은 본문과 표를 인용할 문장과 표 행으로 변환합니다."""

import re
from collections import deque


TABLE_WARNING = "원본 표 확인 필요"
_FOOTNOTE_ID = re.compile(r"주\s*(\d+)\)")
_NOTE_START = re.compile(r"^(?:주|참조|참고)\s*\d+\)")
_PAGE_FOOTER = re.compile(r"-\s*\d+\s*-|법제처|(?:\d+\s+)?국가법령정보센터|의약품 제조 및 품질관리에 관한 규정")


def sentences(text):
    # 조항 번호(가., 4.1)와 소수점은 문장 경계로 사용하지 않는다.
    text = text.strip()
    return re.split(r"(?<=[다요음함]\.)(?<!\b다\.)\s+|(?<=[!?])\s+", text) if text else []


def _table_grid(table):
    """병합 셀을 펼친다. 머리글이나 셀 배치를 확인할 수 없으면 None을 반환한다."""
    cells = table["cells"]
    if not cells or table["cols"] < 2 or not table.get("hasHeader"):
        return None
    width = table["cols"]
    if any(len(row) != width for row in cells):
        return None
    grid = [[""] * width for _ in cells]
    for i, row in enumerate(cells):
        for j, cell in enumerate(row):
            value = " ".join(cell["text"].split())
            if not value:
                continue
            bottom, right = i + cell["rowSpan"], j + cell["colSpan"]
            if bottom > len(cells) or right > width:
                return None
            for r in range(i, bottom):
                if any(grid[r][j:right]):
                    return None
                grid[r][j:right] = [value] * cell["colSpan"]
    return grid


def _table_records(table, following_notes):
    grid = _table_grid(table)
    if grid is None:
        return None
    # 첫 열의 행 병합은 다단 머리글의 높이를 나타낸다(예: KGMP 19쪽).
    header_height = table["cells"][0][0]["rowSpan"]
    if not grid[0][0] or header_height >= len(grid):
        return None
    columns = [" / ".join(dict.fromkeys(filter(None, labels))) for labels in zip(*grid[:header_height])]
    if not all(columns) or len(set(columns)) != len(columns):
        return None
    notes = list(following_notes)
    records = []
    for row in grid[header_height:]:
        uniform = len(set(row)) == 1
        if uniform and row[0].startswith(("주", "참조", "참고", "*")):
            notes.append(row[0])
        elif uniform or not all(row):
            return None
        else:
            records.append(" · ".join(f"{label} = {value}" for label, value in zip(columns, row)))
    if not records:
        return None
    references = set(_FOOTNOTE_ID.findall(" ".join(records + columns)))
    defined = set(_FOOTNOTE_ID.findall(" ".join(notes)))
    warning = TABLE_WARNING if references - defined else ""
    return records, notes, warning


def table_rows(table, caption, following_notes):
    parsed = _table_records(table, following_notes)
    if parsed is None:
        raw = "\n".join(" | ".join(c["text"] for c in row if c["text"]) for row in table["cells"])
        records, notes, warning = [raw], following_notes, TABLE_WARNING
    else:
        records, notes, warning = parsed
    return [("\n".join(filter(None, (caption, record, *notes))), warning) for record in records]


def _continues_paragraph(previous, text):
    if previous["type"] != "paragraph":
        return False
    previous_text = previous["text"].strip()
    if previous_text.endswith((".", "!", "?", ")")) or _NOTE_START.match(previous_text):
        return False
    return not (_NOTE_START.match(text) or re.match(r"^(?:[가-하0-9]+[.)]|[①-⑳])", text))


def _page_blocks(blocks):
    def walk(items):
        for block in items:
            yield block
            yield from walk(block.get("children", []))

    ordered = deque()
    for block in walk(blocks):
        if block["type"] == "image":
            continue
        text = (block.get("text") or "").strip()
        if block["type"] != "table" and (not text or _PAGE_FOOTER.fullmatch(text)):
            continue
        # kordoc이 같은 문장의 줄바꿈을 별도 본문 블록으로 돌려줄 수 있다.
        if ordered and block["type"] == "paragraph" and _continues_paragraph(ordered[-1], text):
            ordered[-1]["text"] += " " + text
        else:
            ordered.append(dict(block))
    return ordered


def pdf_passages(blocks):
    pending = _page_blocks(blocks)
    heading = ""
    while pending:
        block = pending.popleft()
        if block["type"] == "table":
            notes = []
            while pending and pending[0]["type"] != "table":
                note = pending[0]["text"].strip()
                if not _NOTE_START.match(note):
                    break
                pending.popleft()
                notes.append(note)
            table = block["table"]
            for record, warning in table_rows(table, table.get("caption") or heading, notes):
                yield record, heading, warning
            continue

        text = block["text"].strip()
        if block["type"] == "heading" and len(text) < 90 and not text.endswith("."):
            heading = text
        # 테이블로 복원되지 않은 열 정렬 텍스트에는 확인 표시를 남긴다.
        warning = TABLE_WARNING if "\t" in text else ""
        for sentence in sentences(text):
            yield sentence, heading, warning
