"""kordoc의 문장과 표 행을 출처 ID가 있는 인용 단위로 변환합니다."""

import re


TABLE_WARNING = "원본 표 확인 필요"


def sentences(text):
    # 조항 번호(가., 4.1)와 소수점은 문장 경계로 사용하지 않는다.
    return list(filter(None, re.split(r"(?<=[다요음함]\.)(?<!\b다\.)\s+|(?<=[!?])\s+", text.strip())))


def table_rows(table, caption, following_notes):
    cells = table["cells"]
    raw = "\n".join(" | ".join(c["text"] for c in row if c["text"]) for row in cells)
    raw = "\n".join(filter(None, (caption, raw, *following_notes)))
    fallback = [(raw, TABLE_WARNING)]
    if not cells or table["cols"] < 2 or not table.get("hasHeader"):
        return fallback
    width = table["cols"]
    if any(len(row) != width for row in cells):
        return fallback
    grid = [[""] * width for _ in cells]
    for i, row in enumerate(cells):
        for j, cell in enumerate(row):
            value = " ".join(cell["text"].split())
            if not value:
                continue
            bottom, right = i + cell["rowSpan"], j + cell["colSpan"]
            if bottom > len(cells) or right > width or any(
                grid[r][c] for r in range(i, bottom) for c in range(j, right)
            ):
                return fallback
            for r in range(i, bottom):
                grid[r][j:right] = [value] * cell["colSpan"]

    # 첫 열의 행 병합은 다단 머리글의 높이를 나타낸다(예: KGMP 19쪽).
    headers = cells[0][0]["rowSpan"]
    if not grid[0][0] or headers >= len(grid):
        return fallback
    columns = [" / ".join(dict.fromkeys(grid[r][j] for r in range(headers) if grid[r][j]))
               for j in range(width)]
    if not all(columns) or len(set(columns)) != width:
        return fallback
    notes = list(following_notes)
    records = []
    for row in grid[headers:]:
        if len(set(row)) == 1 and re.match(r"(?:주|참조|참고|\*)\s*\d*\)?", row[0]):
            notes.append(row[0])
        elif not all(row) or len(set(row)) == 1:
            return fallback
        else:
            records.append(" · ".join(f"{label} = {value}" for label, value in zip(columns, row)))
    if not records:
        return fallback
    references = set(re.findall(r"주\s*(\d+)\)", " ".join(records + columns)))
    defined = set(re.findall(r"주\s*(\d+)\)", " ".join(notes)))
    warning = TABLE_WARNING if references - defined else ""
    return [("\n".join(filter(None, (caption, record, *notes))), warning) for record in records]


def pdf_passages(blocks):
    def walk(items):
        for block in items:
            yield block
            yield from walk(block.get("children", []))

    ordered = []
    for block in walk(blocks):
        text = (block.get("text") or "").strip()
        if block["type"] == "image":
            continue
        if block["type"] != "table" and (not text or re.fullmatch(
                r"-\s*\d+\s*-|법제처|(?:\d+\s+)?국가법령정보센터|의약품 제조 및 품질관리에 관한 규정", text)):
            continue
        # kordoc이 같은 문장의 줄바꿈을 별도 본문 블록으로 돌려줄 수 있다.
        if (ordered and block["type"] == "paragraph" and ordered[-1]["type"] == "paragraph"
                and not re.search(r"[.!?)]$", ordered[-1]["text"].rstrip())
                and not re.match(r"^(?:[가-하0-9]+[.)]|주\d+\)|[①-⑳])", text)):
            ordered[-1]["text"] += " " + text
        else:
            ordered.append(dict(block))
    heading = ""
    for index, block in enumerate(ordered):
        text = (block.get("text") or "").strip()
        if block["type"] == "table":
            notes = []
            for later in ordered[index + 1:]:
                note = (later.get("text") or "").strip()
                if not re.match(r"^(?:주|참조|참고)\s*\d+\)", note):
                    break
                notes.append(note)
            table = block["table"]
            for record, warning in table_rows(table, table.get("caption") or heading, notes):
                yield record, heading, warning
        else:
            if block["type"] == "heading" and len(text) < 90 and not text.endswith("."):
                heading = text
            # 테이블로 복원되지 않은 열 정렬 텍스트에는 확인 표시를 남긴다.
            warning = TABLE_WARNING if "\t" in text else ""
            for sentence in sentences(text):
                yield sentence, heading, warning
