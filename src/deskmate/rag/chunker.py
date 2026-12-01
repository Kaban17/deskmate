import re
import uuid
from dataclasses import dataclass

_NAMESPACE = uuid.UUID("6b3f5e4d-1c2a-4d8e-9b7a-0f1e2d3c4b5a")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    section: str
    chunk_index: int
    content: str


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            start = 0
            step = max(1, max_chars - overlap)
            while start < len(para):
                pieces.append(para[start : start + max_chars].strip())
                if start + max_chars >= len(para):
                    break
                start += step
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            tail = current[-overlap:].strip() if overlap and current else ""
            current = (
                f"{tail}\n\n{para}".strip()
                if tail and len(tail) + len(para) + 2 <= max_chars
                else para
            )

    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def chunk_markdown(
    source: str, text: str, *, max_chars: int = 800, overlap: int = 120
) -> list[Chunk]:
    """Split a Markdown document by H2/H3 headings, then by paragraphs with overlap."""
    title = source
    sections: list[tuple[str, list[str]]] = []
    current_section = ""
    current_lines: list[str] = []

    in_code_block = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue
        match = None if in_code_block else _HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            if level == 1 and title == source:
                title = heading_text
                continue
            if current_lines:
                sections.append((current_section or title, current_lines))
                current_lines = []
            current_section = heading_text
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section or title, current_lines))

    chunks: list[Chunk] = []
    idx = 0
    for section, lines in sections:
        body = "\n".join(lines).strip()
        for piece in _split_text(body, max_chars=max_chars, overlap=overlap):
            chunk_id = str(uuid.uuid5(_NAMESPACE, f"{source}:{idx}"))
            chunks.append(
                Chunk(
                    id=chunk_id,
                    source=source,
                    title=title,
                    section=section,
                    chunk_index=idx,
                    content=piece,
                )
            )
            idx += 1
    return chunks
