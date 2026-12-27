"""Split markdown files into chunks that follow the document's own sections."""

import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    section: str
    text: str

    @property
    def searchable(self) -> str:
        """Headings often hold the word a question uses, so they are indexed too."""
        return f"{self.section}\n{self.text}"


def _pack(paragraphs: list[str], max_words: int) -> list[str]:
    """Join paragraphs up to max_words. A single longer paragraph stays whole."""
    packed: list[str] = []
    current: list[str] = []
    size = 0
    for paragraph in paragraphs:
        words = len(paragraph.split())
        if current and size + words > max_words:
            packed.append("\n\n".join(current))
            current, size = [], 0
        current.append(paragraph)
        size += words
    if current:
        packed.append("\n\n".join(current))
    return packed


def chunk_markdown(text: str, source: str, max_words: int = 180) -> list[Chunk]:
    title = source
    section = source
    sections: list[tuple[str, list[str]]] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((section, re.split(r"\n\s*\n", content)))
        body.clear()

    for line in text.splitlines():
        match = HEADING.match(line)
        if not match:
            body.append(line)
            continue
        flush()
        if len(match[1]) == 1:
            title = section = match[2]
        else:
            section = f"{title} > {match[2]}"
    flush()

    chunks = []
    for name, paragraphs in sections:
        for part in _pack(paragraphs, max_words):
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, name, part))
    return chunks


def load_folder(folder: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), path.name))
    if not chunks:
        raise ValueError(f"No markdown content found in {folder}")
    return chunks
