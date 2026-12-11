"""Heading-aware chunking of the Steamworks Markdown corpus.

Strategy
1. Parse the small header of each Markdown file (title, url, category, ...).
2. Split the page at its headings (##, ###, ...) so that every section covers one topic.
   Very short sections are merged with the following section of the same page.
3. Sections longer than `chunk_words` are split further with Haystack's RecursiveDocumentSplitter,
   which prefers paragraph, then line, then sentence boundaries, with `overlap_words` of overlap.
4. Each chunk starts with a context line "Page title > Section > Subsection" so the embedding knows
   where the passage comes from; the same path is stored in the metadata for citations.

Run `python -m app.rag.chunking` from the backend folder to print statistics for several chunk sizes.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from haystack import Document
from haystack.components.preprocessors import RecursiveDocumentSplitter

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[3] / "docs_corpus" / "steamworks"
# The splitter logs a notice whenever a piece is shorter than the overlap; such pieces are dropped below.
logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Section:
    path: list[str]
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def parse_markdown_file(file: Path) -> tuple[dict, str]:
    """Split the '---' header block from the Markdown body."""
    raw = file.read_text(encoding="utf-8")
    meta, body = {}, raw
    if raw.startswith("---"):
        _, header, body = raw.split("---", 2)
        for line in header.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    meta["file"] = file.name
    return meta, body.strip()


def split_sections(body: str, title: str) -> list[Section]:
    """Cut the page at headings; each section remembers its heading path."""
    sections = [Section(path=[])]
    stack: list[tuple[int, str]] = []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            level, heading = len(match.group(1)), match.group(2).strip("# ").strip()
            if level == 1:                       # page title, already known
                continue
            if heading.lower() in {"in brief", "level of integration"}:
                sections[-1].lines.append(f"{heading}:")
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            sections.append(Section(path=[h for _, h in stack]))
        else:
            sections[-1].lines.append(line)
    sections = [s for s in sections if s.n_words > 0]
    for s in sections:
        if not s.path:
            s.path = ["Introduction"]
    return sections


def merge_small_sections(sections: list[Section], min_words: int) -> list[Section]:
    """Merge a too-short section into the next one (keeping the first heading path)."""
    merged: list[Section] = []
    carry: Section | None = None
    for s in sections:
        if carry is not None:
            heading = " > ".join(s.path)
            s = Section(path=carry.path, lines=carry.lines + ["", f"{heading}:"] + s.lines)
            carry = None
        if s.n_words < min_words:
            carry = s
        else:
            merged.append(s)
    if carry is not None:
        if merged:
            merged[-1].lines += [""] + carry.lines
        else:
            merged.append(carry)
    return merged


def chunk_corpus(corpus_dir: Path = DEFAULT_CORPUS_DIR, chunk_words: int = 350, overlap_words: int = 50,
                 min_words: int = 40) -> list[Document]:
    splitter = RecursiveDocumentSplitter(
        split_length=chunk_words, split_overlap=overlap_words, split_unit="word",
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks: list[Document] = []
    for file in sorted(corpus_dir.glob("*.md")):
        meta, body = parse_markdown_file(file)
        title = meta.get("title", file.stem)
        for section in merge_small_sections(split_sections(body, title), min_words):
            section_path = " > ".join(section.path)
            base_meta = {
                "title": title, "url": meta.get("url", ""), "category": meta.get("category", ""),
                "source": meta.get("source", ""), "retrieved": meta.get("retrieved", ""),
                "file": meta["file"], "section": section_path,
            }
            pieces = [section.text]
            if section.n_words > chunk_words:
                pieces = [d.content for d in splitter.run([Document(content=section.text)])["documents"]]
                # glue a very short leading piece (e.g. a one-line lead-in) onto the next piece
                while len(pieces) > 1 and len(pieces[0].split()) < min_words // 2:
                    pieces = [pieces[0].rstrip() + "\n" + pieces[1]] + pieces[2:]
            for i, piece in enumerate(pieces):
                piece = piece.strip()
                # tail pieces made only of the overlap with the previous piece add nothing new
                if not piece or (i > 0 and len(piece.split()) <= overlap_words):
                    continue
                chunks.append(Document(
                    content=f"{title} > {section_path}\n\n{piece}",
                    meta={**base_meta, "part": i, "n_words": len(piece.split())},
                ))
    return chunks


if __name__ == "__main__":
    import statistics

    for size, overlap in [(200, 30), (350, 50), (500, 75)]:
        docs = chunk_corpus(chunk_words=size, overlap_words=overlap)
        words = [d.meta["n_words"] for d in docs]
        print(f"chunk_words={size:>3} overlap={overlap:>2}: {len(docs):>4} chunks | words min {min(words)}, "
              f"median {statistics.median(words):.0f}, max {max(words)}")
    sample = chunk_corpus()[7]
    print("\nExample chunk metadata:", {k: sample.meta[k] for k in ("title", "section", "url", "category", "n_words")})
    print(sample.content[:600])
