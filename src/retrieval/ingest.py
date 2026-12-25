"""Turn the guidance documents into citable chunks.

    python -m src.retrieval.ingest

Reads data/guidance/sources.json and the raw files it points to, splits each
document by heading (keeping source, section, page and dates) and writes
data/processed/guidance_chunks.json.

Extra documents can be added without touching this code: put a Markdown file in
data/guidance/manual/ that starts with a small header and uses "## Heading"
sections (see parse_manual_markdown).
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDANCE_DIR = ROOT / "data" / "guidance"
OUT = ROOT / "data" / "processed" / "guidance_chunks.json"

_HEADER_NOISE = ("Office of RBI Ombudsman", "cms.rbi.org.in")
_BULLET = "\u27a2"  # the arrow bullet used in the booklet

# Part C of the booklet has plain-text sub-headings; they are listed explicitly
# because a wrapped bullet line looks the same as a heading in extracted text.
PART_C_HEADINGS = [
    "General precautions",
    "For device / computer security",
    "For safe internet browsing",
    "For safe internet banking",
    "Factors indicating that a phone is being spied",
    "Actions to be taken after occurrence of a fraud",
    "Precautions related to Debit / Credit cards",
    "For E-mail account security",
    "For password security",
    "How do you know whether an NBFC accepting deposit is genuine or not?",
    "Precautions to be taken by depositors",
    "File a complaint",
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def _clean_page(raw: str) -> tuple[str | None, list[str]]:
    """Return (printed page number, content lines) for one PDF page."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in raw.split("\n")]
    lines = [l for l in lines if l and not any(n in l for n in _HEADER_NOISE)]
    page_no = None
    if lines and re.fullmatch(r"\d{1,2}", lines[0]):
        page_no, lines = lines[0], lines[1:]
    # Drop stray page numbers / separators that leak into the body text.
    lines = [l for l in lines if not re.fullmatch(r"\d{1,2}", l) and not re.fullmatch(r"\*+", l)]
    return page_no, lines


def _bullets(lines: list[str]) -> str:
    """Join wrapped lines back into bullets: '- item' per bullet."""
    items: list[str] = []
    for line in lines:
        if line.startswith(_BULLET):
            items.append(line.lstrip(_BULLET).strip())
        elif items:
            items[-1] += " " + line
        else:
            items.append(line)
    return "\n".join(f"- {i}" for i in items)


# --------------------------------------------------------------------------- #
# RBI BE(A)WARE booklet
# --------------------------------------------------------------------------- #

def parse_beaware(pdf_path: Path, doc: dict) -> list[dict]:
    from pypdf import PdfReader

    pages = [(p.extract_text() or "") for p in PdfReader(str(pdf_path)).pages]
    chunks: list[dict] = []
    part: str | None = None
    sec_no, sec_title, sub = None, None, None
    buf: list[str] = []
    first_page = last_page = None
    glossary_started = False

    def base(**kw) -> dict:
        return {
            "doc_id": doc["doc_id"], "doc_title": doc["title"], "url": doc["url"],
            "published": doc["published"], "accessed": doc["accessed"], **kw,
        }

    def flush():
        nonlocal buf, first_page, last_page
        if buf and sec_title:
            text = _bullets(buf) if part != "Preface" else " ".join(buf)
            if part in ("A", "B"):
                cid = f"{doc['doc_id']}/{part}{sec_no}/{_slug(sub or 'text')}"
                label = f"Part {part} section {sec_no}: {sec_title}"
            elif part == "C":
                cid = f"{doc['doc_id']}/C/{_slug(sec_title)}"
                label = f"Part C: {sec_title}"
            else:
                cid, label = f"{doc['doc_id']}/{_slug(sec_title)}", sec_title
            chunks.append(base(
                id=cid, part=part, section_no=sec_no, section=sec_title, subsection=sub,
                citation=f"{doc['title']}, {label}" + (f" ({sub})" if sub else "") + f", p.{first_page}"
                         + (f"-{last_page}" if last_page != first_page else ""),
                page=first_page, text=text,
                retrieval_text=f"{sec_title}. {sub + '. ' if sub else ''}{text}",
            ))
        buf, first_page, last_page = [], None, None

    for raw in pages:
        page_no, lines = _clean_page(raw)
        if not lines:
            continue
        joined = " ".join(lines)

        # Skip the table of contents and cover.
        if lines[0] == "Table of Contents" or not page_no:
            continue

        # Part dividers.
        divider = re.sub(r"[\u2013\u2014-]", "-", joined)
        if divider.startswith("Modus Operandi and Precautions to be taken against Fraudulent Transactions") and "NBFC" in divider:
            flush(); part, sec_no, sec_title, sub = "B", None, None, None; continue
        if divider.startswith("Modus Operandi and Precautions to be taken against Fraudulent Transactions") and "Banks" in divider:
            flush(); part, sec_no, sec_title, sub = "A", None, None, None; continue
        if joined.startswith("General Precautions to be taken for financial transactions"):
            flush(); part, sec_no, sec_title, sub = "C", None, "General precautions", None; continue
        if lines[0] == "Glossary":
            flush(); part, sec_no, sec_title, sub = "Glossary", None, None, None
            glossary_started = True
            lines = lines[1:]

        if part == "Preface" or (part is None and lines[0] == "Preface"):
            if lines[0] == "Preface":
                part, sec_title = "Preface", "Preface"
                lines = lines[1:]
            first_page = first_page or page_no; last_page = page_no
            buf.extend(lines)
            continue

        if part == "Glossary":
            for line in lines:
                if line.startswith(_BULLET):
                    buf.append(line)
                elif buf:
                    buf[-1] += " " + line
            continue

        for line in lines:
            m = re.match(r"^(\d{1,2})\.\s+(\S.*)$", line)
            if part in ("A", "B") and m and not line.startswith(_BULLET):
                flush()
                sec_no, sec_title, sub = int(m.group(1)), m.group(2).strip(), None
                continue
            if part in ("A", "B") and line in ("Modus Operandi", "Precautions", "Precaution"):
                flush(); sub = "precautions" if line.startswith("Precaution") else "modus operandi"; continue
            if part == "C" and line in PART_C_HEADINGS:
                flush(); sec_title = line; continue
            if sec_title is None:
                continue
            first_page = first_page or page_no
            last_page = page_no
            buf.append(line)
        # Sub-sections that continue on the next page keep their state; the page
        # range is extended through last_page.

    flush()

    # Glossary: one chunk per term.
    if glossary_started:
        glossary_chunks = _glossary_chunks(pages, doc, base)
        chunks.extend(glossary_chunks)
    return [c for c in chunks if len(c["text"]) > 40]


def _glossary_chunks(pages: list[str], doc: dict, base) -> list[dict]:
    out, started = [], False
    for raw in pages:
        page_no, lines = _clean_page(raw)
        if not lines:
            continue
        if lines[0] == "Glossary":
            started, lines = True, lines[1:]
        if not started:
            continue
        items: list[str] = []
        for line in lines:
            if line.startswith(_BULLET):
                items.append(line.lstrip(_BULLET).strip())
            elif items:
                items[-1] += " " + line
        for item in items:
            term, _, definition = item.partition(":")
            if not definition.strip() or len(term) > 80:
                continue
            term = term.strip()
            out.append(base(
                id=f"{doc['doc_id']}/G/{_slug(term)}", part="Glossary", section_no=None,
                section=term, subsection="definition",
                citation=f"{doc['title']}, Glossary: {term}, p.{page_no}", page=page_no,
                text=definition.strip(), retrieval_text=f"{term}. {definition.strip()}",
            ))
    return out


# --------------------------------------------------------------------------- #
# RBI press release (HTML)
# --------------------------------------------------------------------------- #

def parse_press_release(html_path: Path, doc: dict) -> list[dict]:
    raw = html_path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", raw)))
    start = text.find("The Reserve Bank has today released")
    end = text.find("(Yogesh Dayal)")
    if start < 0 or end < 0:
        return []
    body = text[start:end].strip()
    return [{
        "doc_id": doc["doc_id"], "doc_title": doc["title"], "url": doc["url"],
        "published": doc["published"], "accessed": doc["accessed"],
        "id": f"{doc['doc_id']}/summary", "part": "Press release", "section_no": None,
        "section": "Summary of the BE(A)WARE booklet", "subsection": None,
        "citation": f"{doc['title']}", "page": None, "text": body,
        "retrieval_text": f"Summary of the BE(A)WARE booklet. {body}",
    }]


# --------------------------------------------------------------------------- #
# Manually added Markdown documents
# --------------------------------------------------------------------------- #

def parse_manual_markdown(path: Path) -> list[dict]:
    """Header lines 'key: value' (doc_id, title, url, published, accessed), a blank
    line, then '## Heading' sections."""
    head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    meta = dict(re.findall(r"^(\w+):\s*(.+)$", head, flags=re.M))
    for key in ("doc_id", "title", "url", "accessed"):
        if key not in meta:
            raise ValueError(f"{path.name}: header is missing '{key}'")
    chunks = []
    for block in re.split(r"(?m)^## ", body)[1:]:
        title, _, text = block.partition("\n")
        text = text.strip()
        if text:
            chunks.append({
                "doc_id": meta["doc_id"], "doc_title": meta["title"], "url": meta["url"],
                "published": meta.get("published"), "accessed": meta["accessed"],
                "id": f"{meta['doc_id']}/{_slug(title)}", "part": None, "section_no": None,
                "section": title.strip(), "subsection": None,
                "citation": f"{meta['title']}, {title.strip()}", "page": None,
                "text": text, "retrieval_text": f"{title.strip()}. {text}",
            })
    return chunks


def build_chunks() -> list[dict]:
    registry = json.loads((GUIDANCE_DIR / "sources.json").read_text(encoding="utf-8"))
    chunks: list[dict] = []
    for doc in registry["documents"]:
        path = ROOT / doc["file"]
        if not path.exists():
            print(f"skip {doc['doc_id']}: {path} not found (download it again from {doc['url']})")
            continue
        if doc["doc_id"] == "RBI-BEAWARE":
            chunks += parse_beaware(path, doc)
        elif doc["format"] == "html":
            chunks += parse_press_release(path, doc)
    for md in sorted((GUIDANCE_DIR / "manual").glob("*.md")) if (GUIDANCE_DIR / "manual").exists() else []:
        chunks += parse_manual_markdown(md)

    ids = [c["id"] for c in chunks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate chunk ids: {sorted(dupes)}")
    return chunks


if __name__ == "__main__":
    chunks = build_chunks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(chunks, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(chunks)} chunks to {OUT}")
    for c in chunks:
        print(f"  {c['id']:<62} {len(c['text']):>5} chars  p.{c['page']}")
