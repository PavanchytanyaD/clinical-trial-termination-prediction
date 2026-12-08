"""Prefill the trial form from a protocol or synopsis PDF.

The text is extracted with pypdf (nothing is stored; the file lives only in
the request). Claude reads the text and answers in a strict JSON schema:
one entry per field it can fill, each with the value and a short verbatim
quote from the document. The service then checks every entry in code and
drops it unless the quote is really in the document, the value fits the
field (a listed option, a number, a date) and, for copied text, the text
itself is in the document. So Claude cannot invent a value; fields the
document does not state stay blank.
"""

import io
import logging
import re

from agent import draft, llm

logger = logging.getLogger(__name__)

MAX_BYTES = 5 * 1024 * 1024
MAX_PAGES = 40
MAX_CHARS = 60000
TEXT_KINDS = ("text", "textarea", "lines")


class PdfError(ValueError):
    """The upload is not a readable PDF within the limits."""


def pdf_text(data):
    """The text of a PDF (bytes), or PdfError."""
    if len(data) > MAX_BYTES:
        raise PdfError(f"The PDF is larger than {MAX_BYTES // 2**20} MB.")
    if not data.startswith(b"%PDF-"):
        raise PdfError("This is not a PDF file.")
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise PdfError("The PDF is password-protected.")
        if len(reader.pages) > MAX_PAGES:
            raise PdfError(f"The PDF has more than {MAX_PAGES} pages; upload "
                           "the synopsis only.")
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    except PdfError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise PdfError("The PDF could not be read.") from exc
    text = text.strip()
    if len(text) < 40:
        raise PdfError("The PDF has no text to read (a scanned image?).")
    return text[:MAX_CHARS]


def _norm(text):
    """Lower case, one space between words, plain quotes and dashes."""
    text = str(text or "").lower()
    text = text.translate(str.maketrans("‘’“”–—‐", "''\"\"---"))
    return re.sub(r"\s+", " ", text).strip()


def field_guide():
    """The fields Claude may fill, with their kinds and allowed values."""
    lines = []
    for key, (_, label, kind, opts, _, help_) in draft.FIELDS.items():
        allowed = ""
        if opts:
            allowed = " One of: " + ", ".join(
                o[0] for o in opts if o[0] not in ("", draft.UNLISTED)) + "."
            if kind == "multi":
                allowed = allowed.replace("One of", "Any of, joined by |")
        what = {"number": " A number.", "date": " YYYY-MM-DD or YYYY-MM.",
                "check": " yes or no.",
                "lines": " One item per line.",
                "textarea": " Copied from the document."}.get(kind, "")
        lines.append(f"- {key} ({label}): {help_}{what}{allowed}".strip())
    return "\n".join(lines)


SYSTEM = """You read a clinical trial protocol or synopsis and fill in a \
registration form. Rules:
1. Use only what the document states. Never guess, infer or use outside \
knowledge. If the document does not state a field, leave it out.
2. For every field you fill, give a quote: a short passage copied word for \
word from the document that states the value.
3. For choice fields use exactly one of the allowed values.
4. For text fields copy the document's own words; do not summarize or \
rewrite. For inclusion and exclusion criteria put one criterion per line."""

SCHEMA = {
    "type": "object",
    "properties": {"fields": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "key": {"type": "string", "enum": list(draft.FIELDS)},
            "value": {"type": "string"},
            "quote": {"type": "string"}},
        "required": ["key", "value", "quote"],
        "additionalProperties": False}}},
    "required": ["fields"],
    "additionalProperties": False,
}


def check(entries, text):
    """The entries that hold up against the document, as draft values:
    {key: value}. An entry is dropped if its quote is not in the document
    or its value does not fit the field."""
    doc = _norm(text)
    out = {}
    for e in entries or []:
        key, value, quote = e.get("key"), str(e.get("value") or ""), \
            e.get("quote") or ""
        if key not in draft.FIELDS or not value.strip():
            continue
        _, _, kind, opts, _, _ = draft.FIELDS[key]
        q = _norm(quote)
        if len(q) < 3 or q not in doc:
            continue                                  # quote not found
        allowed = [o[0] for o in opts] if opts else None
        if kind == "select":
            if value not in allowed or value in ("", draft.UNLISTED):
                continue
        elif kind == "multi":
            parts = [p.strip() for p in value.split("|") if p.strip()]
            if not parts or any(p not in allowed for p in parts):
                continue
            value = parts
        elif kind == "number":
            try:
                value = float(value)
            except ValueError:
                continue
            value = int(value) if value == int(value) else value
        elif kind == "date":
            if not draft.DATE_RE.match(value.strip()):
                continue
            value = value.strip()
        elif kind == "check":
            if value.lower() not in ("yes", "no"):
                continue
            value = value.lower() == "yes"
        elif kind in TEXT_KINDS:
            # copied text must be in the document, line by line
            kept = [ln for ln in value.split("\n")
                    if ln.strip() and _norm(ln)[:60] in doc]
            if not kept:
                continue
            value = kept if kind == "lines" else "\n".join(kept)
        out[key] = value
    return out


async def extract(text, call=None):
    """Field values from a document's text: {key: value}."""
    call = call or llm.complete_json
    prompt = (f"Form fields:\n{field_guide()}\n\nDocument:\n<<<\n{text}\n>>>"
              "\n\nReturn the fields the document states.")
    reply = await call(SYSTEM, prompt, SCHEMA, effort="low")
    return check(reply.get("fields"), text)
