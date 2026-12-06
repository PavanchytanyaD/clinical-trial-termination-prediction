"""Clean AACT free-text fields and split eligibility criteria.

AACT flat-file exports encode line breaks as "~" and keep the registry's
markdown escapes (for example "\\>=" for ">="). Text is normalized with NFKC
so ligatures and full-width characters ("ﬁ", "：", "Ⅲ") become plain
equivalents.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Markdown escapes such as "\>=" -> keep only the escaped character.
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>=|~^%&$])")
# Control characters (except tab and newline) -> replaced with a space.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# Runs of tabs and Unicode spaces -> one plain space.
_SPACES = re.compile(r"[ \t  -​]+")
# List markers at the start of a line: "*", "-", "•", "1.", "2)", "a.", "(iv)".
_BULLET = re.compile(
    r"^(?:[*\-•·▪◦]+(?![\d.])"
    r"|\(?\d{1,3}[.)](?!\d)"
    r"|\(?[a-zA-Z][.)](?=\s)"
    r"|\(?[ivx]{1,4}[.)](?=\s))\s*"
)

# Lines that carry no design information.
_BOILERPLATE = re.compile(
    r"^(?:other\s+)?(?:protocol[- ]defined\s+)?(?:other\s+)?"
    r"(?:inclusion|exclusion|inclusion/exclusion|eligibility)"
    r"\s+criteri(?:a|on)\s+(?:may\s+)?apply\.?$"
    r"|^(?:further|additional|other)\s+"
    r"(?:inclusion|exclusion|inclusion/exclusion)"
    r"\s+criteria\s+(?:may\s+)?apply\.?$",
    re.IGNORECASE,
)
# Placeholder items such as "None" or "N/A", dropped from the criteria lists.
_EMPTY_ITEM = re.compile(r"^(?:none|n/?a|not applicable|nil|-)\.?$",
                         re.IGNORECASE)
# "Non-inclusion criteria" are treated as exclusion criteria.
_NON_INCLUSION = re.compile(r"non[- ]?inclusion", re.IGNORECASE)
# Single-word headers accepted even without the word "criteria".
_BARE_HEADERS = ("inclusion", "exclusion", "non-inclusion")


def clean_text(text: str | None) -> str:
    """Return cleaned text, one line per original line ("" if missing)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("~", "\n")  # AACT stores line breaks as "~"
    text = _MD_ESCAPE.sub(r"\1", text)
    text = _CONTROL.sub(" ", text)
    lines = []
    for line in text.split("\n"):
        line = _SPACES.sub(" ", line).strip()
        # Drop empty lines and "other criteria may apply" boilerplate.
        if line and not _BOILERPLATE.match(_BULLET.sub("", line)):
            lines.append(line)
    return "\n".join(lines)


@dataclass
class Eligibility:
    """Inclusion and exclusion items of one trial's eligibility criteria.

    split_found is True when an inclusion/exclusion header was found; when
    False, every item was put under inclusion.
    """

    inclusion: list = field(default_factory=list)
    exclusion: list = field(default_factory=list)
    split_found: bool = False

    @property
    def inclusion_text(self) -> str:
        """Inclusion items joined by newlines."""
        return "\n".join(self.inclusion)

    @property
    def exclusion_text(self) -> str:
        """Exclusion items joined by newlines."""
        return "\n".join(self.exclusion)


def _header_kind(line: str) -> tuple[str | None, str]:
    """Return (kind, tail) for a section header line, else (None, "").

    kind is "inclusion" or "exclusion"; tail is any text after the colon.
    """
    s = _BULLET.sub("", line).strip()
    head, colon, tail = s.partition(":")
    head = head.strip().lower()
    words = head.split()
    # A header is short: up to 8 words before a colon, or up to 4 words
    # mentioning "criteria" (or a bare "Inclusion"/"Exclusion") without one.
    if colon:
        if len(words) > 8:
            return None, ""
    elif len(words) > 4 or ("criteri" not in head
                            and head not in _BARE_HEADERS):
        return None, ""

    has_exc = "exclusion" in head or bool(_NON_INCLUSION.search(head))
    has_inc = "inclusion" in _NON_INCLUSION.sub("", head)
    if has_inc == has_exc:  # neither, or a combined "inclusion/exclusion"
        return None, ""
    return ("exclusion" if has_exc else "inclusion"), tail.strip()


def split_eligibility(criteria: str | None) -> Eligibility:
    """Split AACT eligibilities.criteria into inclusion and exclusion items.

    Text before the first header, and all text when no header is found, is
    treated as inclusion; split_found tells the two cases apart.
    """
    result = Eligibility()
    section = "inclusion"
    for line in clean_text(criteria).split("\n"):
        kind, tail = _header_kind(line)
        # A header switches the current section; text after its colon
        # (if any) is the first item of the new section.
        if kind:
            section = kind
            result.split_found = True
            line = tail
        item = _BULLET.sub("", line).strip()
        if item and not _EMPTY_ITEM.match(item):
            getattr(result, section).append(item)
    return result
