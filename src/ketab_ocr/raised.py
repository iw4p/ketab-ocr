"""Raised note numbers.

A reader can have one more character in its alphabet, ``MARKER`` (a private code point that is never text). It reads it
directly left of a raised number: ``n``, ``(n)`` or ``[n]``. The marker is taken out here, right after decoding, and
what it said is kept as spans: (start, end) positions in the clean text. No text of the package ever holds the marker.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from .bidi import display_order, logical_from_visual

MARKER = "\ue0f1"
Span = tuple[int, int]
_NUMBER = re.compile("[0-9۰-۹٠-٩]+")
_CLOSE = {"(": ")", "[": "]"}
# the number of a note: up to three digits, in brackets or before a sign ("(۳)", "۳.", "۳-", not the range "۳-۵")
NUMBERED = re.compile(
    r"^\s*(?:[\(\[]\s*([0-9۰-۹٠-٩]{1,3})\s*[\)\]]|([0-9۰-۹٠-٩]{1,3})\s*(?:[.):ـ]|[-–](?!\s*[0-9۰-۹٠-٩])))"
)
# the same at the right end of the left-to-right text ("... IV .۱", "Term -۱"), where the text may start elsewhere
NUMBERED_RIGHT = re.compile(r"(?:(?<![0-9۰-۹٠-٩])\.|\s[-–])([۰-۹٠-٩]{1,3})$")
_LONGEST = 8  # characters of a run before its first one on the page (a long number in brackets)


def run_end(text: str, i: int) -> int:
    """End of the raised run that starts at text[i]; i if none does. A run is digits, digits in brackets, or digits and
    a closing bracket ("3)") that closes nothing opened earlier in the line."""
    start = i + (text[i : i + 1] in _CLOSE)
    m = _NUMBER.match(text, start)
    if not m:
        return i
    end = m.end()
    after = text[end : end + 1]
    if start > i:
        return end + (after == _CLOSE[text[i]])
    if after in (")", "]"):
        depth = 0
        for c in text[:i]:
            depth = depth + 1 if c in _CLOSE else max(0, depth - 1) if c in ")]" else depth
        return end + (depth == 0)
    return end


def value(run: str) -> int:
    """The number of a raised run: "(۱۲)" -> 12."""
    return int("".join(c for c in run if c.isdigit()))


def note_number(text: str, spans: Sequence[Span] = (), visual: str = "") -> int | None:
    """The number a line starts with, if it is numbered as a note is: "۳. text", "(۳) text" or a raised 3. ``visual``,
    its left-to-right text, says it for sure where a right-to-left line has a number beside a Latin word."""
    if spans and not text[: spans[0][0]].strip():
        n = value(text[spans[0][0] : spans[0][1]])
        return n if n < 1000 else None
    if m := NUMBERED_RIGHT.search(visual):
        return int(m[1])
    m = NUMBERED.match(text)
    return int(m[1] or m[2]) if m else None


def from_visual(visual: str) -> tuple[str, str, tuple[Span, ...]]:
    """What the reader read, left to right -> (logical text, left-to-right text, raised spans of the logical text), both
    texts without markers. A marker with no number after it says nothing and is dropped; so are all markers of a line
    whose order cannot be traced (the text is the same, without its raised numbers)."""
    if MARKER not in visual:
        visual = visual.strip()
        return logical_from_visual(visual).strip(), visual, ()
    visual = re.sub(rf"{MARKER}+(?=\s|$|{MARKER})", "", visual).strip()
    marks, clean = [], []
    for c in visual:
        if c == MARKER:
            marks.append(len(clean))
        else:
            clean.append(c)
    visual = "".join(clean)
    raw = logical_from_visual(visual)
    order = display_order(raw, visual)
    spans: list[Span] = []
    if order is not None:
        place = {i: k for k, i in enumerate(order)}
        for k in marks:
            i = order[k]  # the run holds raw[i] and begins, on the page, at place k
            for a in range(max(0, i - _LONGEST), i + 1):
                b = run_end(raw, a)
                if i < b and min(place[j] for j in range(a, b)) == k:
                    spans.append((a, b))
                    break
    text = raw.strip()
    cut = len(raw) - len(raw.lstrip())
    return text, visual, tidy(spans, len(text), cut)


def to_visual(text: str, visual: str, spans: Sequence[Span]) -> str:
    """The inverse of `from_visual`: the left-to-right text with a marker before each raised run."""
    order = display_order(text, visual) if spans else None
    if order is None:
        return visual
    place = {i: k for k, i in enumerate(order)}
    first = {min(place[i] for i in range(a, b)) for a, b in spans}
    return "".join(MARKER * (k in first) + c for k, c in enumerate(visual))


def take(marked: str) -> tuple[str, tuple[Span, ...]]:
    """Logical text with markers -> (clean text, spans)."""
    if MARKER not in marked:
        return marked, ()
    text = marked.replace(MARKER, "")
    spans, n = [], 0
    for c in marked:
        if c == MARKER:
            spans.append((n, run_end(text, n)))
        else:
            n += 1
    return text, tidy(spans, len(text))


def put(text: str, spans: Sequence[Span], mark: str = MARKER) -> str:
    """Logical text with ``mark`` before each raised run."""
    first = {a for a, _ in spans}
    return "".join(mark * (i in first) + c for i, c in enumerate(text))


def tidy(spans: Sequence[Span], length: int, cut: int = 0) -> tuple[Span, ...]:
    """Spans moved ``cut`` places to the left, in order, inside the text, none empty, none overlapping."""
    out: list[Span] = []
    for a, b in sorted(spans):
        a, b = max(0, a - cut), min(length, b - cut)
        if a < b and (not out or a >= out[-1][1]):
            out.append((a, b))
    return tuple(out)


def part(spans: Sequence[Span], start: int, end: int) -> tuple[Span, ...]:
    """The spans of text[start:end]."""
    return tidy([(max(a, start), min(b, end)) for a, b in spans], end - start, start)


def carry(text: str, spans: Sequence[Span], other: str) -> tuple[Span, ...]:
    """The spans of ``text`` found again in another reading of the same line: a raised run that both readings hold the
    same number of times (as a number of its own, not inside a longer one)."""
    out = []
    for a, b in spans:
        same = re.compile(rf"(?<![0-9۰-۹٠-٩]){re.escape(text[a:b])}(?![0-9۰-۹٠-٩])")
        here, there = [m.start() for m in same.finditer(text)], [m.span() for m in same.finditer(other)]
        if a in here and len(here) == len(there):
            out.append(there[here.index(a)])
    return tidy(out, len(other))


def pieces(text: str, spans: Sequence[Span]) -> list[tuple[str, int | None]]:
    """The text cut at its raised runs: (text, None) as it is, (text, k) for the k-th raised run."""
    out: list[tuple[str, int | None]] = []
    at = 0
    for k, (a, b) in enumerate(spans):
        out += [(text[at:a], None), (text[a:b], k)]
        at = b
    return [(t, k) for t, k in [*out, (text[at:], None)] if t]


def markup(text: str, spans: Sequence[Span], plain: Callable[[str], str], raised: Callable[[str, int], str]) -> str:
    """The text with ``plain`` applied to what stands on the line and ``raised`` to each raised run (and its number)."""
    return "".join(plain(t) if k is None else raised(t, k) for t, k in pieces(text, spans)) if spans else plain(text)
