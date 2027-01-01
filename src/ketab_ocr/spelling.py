"""Spelling of a passage: from the printed shapes a reader writes to the spelling of the passage's language.

Newer readers (those with a dotted final ye, ``ي``, in their alphabet) write what the page shows: ``ي`` for a word-final
ye with two dots, one ``ک`` and one set of digits for both languages. Persian text is then given Persian letters
(``ي`` -> ``ی``), Arabic text its own (``ک`` -> ``ك``, a ye inside a word -> ``ي``, a dotless final ye -> ``ى``, Arabic
digits). No character is added or removed. The step is off by default: the text then stays as printed.

A passage is the text of one image, or one paragraph of a book. It is Arabic when its words say so (`language`); when in
doubt it is Persian.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TypeAlias

from .bidi import display_order
from .raised import MARKER, Span, from_visual, to_visual

Line: TypeAlias = tuple[str, str, tuple[Span, ...]]  # text, left-to-right text, raised spans
_MARKS = "\u064b-\u065f\u0670"
_LETTER = "\u0620-\u064a\u066e\u066f\u0671-\u06d3\u06fa-\u06ff"
_FINAL_YE = re.compile(f"ی(?![{_MARKS}]*(?!ء)[{_LETTER}])")  # ye that no letter follows (ء never joins)
_TO_PERSIAN = str.maketrans("يك٠١٢٣٤٥٦٧٨٩", "یک۰۱۲۳۴۵۶۷۸۹")
_TO_ARABIC = str.maketrans("یک", "يك")
_ARABIC_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "٠١٢٣٤٥٦٧٨٩")

_WORD = re.compile(f"[{_LETTER}{_MARKS}\u200c]+")
_VOWELS = re.compile(f"[{_MARKS}\u0640]")
_FOLD = str.maketrans("يىكأإٱ", "ییکااا")
# frequent words of one language that the other does not use (without vowels, in one spelling); names such as علی, and
# words both use, such as بعد, say nothing
_ARABIC_WORDS = frozenset(
    _WORD.findall(
        """
    فی الی عن لم لن قد کان کانت هذا هذه ذلک تلک التی الذی الذین هو هی وهو وهی عند قال ثم اذا لقد کما وقد وفی
    ومن وان ولا وما حیث منذ مع فیه منه له لها بها یکون انه انها وکان لکن ولکن ایضا علیه عنه الا
        """
    )
)
_PERSIAN_WORDS = frozenset(
    _WORD.findall(
        """
    از به که را در این آن با برای است بود شد شده می نمی تا هم یا هر یک دو اگر اما ولی نیز پس هیچ خود او
    شما وی آنها ها های ای باشد کرد کرده کند کنند شود شدند دارد داشت دارند باید بر چه چون همه بوده هست نیست
        """
    )
)
_ARTICLE = re.compile("[وفبک]?ال..|ولل.|لل..")  # الکتاب, والکتاب, بالکتاب, للکتاب
_NO_ARTICLE = re.compile(
    "[بکو]الا|البته$|الان$|الماس|الهام$|الهی$|الکل|الزام|التماس$|التهاب|الحاق$|الفبا|الوار$"
)  # Persian words


def language(text: str) -> str | None:
    """Arabic ("ar") or Persian ("fa") by the words of the text, None when they do not say."""
    arabic = persian = n = 0
    for word in _WORD.findall(text):
        w = _VOWELS.sub("", word).translate(_FOLD)
        n += 1
        if re.search("[پچژگ\u200c]", w) or w in _PERSIAN_WORDS:
            persian += 1
        elif w in _ARABIC_WORDS or w.endswith("ة") or (_ARTICLE.match(w) and not _NO_ARTICLE.match(w)):
            arabic += 1
    if arabic >= 2 and arabic >= 0.25 * n and arabic > 2 * persian:
        return "ar"
    if persian and persian >= arabic:
        return "fa"
    return None


def reads_shapes(alphabet: Sequence[str]) -> bool:
    """Does a reader with this alphabet tell a dotted final ye from a dotless one? Older readers do not: their text is
    left as it is."""
    return "ي" in alphabet


def letters(text: str, arabic: bool) -> str:
    """The letters of the text in the passage's spelling, one for one."""
    if not arabic:
        return text.translate(_TO_PERSIAN)
    return _FINAL_YE.sub("ى", text).translate(_TO_ARABIC)


def spell(text: str, visual: str, raised: tuple[Span, ...], arabic: bool) -> tuple[str, str, tuple[Span, ...]]:
    """One line in the spelling of its passage: (text, left-to-right text, raised spans)."""
    digits = _ARABIC_DIGITS if arabic else _TO_PERSIAN
    changed = to_visual(text, visual, raised).translate(digits)
    if changed.replace(MARKER, "") != visual:  # Arabic and Persian digits order the signs between them differently
        text, visual, raised = from_visual(changed)
    new = letters(text, arabic)
    if new != text:
        order = display_order(text, visual)
        if order is not None:
            visual = "".join(new[i] if new[i] != text[i] else c for i, c in zip(order, visual))
    return new, visual, raised


def spell_passage(lines: Sequence[Line], arabic: bool | None = None) -> list[Line]:
    """The lines (text, visual, raised) of one passage; ``arabic``: its language if known."""
    if arabic is None:
        arabic = language(" ".join(t for t, _, _ in lines)) == "ar"
    return [spell(*x, arabic) for x in lines]


def spell_page(lines: Sequence[Line], paragraphs: Sequence[Sequence[int]]) -> list[Line]:
    """The lines of a page, given its paragraphs (line numbers). A line whose own words are clear decides for itself (an
    Arabic quotation in a Persian paragraph). One that is not goes with the clear line before it in its paragraph, else
    the one after it, else all lines of the paragraph together, else the page, else it is Persian."""
    own = [language(t) for t, _, _ in lines]
    page = language(" ".join(t for t, _, _ in lines))
    found = [x or page for x in own]
    for ids in paragraphs:
        before = next((own[i] for i in ids if own[i]), None) or language(" ".join(lines[i][0] for i in ids)) or page
        for i in ids:
            found[i] = before = own[i] or before
    return [spell(*x, k == "ar") for x, k in zip(lines, found)]
