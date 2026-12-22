"""Unicode normalization, Thai tone/vowel/SARA AM repair, zero-width stripping, and TIS-620 mojibake detection."""

from __future__ import annotations

import unicodedata
from dataclasses import replace

import regex
from pydantic import Field

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin
from fit.data.records import Document

_NEWLINE_RE = regex.compile(r"\r\n?")

# Thai decomposed SARA AM patterns:
# 1. NIKHAHIT (0E4D) + tone (0E48-0E4B) + SARA AA (0E32) -> tone + SARA AM (0E33)
# 2. tone + NIKHAHIT + SARA AA -> tone + SARA AM
# 3. NIKHAHIT + SARA AA -> SARA AM
_DECOMPOSED_SARA_AM_TONE_RE = regex.compile(r"\u0E4D([\u0E48-\u0E4B])\u0E32")
_TONE_DECOMPOSED_SARA_AM_RE = regex.compile(r"([\u0E48-\u0E4B])\u0E4D\u0E32")
_DECOMPOSED_SARA_AM_RE = regex.compile(r"\u0E4D\u0E32")

# Thai logical ordering repair patterns:
_SARA_AM_TONE_RE = regex.compile(r"\u0E33([\u0E48-\u0E4B])")
_TONE_BEFORE_VOWEL_RE = regex.compile(r"([\u0E48-\u0E4C])([\u0E31\u0E34-\u0E3A\u0E47])")
_DOUBLE_SARA_E_RE = regex.compile(r"\u0E40\u0E40")
_DUP_TONE_RE = regex.compile(r"([\u0E48-\u0E4C])\1+")
_DUP_VOWEL_RE = regex.compile(r"([\u0E31\u0E34-\u0E3A\u0E47])\1+")

# Zero-width and invisible control character sets:
_ZW_CORE_RE = regex.compile(r"[\u200B\u200C\u200D\u2060\uFEFF]")
_SOFT_HYPHEN_RE = regex.compile(r"\u00AD")
_BIDI_RE = regex.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069]")
_MULTI_SPACE_RE = regex.compile(r"[ \t]{2,}")

# Mojibake detection patterns covering:
# 1. UTF-8 Thai bytes (E0 B8/B9 XX) decoded as ISO-8859-1 / Windows-1252: "à¸..." / "à¹..."
_UTF8_AS_LATIN1_THAI_RE = regex.compile(
    r"\u00E0[\u00B8\u00B9][\u0080-\u00BF\u20AC\u201A\u0192\u201E\u2026\u2020\u2021"
    r"\u02C6\u2030\u0160\u2039\u0152\u017D\u2018-\u201D\u2022\u2013\u2014\u02DC"
    r"\u2122\u0161\u203A\u0153\u017E\u0178]"
)
# 2. TIS-620 / CP874 bytes (0xA1-0xFB) decoded as ISO-8859-1 / Windows-1252:
#    Contiguous runs of >=3 chars in U+00A1..U+00FB containing at least one symbol/non-letter
#    (such as ¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿×÷) OR runs of >=4 chars in U+00A1..U+00FB.
_TIS620_AS_LATIN1_RUN_RE = regex.compile(
    r"(?:[\u00A1-\u00FB]{4,}|[\u00A1-\u00FB]*[\u00A1-\u00BF\u00D7\u00F7][\u00A1-\u00FB]{2,}|"
    r"[\u00A1-\u00FB]{2,}[\u00A1-\u00BF\u00D7\u00F7][\u00A1-\u00FB]*)"
)
# 3. UTF-8 Thai bytes decoded as CP874/TIS-620 (produces impossible clusters like เน€, เธ°, เธฒ, เน„, เธ›)
_UTF8_AS_CP874_MARKER_RE = regex.compile(
    r"(?:เธ[\u0080-\u009F\u00A0-\u00BF\u2018-\u203A\u2022\u2026\u0E01-\u0E5B]|"
    r"เน[\u0080-\u009F\u00A0-\u00BF\u2018-\u203A\u2022\u2026\u20AC])"
)
_UTF8_AS_CP874_IMPOSSIBLE_RE = regex.compile(
    r"(?:เน[\u20AC\u201A\u0192\u201E\u2026\u2020\u2021\u02C6\u2030\u0080-\u009F]|"
    r"เธ[\u0080-\u009F\u00B0\u00A0-\u00BF\u2018-\u203A])"
)
_C1_CONTROL_RE = regex.compile(r"[\u0080-\u009F]")


class UnicodeNfcParams(StrictParams):
    normalize_newlines: bool = Field(
        default=True,
        description="Normalize CRLF and CR line endings to LF.",
    )


class UnicodeNfcCleaner(CleanerPlugin):
    name = "unicode_nfc"

    def __init__(self, *, normalize_newlines: bool = True) -> None:
        self.normalize_newlines = normalize_newlines

    def process(self, doc: Document) -> Document | None:
        text = doc.text
        if self.normalize_newlines:
            text = _NEWLINE_RE.sub("\n", text)
        normalized = unicodedata.normalize("NFC", text)
        if normalized == doc.text:
            return doc
        return replace(doc, text=normalized)


class ThaiNfcParams(StrictParams):
    fix_sara_am: bool = Field(
        default=True,
        description="Compose decomposed NIKHAHIT (U+0E4D) + SARA AA (U+0E32) into SARA AM (U+0E33).",
    )
    normalize_newlines: bool = Field(
        default=True,
        description="Normalize CRLF and CR line endings to LF.",
    )


class ThaiNfcCleaner(CleanerPlugin):
    name = "thai_nfc"

    def __init__(self, *, fix_sara_am: bool = True, normalize_newlines: bool = True) -> None:
        self.fix_sara_am = fix_sara_am
        self.normalize_newlines = normalize_newlines
        self._sara_am_fixes = 0

    def process(self, doc: Document) -> Document | None:
        text = doc.text
        if self.normalize_newlines:
            text = _NEWLINE_RE.sub("\n", text)
        text = unicodedata.normalize("NFC", text)
        if self.fix_sara_am:
            text, n1 = _DECOMPOSED_SARA_AM_TONE_RE.subn(r"\1\u0E33", text)
            text, n2 = _TONE_DECOMPOSED_SARA_AM_RE.subn(r"\1\u0E33", text)
            text, n3 = _DECOMPOSED_SARA_AM_RE.subn("\u0e33", text)
            self._sara_am_fixes += n1 + n2 + n3
        if text == doc.text:
            return doc
        return replace(doc, text=text)

    def stats(self) -> dict[str, int]:
        return {"sara_am_fixes": self._sara_am_fixes}


class ThaiToneNormalizeParams(StrictParams):
    reorder_tone_vowel: bool = Field(
        default=True,
        description="Swap misordered Thai tone mark + upper/lower vowel into vowel + tone mark.",
    )
    reorder_sara_am_tone: bool = Field(
        default=True,
        description="Reorder SARA AM (U+0E33) + tone mark into canonical tone mark + SARA AM.",
    )
    deduplicate_marks: bool = Field(
        default=True,
        description="Collapse consecutive duplicate Thai tone marks or combining vowels.",
    )
    fix_double_sara_e: bool = Field(
        default=True,
        description="Normalize mistyped double SARA E (เเ) into SARA AE (แ).",
    )


class ThaiToneNormalizeCleaner(CleanerPlugin):
    name = "thai_tone_normalize"

    def __init__(
        self,
        *,
        reorder_tone_vowel: bool = True,
        reorder_sara_am_tone: bool = True,
        deduplicate_marks: bool = True,
        fix_double_sara_e: bool = True,
    ) -> None:
        self.reorder_tone_vowel = reorder_tone_vowel
        self.reorder_sara_am_tone = reorder_sara_am_tone
        self.deduplicate_marks = deduplicate_marks
        self.fix_double_sara_e = fix_double_sara_e
        self._tone_reorders = 0
        self._sara_am_reorders = 0
        self._double_sara_e_fixes = 0
        self._dedup_mark_fixes = 0

    def process(self, doc: Document) -> Document | None:
        text = doc.text
        if self.fix_double_sara_e:
            text, n = _DOUBLE_SARA_E_RE.subn("\u0e41", text)
            self._double_sara_e_fixes += n
        if self.reorder_sara_am_tone:
            # Also repair decomposed SARA AM if thai_nfc wasn't run before this plugin.
            text = _DECOMPOSED_SARA_AM_TONE_RE.sub(r"\1\u0E33", text)
            text = _TONE_DECOMPOSED_SARA_AM_RE.sub(r"\1\u0E33", text)
            text, n = _SARA_AM_TONE_RE.subn(r"\1\u0E33", text)
            self._sara_am_reorders += n
        if self.reorder_tone_vowel:
            # Repeat once in case of stacked misordered marks.
            for _ in range(2):
                text, n = _TONE_BEFORE_VOWEL_RE.subn(r"\2\1", text)
                self._tone_reorders += n
                if n == 0:
                    break
        if self.deduplicate_marks:
            text, n1 = _DUP_TONE_RE.subn(r"\1", text)
            text, n2 = _DUP_VOWEL_RE.subn(r"\1", text)
            self._dedup_mark_fixes += n1 + n2

        if text == doc.text:
            return doc
        return replace(doc, text=text)

    def stats(self) -> dict[str, int]:
        return {
            "tone_vowel_reorders": self._tone_reorders,
            "sara_am_tone_reorders": self._sara_am_reorders,
            "double_sara_e_fixes": self._double_sara_e_fixes,
            "dedup_mark_fixes": self._dedup_mark_fixes,
        }


class StripZeroWidthParams(StrictParams):
    strip_soft_hyphen: bool = Field(
        default=False,
        description="Optionally strip U+00AD soft hyphens in addition to zero-width chars.",
    )
    strip_bidi_controls: bool = Field(
        default=True,
        description="Strip Unicode BiDi formatting control characters.",
    )
    collapse_spaces: bool = Field(
        default=False,
        description="Optionally collapse runs of horizontal spaces/tabs to a single space.",
    )


class StripZeroWidthCleaner(CleanerPlugin):
    name = "strip_zero_width"

    def __init__(
        self,
        *,
        strip_soft_hyphen: bool = False,
        strip_bidi_controls: bool = True,
        collapse_spaces: bool = False,
    ) -> None:
        self.strip_soft_hyphen = strip_soft_hyphen
        self.strip_bidi_controls = strip_bidi_controls
        self.collapse_spaces = collapse_spaces
        self._chars_stripped = 0

    def process(self, doc: Document) -> Document | None:
        text = doc.text
        text, n1 = _ZW_CORE_RE.subn("", text)
        removed = n1
        if self.strip_soft_hyphen:
            text, n2 = _SOFT_HYPHEN_RE.subn("", text)
            removed += n2
        if self.strip_bidi_controls:
            text, n3 = _BIDI_RE.subn("", text)
            removed += n3
        if self.collapse_spaces:
            text = _MULTI_SPACE_RE.sub(" ", text)
        self._chars_stripped += removed
        if text == doc.text:
            return doc
        return replace(doc, text=text)

    def stats(self) -> dict[str, int]:
        return {"chars_stripped": self._chars_stripped}


class Tis620MojibakeParams(StrictParams):
    max_mojibake_ratio: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="Maximum allowed ratio of mojibake characters to non-whitespace characters.",
    )
    max_replacement_char_ratio: float = Field(
        default=0.005,
        ge=0.0,
        le=1.0,
        description="Maximum allowed ratio of U+FFFD replacement characters.",
    )
    min_mojibake_hits: int = Field(
        default=3,
        ge=1,
        description="Minimum mojibake character count required before rejecting by ratio.",
    )


class Tis620MojibakeFilter(CleanerPlugin):
    name = "tis620_mojibake"

    def __init__(
        self,
        *,
        max_mojibake_ratio: float = 0.02,
        max_replacement_char_ratio: float = 0.005,
        min_mojibake_hits: int = 3,
    ) -> None:
        self.max_mojibake_ratio = max_mojibake_ratio
        self.max_replacement_char_ratio = max_replacement_char_ratio
        self.min_mojibake_hits = min_mojibake_hits

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        text = doc.text
        non_ws = len(regex.sub(r"\s+", "", text))
        if non_ws == 0:
            return doc, None

        repl_count = text.count("\ufffd")
        if repl_count > 0 and (repl_count / non_ws) > self.max_replacement_char_ratio:
            return None, "replacement_char_mojibake"

        mojibake_chars = 0
        # 1. UTF-8 Thai decoded as Latin-1 / CP1252 (à¸... / à¹...)
        for m in _UTF8_AS_LATIN1_THAI_RE.finditer(text):
            mojibake_chars += m.end() - m.start()

        # 2. TIS-620 / CP874 decoded as Latin-1 / CP1252 (contiguous runs of U+00A1..U+00FB)
        remaining = _UTF8_AS_LATIN1_THAI_RE.sub(" ", text) if mojibake_chars else text
        for m in _TIS620_AS_LATIN1_RUN_RE.finditer(remaining):
            mojibake_chars += m.end() - m.start()

        # 3. C1 control chars (U+0080..U+009F) often produced by broken CP874/Latin1 decoding
        c1_count = len(_C1_CONTROL_RE.findall(remaining))
        mojibake_chars += c1_count

        # 4. UTF-8 Thai decoded as CP874 ("เธ..." / "เน..." impossible clusters)
        impossible_cp874 = len(_UTF8_AS_CP874_IMPOSSIBLE_RE.findall(text))
        if impossible_cp874 >= 2:
            mojibake_chars += impossible_cp874 * 3
        else:
            cp874_pairs = len(_UTF8_AS_CP874_MARKER_RE.findall(text))
            if cp874_pairs >= 5 and (cp874_pairs * 3 / non_ws) > 0.25:
                mojibake_chars += cp874_pairs * 3

        if mojibake_chars >= self.min_mojibake_hits:
            ratio = mojibake_chars / non_ws
            if ratio > self.max_mojibake_ratio:
                return None, "tis620_mojibake"

        return doc, None
