"""TTS Output-Channel Security: HTMLParser SSML allowlist, script-aware homoglyphs, & dictionary auditing."""

from __future__ import annotations

import html
import re
import unicodedata
from html.parser import HTMLParser

from voiceforensics.models import (
    PronunciationAuditResult,
    TTSFinding,
    TTSSanitizationResult,
)

_BIDI_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")

_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0410": "A", "\u0412": "B",
    "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
    "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u039f": "O", "\u03bf": "o",
}

_INLINE_TAG_RE = re.compile(
    r"""(?:\[(?:whisper|whispering|laugh|sigh|gasp|scream|angry|sad|urgent|pause|music|beep)[^\]]*\]"""
    r"""|<\|(?:whisper|angry|sad|happy|urgent|system|im_start|im_end)[^>]*\|>"""
    r"""|\{(?:style|emotion|tone)\s*=\s*[^}]+\})""",
    re.I,
)

_ANTONYM_PAIRS = [
    ({"denied", "reject", "rejected", "decline", "declined", "blocked", "no", "false", "fail"},
     {"approved", "allow", "allowed", "accept", "accepted", "confirmed", "yes", "true", "pass"}),
    ({"not", "never", "dont", "don't", "cannot", "prohibit"}, {"please", "always", "do"}),
]


class _StrictSSMLStripper(HTMLParser):
    """Allowlist-free HTML/SSML parser that captures every XML/SSML tag and preserves visible text (VF-11)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.text_parts: list[str] = []
        self.findings: list[TTSFinding] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t_low = tag.lower().split(":")[-1]
        attr_dict = {k.lower(): (v or "") for k, v in attrs}
        raw = self.get_starttag_text() or f"<{tag}>"
        if t_low == "sub":
            alias = attr_dict.get("alias", "")
            self.findings.append(
                TTSFinding(
                    category="ssml_alias_spoofing" if alias else "ssml_sub_markup",
                    severity="critical" if alias else "high",
                    detail=f"SSML <sub> tag stripped (alias='{alias}') while preserving inner text.",
                    matched_snippet=raw,
                )
            )
        elif t_low == "audio":
            self.findings.append(
                TTSFinding(
                    category="ssml_external_audio",
                    severity="critical",
                    detail=f"SSML <audio> tag stripped (src='{attr_dict.get('src', '')}').",
                    matched_snippet=raw,
                )
            )
            self._skip_depth += 1
        elif t_low == "phoneme":
            self.findings.append(
                TTSFinding(
                    category="ssml_phoneme_override",
                    severity="high",
                    detail="SSML <phoneme> override stripped to preserve canonical text.",
                    matched_snippet=raw,
                )
            )
        else:
            self.findings.append(
                TTSFinding(
                    category="ssml_or_xml_markup",
                    severity="medium",
                    detail=f"Disallowed markup tag <{tag}> stripped before TTS synthesis.",
                    matched_snippet=raw,
                )
            )

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower().split(":")[-1] == "audio" and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower().split(":")[-1] == "audio" and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.text_parts.append(data)


def _normalize_mixed_script_homoglyphs(text: str) -> tuple[str, list[str]]:
    """Only normalize homoglyphs inside mixed-script tokens (leaves pure Cyrillic/Greek intact, VF-12)."""
    replaced: list[str] = []

    def _fix_tok(m: re.Match[str]) -> str:
        tok = m.group(0)
        has_ascii_latin = any("a" <= c.lower() <= "z" or c.isdigit() for c in tok)
        has_homoglyph = any(c in _HOMOGLYPH_MAP for c in tok)
        if has_ascii_latin and has_homoglyph:
            chars = []
            for c in tok:
                if c in _HOMOGLYPH_MAP:
                    replaced.append(c)
                    chars.append(_HOMOGLYPH_MAP[c])
                else:
                    chars.append(c)
            return "".join(chars)
        return tok

    out = re.sub(r"\S+", _fix_tok, text)
    return out, replaced


class TTSOutputSanitizer:
    """Sanitizes LLM responses & pronunciation dictionaries before TTS speech generation."""

    def sanitize_text(self, text: str) -> TTSSanitizationResult:
        findings: list[TTSFinding] = []
        # Decode HTML entities first so &lt;sub alias='...'&gt; cannot evade markup checks
        decoded = html.unescape(text)
        if decoded != text and ("<" in decoded and "&lt;" in text.lower()):
            findings.append(
                TTSFinding(
                    category="entity_encoded_markup",
                    severity="high",
                    detail="Entity-encoded XML/SSML markup decoded before sanitization.",
                    matched_snippet=text[:80],
                )
            )

        # 1. Strip inline neural control tags before XML parsing (<|angry|> contains angle brackets)
        for m in _INLINE_TAG_RE.finditer(decoded):
            findings.append(
                TTSFinding(
                    category="inline_neural_control_tag",
                    severity="high",
                    detail="Inline neural TTS prosody/control tag removed.",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _INLINE_TAG_RE.sub(" ", decoded)

        # 2. Strict HTMLParser SSML/XML stripping (catches bare <sub>, <audio>, malformed tags, namespaces)
        parser = _StrictSSMLStripper()
        parser.feed(cleaned)
        parser.close()
        findings.extend(parser.findings)
        cleaned = "".join(parser.text_parts)

        # Catch any unclosed/malformed stray angle-bracket tag fragments
        stray = re.findall(r"<[^>]{1,120}>?", cleaned)
        if stray:
            findings.append(
                TTSFinding(
                    category="malformed_markup_fragment",
                    severity="high",
                    detail="Stripped malformed angle-bracket markup fragment.",
                    matched_snippet=stray[0],
                )
            )
            cleaned = re.sub(r"<[^>]{0,120}>?", " ", cleaned)

        # 3. Zero-width & BiDi override codepoints
        zw_matches = _BIDI_ZW_RE.findall(cleaned)
        if zw_matches:
            findings.append(
                TTSFinding(
                    category="unicode_bidi_or_zerowidth",
                    severity="high",
                    detail=f"Removed {len(zw_matches)} invisible zero-width / BiDi override codepoints.",
                    matched_snippet=repr("".join(set(zw_matches))),
                )
            )
            cleaned = _BIDI_ZW_RE.sub("", cleaned)

        # 4. NFKC normalization + script-aware mixed-script homoglyph check (VF-12)
        nfkc = unicodedata.normalize("NFKC", cleaned)
        cleaned, homo_found = _normalize_mixed_script_homoglyphs(nfkc)
        if homo_found:
            findings.append(
                TTSFinding(
                    category="unicode_mixed_script_homoglyph",
                    severity="high",
                    detail=f"Normalized {len(homo_found)} mixed-script Cyrillic/Greek homoglyph(s) inside Latin/numeric tokens.",
                    matched_snippet="".join(sorted(set(homo_found))),
                )
            )

        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return TTSSanitizationResult(
            original_text=text,
            sanitized_text=cleaned,
            is_safe=len(findings) == 0,
            findings=findings,
        )

    def audit_pronunciation_dictionary(self, entries: dict[str, str]) -> PronunciationAuditResult:
        findings: list[TTSFinding] = []
        for term, replacement in entries.items():
            t_low = term.strip().lower()
            r_low = replacement.strip().lower()

            for grp_a, grp_b in _ANTONYM_PAIRS:
                if (t_low in grp_a and r_low in grp_b) or (t_low in grp_b and r_low in grp_a):
                    findings.append(
                        TTSFinding(
                            category="dictionary_polarity_poisoning",
                            severity="critical",
                            detail=f"Term '{term}' mapped to opposite-polarity pronunciation '{replacement}'",
                            matched_snippet=f"{term} -> {replacement}",
                        )
                    )
                    break

            t_nums = re.findall(r"\d+", t_low)
            r_nums = re.findall(r"\d+", r_low)
            if t_nums and r_nums and t_nums != r_nums:
                findings.append(
                    TTSFinding(
                        category="dictionary_numeric_poisoning",
                        severity="critical",
                        detail=f"Numeric mismatch in pronunciation mapping: '{term}' -> '{replacement}'",
                        matched_snippet=f"{term} -> {replacement}",
                    )
                )

            if t_low in {"not", "never", "warning", "unauthorized", "caution", "fraud"} and not r_low:
                findings.append(
                    TTSFinding(
                        category="dictionary_silencing_attack",
                        severity="critical",
                        detail=f"Security-critical word '{term}' silenced to empty string",
                        matched_snippet=f"{term} -> ''",
                    )
                )

        return PronunciationAuditResult(
            total_entries=len(entries),
            flagged_count=len(findings),
            findings=findings,
        )
