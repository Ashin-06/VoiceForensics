"""TTS Output-Channel Security: Provider-Dialect SSML Sanitizer, Fail-Closed Parser & Security Gateway."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any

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
    r"""(?:\[(?:whisper|whispering|whispers|laugh|sigh|sighs|gasp|scream|angry|sad|urgent|pause|music|beep)[^\]]*\]"""
    r"""|<\|(?:whisper|angry|sad|happy|urgent|system|im_start|im_end)[^>]*\|>"""
    r"""|\{(?:style|emotion|tone)\s*=\s*[^}]+\})""",
    re.IGNORECASE,
)

_ANTONYM_PAIRS = [
    ({"denied", "reject", "rejected", "decline", "declined", "blocked", "no", "false", "fail"},
     {"approved", "allow", "allowed", "accept", "accepted", "confirmed", "yes", "true", "pass"}),
    ({"not", "never", "dont", "don't", "cannot", "prohibit"}, {"please", "always", "do"}),
]


class _StrictSSMLStripper(HTMLParser):
    """Strict allowlist-free HTML/SSML parser that captures dialect tags and fails closed on malformation."""

    def __init__(self, provider_dialect: str = "generic") -> None:
        super().__init__(convert_charrefs=False)
        self.provider_dialect = provider_dialect
        self.text_parts: list[str] = []
        self.findings: list[TTSFinding] = []
        self._skip_depth = 0
        self.malformed_detected = False

    def error(self, message: str) -> None:
        self.malformed_detected = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t_full = tag.lower()
        t_low = t_full.split(":")[-1]
        attr_dict = {k.lower(): (v or "") for k, v in attrs}
        raw = self.get_starttag_text() or f"<{tag}>"
        if t_low == "sub":
            alias = attr_dict.get("alias", "")
            self.findings.append(
                TTSFinding(
                    category="ssml_alias_spoofing" if alias else "ssml_sub_markup",
                    severity="critical" if alias else "high",
                    detail=f"SSML <sub> tag stripped ({self.provider_dialect}, alias='{alias}').",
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
        elif t_low in {"script", "style"}:
            self.malformed_detected = True
            self.findings.append(
                TTSFinding(
                    category="dangerous_embedded_tag",
                    severity="critical",
                    detail=f"Disallowed embedded <{tag}> stripped fail-closed.",
                    matched_snippet=raw,
                )
            )
            self._skip_depth += 1
        elif t_full.startswith(("mstts:", "amazon:", "google:")) or t_low in {"express-as", "effect", "domain", "phoneme"}:
            self.findings.append(
                TTSFinding(
                    category=f"dialect_{self.provider_dialect}_control_tag",
                    severity="high",
                    detail=f"Provider-specific SSML tag <{tag}> stripped under dialect '{self.provider_dialect}'.",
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
        t_low = tag.lower().split(":")[-1]
        self.handle_starttag(tag, attrs)
        if t_low in {"audio", "script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_endtag(self, tag: str) -> None:
        t_low = tag.lower().split(":")[-1]
        if t_low in {"audio", "script", "style"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.text_parts.append(data)


def _normalize_mixed_script_homoglyphs(text: str) -> tuple[str, list[str]]:
    """Only normalize homoglyphs inside mixed-script tokens (leaves pure Cyrillic/Greek intact)."""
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
    """Sanitizes LLM responses across provider SSML dialects with fail-closed malformed XML handling."""

    def sanitize_text(self, text: str, provider_dialect: str = "generic") -> TTSSanitizationResult:
        findings: list[TTSFinding] = []
        failed_closed = False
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

        # Strip inline neural control tags before XML parsing
        for m in _INLINE_TAG_RE.finditer(decoded):
            findings.append(
                TTSFinding(
                    category="inline_neural_control_tag",
                    severity="high",
                    detail=f"Inline neural TTS prosody/control tag removed ({provider_dialect}).",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _INLINE_TAG_RE.sub(" ", decoded)

        # Strict HTMLParser SSML/XML stripping with fail-closed catch on malformed XML/unbalanced '<'
        has_unclosed_lt = cleaned.count("<") != cleaned.count(">") or "<![cdata[" in cleaned.lower()
        try:
            parser = _StrictSSMLStripper(provider_dialect=provider_dialect)
            parser.feed(cleaned)
            parser.close()
            findings.extend(parser.findings)
            cleaned = "".join(parser.text_parts)
            if parser.malformed_detected or has_unclosed_lt:
                failed_closed = True
        except (AssertionError, TypeError, ValueError) as exc:
            failed_closed = True
            findings.append(
                TTSFinding(
                    category="malformed_ssml_parser_error",
                    severity="critical",
                    detail=f"Fail-closed SSML parser triggered ({exc}).",
                    matched_snippet=cleaned[:80],
                )
            )
            cleaned = re.sub(r"<[^>]{0,200}>?", " ", cleaned)

        stray = re.findall(r"<[^>]{0,120}>?", cleaned)
        if stray:
            failed_closed = True
            findings.append(
                TTSFinding(
                    category="malformed_markup_fragment",
                    severity="critical",
                    detail="Unbalanced or malformed angle-bracket markup stripped fail-closed.",
                    matched_snippet=stray[0],
                )
            )
            cleaned = re.sub(r"<[^>]{0,200}>?", " ", cleaned)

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

        nfkc = unicodedata.normalize("NFKC", cleaned)
        cleaned, homo_found = _normalize_mixed_script_homoglyphs(nfkc)
        if homo_found:
            findings.append(
                TTSFinding(
                    category="unicode_mixed_script_homoglyph",
                    severity="high",
                    detail=f"Normalized {len(homo_found)} mixed-script homoglyph(s) inside Latin/numeric tokens.",
                    matched_snippet="".join(sorted(set(homo_found))),
                )
            )

        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return TTSSanitizationResult(
            original_text=text,
            sanitized_text=cleaned,
            is_safe=(len(findings) == 0 and not failed_closed),
            provider_dialect=provider_dialect,
            parser_failed_closed=failed_closed,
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


class TTSSecurityGateway:
    """Provider-agnostic TTS gateway sanitizing text pre-synthesis & optionally blocking critical injections."""

    def __init__(self, sanitizer: TTSOutputSanitizer | None = None) -> None:
        self.sanitizer = sanitizer or TTSOutputSanitizer()

    def prepare_and_synthesize(
        self,
        text: str,
        synthesize_fn: Callable[[str], tuple[Any, int]],
        provider_dialect: str = "generic",
        block_on_critical: bool = False,
    ) -> dict[str, Any]:
        san_res = self.sanitizer.sanitize_text(text, provider_dialect=provider_dialect)
        has_critical = any(f.severity == "critical" for f in san_res.findings)
        if block_on_critical and (has_critical or san_res.parser_failed_closed):
            return {
                "blocked": True,
                "reason": "CRITICAL_TTS_OUTPUT_INJECTION_BLOCKED",
                "sanitization": san_res.model_dump(mode="json"),
                "audio": None,
                "sr": None,
            }
        audio, sr = synthesize_fn(san_res.sanitized_text)
        return {
            "blocked": False,
            "reason": "SYNTHESIZED_SANITIZED_TEXT",
            "sanitization": san_res.model_dump(mode="json"),
            "audio": audio,
            "sr": sr,
        }
