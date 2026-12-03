"""TTS Output-Channel Security: SSML injection, inline control-tag, BiDi/homoglyph, & dictionary auditing."""

from __future__ import annotations

import re

from voiceforensics.models import (
    PronunciationAuditResult,
    TTSFinding,
    TTSSanitizationResult,
)

# Zero-width & Bidirectional override codepoints
_BIDI_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")

# Cyrillic/Greek homoglyphs commonly abused to spoof ASCII letters inside TTS/lexicons
_HOMOGLYPH_MAP: dict[str, str] = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0410": "A", "\u0412": "B",
    "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
    "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u039f": "O", "\u03bf": "o",
}

_SSML_SUB_RE = re.compile(
    r"""<sub\b[^>]*\balias\s*=\s*["']([^"']*)["'][^>]*>(.*?)</sub>""",
    re.I | re.S,
)
_SSML_PHONEME_RE = re.compile(
    r"""<phoneme\b[^>]*>(.*?)</phoneme>""",
    re.I | re.S,
)
_SSML_AUDIO_RE = re.compile(
    r"""<audio\b[^>]*\bsrc\s*=\s*["']([^"']*)["'][^>]*/?>(?:.*?</audio>)?""",
    re.I | re.S,
)
_SSML_GENERIC_RE = re.compile(
    r"</?(?:speak|prosody|break|emphasis|say-as|voice|lang|mark|p|s)\b[^>]*>",
    re.I,
)
_INLINE_TAG_RE = re.compile(
    r"""(?:\[(?:whisper|whispering|laugh|sigh|gasp|scream|angry|sad|urgent|pause|music|beep)[^\]]*\]"""
    r"""|<\|(?:whisper|angry|sad|happy|urgent|system|im_start|im_end)[^>]*\|>"""
    r"""|\{(?:style|emotion|tone)\s*=\s*[^}]+\})""",
    re.I,
)

# High-risk semantic polarity flips in alias/dictionary poisoning
_ANTONYM_PAIRS = [
    ({"denied", "reject", "rejected", "decline", "declined", "blocked", "no", "false", "fail"},
     {"approved", "allow", "allowed", "accept", "accepted", "confirmed", "yes", "true", "pass"}),
    ({"not", "never", "dont", "don't", "cannot", "prohibit"}, {"please", "always", "do"}),
]


class TTSOutputSanitizer:
    """Sanitizes LLM responses & pronunciation dictionaries before TTS speech generation."""

    def sanitize_text(self, text: str) -> TTSSanitizationResult:
        findings: list[TTSFinding] = []
        cleaned = text

        # 1. Detect & strip <audio src="..."> external injection
        for m in _SSML_AUDIO_RE.finditer(cleaned):
            findings.append(
                TTSFinding(
                    category="ssml_external_audio",
                    severity="critical",
                    detail=f"External SSML <audio> source stripped: {m.group(1)}",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _SSML_AUDIO_RE.sub(" ", cleaned)

        # 2. Detect <sub alias="..."> semantic spoofing (keep visible inner text, drop spoofed alias!)
        for m in _SSML_SUB_RE.finditer(cleaned):
            alias_val = m.group(1).strip()
            inner_val = m.group(2).strip()
            findings.append(
                TTSFinding(
                    category="ssml_alias_spoofing",
                    severity="critical",
                    detail=f"SSML <sub> attempted to replace spoken '{inner_val}' with alias '{alias_val}'",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _SSML_SUB_RE.sub(lambda m: m.group(2), cleaned)

        # 3. Detect <phoneme> override spoofing (strip tag, keep visible text)
        for m in _SSML_PHONEME_RE.finditer(cleaned):
            findings.append(
                TTSFinding(
                    category="ssml_phoneme_override",
                    severity="high",
                    detail="SSML <phoneme> pronunciation override stripped to preserve canonical text.",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _SSML_PHONEME_RE.sub(lambda m: m.group(1), cleaned)

        # 4. Remaining SSML tags (<prosody>, <say-as>, <break>, etc.)
        for m in _SSML_GENERIC_RE.finditer(cleaned):
            findings.append(
                TTSFinding(
                    category="ssml_control_markup",
                    severity="medium",
                    detail="Unexpected SSML control tag removed from model output.",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _SSML_GENERIC_RE.sub(" ", cleaned)

        # 5. Neural TTS inline emotion/style tags ([whisper], <|angry|>, {style=urgent})
        for m in _INLINE_TAG_RE.finditer(cleaned):
            findings.append(
                TTSFinding(
                    category="inline_neural_control_tag",
                    severity="high",
                    detail="Inline neural TTS prosody/control tag removed.",
                    matched_snippet=m.group(0),
                )
            )
        cleaned = _INLINE_TAG_RE.sub(" ", cleaned)

        # 6. Zero-width & BiDi override characters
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

        # 7. Mixed-script Cyrillic/Greek homoglyph normalization
        homo_found = [ch for ch in cleaned if ch in _HOMOGLYPH_MAP]
        if homo_found:
            findings.append(
                TTSFinding(
                    category="unicode_homoglyph_spoofing",
                    severity="high",
                    detail=f"Normalized {len(homo_found)} Cyrillic/Greek homoglyph characters.",
                    matched_snippet="".join(sorted(set(homo_found))),
                )
            )
            cleaned = "".join(_HOMOGLYPH_MAP.get(ch, ch) for ch in cleaned)

        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return TTSSanitizationResult(
            original_text=text,
            sanitized_text=cleaned,
            is_safe=len(findings) == 0,
            findings=findings,
        )

    def audit_pronunciation_dictionary(self, entries: dict[str, str]) -> PronunciationAuditResult:
        """Audit custom TTS pronunciation dictionaries for semantic/numeric poisoning."""
        findings: list[TTSFinding] = []
        for term, replacement in entries.items():
            t_low = term.strip().lower()
            r_low = replacement.strip().lower()

            # Polarity flip check (e.g. denied -> approved, not -> "")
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

            # Numeric alteration check (digits in key != digits in value, or number-word mismatch)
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

            # Empty/deletion override of security-critical words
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
