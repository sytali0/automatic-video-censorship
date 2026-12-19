"""Turkish- and English-aware multi-layer profanity matcher."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from rapidfuzz import fuzz

from .config import DEFAULT_WORDLIST_PATH

_TR_DIACRITIC_MAP = str.maketrans(
    {
        "ç": "c",
        "ğ": "g",
        "ı": "i",
        "ö": "o",
        "ş": "s",
        "ü": "u",
        "â": "a",
        "î": "i",
        "û": "u",
    }
)

_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
_ELONGATED_RE = re.compile(r"(.)\1{2,}")


@dataclass(frozen=True)
class WordToken:
    text: str
    start: float
    end: float
    probability: float = 1.0


@dataclass(frozen=True)
class MatchResult:
    start: float
    end: float
    text: str
    matched_rule: str
    rule_type: str  # "phrase" | "exact" | "stem" | "fuzzy"
    score: float


def tr_lower(text: str) -> str:
    """Lowercase text using Turkish dotted/dotless I rules."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize_token(text: str) -> str:
    """Normalize a word for Turkish/English matching.

    - Applies Turkish-aware lowercasing (`İ -> i`, `I -> ı`).
    - Folds diacritics (`ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u`).
    - Strips punctuation and collapses 3+ repeated characters (`siiiiktir -> siktir`).
    """
    lowered = tr_lower(text).translate(_TR_DIACRITIC_MAP)
    cleaned = _NON_WORD_RE.sub("", lowered)
    return _ELONGATED_RE.sub(r"\1", cleaned)


def _collapse_all_repeats(token: str) -> str:
    return re.sub(r"(.)\1+", r"\1", token)


def merge_intervals(
    intervals: Sequence[tuple[float, float]],
    pad_before: float = 0.07,
    pad_after: float = 0.08,
    min_gap: float = 0.05,
    max_duration: float | None = None,
) -> list[tuple[float, float]]:
    """Expand match intervals by safety padding and merge overlapping/nearby spans."""
    if not intervals:
        return []
    expanded: list[tuple[float, float]] = []
    for start, end in intervals:
        s = max(0.0, float(start) - pad_before)
        e = max(s, float(end) + pad_after)
        if max_duration is not None:
            e = min(e, max_duration)
        expanded.append((s, e))

    expanded.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [expanded[0]]
    for s, e in expanded[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + min_gap:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


class ProfanityMatcher:
    """Multi-layer matcher: phrases -> allowlist -> exact -> stems -> bounded fuzzy."""

    def __init__(
        self,
        exact: Iterable[str] = (),
        stems: Iterable[str] = (),
        phrases: Iterable[str] = (),
        allowlist: Iterable[str] = (),
        fuzzy_threshold: float = 86.0,
        fuzzy_min_length: int = 5,
    ) -> None:
        self.exact: set[str] = set()
        self.stems: set[str] = set()
        self.phrases: list[tuple[str, ...]] = []
        self.allowlist: set[str] = set()
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.fuzzy_min_length = int(fuzzy_min_length)
        self._fuzzy_vocab: list[str] = []

        for w in exact:
            norm = normalize_token(w)
            if norm:
                self.exact.add(norm)
        for w in stems:
            norm = normalize_token(w)
            if norm:
                self.stems.add(norm)
        for p in phrases:
            parts = tuple(n for n in (normalize_token(tok) for tok in p.split()) if n)
            if parts:
                self.phrases.append(parts)
        for w in allowlist:
            norm = normalize_token(w)
            if norm:
                self.allowlist.add(norm)

        # Longest phrases first so more specific spans take priority
        self.phrases.sort(key=len, reverse=True)
        self._rebuild_fuzzy_vocab()

    def _rebuild_fuzzy_vocab(self) -> None:
        vocab = {
            w
            for w in (self.exact | self.stems)
            if len(w) >= self.fuzzy_min_length
        }
        self._fuzzy_vocab = sorted(vocab)

    @classmethod
    def from_json(
        cls,
        path: str | Path | None = None,
        fuzzy_threshold: float = 86.0,
        fuzzy_min_length: int = 5,
    ) -> "ProfanityMatcher":
        target = Path(path) if path else DEFAULT_WORDLIST_PATH
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            exact=data.get("exact", []),
            stems=data.get("stems", []),
            phrases=data.get("phrases", []),
            allowlist=data.get("allowlist", []),
            fuzzy_threshold=fuzzy_threshold,
            fuzzy_min_length=fuzzy_min_length,
        )

    def add_word(self, word: str, category: str = "exact") -> None:
        """Add a word, stem, phrase, or allowlist entry at runtime."""
        cleaned = word.strip()
        if not cleaned:
            return
        if category == "phrase" or " " in cleaned:
            parts = tuple(n for n in (normalize_token(t) for t in cleaned.split()) if n)
            if parts and parts not in self.phrases:
                self.phrases.append(parts)
                self.phrases.sort(key=len, reverse=True)
            return
        norm = normalize_token(cleaned)
        if not norm:
            return
        if category == "allowlist":
            self.allowlist.add(norm)
        elif category == "stem":
            self.stems.add(norm)
        else:
            self.exact.add(norm)
        self._rebuild_fuzzy_vocab()

    def remove_word(self, word: str, category: str | None = None) -> None:
        norm = normalize_token(word)
        if category in (None, "exact"):
            self.exact.discard(norm)
        if category in (None, "stem"):
            self.stems.discard(norm)
        if category in (None, "allowlist"):
            self.allowlist.discard(norm)
        if category in (None, "phrase"):
            parts = tuple(n for n in (normalize_token(t) for t in word.split()) if n)
            self.phrases = [p for p in self.phrases if p != parts]
        self._rebuild_fuzzy_vocab()

    def _is_allowlisted(self, norm: str) -> bool:
        if norm in self.allowlist:
            return True
        # Guard benign Turkish prefixes such as "gotur..." or "sikayet..."
        for safe in self.allowlist:
            if len(safe) >= 5 and norm.startswith(safe):
                return True
        return False

    def match_single(self, raw_token: str) -> tuple[str, str, float] | None:
        """Return (matched_rule, rule_type, score) if token matches, else None."""
        norm = normalize_token(raw_token)
        if not norm:
            return None
        if self._is_allowlisted(norm):
            return None

        collapsed = _collapse_all_repeats(norm)

        if norm in self.exact:
            return (norm, "exact", 100.0)
        if collapsed in self.exact and len(collapsed) >= 3:
            return (collapsed, "exact", 100.0)

        for stem in self.stems:
            if norm.startswith(stem):
                return (stem, "stem", 100.0)
            if len(stem) >= 4 and collapsed.startswith(_collapse_all_repeats(stem)):
                return (stem, "stem", 100.0)

        if len(norm) >= self.fuzzy_min_length and self._fuzzy_vocab:
            best_word = ""
            best_score = 0.0
            for candidate in self._fuzzy_vocab:
                # Reject large length mismatches quickly
                if abs(len(norm) - len(candidate)) > 2:
                    continue
                score = fuzz.ratio(norm, candidate)
                if score > best_score:
                    best_score = score
                    best_word = candidate
            if best_score >= self.fuzzy_threshold:
                return (best_word, "fuzzy", round(float(best_score), 1))

        return None

    def find_matches(self, tokens: Sequence[WordToken]) -> list[MatchResult]:
        """Match tokens with multi-word phrase spans first, then single-token rules."""
        if not tokens:
            return []

        norm_tokens = [normalize_token(t.text) for t in tokens]
        consumed = [False] * len(tokens)
        results: list[MatchResult] = []

        # 1. Multi-word phrase matching (sliding span)
        n = len(tokens)
        for phrase in self.phrases:
            plen = len(phrase)
            if plen > n:
                continue
            for idx in range(n - plen + 1):
                if any(consumed[idx : idx + plen]):
                    continue
                window = tuple(norm_tokens[idx : idx + plen])
                if window == phrase:
                    for j in range(idx, idx + plen):
                        consumed[j] = True
                    results.append(
                        MatchResult(
                            start=float(tokens[idx].start),
                            end=float(tokens[idx + plen - 1].end),
                            text=" ".join(t.text.strip() for t in tokens[idx : idx + plen]),
                            matched_rule=" ".join(phrase),
                            rule_type="phrase",
                            score=100.0,
                        )
                    )

        # 2. Single-token matching on remaining indices
        for idx, tok in enumerate(tokens):
            if consumed[idx]:
                continue
            hit = self.match_single(tok.text)
            if hit is not None:
                rule, rtype, score = hit
                results.append(
                    MatchResult(
                        start=float(tok.start),
                        end=float(tok.end),
                        text=tok.text.strip(),
                        matched_rule=rule,
                        rule_type=rtype,
                        score=score,
                    )
                )

        results.sort(key=lambda m: (m.start, m.end))
        return results
