"""Shared overlap screening for the external sentiment tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from audit_rureviews_repair_sensitivity import (
    CURRENT_POOLS,
    DATA,
    HISTORY_POOLS,
    LABELS,
    LEGACY_EXPORT,
    REPAIRED_EXPORT,
    contained_candidates,
    normalized,
)

REFERENCE_FILES = (
    *HISTORY_POOLS,
    *CURRENT_POOLS,
    DATA / "joint_reviews.current.jsonl",
    DATA / "joint_reviews.maide7k.jsonl",
    LEGACY_EXPORT,
    REPAIRED_EXPORT,
)

__all__ = ["LABELS", "load_reference", "normalized", "screen_containment"]


def load_reference(root: Path) -> tuple[set[str], dict[str, str]]:
    """Load prior corpus texts and hash their exact input files in the same pass."""
    texts: set[str] = set()
    input_hashes: dict[str, str] = {}
    for path in REFERENCE_FILES:
        digest = hashlib.sha256()
        with (root / path).open("rb") as stream:
            for line in stream:
                digest.update(line)
                if line.strip():
                    review = json.loads(line)
                    text = normalized(review["text"])
                    if text:
                        texts.add(text)
        input_hashes[path.as_posix()] = digest.hexdigest()
    return texts, input_hashes


def screen_containment(candidates: set[str], reference: set[str]) -> set[str]:
    """Screen complete candidates and reference spans covering most of a candidate."""
    matches = contained_candidates(candidates, reference)
    for candidate in candidates - matches:
        tokens = candidate.split()
        token_count = len(tokens)
        minimum = max(8, (4 * token_count + 4) // 5)
        for start in range(token_count - minimum + 1):
            if any(
                " ".join(tokens[start:end]) in reference
                for end in range(start + minimum, token_count + 1)
            ):
                matches.add(candidate)
                break
    return matches
