"""Guardrails for normalization, skip rules, and negation polarity."""

import re

# Matches standalone negation words and common English negative contractions.
_NEGATION_PATTERN = re.compile(
    r"\b(?:"
    r"not|no|never|neither|nor|none|without|"
    r"don't|dont|doesn't|doesnt|didn't|didnt|"
    r"won't|wont|can't|cant|cannot|"
    r"shouldn't|shouldnt|wouldn't|wouldnt|couldn't|couldnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|"
    r"haven't|havent|hasn't|hasnt|hadn't|hadnt|"
    r"mustn't|mustnt|needn't|neednt|ain't|aint"
    r")\b",
    re.IGNORECASE,
)


def normalize_prompt(prompt: str) -> str:
    """Canonicalize whitespace and casing for O(1) exact-tier cache lookups."""
    return " ".join(prompt.strip().lower().split())


def compile_skip_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    """Compile configured skip regex strings once at startup."""
    return [re.compile(pattern, re.IGNORECASE) for pattern in patterns]


def should_skip_cache(prompt: str, compiled_patterns: list[re.Pattern[str]]) -> bool:
    """Return True when a query is time-sensitive or personalized and must bypass cache."""
    return any(pattern.search(prompt) is not None for pattern in compiled_patterns)


def count_negations(text: str) -> int:
    """Count explicit negation markers in text."""
    return len(_NEGATION_PATTERN.findall(text))


def has_negation_mismatch(query: str, candidate: str) -> bool:
    """Detect polarity mismatch such as 'cancel my order' vs 'don't cancel my order'.

    Comparing parity handles paraphrases like 'do not' vs 'don't' (both odd)
    while rejecting affirmative vs negated pairs (0 vs 1).
    """
    return (count_negations(query) % 2) != (count_negations(candidate) % 2)
