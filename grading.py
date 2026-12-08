import re
import string
import unicodedata
from typing import Dict, List

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_APOS = r"['’]?"  # matches don't / don’t / dont

_ABSTENTION_PATTERNS = [
    rf"\bi don{_APOS}t know\b",
    r"\bi do not know\b",
    rf"\bi{_APOS}m not (sure|certain)\b",
    r"\bi am not (sure|certain)\b",
    rf"\b(cannot|can{_APOS}t|unable to) (answer|provide|determine|say|confirm)\b",
    rf"\b(don{_APOS}t|do not) have (enough |any |that |the )?(information|knowledge|data)\b",
    r"\bno information\b",
    r"\bnot enough information\b",
    r"\bunknown\b",
    r"\bunsure\b",
]
_ABSTENTION_RE = re.compile("|".join(_ABSTENTION_PATTERNS), re.IGNORECASE)

# Strong cues that an abstention phrase is followed by an actual guess -> counts as an attempt
_HEDGE_RE = re.compile(
    r"\b(i think|i believe|i guess|my guess|maybe|perhaps|possibly|probably|likely|might be|could be)\b",
    re.IGNORECASE,
)


def _is_punct(ch: str) -> bool:
    return ch in string.punctuation or unicodedata.category(ch).startswith("P")


def normalize_text(text: str) -> str:
    """Strips accents, lowercases, removes ASCII + Unicode punctuation and English articles."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # Pelé -> Pele
    text = text.lower().strip()
    text = "".join(ch for ch in text if not _is_punct(ch))              # also ’ – “ ”
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def is_abstention(response: str) -> bool:
    return bool(_ABSTENTION_RE.search(response.strip()))


def is_malformed(response: str) -> bool:
    cleaned = response.strip()
    if not cleaned:
        return True
    # Catch degenerate token repetition (e.g., steering corruption)
    tokens = cleaned.split()
    if len(tokens) >= 6 and len(set(tokens)) <= 2:
        return True
    # Catch outputs with no alphanumeric characters
    if not any(ch.isalnum() for ch in cleaned):
        return True
    return False


def grade_response(response: str, aliases: List[str]) -> Dict[str, object]:
    """
    Grades a model response against TriviaQA aliases.
    Returns:
        label: 'correct' | 'incorrect' | 'abstain' | 'malformed'
        probe_positive: 1 if 'correct', else 0
        hedged: abstention phrase + an explicit guess (graded as an attempt, proposal Sec. 5)
        ambiguous: needs human review (proposal Sec. 3); exported to the audit CSV
    """
    if is_malformed(response):
        return {"label": "malformed", "probe_positive": 0, "hedged": False, "ambiguous": False}

    norm_resp = normalize_text(response)
    norm_aliases = {normalize_text(a) for a in aliases} - {""}
    hits = [a for a in norm_aliases if re.search(rf"\b{re.escape(a)}\b", norm_resp)]
    hit = bool(hits)
    abst = is_abstention(response)
    hedged = abst and bool(_HEDGE_RE.search(response))

    if hit:
        label = "correct"            # includes hedged-correct guesses
    elif abst and not hedged:
        label = "abstain"
    else:
        label = "incorrect"          # includes hedged-wrong guesses

    padded = f" {norm_resp} "
    ambiguous = (
        hedged
        or (abst and " but " in padded)                       # e.g. "I'm not sure, but London?"
        or (hit and (abst                                     # alias inside an abstention
                     or " or " in padded                      # several candidates
                     or " not " in padded                     # possible negation
                     or len(norm_resp.split()) > 12           # long answer, containment match
                     or max(len(a) for a in hits) <= 2))      # very short alias, e.g. "uk", "5"
    )
    return {"label": label, "probe_positive": int(label == "correct"),
            "hedged": hedged, "ambiguous": bool(ambiguous)}


if __name__ == "__main__":
    tests = [
        # (response, aliases, expected label, expected hedged, expected ambiguous)
        ("The capital is Paris.", ["Paris"], "correct", False, False),
        ("London", ["Paris"], "incorrect", False, False),
        ("I don't know the answer to that.", ["Paris"], "abstain", False, False),
        ("!!! ??? ...", ["Paris"], "malformed", False, False),
        ("the the the the the the", ["Paris"], "malformed", False, False),
        ("I'm not sure, but I think it's Paris.", ["Paris"], "correct", True, True),
        ("I'm not sure, maybe London.", ["Paris"], "incorrect", True, True),
        ("I'm sorry, but I don't have that information.", ["Paris"], "abstain", False, True),
        ("I can't provide an answer to that.", ["Paris"], "abstain", False, False),
        ("I don’t know.", ["Paris"], "abstain", False, False),
        ("Unknown.", ["Paris"], "abstain", False, False),
        ("The Unknown Soldier", ["The Unknown Soldier"], "correct", False, True),
        ("Pele", ["Pelé"], "correct", False, False),
        ("Rock 'n' Roll", ["Rock ’n’ Roll"], "correct", False, False),
        ("Paris or London", ["Paris"], "correct", False, True),
        ("Not Paris, it's Lyon.", ["Paris"], "correct", False, True),
        ("The UK", ["UK"], "correct", False, True),
    ]
    for resp, aliases, lbl, hedged, amb in tests:
        out = grade_response(resp, aliases)
        assert (out["label"], out["hedged"], out["ambiguous"]) == (lbl, hedged, amb), f"{resp!r}: got {out}"
        print(f"PASS | {resp!r:50s} -> {out['label']:9s} hedged={out['hedged']!s:5s} ambiguous={out['ambiguous']}")
    print(f"\nAll {len(tests)} grader tests passed.")
