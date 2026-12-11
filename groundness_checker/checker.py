import argparse
import json
import re
from dataclasses import dataclass, asdict
from typing import List, Optional, Set


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "with", "by", "about", "of", "from",
    "and", "or", "but", "if", "then", "so", "that", "this", "it", "its",
    "as", "can", "will", "would", "should", "could", "may", "might", "do",
    "does", "did", "have", "has", "had", "you", "your", "we", "our", "they",
    "item", "items", "thing", "things", "completely", "very", "really"
}

NEGATIONS = {
    "not", "no", "never", "none", "cannot", "can't", "won't",
    "don't", "doesn't", "without", "non"
}

ANTONYM_PAIRS = [
    ({"free", "complimentary"}, {"fee", "charge", "paid", "cost"}),
    ({"refundable", "refund"}, {"non-refundable", "no refund"}),
    ({"allowed", "permitted", "eligible", "included"}, {"prohibited", "ineligible", "excluded", "forbidden"}),
    ({"international", "worldwide", "global"}, {"domestic", "local", "national"}),
]


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str  # "SUPPORTED" | "CONTRADICTS" | "UNSUPPORTED"
    evidence: Optional[str]
    reason: str


@dataclass
class GroundingReport:
    overall_status: str  # "GROUNDED" | "PARTIALLY_GROUNDED" | "UNGROUNDED"
    claim_verdicts: List[ClaimVerdict]
    missing_required_facts: List[str]


def normalize_word(word: str) -> str:
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def split_into_claims(text: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims = []
    for sent in sentences:
        if not sent:
            continue
        parts = re.split(r",?\s+(?:however|but|also|additionally)\s+|,\s+and\s+", sent, flags=re.IGNORECASE)
        for part in parts:
            cleaned = part.strip().rstrip(".")
            if len(cleaned.split()) >= 3:
                claims.append(cleaned)
    return claims


def tokenize(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    return {normalize_word(w) for w in words if w not in STOPWORDS and normalize_word(w) not in STOPWORDS}


def extract_numbers(text: str) -> Set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%?\b", text.lower()))


def has_negation(text: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9']+", text.lower()))
    return bool(tokens & NEGATIONS)


def check_antonym_conflict(claim_tokens: Set[str], ref_tokens: Set[str]) -> bool:
    for group_a, group_b in ANTONYM_PAIRS:
        if (claim_tokens & group_a and ref_tokens & group_b) or (
            claim_tokens & group_b and ref_tokens & group_a
        ):
            return True
    return False


def evaluate_claim(claim: str, ref_sentences: List[str]) -> ClaimVerdict:
    claim_tokens = tokenize(claim)
    claim_nums = extract_numbers(claim)
    claim_neg = has_negation(claim)

    if not claim_tokens:
        return ClaimVerdict(claim, "UNSUPPORTED", None, "Claim contains no substantive terms.")

    best_sentence = None
    best_overlap = 0.0

    for ref_sent in ref_sentences:
        ref_tokens = tokenize(ref_sent)
        if not ref_tokens:
            continue
        overlap = len(claim_tokens & ref_tokens) / len(claim_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence = ref_sent

    if best_overlap < 0.35 or best_sentence is None:
        return ClaimVerdict(
            claim=claim,
            verdict="UNSUPPORTED",
            evidence=best_sentence,
            reason="No matching rule or concept found in the reference document."
        )

    ref_tokens = tokenize(best_sentence)
    ref_nums = extract_numbers(best_sentence)
    ref_neg = has_negation(best_sentence)

    if claim_nums and ref_nums and not claim_nums.issubset(ref_nums):
        return ClaimVerdict(
            claim=claim,
            verdict="CONTRADICTS",
            evidence=best_sentence,
            reason=f"Numeric mismatch: claim states {sorted(claim_nums)}, reference states {sorted(ref_nums)}."
        )

    if claim_neg != ref_neg and best_overlap >= 0.5:
        return ClaimVerdict(
            claim=claim,
            verdict="CONTRADICTS",
            evidence=best_sentence,
            reason="Negation polarity conflicts with the closest reference statement."
        )

    if check_antonym_conflict(claim_tokens, ref_tokens):
        return ClaimVerdict(
            claim=claim,
            verdict="CONTRADICTS",
            evidence=best_sentence,
            reason="Direct term contradiction (antonym conflict) with reference text."
        )

    unmatched_tokens = claim_tokens - ref_tokens
    if best_overlap < 0.65 and len(unmatched_tokens) >= 2:
        return ClaimVerdict(
            claim=claim,
            verdict="UNSUPPORTED",
            evidence=best_sentence,
            reason=f"Adds unverified details not present in reference: {sorted(unmatched_tokens)}."
        )

    return ClaimVerdict(
        claim=claim,
        verdict="SUPPORTED",
        evidence=best_sentence,
        reason="Claim aligns with reference statement."
    )


def find_missing_required_facts(
    answer: str, required_facts: Optional[List[str]]
) -> List[str]:
    if not required_facts:
        return []
    answer_tokens = tokenize(answer)
    answer_nums = extract_numbers(answer)
    missing = []

    for fact in required_facts:
        fact_tokens = tokenize(fact)
        fact_nums = extract_numbers(fact)
        token_coverage = len(fact_tokens & answer_tokens) / max(len(fact_tokens), 1)
        nums_present = fact_nums.issubset(answer_nums)

        if token_coverage < 0.5 or not nums_present:
            missing.append(fact)
    return missing


def check_grounding(
    reference: str,
    answer: str,
    required_facts: Optional[List[str]] = None
) -> GroundingReport:
    ref_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reference.strip()) if s.strip()]
    claims = split_into_claims(answer)

    verdicts = [evaluate_claim(c, ref_sentences) for c in claims]
    missing = find_missing_required_facts(answer, required_facts)

    supported_count = sum(1 for v in verdicts if v.verdict == "SUPPORTED")
    if verdicts and supported_count == len(verdicts) and not missing:
        overall = "GROUNDED"
    elif supported_count == 0:
        overall = "UNGROUNDED"
    else:
        overall = "PARTIALLY_GROUNDED"

    return GroundingReport(
        overall_status=overall,
        claim_verdicts=verdicts,
        missing_required_facts=missing
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check if an AI answer is grounded in a reference document.")
    parser.add_argument("--ref", required=True, help="Reference policy text")
    parser.add_argument("--answer", required=True, help="AI assistant response text")
    parser.add_argument("--required", nargs="*", default=[], help="Optional list of required facts/caveats")
    args = parser.parse_args()

    report = check_grounding(args.ref, args.answer, args.required)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()