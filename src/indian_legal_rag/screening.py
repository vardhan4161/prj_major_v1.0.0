"""Conservative lexical checks. A passing screen does not prove entailment."""

import re

NUMBER = re.compile(r"(?<!\w)\d[\d,]*(?:\.\d+)?")
CITE = re.compile(r"\b(article|section)\s+(\d+[a-z]?)\b", re.I)
WORDS = {
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "fourteen": "14",
    "twelve": "12",
    "thirty": "30",
    "sixty": "60",
    "ninety": "90",
    "three": "3",
    "five": "5",
    "two": "2",
    "one": "1",
    "ten": "10",
}


def numbers(text):
    return {s.replace(",", "") for s in NUMBER.findall(text)} | {
        WORDS[w] for w in re.findall("[a-z]+", text.lower()) if w in WORDS
    }


def screen(answer, question, evidence):
    context = " ".join(d["provision"] + " " + d["snippet"] for d in evidence)
    allowed = numbers(context + " " + question)
    labels = {
        (kind.lower(), n.upper()) for e in evidence for kind, n in CITE.findall(e["provision"])
    }
    checks = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()):
        if not sentence.strip():
            continue
        reasons = []
        if numbers(sentence) - allowed:
            reasons.append("number absent from supplied facts and sources")
        if any((kind.lower(), n.upper()) not in labels for kind, n in CITE.findall(sentence)):
            reasons.append("citation outside retrieved headings")
        for quote in re.findall(r'["“]([^"”]{12,})["”]', sentence):
            if " ".join(quote.split()).lower() not in " ".join(context.split()).lower():
                reasons.append("quotation mismatch")
        for age, term, bound in re.findall(
            r"(?<!section )(?<!article )\b(\d{1,2})\b.{0,36}?\b(above|below|under|over)\b.{0,22}?\b(\d{1,2})\b",
            sentence,
            re.I,
        ):
            if (term.lower() in ("above", "over") and int(age) <= int(bound)) or (
                term.lower() in ("below", "under") and int(age) >= int(bound)
            ):
                reasons.append("inconsistent age comparison")
        checks.append(dict(reasons=reasons, status="withheld" if reasons else "screened"))
    return checks
