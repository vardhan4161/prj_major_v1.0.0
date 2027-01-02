"""Bounded local search. Check issue coverage before requesting another provision."""

import re
from .library import library
from .citations import scope

ROUTES = [
    ("Pay timing", r"\b(?:wages?|salary|salaries)\b", ["COW 17", "COW 18"]),
    ("Lease terms", r"\b(?:lessee|lessor|tenant|landlord|lease|tenancy)\b", ["TPA 108", "TPA 106"]),
    (
        "Partner retirement",
        r"\b(?:retire\w*|withdraw\w*)\b.{0,48}partner|partner.{0,48}\b(?:retire\w*|withdraw\w*)\b",
        ["IPA 32", "IPA 37"],
    ),
    ("Partnership", r"\bpartners?(?:hip)?\b", ["IPA 13", "IPA 12"]),
    ("Arbitration", r"\barbitrat\w*\b", ["ACA 7", "ACA 11"]),
    (
        "Trade restraint",
        r"non[- ]?compete|restrain\w* (?:of )?trade|join (?:a )?competitor",
        ["ICA 27"],
    ),
    (
        "Enforcement",
        r"barred from suing|never sue|right to sue|restriction on legal proceedings|bank guarantee",
        ["ICA 28"],
    ),
    ("Damages", r"liquidated damages|contractual penalty|penalty for breach", ["ICA 74", "ICA 73"]),
    ("Force majeure", r"force majeure", ["ICA 32", "ICA 56"]),
    ("Indemnity", r"indemnif|indemnity", ["ICA 124", "ICA 125"]),
]


def routes(text):
    domain = scope(text)
    selected = []
    for name, pattern, refs in ROUTES:
        if domain and domain != refs[0].split()[0]:
            continue
        if name == "Partnership" and any(n == "Partner retirement" for n, _ in selected):
            continue
        if re.search(pattern, " ".join(text.split()), re.I):
            selected.append((name, refs))
    return selected[:3]


def research(question, agentic):
    engine = library()
    initial = engine.search(question, 3)
    trace = [dict(tool="Local search", arguments=dict(query=question), status="completed")]
    targets = routes(question) if agentic else []
    if not targets:
        return initial, trace
    hits = {}
    for issue, refs in targets:
        for ref in refs:
            code, n = ref.split()
            match = next(
                (
                    item
                    for item in initial
                    if item[0].get("code") == code and item[0].get("number") == n
                ),
                None,
            )
            # A partial indexed chunk may omit conditions or exceptions.
            if not match or match[1] != match[0]["body"]:
                results = engine.search(ref, 1)
                trace.append(
                    dict(
                        tool="Follow-up statutory lookup",
                        arguments=dict(
                            issue=issue,
                            query=ref,
                            reason="partial passage" if match else "missing source",
                        ),
                        status="completed" if results else "unavailable",
                    )
                )
                match = results[0] if results else None
            if match:
                hits[match[0]["id"]] = match
    # Preserve same-statute candidates within the remaining retrieval budget.
    domains = {ref.split()[0] for _, refs in targets for ref in refs}
    for item in initial:
        if len(hits) < 3 and item[0].get("code") in domains:
            hits.setdefault(item[0]["id"], item)
    return list(hits.values()) or initial, trace
