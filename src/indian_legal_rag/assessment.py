"""Explainable review priorities. These are prompts for review, never legal verdicts."""

import re
from collections import defaultdict, Counter

PROFILES = {
    "Employment": (
        r"employment agreement|employment contract|employee|employer",
        {
            "Pay and timing": r"salary|wages?|remuneration|payroll|compensation",
            "Duties": r"duties|designation|responsibilities|position|job title",
            "Ending employment": r"termination|resign|notice period|dismiss",
            "Leave": r"leave|holiday|vacation",
        },
    ),
    "Rental": (
        r"rental agreement|lease agreement|tenan(?:cy|t)|lessor|lessee|landlord",
        {
            "Rent": r"monthly rent|rent payable|pay rent|rental amount",
            "Deposit": r"security deposit|refundable deposit",
            "Lease term": r"duration|lease term|term of (?:this |the )?lease|tenancy period",
            "Repairs": r"repair|maintenance",
            "Exit": r"termination|vacate|notice period",
        },
    ),
    "Partnership": (
        r"partnership (?:deed|agreement)|partners? of the firm",
        {
            "Capital": r"capital|contribution",
            "Profit allocation": r"profit|loss sharing",
            "Decision rights": r"vot(?:e|ing)|management|decision|authority",
            "Exit": r"retire|dissolution|withdrawal",
        },
    ),
    "Service": (
        r"services? agreement|consulting agreement|service provider|supplier|consultant",
        {
            "Scope": r"scope|deliverable|services? (?:provided|include|shall)|statement of work",
            "Fees": r"fees?|payment|invoice|compensation",
            "Acceptance": r"acceptance|approval criteria|sign.off",
            "Termination": r"terminat|cancellation",
        },
    ),
}
GUIDE = {
    "Trade restrictions": (
        "High",
        "Identify the duration, activity and territory. Consider a narrower confidentiality provision.",
    ),
    "Enforcement restrictions": (
        "High",
        "Preserve available remedies. Check statutory exceptions and whether the deadline extinguishes rights.",
    ),
    "Damages": (
        "High",
        "Document likely loss and test the amount against reasonable compensation.",
    ),
    "Wages": (
        "Medium",
        "Specify pay dates and permissible deductions. Verify the applicable wage rules.",
    ),
    "Notice": ("Medium", "Compare notice obligations for each party and specify any exceptions."),
    "Indemnity": ("Medium", "Specify covered losses, exclusions and limits of liability."),
    "Payment": ("Medium", "State the invoice trigger, deadline and dispute procedure."),
    "Consent": ("Medium", "Check for pressure, undue influence or conflicting consent language."),
    "Performance": ("Medium", "Identify qualifying events, mitigation duties and notice periods."),
    "Termination": ("Medium", "Define breach, cure period and termination procedure."),
    "Jurisdiction": (
        "Review",
        "Confirm forum and governing law before using Indian statutory sources.",
    ),
}
# Each field is keyed by actor and trigger. Do not conflate resignation with dismissal.
TERMS = {
    "Invoice deadline": r"(?:pay|payment|paid|due)[^.;]{0,60}?within\s+(\d+)\s+(days?|weeks?)\s+(?:of|after|from)\s+(?:the )?(?:receipt of (?:the )?invoice|invoice receipt)",
    "Employee notice": r"employee\s+(?:shall|must|will)\s+(?:give|provide)\s+(\d+)\s+(days?|weeks?)[’']?\s+(?:written )?notice",
    "Employer notice": r"employer\s+(?:shall|must|will)\s+(?:give|provide)\s+(\d+)\s+(days?|weeks?)[’']?\s+(?:written )?notice",
    "Monthly salary": r"monthly salary\s*(?:is|of|shall be|:)?\s*(?:rs\.?|inr|₹)\s*([\d,]+)\b(?![.]\d)",
    "Monthly rent": r"monthly rent\s*(?:is|of|shall be|:)?\s*(?:rs\.?|inr|₹)\s*([\d,]+)\b(?![.]\d)",
}


def assess(text, rows):
    flat = " ".join(text.lower().split())
    kind = next(
        (
            k
            for k, (pattern, _) in PROFILES.items()
            if re.search(r"\b(?:" + pattern + r")\b", flat[:1500])
        ),
        "General",
    )
    expected = {
        **PROFILES.get(kind, ("", {}))[1],
        "Governing law": r"governed by|governing law|laws of",
        "Dispute procedure": r"arbitrat|mediat|dispute resolution|courts? (?:of|at|in)",
    }
    gaps = [name for name, pat in expected.items() if not re.search(r"\b(?:" + pat + r")", flat)]
    terms = defaultdict(dict)
    for row in rows:
        body = " ".join(row["text"].lower().split())
        for field, pattern in TERMS.items():
            for match in re.finditer(pattern, body):
                amount = int(match[1].replace(",", "")[:15])
                value = (
                    f"{amount * (7 if match[2].startswith('week') else 1)} days"
                    if match.lastindex == 2
                    else f"INR {amount:,}"
                )
                terms[field].setdefault(value, row)
    conflicts = []
    for field, values in terms.items():
        if len(values) < 2:
            continue
        detail = " versus ".join(f"{r['label']} ({v})" for v, r in values.items())
        conflicts.append(dict(field=field, detail=detail))
        for row in values.values():
            row["issues"].append(
                dict(
                    topic="Possible conflict",
                    status="Review",
                    reason=f"{field} differs. {detail}. Check scope, amendments and precedence.",
                    version=None,
                )
            )
    for row in rows:
        topics = {i["topic"] for i in row["issues"]}
        actions = [GUIDE[k][1] for k in GUIDE if k in topics]
        if "Possible conflict" in topics:
            actions.insert(0, "Reconcile the competing values and state which term controls.")
        priority = (
            "High"
            if "Possible conflict" in topics
            or any(
                i["status"] == "Potential conflict" or GUIDE.get(i["topic"], ("",))[0] == "High"
                for i in row["issues"]
            )
            else "Medium"
            if actions and "Jurisdiction" not in topics
            else "Review"
        )
        row["priority"] = priority
        row["actions"] = actions
    return dict(
        profile=kind,
        missing=gaps,
        conflicts=conflicts,
        counts=dict(Counter(r["priority"] for r in rows)),
    )


def overview(result):
    return [
        f"{result['profile']} agreement · Review priorities",
        " | ".join(f"{k} {v}" for k, v in result["counts"].items()),
        "Topics not detected — " + (", ".join(result["missing"]) or "None on this checklist"),
        "Check the entire agreement and annexes. These topics may be optional. Priorities are screening rules, not findings of invalidity.",
        *[f"Possible conflict — {c['field']}. {c['detail']}" for c in result["conflicts"]],
    ]
