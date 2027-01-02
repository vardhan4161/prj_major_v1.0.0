"""Deterministic legal pinpoints. Never use approximate search for a missing citation."""

import json
import re
from pathlib import Path
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[2] / "data/legal"
BOOKS = {"IPC": {}, "COI": {}, "ICA": {}}
for filename in ["ipc", "constitution"]:
    for line in (ROOT / (filename + ".jsonl")).read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        BOOKS[doc["code"]][doc["number"]] = doc
for doc in json.loads((ROOT / "provisions.json").read_text(encoding="utf-8")):
    if doc["title"].startswith("Section "):
        n = doc["title"].split()[1].rstrip(".")
        BOOKS["ICA"][n] = dict(
            doc,
            number=n,
            code="ICA",
            omitted=False,
            parts={},
            title="Indian Contract Act " + doc["title"],
        )

ACTS = {
    "TPA": ("Transfer of Property Act", 1882),
    "IPA": ("Indian Partnership Act", 1932),
    "ACA": ("Arbitration and Conciliation Act", 1996),
    "COW": ("Code on Wages", 2019),
    "CAL": ("Child and Adolescent Labour (Prohibition and Regulation) Act", 1986),
    "MVA": ("Motor Vehicles Act", 1988),
    "BNS": ("Bharatiya Nyaya Sanhita", 2023),
    "ITA": ("Information Technology Act", 2000),
    "CPA": ("Consumer Protection Act", 2019),
    "HMA": ("Hindu Marriage Act", 1955),
    "POCSO": ("Protection of Children from Sexual Offences Act", 2012),
    "REG": ("Registration Act", 1908),
    "ICA": ("Indian Contract Act", 1872),
}


def numbered_parts(text):
    # Match line-leading markers only. A new peer closes its predecessor and children.
    parts = {}
    stack = []

    def close(end):
        _, path, pos = stack.pop()
        prefix = " ".join(text[:pos].split())
        start = len(prefix) + bool(prefix)
        parts.setdefault(path, []).append([start, start + len(" ".join(text[pos:end].split()))])

    for m in re.finditer(r"(?m)^[ \t]*(?:\d*\[)?\((\d+[A-Za-z]?|[a-z]{1,2}|[ivx]{3,6})\)", text):
        label = m[1].lower()
        kind = "number" if label[0].isdigit() else "letter"
        if re.fullmatch(r"(?:i[ab]|[ivx]+)", label) and (
            len(label) > 1
            or label == "i"
            and not (stack and stack[-1][1].split(".")[-1] == "h")
            or stack
            and stack[-1][0] == "roman"
            and label in ("v", "x")
        ):
            kind = "roman"
        if kind == "number" or kind in [k for k, _, _ in stack]:
            while stack:
                old = stack[-1][0]
                close(m.start())
                if old == kind:
                    break
        path = (stack[-1][1] + "." if stack else "") + label
        stack.append((kind, path, m.start()))
    while stack:
        close(len(text))
    return parts


for code, (name, year) in ACTS.items():
    catalog = json.loads((ROOT / "acts" / (code + ".json")).read_text(encoding="utf-8"))
    book = BOOKS.setdefault(code, {})
    for row in catalog["entries"]:
        n = row["number"]
        if n in book:
            book[n]["parts"] = numbered_parts(book[n]["body"])
            continue  # Keep original ICA identifiers and dated evidence
        book[n] = dict(
            row,
            id=code.lower() + "-" + n,
            code=code,
            url=catalog["url"],
            title=f"{name} Section {n}. {row['title']}",
            parts=numbered_parts(row["body"]),
        )
    BOOKS[code] = {r["number"]: book[r["number"]] for r in catalog["entries"]} | book

SOURCES = {d["id"]: d for book in BOOKS.values() for d in book.values()}
IPC_NOTICE = "Historical Indian Penal Code. The BNS took effect on 1 July 2024, subject to commencement exceptions and savings. Check the offence date, amendments and court rulings."
COI_NOTICE = "Constitution of India, 1 May 2024 edition. Check the linked PDF for notes, commencement and subsequent orders."
NOTICES = {
    "IPC": IPC_NOTICE,
    "COI": COI_NOTICE,
    **{
        code: f"{name}, {year}. Check amendments, commencement and applicable local rules. Additional texts from GSMS-B (CC BY 4.0)."
        for code, (name, year) in ACTS.items()
    },
}
CAUTIONS = {
    ("IPC", "1"): "The territorial wording in this historical source predates the 2019 changes.",
    ("IPC", "124A"): "Check the Supreme Court’s 2022 interim directions in S.G. Vombatkere.",
    ("IPC", "303"): "The Supreme Court struck down this provision in Mithu v. State of Punjab.",
    (
        "IPC",
        "375",
    ): "Read Exception 2 with Independent Thought v. Union of India (2017). The printed age does not reflect that ruling.",
    (
        "IPC",
        "377",
    ): "Read with Navtej Singh Johar v. Union of India (2018) on consensual adult conduct.",
    (
        "IPC",
        "497",
    ): "The Supreme Court struck down this provision in Joseph Shine v. Union of India.",
    (
        "COI",
        "370",
    ): "Read with the 2019 constitutional orders and the Supreme Court judgment of December 2023.",
}
for n in ["124A", "124B", "124C"]:
    CAUTIONS["COI", n] = (
        "Read with the Supreme Court ruling striking down the 99th Amendment in 2015."
    )

ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()


def named_parts(d):
    text = " ".join(d["body"].split())
    matches = list(
        re.finditer(
            r"\b(?:(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth) )?(Exception|Explanation)(?:\s+(\d+|[IVX]+))?\s*[.:-]?[—–-]",
            text,
            re.I,
        )
    )
    for i, m in enumerate(matches):
        kind = m[2].lower()
        num = str(ORDINALS.index(m[1].lower()) + 1) if m[1] else (m[3] or "").lower()
        key = kind + num
        end = next(
            (
                x.start()
                for x in matches[i + 1 :]
                if kind == "explanation" or x[2].lower() == "exception"
            ),
            len(text),
        )
        d["parts"].setdefault(key, []).append([m.start(), end])


for d in BOOKS["IPC"].values():
    named_parts(d)


def warning(d):
    return " ".join(
        filter(
            None,
            [
                NOTICES[d["code"]],
                "Omitted or repealed entry." if d["omitted"] else "",
                CAUTIONS.get((d["code"], d["number"])),
            ],
        )
    )


LABOUR_ACT = r"\bchild(?: and adolescent)? labou?r(?: \(?prohibition and regulation\)?)? act\b"


def scope(q):
    if re.search(LABOUR_ACT, q, re.I):
        return "CAL"
    if re.search(
        r"\b(crpc|bnss|cpc|evidence act|companies act|ndps)\b",
        q,
        re.I,
    ):
        return "OTHER"
    if re.search(r"\b(i\.?p\.?c|indian penal code|penal code)\b", q, re.I):
        return "IPC"
    if re.search(r"\b(ica|contract act)\b", q, re.I):
        return "ICA"
    if re.search(r"\b(constitution|coi|fundamental rights)\b", q, re.I):
        return "COI"
    for code, (name, year) in ACTS.items():
        if re.search(rf"\b({code}|{re.escape(name)})\b", q, re.I):
            return code
    if re.search(r"\bit act\b", q, re.I):
        return "ITA"
    if re.search(r"\bmotor vehicle act\b", q, re.I):
        return "MVA"
    return None


REF = r"(?P<num>\d{1,5}(?:-?[a-z]{1,3})?)(?!\w)(?P<path>(?:\s*\(\s*[a-z0-9]+\s*\))*)"
FIRST = re.compile(
    r"(?<!\w)(?P<kind>arts?(?:icles?)?|sec(?:tions?)?s?|s|u/s|§§?|i\.?p\.?c|indian penal code|ica|coi|mva|bns|ita|cpa|cal|tpa|ipa|aca|cow|hma|pocso|reg)\.?\s*(?:no\.?\s*)?[:#-]?\s*"
    + REF,
    re.I,
)
MORE = re.compile(
    r"\s*(?P<join>,\s*(?:and\s+)?|and\s+|&|r/w|read with|/|to\s+|[-–])\s*" + REF, re.I
)
BARE = re.compile(
    r"^\s*"
    + REF
    + r"(?=\s*(?:$|[,.?]|(?:of\s+)?(?:the\s+)?(?:ipc|ica|indian penal code|contract act|constitution)\b))",
    re.I,
)


@dataclass
class Hit:
    source: dict
    label: str
    passages: list[str]


def pinpoint(code, number, path=""):
    d = BOOKS.get(code, {}).get(number)
    if not d:
        return None
    if not path:
        return Hit(d, d["title"], [d["body"]])
    body = " ".join(d["body"].split())
    spans = d["parts"].get(path, [])
    if not spans:
        return None
    suffix = "".join("(" + p + ")" for p in path.split("."))
    return Hit(d, d["title"].split(".")[0] + suffix, [body[i:j] for i, j in spans])


def lookup(q):
    """Return None for topic search, otherwise ordered hits and diagnostics."""
    # A copied numbered question is not a bare statutory reference.
    q = re.sub(r"^\s*\d{1,3}[.)]\s+(?=\S)", "", q)
    q = re.sub(r"\b(243Z|371)-([IO])\b", r"\1\2", q, flags=re.I)
    q = re.sub(r"\b(IPC|Indian Penal Code)\s*,?\s*1860\b", r"\1", q, flags=re.I)
    q = re.sub(r"\b(\d{2,3})\s+([A-E])(?=$|[?(,])", r"\1\2", q, flags=re.I)
    q = re.sub(
        r"\b(?:clause|sub-?section)\s*\(?([0-9a-z]+)\)?\s+of\s+((?:art(?:icle)?|section)\.?\s*\d+[a-z]*)",
        r"\2(\1)",
        q,
        flags=re.I,
    )
    q = re.sub(
        r"\b(exception|explanation)\s*(\d+)\s+(?:of|to)\s+((?:ipc\s+)?(?:section\s+)?\d+[a-z]*)",
        r"\3 \1 \2",
        q,
        flags=re.I,
    )
    q = re.sub(r"\bIT Act\b", "ITA", q, flags=re.I)
    q = re.sub(r"(?i)\b(?:Indian )?Partnership Act\b", "IPA", q)
    q = re.sub(LABOUR_ACT, "CAL", q, flags=re.I)
    for short, (name, year) in ACTS.items():
        q = re.sub(rf"\b(?:{re.escape(name)}|{short})\b(?:\s*,?\s*{year}\b)?", short, q, flags=re.I)
    code = scope(q)
    if code == "OTHER":
        return [], ["This law is outside the indexed collection. No IPC substitution was made."]
    starts = list(FIRST.finditer(q))
    if not starts:
        m = BARE.match(q)
        if not m:
            return None
        starts = [m]
    hits = []
    errors = []
    seen = set()

    def add(c, n, path):
        if (c, n, path) in seen:
            return
        seen.add((c, n, path))
        h = pinpoint(c, n, path)
        if h:
            hits.append(h)
            if len(h.passages) > 1:
                errors.append(
                    "This label occurs more than once. Review the full context for " + h.label + "."
                )
        else:
            msg = f"No indexed match for {c} {n}" + "".join(
                "(" + x + ")" for x in path.split(".") if x
            )
            if path and n in BOOKS.get(c, {}):
                msg += ". Check the full provision at " + BOOKS[c][n]["url"]
            errors.append(msg)

    for m in starts:
        kind = (m.groupdict().get("kind") or "").lower().replace(".", "")
        active = (
            "COI"
            if kind.startswith("art") or kind == "coi"
            else "IPC"
            if kind in ("ipc", "indian penal code")
            else kind.upper()
            if kind.upper() in ACTS
            else code
        )

        def parts(match):
            return match["num"].upper().replace("-", ""), ".".join(
                re.findall(r"\w+", match["path"].lower())
            )

        n, path = parts(m)
        named = re.match(
            r"\s*[,.:]?\s*(exception|explanation)\s*(\d+|[IVX]+)?\b", q[m.end() :], re.I
        )
        if named:
            path = named[1].lower() + (named[2] or "").lower()
        books = [active] if active else ["IPC"] + (["ICA"] if n in BOOKS["ICA"] else [])
        for c in books:
            add(c, n, path)
        pos = m.end()
        while nxt := MORE.match(q, pos):
            end, next_path = parts(nxt)
            if nxt["join"].strip().lower() in ("to", "-", "–"):
                for c in books:
                    keys = list(BOOKS[c])
                    if (
                        path
                        or next_path
                        or n not in keys
                        or end not in keys
                        or keys.index(n) >= keys.index(end)
                    ):
                        errors.append(f"Invalid range for {c} {n}–{end}")
                    else:
                        for key in keys[keys.index(n) + 1 : keys.index(end) + 1]:
                            add(c, key, "")
            else:
                for c in books:
                    add(c, end, next_path)
            n, path = end, next_path
            pos = nxt.end()
    return hits, errors
