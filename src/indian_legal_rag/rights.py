"""Part III overview. Scope, source IDs and article ranges never depend on the model."""

import json
import re
from .citations import BOOKS, lookup, scope

GROUPS = (
    (
        "Equality",
        "14 15 16 17 18",
        "Article 14 guarantees equality before the law to every person. Articles 15 and 16 address discrimination and equal opportunity in public employment, with specific exceptions. Articles 17 and 18 abolish untouchability and restrict titles.",
        "A qualified applicant excluded from a government post solely because of caste could invoke Article 16.",
    ),
    (
        "Freedom",
        "19 20 21 21A 22",
        "Article 19 protects citizens’ speech, peaceful unarmed assembly, association, movement, residence and occupation, subject to clauses (2)–(6). Articles 20–22 protect people in criminal proceedings, life and personal liberty, and provide safeguards on arrest. Article 21A covers free compulsory education from ages 6 to 14.",
        "A parent seeking free schooling for an eight-year-old can point to Article 21A.",
    ),
    (
        "Protection against exploitation",
        "23 24",
        "Article 23 prohibits trafficking and forced labour, with provision for compulsory public service. Article 24 bars employment of children below 14 in factories, mines and other hazardous work.",
        "A factory employing a 13-year-old engages the prohibition in Article 24.",
    ),
    (
        "Freedom of religion",
        "25 26 27 28",
        "Articles 25 and 26 protect conscience, religious practice and management of religious affairs, subject to limits including public order, morality and health. Articles 27 and 28 address taxes for particular religions and religious instruction or worship in certain educational institutions.",
        "A school wholly maintained by the State generally cannot provide religious instruction. Article 28(2) specifies an exception.",
    ),
    (
        "Cultural and educational rights",
        "29 30",
        "Article 29 protects the distinctive language, script or culture of any section of citizens and bars specified discrimination in admissions to State-run or State-aided institutions. Article 30 protects religious and linguistic minorities’ right to establish and administer educational institutions.",
        "A linguistic minority can establish a school to teach in its own language under Article 30.",
    ),
    (
        "Constitutional remedies",
        "32",
        "Article 32 guarantees the right to move the Supreme Court to enforce Part III rights. The Court can issue directions, orders and writs, including habeas corpus.",
        "A person challenging unlawful detention can seek a writ of habeas corpus.",
    ),
)


def overview(q):
    text = " ".join(q.lower().split())
    return (
        bool(re.search(r"\bfundamental rights\b", text))
        and scope(text) in (None, "COI")
        and lookup(text) is None
        and not re.search(
            r"\b(duties|compare|versus|vs|amend|suspend|emergency|judgments?|cases?|violat\w*|foreigners?|non-citizens?|children|prisoners?|women|privacy|speech|religion|arrest|enforce\w*|education|detention|only|difference|directive principles)\b",
            text,
        )
    )


def heading(index):
    name, nums, *_ = GROUPS[index]
    numbers = nums.split()
    label = f"Articles {numbers[0]}–{numbers[-1]}" if len(numbers) > 1 else f"Article {nums}"
    return f"{index + 1}. {name}  |  {label}"


def collect(a):
    for _, nums, *_ in GROUPS:
        for n in nums.split():
            d = BOOKS["COI"][n]
            body = " ".join(d["body"].split())
            # Preserve the exact passage, even if the printed text contains amendment marks.
            if n == "19" and "(2)" in body:
                body = body.split("(2)", 1)[0].strip()
            elif len(body) > 250:
                end = max(body.rfind(mark, 0, 245) for mark in (";", ".", ":"))
                body = body[: end + 1] if end > 110 else body[:245].rsplit(" ", 1)[0]
            a.retrieved_evidence.append(
                dict(
                    source_id=d["id"],
                    type="Provision",
                    url=d["url"],
                    provision=d["title"],
                    snippet=body,
                    article=n,
                )
            )
    a.tool_trace = [
        dict(tool="Part III article lookup", status="completed", arguments={"articles": g[1]})
        for g in GROUPS
    ]
    compose(a)


def compose(a, examples=None):
    lines = [
        "Fundamental rights in India",
        "Part III of the Constitution protects six groups of rights. Some apply to everyone and others only to citizens.",
    ]
    for i, (_, _, explanation, example) in enumerate(GROUPS):
        lines.extend(
            [heading(i), explanation, "Example — " + (examples[i] if examples else example)]
        )
    a.final_answer = "\n\n".join(lines)


def example_prompt(a):
    groups = []
    for _, nums, summary, _ in GROUPS:
        groups.append(
            dict(
                summary=summary,
                articles={
                    n: " ".join(BOOKS["COI"][n]["body"].split())[:1050] for n in nums.split()
                },
            )
        )
    return json.dumps(dict(question=a.input_data, groups=groups), ensure_ascii=False)


def parse_examples(text):
    rows = json.loads(text)
    if not isinstance(rows, list) or len(rows) != len(GROUPS):
        raise ValueError("Incomplete groups")
    examples = []
    for row, (_, nums, _, _) in zip(rows, GROUPS):
        n = row["article"]
        example = row["example"].strip()
        quote = " ".join(row["quote"].split())
        if (
            n not in nums.split()
            or len(quote) < 24
            or quote not in " ".join(BOOKS["COI"][n]["body"].split())
            or not 20 <= len(example) <= 220
            or not example.endswith(".")
            or re.search(r"[\n#*<>]|\[SOURCE|https?://", example, re.I)
            or any(k != n for k in re.findall(r"\bArticle\s+(\d+[A-Z]?)", example, re.I))
        ):
            raise ValueError("Unusable example or source")
        examples.append(f"{example} (Art. {n})")
    return examples


def local_examples_request(budget):
    """One source per group. Ollama only needs to supply the illustrative sentence."""
    from .llm.provider import LLMRequest

    sources = {
        n: " ".join(BOOKS["COI"][n]["body"].split())[:360]
        for n in ("14", "21A", "24", "25", "30", "32")
    }
    schema = {
        "type": "object",
        "properties": {n: {"type": "string"} for n in sources},
        "required": list(sources),
        "additionalProperties": False,
    }
    return LLMRequest(
        system_prompt="Return a JSON object keyed by the six supplied article numbers. For each value write one short hypothetical everyday example illustrating that article. Use 10 to 20 words ending in a period. No legal conclusions, links or citations.",
        prompt=json.dumps(sources, ensure_ascii=False),
        max_tokens=min(384, budget),
        metadata={"schema": schema, "sources": sources},
    )


def parse_local_examples(request, content):
    values = json.loads(content)
    sources = request.metadata["sources"]
    if not isinstance(values, dict) or values.keys() != sources.keys():
        raise ValueError("Missing or unexpected articles")
    return parse_examples(
        json.dumps([dict(article=n, quote=text, example=values[n]) for n, text in sources.items()])
    )
