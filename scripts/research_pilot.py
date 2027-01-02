"""Offline development-set evaluation. Optional local-only generation for blinded human rating."""

import argparse, csv, sys, json, random, time, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root), str(root / "scripts")]
from indian_legal_rag.planner import research, library
from indian_legal_rag.citations import BOOKS
from indian_legal_rag.crosswalk import LINKS
from evaluate_temporal import evaluate


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=root / "research")
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Run 72 local inference calls with synthetic questions only",
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    data = root / "data/legal"
    questions = list(
        csv.DictReader((data / "research_queries.csv").read_text(encoding="utf8").splitlines())
    )
    rows = []
    ratings = []
    key = []
    rng = random.Random(2026)
    engine = library()
    if args.ollama:
        from indian_legal_rag.llm.ollama import OllamaProvider, readiness
        from indian_legal_rag.llm.provider import LLMRequest

        status = readiness()
        if not status["available"]:
            raise SystemExit(status["message"])
        provider = OllamaProvider()
    for num, item in enumerate(questions, 1):
        query = item["query"]
        gold = {BOOKS[c][n]["id"] for c, n in (s.split(":") for s in item["targets"].split())}
        conditions = {"standalone": []}
        for mode in ("standard", "agentic"):
            hits, trace = research(query, mode == "agentic")
            hits = hits[:3]
            conditions[mode] = hits
            ids = [d["id"] for d, _, _ in hits]
            ranks = [i for i, sid in enumerate(ids, 1) if sid in gold]
            rows.append(
                dict(
                    question=num,
                    mode=mode,
                    domain=item["domain"],
                    targets=item["targets"],
                    ids=" ".join(ids),
                    hits=len(ranks),
                    precision3=len(ranks) / 3,
                    recall3=len(ranks) / len(gold),
                    rr3=1 / min(ranks) if ranks else 0,
                    searches=len(trace),
                )
            )
        if args.ollama:
            order = list(conditions)
            rng.shuffle(order)
            for mode in order:
                context = [(doc["title"], snippet[:1200]) for doc, snippet, _ in conditions[mode]]
                before = time.perf_counter()
                r = provider.generate(
                    LLMRequest(
                        system_prompt="Answer the Indian legal question briefly with citations. State uncertainty. If excerpts are provided, use only them. Return JSON with a single answer string.",
                        prompt=json.dumps(dict(question=query, excerpts=context)),
                        max_tokens=384,
                    )
                )
                elapsed = round(time.perf_counter() - before, 3)
                try:
                    answer = json.loads(r.content)["answer"]
                    if (
                        not r.success
                        or r.metadata.get("finish_reason") == "length"
                        or not isinstance(answer, str)
                        or not answer.strip()
                    ):
                        raise ValueError
                except (ValueError, TypeError, KeyError):
                    answer = "[No complete answer]"
                code = f"Q{num:02}-{len(ratings) % 3 + 1}"
                ratings.append(
                    dict(
                        code=code,
                        question=query,
                        answer=answer,
                        correct="",
                        supported="",
                        citation_correct="",
                        notes="",
                    )
                )
                key.append(
                    dict(
                        code=code,
                        mode=mode,
                        model=r.model,
                        seconds=elapsed,
                        tokens=r.tokens_used,
                        finish=r.metadata.get("finish_reason"),
                        error=r.error,
                        context=json.dumps(context),
                    )
                )
                save(out / "ratings.csv", ratings)
                save(out / "key.csv", key)
                print(f"{len(key)}/72", flush=True)
    save(out / "retrieval.csv", rows)
    temporal = list(evaluate(json.loads((data / "evaluation.json").read_text())))
    save(out / "temporal.csv", temporal)
    save(
        out / "crosswalk.csv",
        [
            dict(ipc=sid, related=ref, basis=basis)
            for sid, links in sorted(LINKS.items())
            if sid.startswith("ipc-")
            for ref, basis in links
        ],
    )
    summary = dict(encoder=engine.method, records={k: len(v) for k, v in BOOKS.items()})
    for mode in ("standard", "agentic"):
        subset = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            m: round(statistics.mean(r[m] for r in subset), 4)
            for m in ("precision3", "recall3", "rr3", "searches")
        }
    for mode in ("latest", "dated"):
        group = [r for r in temporal if r["method"] == mode]
        summary[mode] = {
            m: sum(r[m] for r in group) for m in ("known", "correct", "unsupported", "incomplete")
        }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
