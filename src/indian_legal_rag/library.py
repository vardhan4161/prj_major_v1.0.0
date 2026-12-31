"""Small, source-linked local search index for a clean checkout."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from .citations import SOURCES, lookup, scope
from .topics import identify, theft_references as theft_references
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[2] / "data/legal"
DOCS = {r["id"]: r for r in json.loads((ROOT / "provisions.json").read_text(encoding="utf-8"))}
DOCS.update(SOURCES)
CASE = DOCS["SCR-2016-11-700"]
VERSIONS = json.loads((ROOT / "versions.json").read_text(encoding="utf-8"))


def tokens(t):
    return [w for w in re.findall(r"\w+", t.lower()) if w not in ENGLISH_STOP_WORDS]


class Library:
    def __init__(self):
        self.rows = []
        for doc in DOCS.values():
            words = doc["body"].split()
            for pos in range(0, len(words), 135):
                self.rows.append((doc, " ".join(words[pos : pos + 160])))
        texts = [d["title"] + " " + body for d, body in self.rows]
        self.token_rows = [set(tokens(t)) for t in texts]
        self.bm = BM25Okapi([tokens(t) for t in texts])
        model = os.getenv("LEXINDIA_ENCODER")
        if model:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model, local_files_only=True, device="cpu")
            self.method = "MiniLM/FAISS"
        else:
            self.model = TfidfVectorizer(
                dtype=np.float32, stop_words="english", ngram_range=(1, 2), max_features=7000
            ).fit(texts)
            self.method = "TF-IDF/FAISS"
        vectors = self.encode(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def encode(self, texts):
        if isinstance(self.model, TfidfVectorizer):
            return self.model.transform(texts).toarray().astype("float32")
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def search(self, q, k=4, backend="rrf", cases=False):
        # The sole bundled case deals with bank guarantees and contractual limitation.
        if cases and not re.search(
            r"\b(indusind|bank guarantees?|contractual limitation|enforcement restrictions|"
            r"extinguish\w*|section 28|ica 28|scr-2016-11-700)\b",
            q,
            re.I,
        ):
            return []
        if not cases and (result := lookup(q)) is not None:
            return [(h.source, "\n".join(h.passages), 1.0) for h in result[0]][:k]
        topic = None if cases else identify(q)
        if topic:
            return [
                (doc, doc["body"], 1 / (61 + rank)) for rank, doc in enumerate(topic.sources()[:k])
            ]
        instrument = scope(q)
        if not instrument and re.search(r"\b(contracts?|consent under|contractual)\b", q, re.I):
            instrument = "ICA"
        if not cases and instrument is None:
            sections = theft_references(q)
            if sections:
                docs = [DOCS[f"ipc-{n}"] for n in sections[:k]]
                return [(doc, doc["body"], 1 / (61 + rank)) for rank, doc in enumerate(docs)]
        # Keep unrelated laws that merely mention children out of employment answers.
        if (
            not cases
            and instrument in (None, "COI", "CAL")
            and (
                re.search(r"\bchild labou?r\b", q, re.I)
                or (
                    re.search(
                        r"\b(child|children|minor|underage|adolescents?|(?:[1-9]|1[0-7])[- ]years?[- ]old)\b",
                        q,
                        re.I,
                    )
                    and re.search(r"\b(factory|factories|mines?|hazardous)\b", q, re.I)
                    and re.search(r"\b(work\w*|employ\w*|labou?r|hir\w*)\b", q, re.I)
                )
            )
        ):
            ids = ["coi-24", "cal-3", "cal-2"]
            if re.search(r"\b(adolescents?|1[4-7]|teenagers?)\b", q, re.I):
                ids = ["cal-3A", "cal-2", "coi-24"]
            if re.search(r"\b(penalt\w*|punish\w*|fine)\b", q, re.I):
                ids.insert(0, "cal-14")
            docs = [DOCS[sid] for sid in ids if not instrument or DOCS[sid]["code"] == instrument]
            results = []
            for rank, doc in enumerate(docs[:k]):
                body = doc["body"]
                if doc["id"] == "cal-2":
                    body = lookup("CAL 2(i)" if "cal-3A" in ids else "CAL 2(ii)")[0][0].passages[0]
                results.append((doc, body, 1 / (rank + 1)))
            return results
        # Avoid returning damages passages for unrelated fields based on a lone common term.
        terms = set(tokens(q))
        if not terms:
            return []
        if not instrument and (
            not cases
            and len(terms) >= 3
            and not any(len(terms.intersection(row)) >= 2 for row in self.token_rows)
        ):
            return []
        if re.search("valid contract|requirements for (?:a )?contract", q, re.I):
            q += " agreements free consent consideration lawful object competent"
        if re.search("fundamental rights", q, re.I):
            q += " equality freedom life liberty constitutional remedies"
        if re.search("breach of contract", q, re.I):
            q += " damages compensation penalty rescission"
        scores = {}
        if backend != "faiss":
            weights = self.bm.get_scores(tokens(q))
            for rank, i in enumerate(np.argsort(-weights)):
                if weights[i] > 0:
                    scores[int(i)] = 1 / (61 + rank)
        if backend != "bm25":
            values, ids = self.index.search(self.encode([q]), len(self.rows))
            for rank, (val, i) in enumerate(zip(values[0], ids[0])):
                if val > 0.08:
                    scores[int(i)] = scores.get(int(i), 0) + 1 / (61 + rank)
        # Rank direct title matches above incidental terms and downweight
        # fragmentary tail chunks when richer context is available.
        for i in scores:
            doc, passage = self.rows[i]
            overlap = len(terms.intersection(tokens(doc["title"])))
            scores[i] *= 1 + 0.15 * min(overlap, 4)
            if len(passage.split()) < 24 and len(doc["body"].split()) > 160:
                scores[i] *= 0.45
        out = []
        seen = set()
        for i in sorted(scores, key=scores.get, reverse=True):
            doc, body = self.rows[i]
            if not cases and (doc.get("omitted") or (instrument and doc.get("code") != instrument)):
                continue
            if (doc is CASE) != cases or doc["id"] in seen:
                continue
            seen.add(doc["id"])
            out.append((doc, body, scores[i]))
            if len(out) >= k:
                break
        return out


@lru_cache(maxsize=1)
def library():
    return Library()


def local_results(q, k, backend, cases=False, include_text=True):
    exact = None if cases else lookup(q)
    if exact is not None:
        hits, errors = exact
        results = []
        for rank, h in enumerate(hits[:k], 1):
            d = h.source
            row = dict(
                doc_id=d["id"],
                statute_id=d["id"],
                provision_name=h.label,
                source_url=d["url"],
                rank=rank,
                score=1.0,
                exact_match=True,
            )
            if include_text:
                row.update(text_snippet="\n".join(h.passages), full_text=d["body"])
            results.append(row)
        return dict(query=q, count=len(results), results=results, errors=errors)
    rows = []
    for rank, (d, body, score) in enumerate(
        library().search(q, k, getattr(backend, "value", backend), cases), 1
    ):
        r = dict(doc_id=d["id"], rank=rank, score=score, source_url=d["url"])
        if cases:
            r.update(
                case_id=d["id"],
                title=d["title"],
                case_name=d["title"],
                case_title=d["title"],
                date="2016-09-15",
            )
        else:
            r.update(statute_id=d["id"], provision_name=d["title"])
        if include_text:
            r.update(text_snippet=body, full_text=d["body"])
        rows.append(r)
    return dict(query=q, count=len(rows), results=rows)
