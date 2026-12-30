from fastapi.testclient import TestClient
from api import main
from indian_legal_rag.citations import BOOKS, lookup, SOURCES
from indian_legal_rag.library import local_results
from indian_legal_rag.tools import LegalTools
import pytest


def test_number_coverage():
    assert len(BOOKS["IPC"]) == 575
    assert len(BOOKS["COI"]) == 506
    for code, last in [("IPC", 511), ("COI", 395)]:
        assert set(map(str, range(1, last + 1))) <= BOOKS[code].keys()
    assert len(SOURCES) == sum(map(len, BOOKS.values()))


@pytest.mark.parametrize("code,prefix", [("IPC", "IPC Section "), ("COI", "Article ")])
def test_every_provision_and_part(code, prefix):
    tools = LegalTools()
    for n, d in BOOKS[code].items():
        query = prefix + n
        hits, errors = lookup(query)
        assert not errors and len(hits) == 1 and hits[0].source == d, query
        assert hits[0].passages == [d["body"]] and d["body"].strip()
        assert main.get_source(d["id"])["body"] == d["body"]
        assert tools.get_statute_content(d["id"]).data["full_text"] == d["body"]
        result = tools.search_statutes(query).data["results"]
        assert (
            len(result) == 1
            and result[0]["statute_id"] == d["id"]
            and result[0]["full_text"] == d["body"]
        )
        body = " ".join(d["body"].split())
        for key, spans in d["parts"].items():
            q = query + "".join("(" + x + ")" for x in key.split("."))
            result = main.exact_lookup(q)["results"]
            assert len(result) == 1 and result[0]["source_id"] == d["id"], q
            assert all(0 <= start < end <= len(body) for start, end in spans), q
            assert result[0]["passages"] == [body[a:b] for a, b in spans], q


@pytest.mark.parametrize(
    "q,fragment",
    [
        ("IPC 302", "death, or imprisonment for life"),
        ("Section 333 of the Indian Penal Code", "ten years"),
        ("IPC 420", "delivery of property"),
        ("IPC 498-A", "cruelty"),
        ("IPC 354A(1)(ii)", "sexual favours"),
        ("IPC 376(2)(a)(i)", "police station"),
        ("IPC 300 exception 1", "grave and sudden provocation"),
        ("IPC 499 exception 1", "public good"),
        ("Article 19(1)(a)", "freedom of speech and expression"),
        ("Art. 21A", "free and compulsory education"),
        ("Article 51A(g)", "natural environment"),
        ("Article 239AA(2)(ba)", "women"),
        ("Article 330A(1)", "women"),
        ("Article 243Z-I", "co-operative societies"),
        ("Article 370(1)(b)(ii)", "other matters"),
        ("Article 395", "Indian Independence Act"),
    ],
)
def test_independent_anchors(q, fragment):
    result = main.exact_lookup(q)["results"][0]
    assert fragment.lower() in (
        " ".join([result["provision"], *result["passages"]])
    ).lower().replace("\n", " ")


def test_scope_and_ranges():
    def ids(q):
        return [x["source_id"] for x in main.exact_lookup(q)["results"]]

    assert ids("IPC 302, 307 and 420") == ["ipc-302", "ipc-307", "ipc-420"]
    assert ids("IPC 302 to 305") == [
        "ipc-302",
        "ipc-303",
        "ipc-304",
        "ipc-304A",
        "ipc-304B",
        "ipc-305",
    ]
    assert ids("IPC 73") == ["ipc-73"]
    assert ids("Section 73 Indian Contract Act") == ["339747"]
    assert ids("Article 14") == ["367586"]
    assert ids("Section 14 IPC") == ["ipc-14"]
    for q in ("IPC 512", "Article 396", "BNS 420", "IPC 420(12)", "Article 19(1)(z)"):
        assert not ids(q) and main.exact_lookup(q)["errors"]
    assert BOOKS["IPC"]["59"]["omitted"] and BOOKS["COI"]["238"]["omitted"]


def test_live_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    with TestClient(main.app) as c:
        for code in ["IPC", "COI"]:
            assert len(c.get("/api/laws/" + code).json()["entries"]) == len(BOOKS[code])
        assert (
            c.get("/api/lookup", params={"q": "IPC 354A(1)(i)"}).json()["results"][0]["source_id"]
            == "ipc-354A"
        )
        response = c.post("/api/analyze", json={"input_type": "question", "input_data": "IPC 300"})
        data = c.get("/api/analyze/" + response.json()["analysis_id"] + "/result").json()
        assert data["status"] == "completed"
        assert BOOKS["IPC"]["300"]["body"] in data["final_answer"]
        assert "Exception 5" in data["final_answer"]


@pytest.mark.parametrize("join", ["r/w", "read with"])
def test_read_with(join):
    hits, errors = lookup(f"IPC 302 {join} 34")
    assert not errors
    assert [hit.source["number"] for hit in hits] == ["302", "34"]
