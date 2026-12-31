import json
from pathlib import Path
from unittest.mock import Mock
from fastapi.testclient import TestClient
import pytest
from api import main
from indian_legal_rag.citations import BOOKS, lookup
from indian_legal_rag.topics import identify

examples = json.loads(Path("frontend/src/examples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("example", examples)
def test_demo_questions(example, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    q, *citations = example
    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze", json=dict(input_type="question", input_data=q, rag_mode="agentic")
        )
        aid = response.json()["analysis_id"]
        data = client.get("/api/analyze/" + aid + "/result").json()
        assert data["status"] == "completed", data["error"]
        expected = [BOOKS[c][n]["id"] for c, n in (ref.split() for ref in citations)]
        assert [e["source_id"] for e in data["retrieved_evidence"]] == expected
        assert data["verification_result"]["verified_count"] == len(expected)
        stages = {event.stage for event in main.analyses.pop(aid).events}
        assert {
            "QUERY_UNDERSTANDING",
            "AGENT_EXECUTION",
            "RETRIEVAL",
            "EVIDENCE_VERIFICATION",
        } <= stages
        assert "LLM_GENERATION" not in stages
        if "18 can" in q:
            assert "meet that age requirement" in data["final_answer"]
        if "17." in q:
            assert "below that age requirement" in data["final_answer"]
        assert client.get("/api/reports/" + data["txt_report"]).text == data["final_answer"]


@pytest.mark.parametrize(
    "code,count",
    [
        ("ICA", 268),
        ("BNS", 358),
        ("REG", 96),
        ("CPA", 107),
        ("ITA", 125),
        ("MVA", 257),
        ("HMA", 37),
        ("POCSO", 47),
    ],
)
def test_added_books(code, count):
    assert len(BOOKS[code]) == count
    for number, doc in BOOKS[code].items():
        hits, errors = lookup(f"{code} {number}")
        assert not errors and len(hits) == 1 and hits[0].source == doc
        for label in doc["parts"]:
            ref = f"{code} {number}" + "".join(f"({i})" for i in label.split("."))
            matches, _ = lookup(ref)
            assert matches and all(
                p.strip() and p in " ".join(doc["body"].split()) for p in matches[0].passages
            ), ref


def test_act_guards():
    assert "bridegroom" in lookup("HMA 5(iii)")[0][0].passages[0]
    assert "voluntary consumer association" in lookup("CPA 2(5)(ii)")[0][0].passages[0]
    assert identify("Can I drive a car under IPC?") is None
    assert identify("What is the fine for drunk driving?") is None
    assert "below the age of eighteen" in lookup("POCSO 2(1)(d)")[0][0].passages[0]
    assert "eighteen years" in lookup("Motor Vehicles Act, 1988 Section 4(1)")[0][0].passages[0]
    assert lookup("IT Act 66A")[0][0].source["omitted"]
    assert lookup("BNS 359")[1]


def test_verify_and_provider(monkeypatch):
    a = main.AnalysisState(
        "demo", "question", "Can I drive a car at 18?", "standard", use_provider=True
    )
    main.local_question(a)
    main.verify_local(a)
    assert a.verification_result["verified_count"] == 2
    provider = Mock()
    monkeypatch.setattr("indian_legal_rag.llm.provider.get_default_provider", lambda: provider)
    for quote, valid in [("no licence required", False), ("eighteen years", True)]:
        provider.generate.return_value = Mock(
            success=True, content=json.dumps(dict(id="mva-4", quote=quote))
        )
        main.provider_excerpt(a)
        assert ("Model-selected excerpt [mva-4]" in a.final_answer) == valid
    a.retrieved_evidence[0]["snippet"] = "forged evidence"
    main.verify_local(a)
    assert not a.retrieved_evidence and "did not match" in a.final_answer


@pytest.mark.parametrize(
    "query,lead",
    [
        ("MVA minimum age for motorists", "mva-4"),
        ("BNS dishonest inducement of delivery of property", "bns-318"),
        ("MVA requirement to insure against third party risk", "mva-146"),
    ],
)
def test_paraphrase_ranking(query, lead):
    from indian_legal_rag.library import library

    assert library().search(query, 3)[0][0]["id"] == lead
    answer = main.AnalysisState("demo", "question", query, "agentic")
    main.local_question(answer)
    main.verify_local(answer)
    assert answer.retrieved_evidence[0]["source_id"] == lead


def test_child_work_catalog_and_scope():
    from indian_legal_rag.library import library

    assert len(BOOKS["CAL"]) == 29
    for number, doc in BOOKS["CAL"].items():
        assert lookup("CAL " + number)[0][0].source["id"] == doc["id"]
    assert "family enterprise" in lookup("Child Labour Act Section 3(2)(a)")[0][0].passages[0]
    assert (
        lookup("Child and Adolescent Labour (Prohibition and Regulation) Act, 1986 Section 3A")[0][
            0
        ].source["id"]
        == "cal-3A"
    )
    assert (
        library().search("Can a 16-year-old work in a hazardous factory?")[0][0]["id"] == "cal-3A"
    )
    assert library().search("Constitution child employment in factories")[0][0]["id"] == "coi-24"
    assert lookup("POCSO 24")[0][0].source["id"] == "pocso-24"


def test_factory_report(monkeypatch, tmp_path):
    from pypdf import PdfReader
    from indian_legal_rag.llm.provider import LLMResponse
    from indian_legal_rag.llm.ollama import OllamaProvider

    q = "Can a 12-year-old child work in a factory in India?"
    model = Mock(
        return_value=LLMResponse(
            json.dumps(
                {
                    "explanation": "No. Under coi-24 a child under fourteen cannot be employed in a factory."
                }
            ),
            "ollama",
            "qwen3:4b",
        )
    )
    monkeypatch.setattr(OllamaProvider, "generate", model)
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    with TestClient(main.app) as client:
        aid = client.post(
            "/api/analyze", json=dict(input_type="question", input_data=q, model_mode="local")
        ).json()["analysis_id"]
        data = client.get("/api/analyze/" + aid + "/result").json()
        assert data["generation"]["used"]
        assert data["verification_result"]["relevance_score"] is None
        assert data["verification_result"]["verified_count"] == 3
        assert "No. Under Article 24" in data["final_answer"]
        assert "coi-24" not in data["final_answer"]
        pdf = PdfReader(tmp_path / data["pdf_report"])
        text = " ".join(" ".join(page.extract_text() for page in pdf.pages).split())
        assert text.count("No child below the age of fourteen") == 1
        assert "POCSO" not in text and "Sexual Offences" not in text
        assert "Section 3." in text and "Section 2." in text
