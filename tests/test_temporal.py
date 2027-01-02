from io import BytesIO
from pathlib import Path
from docx import Document
from pypdf import PdfReader
from reportlab.pdfgen.canvas import Canvas
from fastapi.testclient import TestClient
import pytest
from api import main
from indian_legal_rag.review import (
    Facts,
    inspect_contract,
    clauses,
    review,
    timeline,
    restraint,
    payment,
    VERSIONS,
)
from indian_legal_rag.agent.evidence_policy import format_citations_for_verification
from indian_legal_rag.tools import ToolResult

SAMPLE = Path("data/demo/sample_service_agreement.txt").read_text()
TERM = "The customer's rights expire after six months."
INVOICE = "The client must pay each invoice within 45 days of receipt of invoice."


def facts(**kw):
    return Facts(
        **dict(
            dict(
                agreement="1997-01-08",
                jurisdiction="India",
                parties="A and B",
                guarantee="ordinary",
                confirmed=True,
            ),
            **kw,
        )
    )


@pytest.mark.parametrize(
    "day,index", [("1997-01-07", 0), ("1997-01-08", 1), ("2013-01-17", 1), ("2013-01-18", 2)]
)
def test_time(day, index):
    v, _ = timeline(facts(agreement=day))
    assert v == VERSIONS[index]


def test_review():
    assert not timeline(facts(confirmed=False))[0]
    assert not timeline(facts(agreement=None))[0]
    assert not timeline(facts(jurisdiction="Other"))[0]
    assert not timeline(facts(), versions=VERSIONS * 2)[0]
    assert restraint(TERM, facts())[0] == "Potential conflict"
    assert restraint(TERM + " except in arbitration", facts())[0] == "Review"
    assert restraint(TERM, facts(agreement="2014-01-01", guarantee="bank"))[0] == "Review"
    assert payment(INVOICE, facts(receipt="2024-02-01", paid="2024-03-17"))[0] == "Within deadline"
    assert payment(INVOICE, facts(receipt="2024-02-01", paid="2024-03-18"))[0] == "After deadline"
    assert payment(INVOICE, facts())[0] == "Review"


def test_no_truncation():
    pieces = list(clauses(SAMPLE))
    assert len(pieces) == 11
    assert SAMPLE[pieces[0]["start"] :] == "".join(x["text"] for x in pieces)
    parsed = inspect_contract(SAMPLE)
    assert "TechNova" in parsed["parties"] and parsed["dates"][0]["date"] == "2025-01-01"
    assert review("A " * 500 + TERM, facts())[0]["issues"][0]["version"] == VERSIONS[1]
    assert len(list(clauses("1. First\n2. Second"))) == 2


def test_repeated_citation():
    rows = [ToolResult(True, dict(results=[dict(statute_id="12"), dict(statute_id="13")]))]
    out = format_citations_for_verification(
        rows, "q", "A [SOURCE: 12]. B [SOURCE: 12]. C [SOURCE: 77]."
    )
    assert [c["lookup_id"] for c in out] == ["12", "12", ""]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    with TestClient(main.app) as c:
        yield c
    main.analyses.clear()


def test_upload(client):
    def upload(name, b):
        return client.post("/api/upload-contract", files={"file": (name, b)})

    assert upload("a.TXT", SAMPLE.encode()).json()["content"] == SAMPLE
    stream = BytesIO()
    doc = Document()
    doc.add_paragraph(TERM)
    doc.add_table(rows=1, cols=1).cell(0, 0).text = INVOICE
    doc.save(stream)
    assert upload("a.docx", stream.getvalue()).json()["content"] == TERM + "\n" + INVOICE
    stream = BytesIO()
    pdf = Canvas(stream)
    pdf.drawString(40, 710, TERM)
    pdf.save()
    assert TERM in upload("a.pdf", stream.getvalue()).json()["content"]
    assert upload("a.pdf", b"bad").status_code == 422


@pytest.mark.parametrize(
    "kind,body", [("contract", SAMPLE), ("contract", TERM), ("question", "Article 14")]
)
def test_end_to_end(client, kind, body):
    payload = dict(input_type=kind, input_data=body, facts=facts().model_dump(mode="json"))
    res = client.post("/api/analyze", json=payload)
    base = "/api/analyze/" + res.json()["analysis_id"]
    data = client.get(base + "/result").json()
    assert data["status"] == "completed", data["error"]
    assert "final_answer" in client.get(base + "/events").text
    if body == TERM:
        assert data["verification_result"]["verified_count"] == 1
    if body == SAMPLE:
        assert len(data["findings"]) == 11
    if kind == "question":
        assert "Article 14" in data["final_answer"]
        assert data["retrieved_evidence"][0]["source_id"] == "367586"
    assert (
        len(PdfReader(BytesIO(client.get("/api/reports/" + data["pdf_report"]).content)).pages) > 0
    )
    assert client.get("/api/reports/" + data["txt_report"]).text == data["final_answer"]


def test_slide_payment_example():
    term = "The client must pay each invoice within 45 days of receipt."
    assert payment(term, facts(receipt="2025-01-01", paid="2025-02-16"))[0] == "After deadline"


def test_full_workflow(client):
    payload = dict(
        input_type="contract",
        input_data="Agreement between Buyer and Supplier.\nClause 1: The buyer’s rights expire after six months.\nClause 2: The client must pay each invoice within 45 days of receipt.",
    )
    result = client.post("/api/inspect-contract", json=payload).json()
    assert result["parties"] == "Buyer and Supplier" and result["clauses"] == 2
    assert client.get("/api/sources/1224074").json()["body"].startswith("Every agreement")
    assert client.get("/api/sources/unknown").status_code == 404
    assert client.post("/api/analyze", json=dict(payload, input_data=" ")).status_code == 422


@pytest.mark.parametrize("mode", ["standard", "agentic"])
def test_optional_provider(client, monkeypatch, mode):
    from indian_legal_rag.llm.provider import LLMResponse
    from unittest.mock import Mock

    provider = Mock()
    provider.generate.return_value = LLMResponse(
        content="The State shall not deny to any person equality before the law [SOURCE: 367586].",
        provider="test",
        model="fixture",
    )
    monkeypatch.setattr("indian_legal_rag.llm.provider.get_default_provider", lambda: provider)
    result = client.post(
        "/api/analyze",
        json=dict(
            input_type="question",
            input_data="What does Article 14 say?",
            rag_mode=mode,
            use_provider=True,
        ),
    ).json()
    data = client.get("/api/analyze/" + result["analysis_id"] + "/result").json()
    assert data["status"] == "completed" and provider.generate.called, data["final_answer"]
    assert data["verification_result"]["total_count"] == 1


def test_pilot():
    import json
    from scripts.evaluate_temporal import evaluate

    results = list(evaluate(json.loads(Path("data/legal/evaluation.json").read_text())))
    assert len(results) == 20
    dated = [item for item in results if item["method"] == "dated"]
    assert all(
        t["expected"] == t["predicted"] and t["expected_status"] == t["status"] for t in dated
    )
    assert sum(t["supported"] for t in dated) == 7


def test_scanned_pdf(client):
    import shutil

    if not shutil.which("tesseract"):
        pytest.skip("optional local OCR unavailable")
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (1100, 260), "white")
    draw = ImageDraw.Draw(im)
    draw.text((70, 70), "Contract payment due", font=ImageFont.load_default(size=62), fill="black")
    buf = BytesIO()
    im.save(buf, format="PDF")
    res = client.post("/api/upload-contract", files={"file": ("scan.pdf", buf.getvalue())})
    assert "payment" in res.json()["content"].lower()


def test_model_quotes_cannot_override_source():
    from indian_legal_rag.review import select_passages
    from indian_legal_rag.library import DOCS
    from unittest.mock import Mock
    import json

    provider = Mock()
    quote = DOCS["367586"]["body"]
    provider.generate.return_value.content = json.dumps(
        [
            dict(id="367586", quote=quote),
            dict(id="367586", quote="An unsupported conclusion about this agreement."),
            dict(id="999", quote=quote),
        ]
    )
    assert select_passages(dict(candidates=["367586"], issues=[], text=TERM), provider) == [
        dict(id="367586", quote=quote)
    ]


@pytest.mark.parametrize("scenario", ["ok", "offline", "wrong_id", "retrieval"])
def test_contract_local_generation(client, monkeypatch, scenario):
    import json
    from indian_legal_rag.llm import ollama, provider

    calls = []

    def generate(self, request):
        calls.append(request)
        if scenario == "offline":
            return provider.LLMResponse(
                "", "ollama", "qwen3:4b", success=False, error="Start Ollama"
            )
        notes = {
            key: "Check the scope and deadline in the original clause."
            for key in json.loads(request.prompt)
        }
        if scenario == "wrong_id":
            notes["999"] = "A fabricated reference."
        return provider.LLMResponse(json.dumps(notes), "ollama", "qwen3:4b")

    monkeypatch.setattr(ollama.OllamaProvider, "generate", generate)
    monkeypatch.setattr(
        provider, "get_default_provider", lambda: pytest.fail("unexpected cloud call")
    )
    payload = dict(
        input_type="contract",
        input_data=SAMPLE,
        model_mode="retrieval" if scenario == "retrieval" else "local",
    )
    base = "/api/analyze/" + client.post("/api/analyze", json=payload).json()["analysis_id"]
    data = client.get(base + "/result").json()
    assert data["status"] == "completed" and len(data["findings"]) == 11
    assert len(calls) == int(scenario != "retrieval")
    assert "Contract review for human assessment" in data["final_answer"]
    assert ("AI clause notes" in data["final_answer"]) == (scenario == "ok")
    assert "fabricated" not in data["final_answer"]
    if scenario == "ok":
        assert all(r.get("ai_note") for r in data["findings"])
        pdf = PdfReader(BytesIO(client.get("/api/reports/" + data["pdf_report"]).content))
        assert "AI clause notes" in pdf.pages[0].extract_text()
        assert client.get("/api/reports/" + data["txt_report"]).text == data["final_answer"]


@pytest.mark.parametrize("age", [18, 19, 20, 21])
def test_bus_age_never_delegated_to_model(age, monkeypatch):
    from indian_legal_rag.llm import ollama, provider

    query = f"I am {age} can i drive a heavy vehicle like bus"
    a = main.AnalysisState(
        "test", "question", query, "agentic", model_mode="local", use_provider=True
    )
    main.local_question(a)
    main.verify_local(a)

    def generate(self, request):
        assert (
            "Motor Vehicles Act Section 4"
            in request.metadata["schema"]["properties"]["explanation"]["enum"]
        )
        return provider.LLMResponse(
            '{"explanation":"You are above the age limit."}', "ollama", "qwen3:4b"
        )

    monkeypatch.setattr(ollama.OllamaProvider, "generate", generate)
    main.explain_provisions(a)
    assert "above the age limit" not in a.final_answer
    assert ("below the general minimum" if age < 20 else "meet the general age") in a.final_answer
    assert "effective licence" in a.final_answer


def test_foreign_fragment_review():
    text = """Agreement between you and the Company regarding the subject matter.
13. Arbitration Agreement. Texas law shall apply to gaps.
14. Severability. If a term is unenforceable, other terms remain binding.
EXHIBIT A
1. Services. Provide marketing support.
2. Compensation. Consultant receives $400 per hour."""
    assert not inspect_contract(text)["parties"]
    rows = review(text, Facts())
    assert [r["label"] for r in rows] == [
        "Clause 13",
        "Clause 14",
        "Exhibit A · Clause 1",
        "Exhibit A · Clause 2",
    ]
    assert not any(r["candidates"] for r in rows)
    assert not review(
        "13. Arbitration Agreement. Disputes go to arbitration.", Facts(jurisdiction="Other")
    )[0]["candidates"]


def test_auto_suggestions(client):
    text = """EMPLOYMENT AGREEMENT
This Employment Agreement is executed on 1 January 2025 between
TechVision Solutions Private Limited, Hyderabad, Telangana, India,
and Rahul Sharma, residing in Hyderabad, Telangana, India.
1. This agreement shall be governed by the laws of India.
2. Salary is payable within 90 days."""
    result = client.post(
        "/api/inspect-contract", json=dict(input_type="contract", input_data=text)
    ).json()
    assert result["suggestions"] == dict(
        agreement="2025-01-01",
        parties="TechVision Solutions Private Limited and Rahul Sharma",
        jurisdiction="India",
        guarantee="ordinary",
    )
    assert inspect_contract(SAMPLE)["suggestions"]["agreement"] == "2025-01-01"


def test_distinct_events():
    values = inspect_contract(
        "Bank guarantee signed on 3 May 2023. Invoice received on 4 June 2024. Payment was made on 2024-07-05. Governed by the laws of Texas."
    )["suggestions"]
    assert values == dict(
        parties="",
        agreement="2023-05-03",
        receipt="2024-06-04",
        paid="2024-07-05",
        jurisdiction="Other",
        guarantee="bank",
    )


@pytest.mark.parametrize(
    "text",
    [
        "Signed on 01/02/2024.",
        "Signed on 1 January 2024. Effective date: 1 March 2024.",
        "Invoice received on 3 May 2024. Invoice received on 4 May 2024.",
        "Payment shall be made on 2 January 2025. Invoice must be received on 1 January 2025.",
    ],
)
def test_uncertain_events(text):
    assert not {"paid", "agreement", "receipt", "confirmed"}.intersection(
        inspect_contract(text)["suggestions"]
    )


def test_wrapped_notice_and_employment_sources():
    text = """1. Salary
The employer may withhold salary for 90 days.
2. Employment bond
The employee shall pay a penalty of Rs 500000 for resigning.
3. Non-compete
The employee shall not work for a competitor.
4. General duties
The employee shall perform assigned duties.
5. Confidentiality
The employee shall protect confidential information.
6. Termination
The employer may terminate immediately without notice. The employee must provide
180 days of written notice before resignation.
7. Restriction
The employee shall never sue the employer.
8. Limitation
All rights shall expire after 30 days.
9. Liquidated damages
The employee shall pay liquidated damages for any breach.
10. Indemnity
The employee shall indemnify the employer.
11. Force majeure
Natural disasters may prevent performance.
12. Governing law
The laws of India apply."""
    rows = review(text, facts(agreement="2025-01-01"))
    assert [r["label"] for r in rows] == [f"Clause {i}" for i in range(1, 13)]
    assert "180 days" in rows[5]["text"]
    assert rows[5]["issues"][0]["topic"] == "Notice"
    assert not rows[3]["candidates"]
    assert rows[0]["issues"][0]["topic"] == "Wages"
    assert all(i["topic"] != "Payment" for r in rows for i in r["issues"])
    assert all(r["issues"][0]["version"] for r in rows[6:8])
    assert any("Section 32." in t for t in rows[10]["candidate_titles"].values())


@pytest.mark.parametrize("failure", ["none", "invalid", "offline"])
def test_contract_batches(client, monkeypatch, failure):
    import json
    from indian_legal_rag.llm import ollama, provider

    calls = []

    def generate(self, request):
        keys = list(json.loads(request.prompt))
        calls.append(keys)
        if len(calls) == 2 and failure == "offline":
            return provider.LLMResponse("", "ollama", "qwen3:4b", success=False, error="offline")
        notes = {k: f"Review the duty in clause {k}." for k in keys}
        if len(calls) == 2 and failure == "invalid":
            notes = {"1": "This is the wrong batch."}
        return provider.LLMResponse(json.dumps(notes), "ollama", "qwen3:4b", tokens_used=10)

    monkeypatch.setattr(ollama.OllamaProvider, "generate", generate)
    text = "\n".join(f"{i}. Supplier shall deliver product {i}." for i in range(1, 26))
    result = client.post(
        "/api/analyze", json=dict(input_type="contract", input_data=text, model_mode="local")
    )
    data = client.get("/api/analyze/" + result.json()["analysis_id"] + "/result").json()
    assert data["status"] == "completed" and len(data["findings"]) == 25
    assert list(map(len, calls)) == ([12, 12] if failure == "offline" else [12, 12, 1])
    assert data["token_usage"]["total"] == (10 if failure == "offline" else 30)
    assert data["stage_status"]["LLM_GENERATION"] == (
        "completed" if failure == "none" else "fallback"
    )
    assert (
        sum("ai_note" in row for row in data["findings"])
        == {"none": 25, "invalid": 13, "offline": 12}[failure]
    )
    assert ("Review the duty in clause 25." in data["final_answer"]) == (failure != "offline")
    assert "wrong batch" not in data["final_answer"]
