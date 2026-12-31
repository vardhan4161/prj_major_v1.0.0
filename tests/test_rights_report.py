import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from api import main
from indian_legal_rag import rights
from indian_legal_rag.citations import BOOKS
from indian_legal_rag.agent.evidence_policy import (
    EvidencePolicy,
    CitationStatus,
    extract_citations_from_answer,
)
from indian_legal_rag.llm.provider import LLMResponse
from indian_legal_rag.tools import LegalTools

QUESTION = "Explain the fundamental rights guaranteed under the Indian Constitution with relevant articles and real-life examples."


@pytest.mark.parametrize("label", list("abcdeg"))
def test_report_pinpoints(label):
    source = BOOKS["COI"]["19"]
    text = " ".join(source["body"].split())
    start, end = source["parts"]["1." + label][0]
    citation = extract_citations_from_answer(
        f"Earlier claim [SOURCE: 367586]\n- Freedom [SOURCE: 1218090: clause (1)({label})]"
    )[1]
    assert citation["claim"] == "Freedom" and citation["source_id"] == "1218090"
    policy = EvidencePolicy(legal_tools=LegalTools(), verification_backend="jaccard")
    policy._assess_semantic_support = Mock(return_value=(0.7, {}))
    policy._verify_single_citation(citation)
    assert policy._assess_semantic_support.call_args.args[1] == text[start:end]
    bad = policy._verify_single_citation(dict(citation, pinpoint="1.z"))
    assert bad.status == CitationStatus.SOURCE_NOT_FOUND
    fake = policy._verify_single_citation(
        dict(citation, quoted_text="This invented quotation is absent.")
    )
    assert fake.status == CitationStatus.CONTENT_MISMATCH


@pytest.mark.parametrize("mode", ["local", "length", "malformed", "valid"])
def test_overview_flow(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(main.get_settings().llm, "max_tokens", 4096)
    provider = Mock()
    examples = []
    for _, numbers, _, example in rights.GROUPS:
        n = numbers.split()[0]
        examples.append(
            dict(
                article=n,
                quote=" ".join(BOOKS["COI"][n]["body"].split())[:70],
                example="A hypothetical dispute arises over this protection.",
            )
        )
    provider.generate.return_value = LLMResponse(
        json.dumps(examples) if mode == "valid" else "unfinished answer and no person attending",
        "test",
        "sample-model",
        tokens_used=510,
        metadata={"finish_reason": "length" if mode == "length" else "stop"},
    )
    monkeypatch.setattr("indian_legal_rag.llm.provider.get_default_provider", lambda: provider)
    with TestClient(main.app) as c:
        aid = c.post(
            "/api/analyze",
            json=dict(input_type="question", input_data=QUESTION, use_provider=mode != "local"),
        ).json()["analysis_id"]
        data = c.get("/api/analyze/" + aid + "/result").json()
        assert data["status"] == "completed", data["error"]
        answer = data["final_answer"]
        assert all(rights.heading(i) in answer for i in range(6))
        assert answer.count("Example —") == 6
        assert "unfinished answer" not in answer
        assert {ev["article"] for ev in data["retrieved_evidence"]} == {
            *map(str, range(14, 31)),
            "21A",
            "32",
        }
        assert data["verification_result"]["verified_count"] == 19
        pdf = PdfReader(tmp_path / data["pdf_report"])
        text = " ".join(page.extract_text() for page in pdf.pages)
        assert "##" not in text and "**" not in text and "Article 32" in text
        assert "Fundamental duties" not in text
        if mode != "local":
            assert provider.generate.call_args.args[0].max_tokens == 4096
            assert "sample-model" in text and "510 tokens" in text
            assert ("hypothetical dispute" in answer) == (mode == "valid")
            if mode == "length":
                assert "Output limit" in text
        else:
            assert not provider.generate.called and len(pdf.pages) == 3
        main.analyses.pop(aid)


def test_specific_question_not_overridden():
    assert not rights.overview("Explain fundamental rights under Article 19(1)(a)")
    assert not rights.overview("Compare fundamental rights and duties")


def test_general_cutoff():
    provider = Mock()
    provider.generate.return_value = LLMResponse(
        "cut off", "test", "model", metadata={"finish_reason": "length"}
    )
    analysis = main.AnalysisState("test", "question", "Explain equality", "standard")
    with pytest.raises(RuntimeError, match="output limit"):
        main.ProgressProvider(provider, analysis).generate(Mock(max_tokens=123))


def test_scope_rejects_irrelevant_case():
    from indian_legal_rag.library import library

    assert not rights.overview("What fundamental rights protect free speech?")
    assert not library().search(QUESTION, cases=True)
    assert library().search("IndusInd Bank guarantee", cases=True)
