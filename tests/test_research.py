import pytest
from indian_legal_rag.assessment import assess
from indian_legal_rag.citations import BOOKS, lookup
from indian_legal_rag.crosswalk import LINKS, related
from indian_legal_rag.planner import research
from indian_legal_rag.screening import screen


@pytest.mark.parametrize("code", ["IPA", "TPA", "COW", "ACA"])
def test_all_new_headings(code):
    for n, d in BOOKS[code].items():
        hits, _ = lookup(f"{code} {n}")
        assert hits and hits[0].source["id"] == d["id"], (code, n)


def test_links():
    assert any(t == "BNS 318" for t, _ in related("ipc-420", "Compare with BNS"))
    assert not related("ipc-420", "IPC 420")
    for sid, links in LINKS.items():
        for ref, _ in links:
            code, n = ref.split()
            assert any(
                x.lower().replace(" ", "-") == sid.lower() for x, _ in LINKS[BOOKS[code][n]["id"]]
            )


def test_conflict():
    rows = [
        dict(label=str(i), text=f"{who} must give {term} notice.", issues=[])
        for i, (who, term) in enumerate(
            [("Employee", "2 weeks"), ("Employee", "14 days"), ("Employer", "30 days")]
        )
    ]
    assert not assess("Employment contract", rows)["conflicts"]
    rows[1]["text"] = "Employee shall give 45 days notice."
    a = assess("Employment contract", rows)
    assert len(a["conflicts"]) == 1 and a["counts"]["High"] == 2 and rows[0]["actions"]
    assert "Leave" in a["missing"]
    assert "Deposit" in assess("Rental agreement", [])["missing"]


@pytest.mark.parametrize(
    "answer",
    [
        "Section 4 prohibits it.",
        'It says "this is entirely invented".',
        "It costs 5 rupees.",
        "At 17 you are above 18.",
    ],
)
def test_withheld(answer):
    ev = [dict(provision="Section 3", snippet="Minimum age eighteen.")]
    assert screen(answer, "I am 17", ev)[0]["reasons"]
    assert not screen("At 17 you are below 18.", "I am 17", ev)[0]["reasons"]


def test_planning():
    hits, trace = research("What happens on force majeure?", True)
    assert {"32", "56"} <= {d["number"] for d, _, _ in hits if d["code"] == "ICA"}
    assert trace[0]["tool"] == "Local search"
    assert len(research("What happens on force majeure?", False)[1]) == 1


def test_contract_report(tmp_path, monkeypatch):
    from api import main

    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    a = main.AnalysisState(
        "sample",
        "contract",
        "RENTAL AGREEMENT\n1. Monthly rent is INR 10000.\n2. Monthly rent is INR 15000.",
        "agentic",
        model_mode="retrieval",
    )
    main.contract_review(a)
    assert a.assessment["conflicts"]
    main.save_review(a)
    assert "Possible conflict" in next(tmp_path.glob("*.txt")).read_text(encoding="utf8")


def test_blind_export(tmp_path, monkeypatch):
    import csv, sys
    from pathlib import Path
    from indian_legal_rag.llm import ollama
    from indian_legal_rag.llm.provider import LLMResponse

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import research_pilot

    monkeypatch.setattr(ollama, "readiness", lambda: {"available": True})
    monkeypatch.setattr(
        ollama.OllamaProvider,
        "generate",
        lambda self, req: LLMResponse('{"answer":"sample"}', "test", "test"),
    )
    monkeypatch.setattr(sys, "argv", ["pilot", "--ollama", "--out", str(tmp_path)])
    research_pilot.main()
    ratings = list(
        csv.DictReader((tmp_path / "ratings.csv").read_text(encoding="utf8").splitlines())
    )
    assert len({r["code"] for r in ratings}) == 72
    assert all("mode" not in r and r["answer"] == "sample" for r in ratings)


def test_employment_restrictions_and_pay_period():
    from api import main

    text = """EMPLOYMENT AGREEMENT
1. Monthly salary is INR 50,000.
2. The employee shall never work for a competitor after resignation.
3. The employee shall have no right to initiate legal proceedings against the employer.
4. The employee may work for a competitor after resignation."""
    a = main.AnalysisState(
        "sample",
        "contract",
        text,
        "agentic",
        model_mode="retrieval",
        facts=main.Facts(
            agreement="2025-01-01",
            jurisdiction="India",
            parties="Employer and Employee",
            confirmed=True,
        ),
    )
    main.contract_review(a)
    assert "seventh day of the succeeding month" in a.final_answer
    assert "Trade restrictions" in [i["topic"] for i in a.findings[1]["issues"]]
    assert a.findings[1]["priority"] == "High"
    assert any(i["status"] == "Potential conflict" for i in a.findings[2]["issues"])
    assert all(i["topic"] != "Trade restrictions" for i in a.findings[3]["issues"])


def test_labelled_employment_preamble():
    from indian_legal_rag.review import inspect_contract
    text = "Agreement Date: 01 January 2025\r\nEmployer: TechVision Solutions Private Limited\r\nEmployee: Rahul Sharma\r\nGoverning Law: India\r\nEMPLOYMENT AGREEMENT"
    facts = inspect_contract(text)
    assert facts["parties"] == "TechVision Solutions Private Limited and Rahul Sharma"
    assert not inspect_contract(text.replace("Rahul Sharma", ""))["parties"]
