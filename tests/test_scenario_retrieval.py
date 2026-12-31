from types import SimpleNamespace

import pytest

from api.main import local_question
from indian_legal_rag.library import theft_references
from indian_legal_rag.review import review


@pytest.mark.parametrize(
    "query, expected",
    [
        (
            "Someone stole my mobile phone without my permission. Which IPC sections are applicable?",
            ["ipc-378", "ipc-379"],
        ),
        ("My bicycle was stolen", ["ipc-378", "ipc-379"]),
        ("A stranger took my wallet without my consent", ["ipc-378", "ipc-379"]),
        ("What is punishment for theft?", ["ipc-379", "ipc-378"]),
        ("IPC 380 theft", ["ipc-380"]),
        ("BNS theft", ["bns-303"]),
    ],
)
def test_local_answer(query, expected):
    answer = SimpleNamespace(input_data=query, retrieved_evidence=[], rag_mode="agentic")
    local_question(answer)
    assert [item["source_id"] for item in answer.retrieved_evidence] == expected
    assert all(item["provision"] in answer.final_answer for item in answer.retrieved_evidence)
    assert all(f"[{sid}]" not in answer.final_answer for sid in expected)


@pytest.mark.parametrize("query", ["identity theft", "receiving stolen goods", "theft by servant"])
def test_distinct_topics(query):
    assert not theft_references(query)


@pytest.mark.parametrize(
    "clause",
    [
        "The employee shall not work for any competing company anywhere in India for five years after termination of employment.",
        "After leaving, the manager must not join a competitor.",
        "The consultant is prohibited from providing services to a rival firm.",
        "Staff may not accept employment with a competing business.",
    ],
)
def test_trade_restrictions(clause):
    row = review(clause, {})[0]
    assert "Section 27." in row["candidate_titles"][row["candidates"][0]]
    assert any(
        i["topic"] == "Trade restrictions" and i["status"] == "Review" for i in row["issues"]
    )


def test_permitted_employment():
    row = review("The employee may work for any competing company after leaving.", {})[0]
    assert all(i["topic"] != "Trade restrictions" for i in row["issues"])
