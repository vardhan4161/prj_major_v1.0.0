import json

import httpx
import pytest
from fastapi import BackgroundTasks

from api import main
from indian_legal_rag.llm import ollama, provider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,scenario",
    [
        ("local", "ready"),
        ("local", "offline"),
        ("local", "remote"),
        ("local", "timeout"),
        ("retrieval", "ready"),
    ],
)
async def test_local_flow(monkeypatch, mode, scenario):
    calls = []

    def handle(req):
        assert req.url.host == "127.0.0.1"
        calls.append(req.url.path)
        if scenario == "offline":
            raise httpx.ConnectError("offline")
        if req.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        dict(name="qwen3:4b", remote_host="cloud" if scenario == "remote" else "")
                    ]
                },
            )
        body = json.loads(req.content)
        assert body["think"] is False and body["model"] == "qwen3:4b"
        if scenario == "timeout":
            raise httpx.ReadTimeout("timeout")
        sources = json.loads(body["messages"][-1]["content"])["sources"]
        assert sources["Motor Vehicles Act Section 4"]["text"]
        assert body["format"]["required"] == ["explanation"]
        answer = json.dumps(
            {
                "explanation": "At 18 you meet the age requirement for a private car, but need a valid licence."
            }
        )
        return httpx.Response(
            200, json=dict(done=True, done_reason="stop", message=dict(content=answer))
        )

    monkeypatch.setattr(
        ollama,
        "client",
        lambda: httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handle)
        ),
    )
    monkeypatch.setattr(
        provider, "get_default_provider", lambda: pytest.fail("unexpected cloud call")
    )
    monkeypatch.setattr(main, "save_review", lambda a: None)
    tasks = BackgroundTasks()
    result = await main.start_analysis(
        main.AnalyzeRequest(
            input_type="question",
            input_data="i am 18 can i drive a car",
            model_mode=mode,
            use_provider=True,
        ),
        tasks,
    )
    await tasks()
    state = main.analyses.pop(result.analysis_id)
    assert state.status == "completed" and "Motor Vehicles Act Section 4" in state.final_answer
    assert bool(state.generation.get("used")) == (mode == "local" and scenario == "ready")
    assert bool(calls) == (mode == "local")
    assert ("/api/chat" in calls) == (mode == "local" and scenario in ("ready", "timeout"))


@pytest.mark.parametrize("scenario", ["ok", "timeout", "missing"])
def test_rights_local(monkeypatch, scenario):
    def handle(req):
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}]})
        body = json.loads(req.content)
        assert body["options"]["num_ctx"] == 2048
        assert body["options"]["num_predict"] <= 384
        sources = json.loads(body["messages"][-1]["content"])
        assert len(sources) == 6 and list(sources) == body["format"]["required"]
        if scenario == "timeout":
            raise httpx.ReadTimeout("private")
        values = {n: g[-1] for n, g in zip(sources, main.rights.GROUPS)}
        values["14"] = "Two residents ask the city to apply the same permit rules equally."
        values["25"] = "A family gathers peacefully at a temple for a religious festival."
        if scenario == "missing":
            del values["32"]
        return httpx.Response(200, json=dict(done=True, message=dict(content=json.dumps(values))))

    monkeypatch.setattr(
        ollama,
        "client",
        lambda: httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handle)
        ),
    )
    state = main.AnalysisState(
        "demo",
        "question",
        "What are fundamental rights?",
        "agentic",
        model_mode="local",
        use_provider=True,
    )
    main.rights.collect(state)
    original = state.final_answer
    status = main.generate_examples(state)
    if scenario == "ok":
        assert state.generation.get("used"), status
    else:
        assert state.final_answer == original and "retained" in status
        if scenario == "timeout":
            assert "timed out" in status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question,count,mode",
    [
        ("IPC Section 302", 1, "local"),
        ("Compare IPC Section 302 with its corresponding BNS provision", 2, "local"),
        ("Compare BNS 103 with its IPC equivalent", 2, "local"),
        ("IPC Section 302", 1, "retrieval"),
        ("Article 19(1)(a)", 1, "local"),
    ],
)
async def test_local_statutory_explanation(monkeypatch, question, count, mode):
    calls = []

    def generate(self, request):
        calls.append(json.loads(request.prompt)["sources"])
        return provider.LLMResponse(
            json.dumps({"explanation": "A separate model explanation for testing."}),
            "ollama",
            "qwen3:4b",
        )

    monkeypatch.setattr(ollama.OllamaProvider, "generate", generate)
    monkeypatch.setattr(provider, "get_default_provider", lambda: pytest.fail("cloud"))
    monkeypatch.setattr(main, "save_review", lambda a: None)
    tasks = BackgroundTasks()
    response = await main.start_analysis(
        main.AnalyzeRequest(input_type="question", input_data=question, model_mode=mode), tasks
    )
    await tasks()
    state = main.analyses.pop(response.analysis_id)
    assert state.status == "completed"
    assert state.verification_result["verified_count"] == count
    assert ("AI explanation" in state.final_answer) == (mode == "local")
    assert len(calls) == int(mode == "local")
    if count == 2:
        assert len(calls[0]) == 2 and "IPC Section 302" in calls[0]
        assert "103(1)" in state.final_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
async def test_free_text_explanation(monkeypatch, valid):
    question = "Can a child work in a factory?"
    calls = []

    def generate(self, request):
        payload = json.loads(request.prompt)
        calls.append(payload)
        assert payload["question"] == question
        assert request.max_tokens <= 384
        content = (
            {"explanation": "Article 24 prohibits factory employment of children under fourteen."}
            if valid
            else {"quote": "unmatched"}
        )
        return provider.LLMResponse(json.dumps(content), "ollama", "qwen3:4b")

    monkeypatch.setattr(ollama.OllamaProvider, "generate", generate)
    monkeypatch.setattr(provider, "get_default_provider", lambda: pytest.fail("cloud call"))
    monkeypatch.setattr(main, "save_review", lambda a: None)
    tasks = BackgroundTasks()
    response = await main.start_analysis(
        main.AnalyzeRequest(input_type="question", input_data=question, model_mode="local"), tasks
    )
    await tasks()
    result = await main.get_result(response.analysis_id)
    assert result["stage_status"]["LLM_GENERATION"] == ("completed" if valid else "fallback")
    state = main.analyses.pop(response.analysis_id)
    assert state.status == "completed"
    assert len(calls) == 1 and len(calls[0]["sources"]) == 3
    assert "Article 24" in calls[0]["sources"]
    assert "Article 24" in state.final_answer and "coi-24" not in state.final_answer
    assert ("AI explanation" in state.final_answer) == valid
    assert bool(state.generation.get("used")) == valid
    assert any(
        e.status == (main.EventStatus.COMPLETED if valid else main.EventStatus.FALLBACK)
        for e in state.events
        if e.stage == "LLM_GENERATION"
    )
