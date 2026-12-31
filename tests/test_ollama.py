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
        quote = json.dumps({"id": "mva-4", "quote": sources["mva-4"][:80]})
        return httpx.Response(
            200, json=dict(done=True, done_reason="stop", message=dict(content=quote))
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
    assert state.status == "completed" and "mva-4" in state.final_answer
    assert bool(state.generation.get("used")) == (mode == "local" and scenario == "ready")
    assert bool(calls) == (mode == "local")
    assert ("/api/chat" in calls) == (mode == "local" and scenario in ("ready", "timeout"))
