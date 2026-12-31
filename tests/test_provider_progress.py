import asyncio
import json
import threading
from unittest.mock import Mock

import pytest
from fastapi import BackgroundTasks

from api import main
from indian_legal_rag.llm.provider import LLMResponse


@pytest.mark.asyncio
async def test_live_progress_during_provider_wait(monkeypatch, tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def delayed(request):
        entered.set()
        release.wait(5)
        return LLMResponse(
            "", "nvidia", "fixture", success=False, error="Request timed out. private-detail"
        )

    provider = Mock()
    provider.generate.side_effect = delayed
    monkeypatch.setattr("indian_legal_rag.llm.provider.get_default_provider", lambda: provider)
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    tasks = BackgroundTasks()
    request = main.AnalyzeRequest(
        input_type="question",
        input_data="What does Article 14 say?",
        rag_mode="agentic",
        use_provider=True,
    )
    aid = (await main.start_analysis(request, tasks)).analysis_id
    worker = asyncio.create_task(tasks())
    try:
        assert await asyncio.to_thread(entered.wait, 30)
        assert not worker.done()
        assert (await main.health_check())["status"] == "healthy"
        assert (await main.get_result(aid))["status"] == "running"
        stream = (await main.get_events(aid)).body_iterator
        async for event in stream:
            data = json.loads(event["data"])
            if data["stage"] == "LLM_GENERATION":
                assert data["status"] == "running"
                break
        else:
            pytest.fail("No live generation event")
        await stream.aclose()
    finally:
        release.set()
        await worker
    result = await main.get_result(aid)
    assert result["status"] == "failed"
    assert "timed out" in result["error"]
    assert "private-detail" not in str(result)
    main.analyses.pop(aid)
