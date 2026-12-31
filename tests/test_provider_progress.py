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


@pytest.mark.asyncio
async def test_next_question_while_optional_excerpt_is_pending(monkeypatch, tmp_path):
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_quote(request):
        entered.set()
        release.wait(10)
        finished.set()
        return LLMResponse('{"id":"mva-4","quote":"eighteen years"}', "test", "late")

    provider = Mock()
    provider.generate.side_effect = slow_quote
    monkeypatch.setattr("indian_legal_rag.llm.provider.get_default_provider", lambda: provider)
    monkeypatch.setattr(main, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(main, "EXCERPT_SECONDS", 1)
    first = BackgroundTasks()
    req = main.AnalyzeRequest(
        input_type="question", input_data="I am 18 can I drive a car?", use_provider=True
    )
    aid = (await main.start_analysis(req, first)).analysis_id
    worker = asyncio.create_task(first())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        result = await main.get_result(aid)
        assert result["status"] == "running"
        assert "meet that age requirement" in result["preview"]["answer"]
        assert main.analyses[aid].events[-1].metadata["preview"] == result["preview"]
        second = BackgroundTasks()
        bid = (
            await main.start_analysis(
                main.AnalyzeRequest(input_type="question", input_data="Article 14"), second
            )
        ).analysis_id
        await second()
        assert "equality before" in (await main.get_result(bid))["final_answer"].lower()
        await asyncio.wait_for(worker, 4)
        complete = await main.get_result(aid)
        assert complete["status"] == "completed"
        assert "timed out" in complete["generation"]["status"]
        stages = [e.status for e in main.analyses[aid].events if e.stage == "LLM_GENERATION"]
        assert stages == ["running","fallback"]
        assert (tmp_path / complete["pdf_report"]).exists()
        assert complete["final_answer"] == result["preview"]["answer"]
    finally:
        release.set()
        await worker
    assert await asyncio.to_thread(finished.wait, 2)
    assert (await main.get_result(aid))["final_answer"] == complete["final_answer"]
    main.analyses.pop(aid)
    main.analyses.pop(bid)
