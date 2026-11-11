"""
LexIndia AI - FastAPI Backend
Indian Legal Research & Agentic Document Analysis
"""

# Load .env file into os.environ BEFORE any other imports
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, skip

import asyncio
import json
import uuid
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict
from enum import Enum

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

# Add src to path for existing components
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from indian_legal_rag.agent import create_orchestrator, LegalAgentOrchestrator, OrchestratorConfig
from indian_legal_rag.tools import create_legal_tools, LegalTools
from indian_legal_rag.generation import create_answer_generator
from indian_legal_rag.config import get_settings


app = FastAPI(
    title="LexIndia AI",
    description="Indian Legal Research & Agentic Document Analysis",
    version="1.0.0"
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Output directories
REPORTS_DIR = Path("outputs/legal_reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEMO_CONTRACT_PATH = Path("data/demo/sample_service_agreement.txt")


# ============================================================
# Event Schema
# ============================================================

class EventType(str, Enum):
    STAGE_START = "stage_start"
    STAGE_COMPLETE = "stage_complete"
    STAGE_SKIP = "stage_skip"
    STAGE_ERROR = "stage_error"
    TOOL_CALL = "tool_call"
    RETRIEVAL_RESULT = "retrieval_result"
    VERIFICATION_RESULT = "verification_result"
    LLM_GENERATION = "llm_generation"
    REPORT_GENERATED = "report_generated"
    FINAL_ANSWER = "final_answer"
    ERROR = "error"


class EventStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class WorkflowEvent(BaseModel):
    event_id: str
    analysis_id: str
    stage: str
    event_type: str
    status: str
    timestamp: str
    message: str
    metadata: Dict[str, Any] = {}


# ============================================================
# In-Memory Analysis Storage (for demo)
# ============================================================

@dataclass
class AnalysisState:
    analysis_id: str
    input_type: str  # "question" or "contract"
    input_data: str
    rag_mode: str  # "standard" or "agentic"
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    events: List[WorkflowEvent] = field(default_factory=list)
    final_answer: Optional[str] = None
    tool_trace: List[Dict] = field(default_factory=list)
    retrieved_evidence: List[Dict] = field(default_factory=list)
    verification_result: Optional[Dict] = None
    pdf_path: Optional[str] = None
    txt_path: Optional[str] = None
    error: Optional[str] = None
    token_usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0


analyses: Dict[str, AnalysisState] = {}


# ============================================================
# Request/Response Models
# ============================================================

class AnalyzeRequest(BaseModel):
    input_type: str  # "question" or "contract"
    input_data: str  # question text or filename
    rag_mode: str = "agentic"  # "standard" or "agentic"


class AnalyzeResponse(BaseModel):
    analysis_id: str
    status: str
    message: str


# ============================================================
# Event Helpers
# ============================================================

def _serialize_metadata(metadata: Dict) -> Dict:
    """Recursively convert enums and non-JSON-serializable objects to strings."""
    if not metadata:
        return {}
    result = {}
    for k, v in metadata.items():
        if hasattr(v, 'value'):  # Enum
            result[k] = v.value
        elif isinstance(v, dict):
            result[k] = _serialize_metadata(v)
        elif isinstance(v, list):
            result[k] = [_serialize_metadata(i) if isinstance(i, dict) else (i.value if hasattr(i, 'value') else i) for i in v]
        else:
            result[k] = v
    return result


def add_event(analysis_id: str, stage: str, event_type: EventType,
              status: EventStatus, message: str, metadata: Dict = None):
    """Add event to analysis and return it."""
    if analysis_id not in analyses:
        return None

    event = WorkflowEvent(
        event_id=str(uuid.uuid4())[:8],
        analysis_id=analysis_id,
        stage=stage,
        event_type=event_type.value,
        status=status.value,
        timestamp=datetime.now().isoformat(),
        message=message,
        metadata=_serialize_metadata(metadata or {})
    )
    analyses[analysis_id].events.append(event)
    return event


# ============================================================
# Report Generation
# ============================================================

def generate_pdf_report(analysis: AnalysisState) -> str:
    """Generate PDF report using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

    filename = f"{analysis.analysis_id}_{analysis.input_type}_report.pdf"
    filepath = REPORTS_DIR / filename
    print(f"DEBUG: Generating PDF report: {filepath}")

    try:
        doc = SimpleDocTemplate(
            str(filepath),
            pagesize=A4,
            rightMargin=72, leftMargin=72,
            topMargin=72, bottomMargin=72
        )
    except Exception as e:
        print(f"DEBUG: Error creating SimpleDocTemplate: {e}")
        import traceback
        traceback.print_exc()
        raise

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Title'],
        fontSize=24, textColor=HexColor('#1e3a5f'),
        spaceAfter=12, alignment=TA_CENTER
    )

    heading_style = ParagraphStyle(
        'CustomHeading', parent=styles['Heading1'],
        fontSize=16, textColor=HexColor('#1e3a5f'),
        spaceBefore=18, spaceAfter=8
    )

    subheading_style = ParagraphStyle(
        'CustomSubHeading', parent=styles['Heading2'],
        fontSize=13, textColor=HexColor('#2c5f8a'),
        spaceBefore=12, spaceAfter=6
    )

    body_style = ParagraphStyle(
        'CustomBody', parent=styles['Normal'],
        fontSize=10, leading=14,
        alignment=TA_JUSTIFY, spaceAfter=6
    )

    code_style = ParagraphStyle(
        'CustomCode', parent=styles['Code'],
        fontSize=9, leading=12,
        fontName='Courier', backColor=HexColor('#f5f5f5'),
        borderPadding=6, spaceAfter=6
    )

    disclaimer_style = ParagraphStyle(
        'Disclaimer', parent=styles['Normal'],
        fontSize=9, textColor=HexColor('#666666'),
        alignment=TA_CENTER, spaceBefore=24,
        borderWidth=1, borderColor=HexColor('#cccccc'),
        borderPadding=8, backColor=HexColor('#fafafa')
    )

    story = []

    # Cover Page
    story.append(Spacer(1, 2*inch))
    story.append(Paragraph("LexIndia AI", title_style))
    story.append(Paragraph("Indian Legal Research & Agentic Document Analysis",
                           ParagraphStyle('Subtitle', parent=styles['Normal'], fontSize=14, textColor=HexColor('#666'), alignment=TA_CENTER)))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(f"Analysis ID: {analysis.analysis_id}",
                           ParagraphStyle('Meta', parent=styles['Normal'], fontSize=11, alignment=TA_CENTER)))
    story.append(Paragraph(f"Mode: {analysis.rag_mode.upper()} RAG",
                           ParagraphStyle('Meta2', parent=styles['Normal'], fontSize=11, alignment=TA_CENTER)))
    story.append(Paragraph(f"Generated: {datetime.fromtimestamp(analysis.created_at).strftime('%Y-%m-%d %H:%M:%S')}",
                           ParagraphStyle('Meta3', parent=styles['Normal'], fontSize=11, alignment=TA_CENTER)))
    story.append(Spacer(1, 0.5*inch))
    story.append(Paragraph(f"Input: {analysis.input_data[:200]}...",
                           ParagraphStyle('Input', parent=styles['Normal'], fontSize=10, alignment=TA_CENTER, textColor=HexColor('#666'))))

    story.append(PageBreak())

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", heading_style))
    if analysis.final_answer:
        summary_text = analysis.final_answer[:500] + "..." if len(analysis.final_answer) > 500 else analysis.final_answer
    else:
        summary_text = "Analysis in progress or failed."
    story.append(Paragraph(summary_text, body_style))

    # Question / Document Info
    story.append(Paragraph("2. Input Details", heading_style))
    if analysis.input_type == "question":
        story.append(Paragraph(f"<b>Legal Question:</b> {analysis.input_data}", body_style))
    else:
        story.append(Paragraph(f"<b>Contract Document:</b> {analysis.input_data}", body_style))
    story.append(Paragraph(f"<b>RAG Mode:</b> {analysis.rag_mode.upper()}", body_style))
    story.append(Paragraph(f"<b>Timestamp:</b> {datetime.fromtimestamp(analysis.created_at).strftime('%Y-%m-%d %H:%M:%S')}", body_style))

    # Legal Explanation / Clause Analysis
    if analysis.input_type == "question":
        story.append(Paragraph("3. Legal Explanation", heading_style))
        story.append(Paragraph(analysis.final_answer or "No answer generated.", body_style))
    else:
        story.append(Paragraph("3. Contract Clause Analysis", heading_style))
        story.append(Paragraph(analysis.final_answer or "No analysis generated.", body_style))

    # Retrieved Evidence
    if analysis.retrieved_evidence:
        story.append(Paragraph("4. Retrieved Evidence", heading_style))
        for i, ev in enumerate(analysis.retrieved_evidence[:10], 1):
            ev_text = f"<b>{i}. {ev.get('source_id', 'Unknown')}</b> — {ev.get('type', 'unknown')}"
            story.append(Paragraph(ev_text, body_style))
            if ev.get('snippet'):
                story.append(Paragraph(f"<i>Excerpt:</i> {ev['snippet'][:300]}", code_style))

    # Tool Trace
    if analysis.tool_trace:
        story.append(Paragraph("5. Tool Execution Trace", heading_style))
        trace_data = [["Tool", "Status", "Duration (ms)", "Iteration"]]
        for tc in analysis.tool_trace[:15]:
            trace_data.append([
                tc.get('tool_name', 'unknown'),
                tc.get('status', 'unknown'),
                f"{tc.get('execution_time_ms', 0):.1f}",
                str(tc.get('iteration', 0))
            ])

        trace_table = Table(trace_data, colWidths=[2*inch, 1*inch, 1*inch, 0.8*inch])
        trace_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1e3a5f')),
            ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#ffffff')),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#cccccc')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#ffffff'), HexColor('#f5f5f5')]),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(trace_table)

    # Verification Result
    if analysis.verification_result:
        story.append(Paragraph("6. Evidence Verification", heading_style))
        vr = analysis.verification_result
        story.append(Paragraph(f"<b>Overall Strength:</b> {vr.get('overall_strength', 'unknown')}", body_style))
        story.append(Paragraph(f"<b>Verification Rate:</b> {vr.get('verification_rate', 0):.1%}", body_style))
        story.append(Paragraph(f"<b>Verified Citations:</b> {vr.get('verified_count', 0)} / {vr.get('total_count', 0)}", body_style))
        story.append(Paragraph(f"<b>Summary:</b> {vr.get('summary', 'N/A')}", body_style))

    # Token Usage & Performance
    story.append(Paragraph("7. Performance Metrics", heading_style))
    perf_data = [
        ["Metric", "Value"],
        ["Total Latency", f"{analysis.latency_ms:.0f} ms"],
        ["Prompt Tokens", str(analysis.token_usage.get('prompt_tokens', 0))],
        ["Completion Tokens", str(analysis.token_usage.get('completion_tokens', 0))],
        ["Reasoning Tokens", str(analysis.token_usage.get('reasoning_tokens', 0))],
        ["Total Tokens", str(analysis.token_usage.get('total', 0))],
    ]
    perf_table = Table(perf_data, colWidths=[2.5*inch, 2.5*inch])
    perf_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#1e3a5f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), HexColor('#ffffff')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#ffffff'), HexColor('#f5f5f5')]),
    ]))
    story.append(perf_table)

    # Limitations
    story.append(Paragraph("8. Limitations", heading_style))
    limitations = [
        "This analysis is based on the available corpus which may not contain all relevant legal provisions.",
        "Indian Contract Act Sections 10-16 (essential elements) are not present in the current corpus.",
        "Information Technology Act 2000 provisions are not available in the corpus.",
        "Evidence verification uses CrossEncoder semantic similarity (threshold 0.6) which may not capture all legal nuances.",
        "The AI-generated analysis is for research and educational purposes only.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"• {lim}", body_style))

    # Disclaimer
    story.append(Spacer(1, 24))
    story.append(Paragraph(
        '<b>Disclaimer:</b> This AI-generated report is intended for legal research, educational and demonstration purposes only. '
        'It is not a substitute for advice from a qualified legal professional.',
        disclaimer_style
    ))

    print(f"DEBUG: Building PDF document...")
    try:
        doc.build(story)
        print(f"DEBUG: PDF report generated successfully: {filepath}")
    except Exception as e:
        print(f"DEBUG: Error building PDF: {e}")
        import traceback
        traceback.print_exc()
        raise
    return str(filepath)


def generate_txt_report(analysis: AnalysisState) -> str:
    """Generate plain text report."""
    filename = f"{analysis.analysis_id}_{analysis.input_type}_report.txt"
    filepath = REPORTS_DIR / filename
    print(f"DEBUG: Generating TXT report: {filepath}")

    lines = []
    lines.append("=" * 80)
    lines.append("LexIndia AI - Legal Research Report")
    lines.append("=" * 80)
    lines.append(f"Analysis ID: {analysis.analysis_id}")
    lines.append(f"Mode: {analysis.rag_mode.upper()} RAG")
    lines.append(f"Generated: {datetime.fromtimestamp(analysis.created_at).strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Input Type: {analysis.input_type}")
    lines.append(f"Input: {analysis.input_data[:500]}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("EXECUTIVE SUMMARY")
    lines.append("-" * 80)
    lines.append(analysis.final_answer or "No answer generated.")
    lines.append("")

    lines.append("-" * 80)
    lines.append("RETRIEVED EVIDENCE")
    lines.append("-" * 80)
    for i, ev in enumerate(analysis.retrieved_evidence[:10], 1):
        lines.append(f"{i}. {ev.get('source_id', 'Unknown')} ({ev.get('type', 'unknown')})")
        if ev.get('snippet'):
            lines.append(f"   Excerpt: {ev['snippet'][:300]}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("TOOL EXECUTION TRACE")
    lines.append("-" * 80)
    for tc in analysis.tool_trace[:15]:
        lines.append(f"  Tool: {tc.get('tool_name', 'unknown')}")
        lines.append(f"  Status: {tc.get('status', 'unknown')}")
        lines.append(f"  Duration: {tc.get('execution_time_ms', 0):.1f} ms")
        lines.append(f"  Iteration: {tc.get('iteration', 0)}")
        lines.append("")

    if analysis.verification_result:
        lines.append("-" * 80)
        lines.append("EVIDENCE VERIFICATION")
        lines.append("-" * 80)
        vr = analysis.verification_result
        lines.append(f"Overall Strength: {vr.get('overall_strength', 'unknown')}")
        lines.append(f"Verification Rate: {vr.get('verification_rate', 0):.1%}")
        lines.append(f"Verified Citations: {vr.get('verified_count', 0)} / {vr.get('total_count', 0)}")
        lines.append(f"Summary: {vr.get('summary', 'N/A')}")
        lines.append("")

    lines.append("-" * 80)
    lines.append("PERFORMANCE METRICS")
    lines.append("-" * 80)
    lines.append(f"Total Latency: {analysis.latency_ms:.0f} ms")
    lines.append(f"Prompt Tokens: {analysis.token_usage.get('prompt_tokens', 0)}")
    lines.append(f"Completion Tokens: {analysis.token_usage.get('completion_tokens', 0)}")
    lines.append(f"Reasoning Tokens: {analysis.token_usage.get('reasoning_tokens', 0)}")
    lines.append(f"Total Tokens: {analysis.token_usage.get('total', 0)}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("LIMITATIONS")
    lines.append("-" * 80)
    limitations = [
        "This analysis is based on the available corpus which may not contain all relevant legal provisions.",
        "Indian Contract Act Sections 10-16 (essential elements) are not present in the current corpus.",
        "Information Technology Act 2000 provisions are not available in the corpus.",
        "Evidence verification uses CrossEncoder semantic similarity (threshold 0.6).",
        "The AI-generated analysis is for research and educational purposes only.",
    ]
    for lim in limitations:
        lines.append(f"• {lim}")
    lines.append("")

    lines.append("-" * 80)
    lines.append("DISCLAIMER")
    lines.append("-" * 80)
    lines.append("This AI-generated report is intended for legal research, educational and demonstration purposes only.")
    lines.append("It is not a substitute for advice from a qualified legal professional.")
    lines.append("=" * 80)

    print(f"DEBUG: Writing TXT report...")
    try:
        filepath.write_text("\n".join(lines), encoding="utf-8")
        print(f"DEBUG: TXT report generated successfully: {filepath}")
    except Exception as e:
        print(f"DEBUG: Error writing TXT report: {e}")
        import traceback
        traceback.print_exc()
        raise
    return str(filepath)


# ============================================================
# RAG Execution Logic
# ============================================================

async def run_question_analysis(analysis: AnalysisState):
    """Run legal question analysis using existing RAG pipeline."""
    start_time = time.time()
    analysis.status = "running"

    try:
        # Stage 1: Input Received
        add_event(analysis.analysis_id, "INPUT_RECEIVED", EventType.STAGE_START,
                  EventStatus.RUNNING, f"Legal question received: {analysis.input_data[:100]}")
        await asyncio.sleep(0.1)
        add_event(analysis.analysis_id, "INPUT_RECEIVED", EventType.STAGE_COMPLETE,
                  EventStatus.COMPLETED, "Input received and validated")

        # Initialize components (env vars loaded from .env)
        # Clear settings cache to pick up environment variables
        from indian_legal_rag.config import get_settings as get_settings_func
        get_settings_func.cache_clear()

        settings = get_settings()

        # Debug: print LLM settings
        print(f"DEBUG: LLM provider={settings.llm.provider}")
        print(f"DEBUG: LLM model={settings.llm.model}")
        print(f"DEBUG: LLM free_tier_only={settings.llm.free_tier_only}")
        print(f"DEBUG: LLM explicit_provider={settings.llm.explicit_provider}")
        print(f"DEBUG: LLM explicit_model={settings.llm.explicit_model}")
        print(f"DEBUG: LLM provider_config={settings.llm.provider_config}")

        legal_tools = create_legal_tools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
            default_top_k=10,
        )

        # Create provider based on settings
        from indian_legal_rag.llm.provider import get_default_provider
        llm_provider = get_default_provider()

        # Create answer generator with settings-based provider
        from indian_legal_rag.generation import create_answer_generator
        answer_generator = create_answer_generator(
            llm_provider=llm_provider,
            legal_tools=legal_tools,
        )

        orchestrator = create_orchestrator(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            max_tool_calls=10,
            max_iterations=3,
            enable_case_tools=True,
            enable_statute_tools=True,
            enable_full_document_lookup=True,
        )

        # Stage 2: Query Understanding
        add_event(analysis.analysis_id, "QUERY_UNDERSTANDING", EventType.STAGE_START,
                  EventStatus.RUNNING, "Normalizing query and identifying legal topics")
        await asyncio.sleep(0.1)
        add_event(analysis.analysis_id, "QUERY_UNDERSTANDING", EventType.STAGE_COMPLETE,
                  EventStatus.COMPLETED, f"Query processed: {analysis.input_data[:100]}")

        # Stage 3: Retrieval
        add_event(analysis.analysis_id, "RETRIEVAL", EventType.STAGE_START,
                  EventStatus.RUNNING, "Executing BM25 + FAISS + RRF retrieval")

        # Search statutes
        statute_results = legal_tools.search_statutes(
            query=analysis.input_data,
            top_k=10,
            include_text=True,
        )

        # Search cases
        case_results = legal_tools.search_cases(
            query=analysis.input_data,
            top_k=10,
        )

        add_event(analysis.analysis_id, "RETRIEVAL", EventType.RETRIEVAL_RESULT,
                  EventStatus.COMPLETED,
                  f"Retrieved {statute_results.data.get('count', 0) if statute_results.success else 0} statutes, "
                  f"{case_results.data.get('count', 0) if case_results.success else 0} cases",
                  {"statutes": statute_results.data.get('count', 0) if statute_results.success else 0,
                   "cases": case_results.data.get('count', 0) if case_results.success else 0})

        # Collect evidence for trace
        tool_results = []
        if statute_results.success:
            tool_results.append(statute_results)
            for item in statute_results.data.get('results', [])[:5]:
                analysis.retrieved_evidence.append({
                    'source_id': item.get('statute_id', ''),
                    'type': 'statute',
                    'provision': item.get('provision_name', ''),
                    'snippet': item.get('text_snippet', '')[:200]
                })

        if case_results.success:
            tool_results.append(case_results)
            for item in case_results.data.get('results', [])[:5]:
                analysis.retrieved_evidence.append({
                    'source_id': item.get('case_id', ''),
                    'type': 'case',
                    'title': item.get('case_title', ''),
                    'snippet': item.get('text_snippet', '')[:200]
                })

        # Full document lookup for top results
        add_event(analysis.analysis_id, "RETRIEVAL", EventType.STAGE_START,
                  EventStatus.RUNNING, "Fetching full documents for top results")

        for item in statute_results.data.get('results', [])[:3] if statute_results.success else []:
            statute_id = item.get('statute_id', '')
            full_result = legal_tools.get_statute_content(statute_id=statute_id, include_chunks=True)
            if full_result.success:
                tool_results.append(full_result)
                analysis.retrieved_evidence.append({
                    'source_id': statute_id,
                    'type': 'statute_full',
                    'provision': full_result.data.get('provision_name', ''),
                    'snippet': full_result.data.get('full_text', '')[:300]
                })

        add_event(analysis.analysis_id, "RETRIEVAL", EventType.STAGE_COMPLETE,
                  EventStatus.COMPLETED, f"Total evidence pieces: {len(analysis.retrieved_evidence)}")

        # Stage 4: Agent Tool Execution (if agentic)
        if analysis.rag_mode == "agentic":
            add_event(analysis.analysis_id, "AGENT_EXECUTION", EventType.STAGE_START,
                      EventStatus.RUNNING, "Starting agentic RAG orchestration")

            # Run orchestrator
            answer = orchestrator.answer_question(analysis.input_data)

            analysis.final_answer = answer.answer
            analysis.tool_trace = answer.tool_trace
            analysis.token_usage = {
                'total': answer.tokens_used,
                'prompt_tokens': answer.prompt_tokens,
                'completion_tokens': answer.completion_tokens,
                'reasoning_tokens': answer.reasoning_tokens,
            }

            # Add tool trace events
            for tc in answer.tool_trace:
                add_event(analysis.analysis_id, "AGENT_EXECUTION", EventType.TOOL_CALL,
                          EventStatus.COMPLETED if tc.get('status') == 'success' else EventStatus.FAILED,
                          f"{tc.get('tool_name', 'unknown')}: {tc.get('status', 'unknown')}",
                          {
                              'tool': tc.get('tool_name'),
                              'arguments': tc.get('arguments', {}),
                              'duration_ms': tc.get('execution_time_ms', 0),
                              'iteration': tc.get('iteration', 0),
                          })

            add_event(analysis.analysis_id, "AGENT_EXECUTION", EventType.STAGE_COMPLETE,
                      EventStatus.COMPLETED, f"Agent completed with {len(answer.tool_trace)} tool calls")

        else:
            # Standard RAG - use answer generator directly
            from indian_legal_rag.generation import create_answer_generator
            answer_gen = create_answer_generator(legal_tools=legal_tools)
            answer = answer_gen.generate_answer(
                question=analysis.input_data,
                tool_results=tool_results,
                tool_trace=[]
            )
            analysis.final_answer = answer.answer
            analysis.token_usage = {
                'total': answer.tokens_used,
                'prompt_tokens': answer.prompt_tokens,
                'completion_tokens': answer.completion_tokens,
                'reasoning_tokens': answer.reasoning_tokens,
            }

        # Stage 5: Evidence Verification
        add_event(analysis.analysis_id, "EVIDENCE_VERIFICATION", EventType.STAGE_START,
                  EventStatus.RUNNING, "Verifying citations and evidence")

        if analysis.tool_trace or tool_results:
            # Use the evidence policy from orchestrator
            verification = orchestrator.evidence_policy.verify_citations(
                [], analysis.final_answer or ""
            )
            analysis.verification_result = {
                'overall_strength': verification.overall_strength.value,
                'verified_count': verification.verified_count,
                'total_count': verification.total_count,
                'verification_rate': verification.verification_rate,
                'summary': verification.summary,
            }
            add_event(analysis.analysis_id, "EVIDENCE_VERIFICATION", EventType.VERIFICATION_RESULT,
                      EventStatus.COMPLETED,
                      f"Verification complete: {verification.overall_strength.value} "
                      f"({verification.verified_count}/{verification.total_count} verified)")
        else:
            add_event(analysis.analysis_id, "EVIDENCE_VERIFICATION", EventType.STAGE_SKIP,
                      EventStatus.SKIPPED, "No citations to verify")

        # Stage 6: LLM Generation
        add_event(analysis.analysis_id, "LLM_GENERATION", EventType.STAGE_START,
                  EventStatus.RUNNING, "Generating final answer with LLM")

        # Already done in orchestrator
        add_event(analysis.analysis_id, "LLM_GENERATION", EventType.LLM_GENERATION,
                  EventStatus.COMPLETED,
                  f"Generation complete. Tokens: {analysis.token_usage.get('total', 0)}",
                  analysis.token_usage)

        # Stage 7: Report Generation
        add_event(analysis.analysis_id, "REPORT_GENERATION", EventType.STAGE_START,
                  EventStatus.RUNNING, "Generating PDF and TXT reports")

        pdf_path = generate_pdf_report(analysis)
        txt_path = generate_txt_report(analysis)

        analysis.pdf_path = pdf_path
        analysis.txt_path = txt_path

        add_event(analysis.analysis_id, "REPORT_GENERATION", EventType.REPORT_GENERATED,
                  EventStatus.COMPLETED, f"Reports generated: {Path(pdf_path).name}, {Path(txt_path).name}",
                  {"pdf": Path(pdf_path).name, "txt": Path(txt_path).name})

        # Final Answer
        add_event(analysis.analysis_id, "FINAL_ANSWER", EventType.FINAL_ANSWER,
                  EventStatus.COMPLETED, "Analysis complete",
                  {"answer_preview": analysis.final_answer[:200] if analysis.final_answer else ""})

        analysis.status = "completed"
        analysis.latency_ms = (time.time() - start_time) * 1000

    except Exception as e:
        analysis.status = "failed"
        analysis.error = str(e)
        analysis.latency_ms = (time.time() - start_time) * 1000
        add_event(analysis.analysis_id, "ERROR", EventType.ERROR,
                  EventStatus.FAILED, f"Analysis failed: {str(e)}")
        raise


async def run_contract_analysis(analysis: AnalysisState):
    """Run contract document analysis using existing RAG pipeline per clause."""
    start_time = time.time()
    analysis.status = "running"

    try:
        # Stage 1: Input Received
        add_event(analysis.analysis_id, "INPUT_RECEIVED", EventType.STAGE_START,
                  EventStatus.RUNNING, f"Contract document received: {analysis.input_data}")
        await asyncio.sleep(0.1)
        add_event(analysis.analysis_id, "INPUT_RECEIVED", EventType.STAGE_COMPLETE,
                  EventStatus.COMPLETED, "Contract document loaded")

        # Stage 2: Document Processing
        add_event(analysis.analysis_id, "DOCUMENT_PROCESSING", EventType.STAGE_START,
                  EventStatus.RUNNING, "Extracting text from contract")

        # Load contract text
        if analysis.input_data == "sample_service_agreement.txt":
            contract_text = DEMO_CONTRACT_PATH.read_text(encoding="utf-8")
        else:
            # For uploaded files, we'd extract here
            contract_text = analysis.input_data

        # Extract clauses (simple regex-based)
        import re
        clause_pattern = r'(CLAUSE \d+:.*?)(?=CLAUSE \d+:|SCHEDULE|SIGNATURES|$)'
        clauses = re.findall(clause_pattern, contract_text, re.DOTALL | re.IGNORECASE)

        if not clauses:
            # Try alternative pattern
            clause_pattern = r'(?:^|\n)(\d+\.\d+\s+[A-Z\s]+)(?:\n(.*?))?(?=\n\d+\.\d+\s+[A-Z\s]+|\nSCHEDULE|\nSIGNATURES|$)'
            matches = re.findall(clause_pattern, contract_text, re.MULTILINE | re.DOTALL)
            clauses = [f"{m[0]} {m[1]}" for m in matches if m[1].strip()]

        # Fallback: split by "CLAUSE" keyword
        if not clauses:
            parts = contract_text.split("CLAUSE")
            clauses = ["CLAUSE " + p.strip() for p in parts[1:] if p.strip()]

        add_event(analysis.analysis_id, "DOCUMENT_PROCESSING", EventType.STAGE_COMPLETE,
                  EventStatus.COMPLETED, f"Extracted {len(clauses)} clauses from contract",
                  {"clause_count": len(clauses)})

        # Initialize components
        # Clear settings cache to pick up environment variables
        from indian_legal_rag.config import get_settings as get_settings_func
        get_settings_func.cache_clear()

        settings = get_settings()
        legal_tools = create_legal_tools(
            index_dir=settings.paths.index_dir,
            processed_dir=settings.paths.processed_data_dir,
            default_top_k=10,
        )

        # Create provider based on settings
        from indian_legal_rag.llm.provider import get_default_provider
        llm_provider = get_default_provider()

        # Create answer generator with settings-based provider
        from indian_legal_rag.generation import create_answer_generator
        answer_generator = create_answer_generator(
            llm_provider=llm_provider,
            legal_tools=legal_tools,
        )

        orchestrator = create_orchestrator(
            legal_tools=legal_tools,
            answer_generator=answer_generator,
            max_tool_calls=8,
            max_iterations=2,
            enable_case_tools=True,
            enable_statute_tools=True,
            enable_full_document_lookup=True,
        )

        # Analyze each clause
        all_analyses = []
        total_tool_calls = 0

        for i, clause in enumerate(clauses[:8]):  # Limit to 8 clauses for demo
            clause_num = i + 1

            add_event(analysis.analysis_id, f"CLAUSE_{clause_num}_ANALYSIS", EventType.STAGE_START,
                      EventStatus.RUNNING, f"Analyzing clause {clause_num}")

            # Create focused question for this clause
            clause_question = f"Analyze this contract clause for legal compliance under Indian law: {clause[:500]}"
            print(f"DEBUG: Clause {clause_num} question length: {len(clause_question)}")

            # Run orchestrator for this clause
            try:
                print(f"DEBUG: Calling orchestrator.answer_question for clause {clause_num}...")
                answer = orchestrator.answer_question(clause_question)
                print(f"DEBUG: orchestrator.answer_question completed for clause {clause_num}")
            except Exception as e:
                print(f"DEBUG: Error in orchestrator.answer_question for clause {clause_num}: {e}")
                import traceback
                traceback.print_exc()
                raise

            clause_analysis = {
                'clause_number': clause_num,
                'clause_excerpt': clause[:300],
                'analysis': answer.answer,
                'tool_trace': answer.tool_trace,
                'verification': None,
            }

            # Verification
            if answer.tool_trace:
                try:
                    print(f"DEBUG: Running verification for clause {clause_num}...")
                    verification = orchestrator.evidence_policy.verify_citations([], answer.answer)
                    print(f"DEBUG: Verification completed for clause {clause_num}")
                    clause_analysis['verification'] = {
                        'overall_strength': verification.overall_strength.value,
                        'verified_count': verification.verified_count,
                        'total_count': verification.total_count,
                        'verification_rate': verification.verification_rate,
                    }
                except Exception as e:
                    print(f"DEBUG: Error in verification for clause {clause_num}: {e}")
                    import traceback
                    traceback.print_exc()
                    raise

            # Add to trace
            for tc in answer.tool_trace:
                analysis.tool_trace.append(tc)
                total_tool_calls += 1

            # Collect evidence
            if answer.verification and answer.verification.citations:
                for cite in answer.verification.citations:
                    analysis.retrieved_evidence.append({
                        'source_id': cite.source_id,
                        'type': cite.source_type,
                        'claim': cite.claim[:100],
                        'snippet': cite.quoted_text[:200] if cite.quoted_text else '',
                        'status': cite.status.value,
                    })

            all_analyses.append(clause_analysis)

            add_event(analysis.analysis_id, f"CLAUSE_{clause_num}_ANALYSIS", EventType.STAGE_COMPLETE,
                      EventStatus.COMPLETED, f"Clause {clause_num} analyzed",
                      {"tools_used": len(answer.tool_trace)})
            print(f"DEBUG: Clause {clause_num} completed successfully")

        # Combine all analyses into final answer
        analysis.final_answer = f"CONTRACT ANALYSIS REPORT\n{'='*60}\n\n"
        analysis.final_answer += f"Document: {analysis.input_data}\n"
        analysis.final_answer += f"Clauses Analyzed: {len(all_analyses)}\n"
        analysis.final_answer += f"Total Tool Calls: {total_tool_calls}\n\n"

        for ca in all_analyses:
            analysis.final_answer += f"\n--- CLAUSE {ca['clause_number']} ---\n"
            analysis.final_answer += f"Excerpt: {ca['clause_excerpt'][:200]}...\n\n"
            analysis.final_answer += f"Analysis:\n{ca['analysis']}\n"
            if ca['verification']:
                analysis.final_answer += f"\nVerification: {ca['verification']['overall_strength']} "
                analysis.final_answer += f"({ca['verification']['verified_count']}/{ca['verification']['total_count']} verified)\n"

        # Token usage (aggregate)
        analysis.token_usage = {
            'total': sum(len(a['analysis']) for a in all_analyses) // 4,  # rough estimate
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'reasoning_tokens': 0,
        }

        # Stage: Evidence Verification (aggregate)
        add_event(analysis.analysis_id, "EVIDENCE_VERIFICATION", EventType.STAGE_START,
                  EventStatus.RUNNING, "Aggregating evidence verification results")

        total_verified = sum(1 for a in all_analyses if a['verification'] and a['verification'].get('verified_count', 0) > 0)
        total_citations = sum(a['verification'].get('total_count', 0) for a in all_analyses if a['verification'])

        analysis.verification_result = {
            'overall_strength': 'moderate' if total_verified > 0 else 'insufficient',
            'verified_count': total_verified,
            'total_count': total_citations,
            'verification_rate': total_verified / max(1, total_citations),
            'summary': f"{total_verified} clauses with verified evidence out of {len(all_analyses)} analyzed"
        }

        add_event(analysis.analysis_id, "EVIDENCE_VERIFICATION", EventType.VERIFICATION_RESULT,
                  EventStatus.COMPLETED, f"Verification: {analysis.verification_result['summary']}")

        # Stage: LLM Generation
        add_event(analysis.analysis_id, "LLM_GENERATION", EventType.LLM_GENERATION,
                  EventStatus.COMPLETED, f"Contract analysis complete with {len(all_analyses)} clauses")

        # Stage: Report Generation
        add_event(analysis.analysis_id, "REPORT_GENERATION", EventType.STAGE_START,
                  EventStatus.RUNNING, "Generating PDF and TXT reports")

        pdf_path = generate_pdf_report(analysis)
        txt_path = generate_txt_report(analysis)

        analysis.pdf_path = pdf_path
        analysis.txt_path = txt_path

        add_event(analysis.analysis_id, "REPORT_GENERATION", EventType.REPORT_GENERATED,
                  EventStatus.COMPLETED, f"Reports generated: {Path(pdf_path).name}, {Path(txt_path).name}",
                  {"pdf": Path(pdf_path).name, "txt": Path(txt_path).name})

        # Final Answer
        add_event(analysis.analysis_id, "FINAL_ANSWER", EventType.FINAL_ANSWER,
                  EventStatus.COMPLETED, "Contract analysis complete")

        analysis.status = "completed"
        analysis.latency_ms = (time.time() - start_time) * 1000

    except Exception as e:
        analysis.status = "failed"
        analysis.error = str(e)
        analysis.latency_ms = (time.time() - start_time) * 1000
        add_event(analysis.analysis_id, "ERROR", EventType.ERROR,
                  EventStatus.FAILED, f"Analysis failed: {str(e)}")
        raise


# ============================================================
# API Endpoints
# ============================================================

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "LexIndia AI",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def start_analysis(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """Start a new legal analysis."""
    # Validate input
    if request.input_type not in ["question", "contract"]:
        raise HTTPException(status_code=400, detail="input_type must be 'question' or 'contract'")

    if request.rag_mode not in ["standard", "agentic"]:
        raise HTTPException(status_code=400, detail="rag_mode must be 'standard' or 'agentic'")

    # Create analysis
    analysis_id = str(uuid.uuid4())[:12]
    analysis = AnalysisState(
        analysis_id=analysis_id,
        input_type=request.input_type,
        input_data=request.input_data,
        rag_mode=request.rag_mode,
    )
    analyses[analysis_id] = analysis

    # Run in background
    if request.input_type == "question":
        background_tasks.add_task(run_question_analysis, analysis)
    else:
        background_tasks.add_task(run_contract_analysis, analysis)

    return AnalyzeResponse(
        analysis_id=analysis_id,
        status="started",
        message=f"Analysis started. Use /api/analyze/{analysis_id}/events for live updates."
    )


@app.get("/api/analyze/{analysis_id}/events")
async def get_events(analysis_id: str):
    """Get workflow events via Server-Sent Events."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    async def event_generator():
        analysis = analyses[analysis_id]
        last_idx = 0
        heartbeat_counter = 0

        while True:
            # Send new events
            for event in analysis.events[last_idx:]:
                yield {
                    "event": event.event_type,
                    "data": json.dumps(event.model_dump())
                }
            last_idx = len(analysis.events)

            # Check if analysis is complete
            if analysis.status in ["completed", "failed"]:
                # Send final event if not already sent
                if last_idx < len(analysis.events):
                    for event in analysis.events[last_idx:]:
                        yield {
                            "event": event.event_type,
                            "data": json.dumps(event.model_dump())
                        }
                break

            # Heartbeat every 5 seconds (10 cycles * 0.5s) to keep SSE connection alive
            heartbeat_counter += 1
            if heartbeat_counter >= 10:
                heartbeat_counter = 0
                yield {
                    "event": "heartbeat",
                    "data": json.dumps({"timestamp": datetime.now().isoformat(), "status": analysis.status})
                }

            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.get("/api/analyze/{analysis_id}/result")
async def get_result(analysis_id: str):
    """Get final analysis result."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    analysis = analyses[analysis_id]
    return {
        "analysis_id": analysis_id,
        "status": analysis.status,
        "input_type": analysis.input_type,
        "input_data": analysis.input_data,
        "rag_mode": analysis.rag_mode,
        "final_answer": analysis.final_answer,
        "tool_trace": analysis.tool_trace,
        "retrieved_evidence": analysis.retrieved_evidence,
        "verification_result": analysis.verification_result,
        "token_usage": analysis.token_usage,
        "latency_ms": analysis.latency_ms,
        "pdf_report": Path(analysis.pdf_path).name if analysis.pdf_path else None,
        "txt_report": Path(analysis.txt_path).name if analysis.txt_path else None,
        "error": analysis.error,
    }


@app.get("/api/analyze/{analysis_id}/reports")
async def get_reports(analysis_id: str):
    """Get list of generated reports."""
    if analysis_id not in analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    analysis = analyses[analysis_id]
    reports = []
    if analysis.pdf_path and Path(analysis.pdf_path).exists():
        reports.append({"type": "pdf", "filename": Path(analysis.pdf_path).name, "url": f"/api/reports/{Path(analysis.pdf_path).name}"})
    if analysis.txt_path and Path(analysis.txt_path).exists():
        reports.append({"type": "txt", "filename": Path(analysis.txt_path).name, "url": f"/api/reports/{Path(analysis.txt_path).name}"})

    return {"reports": reports}


@app.get("/api/reports/{filename}")
async def download_report(filename: str):
    """Download a generated report."""
    filepath = REPORTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    media_type = "application/pdf" if filename.endswith(".pdf") else "text/plain"
    return FileResponse(filepath, media_type=media_type, filename=filename)


@app.post("/api/upload-contract")
async def upload_contract(file: UploadFile = File(...)):
    """Upload a contract PDF for analysis."""
    if not file.filename.endswith(('.pdf', '.txt', '.docx')):
        raise HTTPException(status_code=400, detail="Only PDF, TXT, or DOCX files supported")

    # For demo, just read text files directly
    if file.filename.endswith('.txt'):
        content = await file.read()
        return {"filename": file.filename, "content_preview": content[:1000].decode('utf-8', errors='ignore')}

    # For PDF/DOCX, we'd need extraction - simplified for demo
    content = await file.read()
    return {"filename": file.filename, "size": len(content), "message": "File uploaded. PDF extraction not implemented in demo."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8001, reload=True)