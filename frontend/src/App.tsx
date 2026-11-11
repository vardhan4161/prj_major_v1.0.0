import { useState, useEffect, useRef } from 'react';
import './App.css';

// ============================================================
// Types
// ============================================================

interface WorkflowEvent {
  event_id: string;
  analysis_id: string;
  stage: string;
  event_type: string;
  status: string;
  timestamp: string;
  message: string;
  metadata: Record<string, any>;
}

interface AnalysisResult {
  analysis_id: string;
  status: string;
  input_type: string;
  input_data: string;
  rag_mode: string;
  final_answer: string | null;
  tool_trace: any[];
  retrieved_evidence: any[];
  verification_result: any;
  token_usage: Record<string, number>;
  latency_ms: number;
  pdf_report: string | null;
  txt_report: string | null;
  error: string | null;
}

type InputType = 'question' | 'contract';
type RAGMode = 'standard' | 'agentic';

interface AnalysisState {
  id: string;
  inputType: InputType;
  inputData: string;
  ragMode: RAGMode;
  events: WorkflowEvent[];
  result: AnalysisResult | null;
  status: 'idle' | 'starting' | 'running' | 'completed' | 'failed';
  currentStage: string;
  progress: number;
  error: string | null;
}

// ============================================================
// Constants
// ============================================================

const API_BASE = 'http://127.0.0.1:8002/api';

const STAGES = [
  { id: 'INPUT_RECEIVED', label: 'Input Received', icon: '📥' },
  { id: 'QUERY_UNDERSTANDING', label: 'Query Understanding', icon: '🔍' },
  { id: 'RETRIEVAL', label: 'Retrieval', icon: '📚' },
  { id: 'AGENT_EXECUTION', label: 'Agent Execution', icon: '🤖' },
  { id: 'EVIDENCE_VERIFICATION', label: 'Evidence Verification', icon: '✅' },
  { id: 'LLM_GENERATION', label: 'LLM Generation', icon: '🧠' },
  { id: 'REPORT_GENERATION', label: 'Report Generation', icon: '📄' },
  { id: 'FINAL_ANSWER', label: 'Final Answer', icon: '✨' },
];

const CONTRACT_STAGES = [
  { id: 'INPUT_RECEIVED', label: 'Document Received', icon: '📥' },
  { id: 'DOCUMENT_PROCESSING', label: 'Document Processing', icon: '📄' },
  { id: 'CLAUSE_1_ANALYSIS', label: 'Clause 1 Analysis', icon: '📋' },
  { id: 'CLAUSE_2_ANALYSIS', label: 'Clause 2 Analysis', icon: '📋' },
  { id: 'CLAUSE_3_ANALYSIS', label: 'Clause 3 Analysis', icon: '📋' },
  { id: 'CLAUSE_4_ANALYSIS', label: 'Clause 4 Analysis', icon: '📋' },
  { id: 'CLAUSE_5_ANALYSIS', label: 'Clause 5 Analysis', icon: '📋' },
  { id: 'EVIDENCE_VERIFICATION', label: 'Evidence Verification', icon: '✅' },
  { id: 'LLM_GENERATION', label: 'LLM Generation', icon: '🧠' },
  { id: 'REPORT_GENERATION', label: 'Report Generation', icon: '📄' },
  { id: 'FINAL_ANSWER', label: 'Final Answer', icon: '✨' },
];

const DEMO_QUESTION = "What fundamental rights are guaranteed under the Indian Constitution?";
const DEMO_CONTRACT = "sample_service_agreement.txt";

// ============================================================
// Components
// ============================================================

function StageIndicator({ stage, status, isActive }: {
  stage: { id: string; label: string; icon: string };
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed';
  isActive: boolean;
}) {
  const statusColors = {
    pending: 'var(--color-pending)',
    running: 'var(--color-running)',
    completed: 'var(--color-completed)',
    skipped: 'var(--color-skipped)',
    failed: 'var(--color-failed)',
  };

  const statusLabels = {
    pending: '⏳',
    running: '⚡',
    completed: '✅',
    skipped: '⏭️',
    failed: '❌',
  };

  return (
    <div className={`stage-item ${status} ${isActive ? 'active' : ''}`}>
      <div className="stage-icon" style={{ backgroundColor: statusColors[status] }}>
        {statusLabels[status]}
      </div>
      <div className="stage-info">
        <div className="stage-label">{stage.icon} {stage.label}</div>
        <div className="stage-status">{status.charAt(0).toUpperCase() + status.slice(1)}</div>
      </div>
    </div>
  );
}

function EventLog({ events }: { events: WorkflowEvent[] }) {
  const eventTypeColors: Record<string, string> = {
    stage_start: 'var(--color-event-start)',
    stage_complete: 'var(--color-event-complete)',
    stage_skip: 'var(--color-event-skip)',
    stage_error: 'var(--color-event-error)',
    tool_call: 'var(--color-event-tool)',
    retrieval_result: 'var(--color-event-retrieval)',
    verification_result: 'var(--color-event-verification)',
    llm_generation: 'var(--color-event-llm)',
    report_generated: 'var(--color-event-report)',
    final_answer: 'var(--color-event-final)',
    error: 'var(--color-event-error)',
  };

  return (
    <div className="event-log">
      <h4>Live Event Stream</h4>
      <div className="events-container">
        {events.length === 0 && (
          <div className="no-events">Waiting for events...</div>
        )}
        {events.slice().reverse().map((event) => (
          <div key={event.event_id} className="event-entry">
            <span
              className="event-type-badge"
              style={{ backgroundColor: eventTypeColors[event.event_type] || 'var(--color-event-default)' }}
            >
              {event.event_type}
            </span>
            <span className="event-time">
              {new Date(event.timestamp).toLocaleTimeString()}
            </span>
            <span className="event-message">{event.message}</span>
            {event.metadata && Object.keys(event.metadata).length > 0 && (
              <details className="event-metadata">
                <summary>Metadata</summary>
                <pre>{JSON.stringify(event.metadata, null, 2)}</pre>
              </details>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

function ReportDownloads({ reports }: { reports: { type: string; filename: string; url: string }[] }) {
  if (!reports || reports.length === 0) {
    return <div className="no-reports">No reports generated yet</div>;
  }

  return (
    <div className="report-downloads">
      <h4>Generated Reports</h4>
      <div className="reports-grid">
        {reports.map((report) => (
          <a
            key={report.filename}
            href={report.url}
            target="_blank"
            rel="noopener noreferrer"
            className={`report-card ${report.type}`}
          >
            <span className="report-icon">{report.type === 'pdf' ? '📄' : '📝'}</span>
            <span className="report-name">{report.filename}</span>
            <span className="report-download">Download</span>
          </a>
        ))}
      </div>
    </div>
  );
}

function TokenUsage({ usage }: { usage: Record<string, number> }) {
  if (!usage || Object.keys(usage).length === 0) return null;

  return (
    <div className="token-usage">
      <h4>Token Usage</h4>
      <div className="tokens-grid">
        <div className="token-item">
          <span className="token-label">Prompt</span>
          <span className="token-value">{usage.prompt_tokens || 0}</span>
        </div>
        <div className="token-item">
          <span className="token-label">Completion</span>
          <span className="token-value">{usage.completion_tokens || 0}</span>
        </div>
        <div className="token-item">
          <span className="token-label">Reasoning</span>
          <span className="token-value">{usage.reasoning_tokens || 0}</span>
        </div>
        <div className="token-item total">
          <span className="token-label">Total</span>
          <span className="token-value">{usage.total || 0}</span>
        </div>
      </div>
    </div>
  );
}

function FinalAnswer({ answer, evidence, verification }: {
  answer: string | null;
  evidence: any[];
  verification: any;
}) {
  if (!answer) return <div className="no-answer">No answer generated yet</div>;

  return (
    <div className="final-answer">
      <div className="answer-header">
        <h3>Final Answer</h3>
        {verification && (
          <span className={`verification-badge ${verification.overall_strength || 'unknown'}`}>
            Verification: {verification.overall_strength}
          </span>
        )}
      </div>
      <div className="answer-content" dangerouslySetInnerHTML={{ __html: answer.replace(/\n/g, '<br>') }} />

      {evidence && evidence.length > 0 && (
        <details className="evidence-section">
          <summary>Retrieved Evidence ({evidence.length} items)</summary>
          <div className="evidence-list">
            {evidence.slice(0, 10).map((ev, idx) => (
              <div key={idx} className="evidence-item">
                <div className="evidence-source">
                  <strong>{ev.source_id || 'Unknown'}</strong> ({ev.type || 'unknown'})
                </div>
                {ev.snippet && <div className="evidence-snippet">{ev.snippet}</div>}
                {ev.provision && <div className="evidence-provision">Provision: {ev.provision}</div>}
              </div>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

function ToolTrace({ trace }: { trace: any[] }) {
  if (!trace || trace.length === 0) return null;

  return (
    <details className="tool-trace">
      <summary>Tool Execution Trace ({trace.length} calls)</summary>
      <table className="trace-table">
        <thead>
          <tr>
            <th>Tool</th>
            <th>Status</th>
            <th>Duration (ms)</th>
            <th>Iteration</th>
            <th>Arguments</th>
          </tr>
        </thead>
        <tbody>
          {trace.slice(0, 20).map((tc, idx) => (
            <tr key={idx}>
              <td>{tc.tool_name || tc.tool || 'unknown'}</td>
              <td><span className={`status-${tc.status || 'unknown'}`}>{tc.status || 'unknown'}</span></td>
              <td>{tc.execution_time_ms || tc.duration_ms || 0}</td>
              <td>{tc.iteration || 0}</td>
              <td><pre>{JSON.stringify(tc.arguments || tc.input || {}, null, 2)}</pre></td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

// ============================================================
// Main App Component
// ============================================================

function App() {
  const [analyses, setAnalyses] = useState<Map<string, AnalysisState>>(new Map());
  const [activeAnalysisId, setActiveAnalysisId] = useState<string | null>(null);
  const [inputType, setInputType] = useState<InputType>('question');
  const [ragMode, setRagMode] = useState<RAGMode>('agentic');
  const [questionInput, setQuestionInput] = useState(DEMO_QUESTION);
  const [contractInput, setContractInput] = useState(DEMO_CONTRACT);
  const [isHealthy, setIsHealthy] = useState(false);

  const eventSourceRef = useRef<EventSource | null>(null);

  // Health check
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch(`${API_BASE}/health`);
        if (res.ok) setIsHealthy(true);
      } catch {
        setIsHealthy(false);
      }
    };
    checkHealth();
    const interval = setInterval(checkHealth, 30000);
    return () => clearInterval(interval);
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  const startAnalysis = async () => {
    const inputData = inputType === 'question' ? questionInput : contractInput;
    if (!inputData.trim()) {
      alert('Please enter a question or select a contract');
      return;
    }

    const analysisId = `analysis_${Date.now()}`;
    const newAnalysis: AnalysisState = {
      id: analysisId,
      inputType,
      inputData,
      ragMode,
      events: [],
      result: null,
      status: 'starting',
      currentStage: 'INPUT_RECEIVED',
      progress: 0,
      error: null,
    };

    setAnalyses(prev => new Map(prev).set(analysisId, newAnalysis));
    setActiveAnalysisId(analysisId);

    try {
      const res = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input_type: inputType, input_data: inputData, rag_mode: ragMode }),
      });

      if (!res.ok) throw new Error('Failed to start analysis');

      const data = await res.json();
      const actualId = data.analysis_id;

      // Update with server-assigned ID
      setAnalyses(prev => {
        const next = new Map(prev);
        next.delete(analysisId);
        const updated = { ...newAnalysis, id: actualId };
        next.set(actualId, updated);
        return next;
      });
      setActiveAnalysisId(actualId);

      // Connect to SSE
      connectSSE(actualId);
    } catch (err) {
      setAnalyses(prev => {
        const next = new Map(prev);
        const analysis = next.get(analysisId);
        if (analysis) {
          next.set(analysisId, { ...analysis, status: 'failed', error: String(err) });
        }
        return next;
      });
    }
  };

  const connectSSE = (analysisId: string) => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }

    const es = new EventSource(`${API_BASE}/analyze/${analysisId}/events`);
    eventSourceRef.current = es;

    es.onmessage = (event) => {
      // Handle default messages
    };

    // Listen for specific event types
    const eventTypes = [
      'stage_start', 'stage_complete', 'stage_skip', 'stage_error',
      'tool_call', 'retrieval_result', 'verification_result',
      'llm_generation', 'report_generated', 'final_answer', 'error'
    ];

    eventTypes.forEach(type => {
      es.addEventListener(type, (event) => {
        try {
          const data: WorkflowEvent = JSON.parse(event.data);
          setAnalyses(prev => {
            const next = new Map(prev);
            const analysis = next.get(analysisId);
            if (analysis) {
              const newEvents = [...analysis.events, data];
              const stage = data.stage;
              const status = data.status;
              let progress = analysis.progress;
              const stages = inputType === 'question' ? STAGES : CONTRACT_STAGES;
              const stageIndex = stages.findIndex(s => s.id === stage);
              if (stageIndex >= 0) {
                progress = ((stageIndex + 1) / stages.length) * 100;
              }
              next.set(analysisId, {
                ...analysis,
                events: newEvents,
                currentStage: stage,
                progress,
                status: status === 'failed' ? 'failed' : 'running'
              });
            }
            return next;
          });
        } catch (e) {
          console.error('Failed to parse SSE event:', e);
        }
      });
    });

    es.onerror = () => {
      // Connection error - will retry or fallback to polling
      console.warn('SSE connection error, falling back to polling');
      es.close();
      pollResults(analysisId);
    };
  };

  const pollResults = async (analysisId: string) => {
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/analyze/${analysisId}/result`);
        if (!res.ok) return;
        const data: AnalysisResult = await res.json();

        setAnalyses(prev => {
          const next = new Map(prev);
          const analysis = next.get(analysisId);
          if (analysis) {
            next.set(analysisId, {
              ...analysis,
              result: data,
              status: data.status === 'completed' ? 'completed' :
                      data.status === 'failed' ? 'failed' : 'running',
              progress: 100
            });
          }
          return next;
        });

        if (data.status === 'completed' || data.status === 'failed') {
          // Fetch reports
          const reportsRes = await fetch(`${API_BASE}/analyze/${analysisId}/reports`);
          if (reportsRes.ok) {
            const reportsData = await reportsRes.json();
            setAnalyses(prev => {
              const next = new Map(prev);
              const analysis = next.get(analysisId);
              if (analysis) {
                next.set(analysisId, { ...analysis, result: { ...data, pdf_report: reportsData.reports?.[0]?.filename || data.pdf_report, txt_report: reportsData.reports?.[1]?.filename || data.txt_report } });
              }
              return next;
            });
          }
          return;
        }
        setTimeout(poll, 2000);
      } catch (e) {
        console.error('Polling error:', e);
        setTimeout(poll, 5000);
      }
    };
    poll();
  };

  const activeAnalysis = activeAnalysisId ? analyses.get(activeAnalysisId) : null;
  const stages = inputType === 'question' ? STAGES : CONTRACT_STAGES;

  return (
    <div className="app">
      <header className="header">
        <div className="logo">
          <span className="logo-icon">⚖️</span>
          <h1>LexIndia AI</h1>
          <span className="tagline">Indian Legal Research & Agentic Document Analysis</span>
        </div>
        <div className="health-status">
          <span className={isHealthy ? 'healthy' : 'unhealthy'}>{isHealthy ? '● Backend Connected' : '○ Backend Offline'}</span>
        </div>
      </header>

      <main className="main">
        {/* Input Panel */}
        <aside className="input-panel">
          <div className="panel-section">
            <h2>Analysis Mode</h2>
            <div className="mode-selector">
              <label className={`mode-btn ${inputType === 'question' ? 'active' : ''}`}>
                <input
                  type="radio"
                  name="inputType"
                  value="question"
                  checked={inputType === 'question'}
                  onChange={() => setInputType('question')}
                />
                <span>🔍 Legal Question</span>
              </label>
              <label className={`mode-btn ${inputType === 'contract' ? 'active' : ''}`}>
                <input
                  type="radio"
                  name="inputType"
                  value="contract"
                  checked={inputType === 'contract'}
                  onChange={() => setInputType('contract')}
                />
                <span>📄 Contract Analysis</span>
              </label>
            </div>
          </div>

          <div className="panel-section">
            <h2>RAG Mode</h2>
            <div className="mode-selector">
              <label className={`mode-btn ${ragMode === 'standard' ? 'active' : ''}`}>
                <input
                  type="radio"
                  name="ragMode"
                  value="standard"
                  checked={ragMode === 'standard'}
                  onChange={() => setRagMode('standard')}
                />
                <span>Standard RAG</span>
              </label>
              <label className={`mode-btn ${ragMode === 'agentic' ? 'active' : ''}`}>
                <input
                  type="radio"
                  name="ragMode"
                  value="agentic"
                  checked={ragMode === 'agentic'}
                  onChange={() => setRagMode('agentic')}
                />
                <span>Agentic RAG</span>
              </label>
            </div>
          </div>

          <div className="panel-section">
            <h2>Input</h2>
            {inputType === 'question' ? (
              <textarea
                value={questionInput}
                onChange={(e) => setQuestionInput(e.target.value)}
                placeholder="Enter your legal question..."
                rows={4}
                className="input-textarea"
              />
            ) : (
              <div>
                <label className="file-label">Contract Document</label>
                <select
                  value={contractInput}
                  onChange={(e) => setContractInput(e.target.value)}
                  className="input-select"
                >
                  <option value="sample_service_agreement.txt">Sample Service Agreement (Synthetic)</option>
                  <option value="custom">Upload Custom Contract...</option>
                </select>
                {contractInput === 'custom' && (
                  <input
                    type="file"
                    accept=".txt,.pdf,.docx"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (file) {
                        const formData = new FormData();
                        formData.append('file', file);
                        const res = await fetch(`${API_BASE}/upload-contract`, { method: 'POST', body: formData });
                        const data = await res.json();
                        if (data.content_preview) {
                          setContractInput(data.content_preview);
                        }
                      }
                    }}
                    className="file-input"
                  />
                )}
              </div>
            )}
          </div>

          <div className="panel-section">
            <button
              onClick={startAnalysis}
              disabled={activeAnalysis?.status === 'running' || activeAnalysis?.status === 'starting'}
              className="start-btn"
            >
              {activeAnalysis?.status === 'running' ? '🔄 Analysis Running...' :
               activeAnalysis?.status === 'starting' ? '⏳ Starting...' :
               '▶️ Start Analysis'}
            </button>
          </div>

          {/* History */}
          {analyses.size > 0 && (
            <div className="panel-section history">
              <h3>Recent Analyses</h3>
              <ul className="history-list">
                {Array.from(analyses.values()).slice(-5).reverse().map((a) => (
                  <li key={a.id} onClick={() => setActiveAnalysisId(a.id)} className={a.id === activeAnalysisId ? 'active' : ''}>
                    <span className="history-type">{a.inputType === 'question' ? '🔍' : '📄'}</span>
                    <span className="history-text">{a.inputData.slice(0, 50)}...</span>
                    <span className={`history-status ${a.status}`}>{a.status}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </aside>

        {/* Workflow Visualization */}
        <section className="workflow-panel">
          <div className="panel-header">
            <h2>Workflow Visualization</h2>
            {activeAnalysis && (
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${activeAnalysis.progress}%` }}></div>
              </div>
            )}
          </div>

          {activeAnalysis ? (
            <div className="workflow-stages">
              {stages.map((stage, idx) => {
                const event = activeAnalysis.events.find(e => e.stage === stage.id);
                const status = event ? event.status : (idx === 0 && activeAnalysis.status !== 'idle' ? 'running' : 'pending');
                const isActive = status === 'running';
                return (
                  <StageIndicator
                    key={stage.id}
                    stage={stage}
                    status={status as any}
                    isActive={isActive}
                  />
                );
              })}
            </div>
          ) : (
            <div className="empty-state">
              <p>Start an analysis to see the workflow visualization</p>
            </div>
          )}

          {activeAnalysis && (
            <EventLog events={activeAnalysis.events} />
          )}
        </section>

        {/* Results Panel */}
        <section className="results-panel">
          {activeAnalysis?.result ? (
            <>
              <div className="panel-header">
                <h2>Results</h2>
                <div className="result-meta">
                  <span className="latency">⏱️ {activeAnalysis.result.latency_ms.toFixed(0)}ms</span>
                  <span className="mode-badge">{activeAnalysis.ragMode.toUpperCase()} RAG</span>
                </div>
              </div>

              <div className="results-tabs">
                <button className="tab-btn active">Answer</button>
                <button className="tab-btn">Evidence</button>
                <button className="tab-btn">Verification</button>
                <button className="tab-btn">Trace</button>
              </div>

              <div className="tab-content">
                <FinalAnswer
                  answer={activeAnalysis.result.final_answer}
                  evidence={activeAnalysis.result.retrieved_evidence}
                  verification={activeAnalysis.result.verification_result}
                />
                <TokenUsage usage={activeAnalysis.result.token_usage} />
                <ToolTrace trace={activeAnalysis.result.tool_trace} />
                <ReportDownloads reports={[
                  ...(activeAnalysis.result.pdf_report ? [{ type: 'pdf', filename: activeAnalysis.result.pdf_report, url: `${API_BASE}/reports/${activeAnalysis.result.pdf_report}` }] : []),
                  ...(activeAnalysis.result.txt_report ? [{ type: 'txt', filename: activeAnalysis.result.txt_report, url: `${API_BASE}/reports/${activeAnalysis.result.txt_report}` }] : []),
                ]} />
              </div>
            </>
          ) : activeAnalysis?.status === 'failed' ? (
            <div className="error-state">
              <h3>Analysis Failed</h3>
              <pre>{activeAnalysis.error}</pre>
            </div>
          ) : (
            <div className="empty-state">
              <p>Results will appear here after analysis completes</p>
            </div>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>LexIndia AI — For legal research, educational and demonstration purposes only. Not a substitute for qualified legal advice.</p>
      </footer>
    </div>
  );
}

export default App;