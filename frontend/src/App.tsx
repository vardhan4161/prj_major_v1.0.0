import examples from './examples.json'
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

type Preview = {answer:string; verification:{summary:string}; note:string}

interface AnalysisResult {
  stage_status?: Record<string,string>;
  preview?: Preview;
  assessment?: {profile:string,counts:Record<string,number>,missing:string[],conflicts:{field:string,detail:string}[]}
  findings?: {priority?:string,actions?:string[],label?:string,ai_note?:string,number:number,page:number,start:number,end:number,text:string,obligations:string[],references:string[],candidate_titles:Record<string,string>,candidates:string[],issues:{status:string,topic:string,reason:string}[]}[]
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
  generation?: {status: string; model?: string; finish_reason?: string; max_tokens?: number};
  latency_ms: number;
  pdf_report: string | null;
  txt_report: string | null;
  error: string | null;
}

type InputType = 'question' | 'contract';
type RAGMode = 'standard' | 'agentic';

interface AnalysisState {
  preview?: Preview;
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

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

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
  { id: 'CLAUSE_ANALYSIS', label: 'Review all clauses', icon: '📋' },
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
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed' | 'fallback';
  isActive: boolean;
}) {
  const statusColors = {
    pending: 'var(--color-pending)',
    running: 'var(--color-running)',
    completed: 'var(--color-completed)',
    skipped: 'var(--color-skipped)',
    fallback: 'var(--color-skipped)',
    failed: 'var(--color-failed)',
  };

  const statusLabels = {
    pending: '⏳',
    running: '⚡',
    completed: '✅',
    skipped: '⏭️',
    fallback: '↩',
    failed: '❌',
  };

  return (
    <div className={`stage-item ${status} ${isActive ? 'active' : ''}`}>
      <div className="stage-icon" style={{ backgroundColor: statusColors[status] }}>
        {statusLabels[status]}
      </div>
      <div className="stage-info">
        <div className="stage-label">{stage.icon} {stage.label}</div>
        <div className="stage-status">{status === 'fallback' ? 'Check coverage' : status.charAt(0).toUpperCase() + status.slice(1)}</div>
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

function FinalAnswer({ answer, evidence, verification, preview=false }: {
  preview?: boolean;
  answer: string | null;
  evidence: any[];
  verification: any;
}) {
  if (!answer) return <div className="no-answer">No answer generated yet</div>;

  const sourceNames = new Map(evidence?.map(e=>[e.source_id,e.provision?.split('.')[0]]))
  const formatted = answer.split('\n').map((raw,i)=>{
    const line = raw.replace(/\*\*([^*]+)\*\*/g,'$1')
      .replace(/\[SOURCE:\s*([^:\]]+)(:[^\]]+)?\]/g,(_,id,part)=>'['+(sourceNames.get(id)||id)+(part||'')+']')
    if (/^https?:\/\/\S+$/.test(line)) return <div key={i}><a href={line} target="_blank" rel="noreferrer">Open source document</a></div>
    if (/^(#{1,6}\s|\d+\. .* \|  Article)/.test(line)) return <h4 key={i}>{line.replace(/^#+\s*/,'')}</h4>
    return <div key={i} className={line.startsWith('Example —')?'legal-example':''}>{line || <br/>}</div>
  })

  return (
    <div className="final-answer">
      <div className="answer-header">
        <h3>{preview ? 'Local answer' : 'Final Answer'}</h3>
        {verification && (
          <span className={`verification-badge ${verification.overall_strength || 'unknown'}`}>
            Verification: {verification.overall_strength}
          </span>
        )}
      </div>
      <div className="answer-content" style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{formatted}</div>

      {evidence && evidence.length > 0 && (
        <details className="evidence-section">
          <summary>Retrieved Evidence ({evidence.length} items)</summary>
          <div className="evidence-list">
            {evidence.map((ev, idx) => (
              <div key={idx} className="evidence-item">
                <div className="evidence-source">
                  <strong>{ev.provision?.split('.')[0] || ev.source_id || 'Unknown'}</strong> ({ev.type || 'unknown'})
                </div>
                {ev.url && <a href={ev.url} target="_blank" rel="noreferrer">Open source</a>}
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
          {trace.map((tc, idx) => (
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

const blankFacts={agreement:'',receipt:'',paid:'',parties:'',jurisdiction:'Unknown',guarantee:'unknown',confirmed:false}
type Entry = {id:string, number:string, title:string, omitted:boolean}
function LawPicker({choose}:{choose:(q:string)=>void}) {
  const [book,setBook]=useState('IPC')
  const [entries,setEntries]=useState<Entry[]>([])
  const [notice,setNotice]=useState('')
  const [entry,setEntry]=useState('')
  const [parts,setParts]=useState<string[]>([])
  const [part,setPart]=useState('')
  const prefix=book==='COI'?'Article ':book+' '
  useEffect(()=>{
    const abort=new AbortController()
    fetch(API_BASE+'/laws/'+book,{signal:abort.signal})
      .then(r=>{if(!r.ok)throw Error();return r.json()})
      .then(data=>{setEntries(data.entries);setNotice(data.notice)})
      .catch(()=>{if(!abort.signal.aborted)setNotice('Cannot load the law index. Check the API connection.')})
    return ()=>abort.abort()
  },[book])
  useEffect(()=>{
    if(!entry)return
    const abort=new AbortController()
    fetch(API_BASE+'/sources/'+entry,{signal:abort.signal}).then(r=>r.json())
      .then(d=>setParts(Object.keys(d.parts))).catch(()=>{if(!abort.signal.aborted)setParts([])})
    return ()=>abort.abort()
  },[entry])
  const suffix=(key:string)=>key.split('.').map(s=>'('+s+')').join('')
  const selected=entries.find(e=>e.id===entry)
  return <details className="law-picker">
    <summary>Browse sections and articles</summary>
    <label>Law<select className="input-select" value={book} onChange={e=>{
      setBook(e.target.value);setEntries([]);setNotice('');setEntry('');setPart('');setParts([])
    }}><option value="IPC">Indian Penal Code</option><option value="COI">Constitution of India</option><option value="MVA">Motor Vehicles Act</option><option value="BNS">Bharatiya Nyaya Sanhita</option><option value="ITA">Information Technology Act</option><option value="TPA">Transfer of Property Act</option><option value="IPA">Indian Partnership Act</option><option value="ACA">Arbitration and Conciliation Act</option><option value="COW">Code on Wages</option><option value="CAL">Child and Adolescent Labour Act</option><option value="CPA">Consumer Protection Act</option><option value="HMA">Hindu Marriage Act</option><option value="POCSO">POCSO Act</option><option value="REG">Registration Act</option><option value="ICA">Indian Contract Act</option></select></label>
    <small>{notice}</small>
    <label>Provision<select className="input-select" value={entry} onChange={e=>{
      const d=entries.find(x=>x.id===e.target.value)
      setEntry(e.target.value);setParts([]);setPart('')
      if(d)choose(prefix+d.number)
    }}><option value="">Choose from {entries.length} entries</option>
    {entries.map(e=><option key={e.id} value={e.id}>{e.title}{e.omitted?' (omitted or repealed)':''}</option>)}</select></label>
    {selected && parts.length>0 && <label>Part<select className="input-select" value={part} onChange={e=>{
      setPart(e.target.value);choose(prefix+selected.number+(e.target.value?suffix(e.target.value):''))
    }}><option value="">Full text</option>{parts.map(key=><option key={key} value={key}>{suffix(key)}</option>)}</select></label>}
    <small>Choose a provision, then start analysis. You can also type IPC 376(2)(a), IPC 302 to 305 or Article 19(1)(a).</small>
  </details>
}

function App() {
  const [reading,setReading]=useState<{title:string,body:string,url:string}|null>(null)
  const [source,setSource]=useState('sample')
  const [busy,setBusy]=useState(false)
  const [problem,setProblem]=useState('')
  const [modelMode,setModelMode]=useState('local')
  const [ollama,setOllama]=useState('Checking Ollama…')
  useEffect(()=>{
    if(modelMode!=='local') return
    const controller=new AbortController()
    const check=()=>fetch(API_BASE+'/ollama',{signal:controller.signal})
      .then(r=>r.json()).then(data=>setOllama(data.available?'Qwen3 4B ready on this computer':data.message+'. Using local retrieval only.'))
      .catch(()=>{if(!controller.signal.aborted)setOllama('Unable to check Ollama')})
    void check()
    const timer=setInterval(check,15000)
    return ()=>{clearInterval(timer);controller.abort()}
  },[modelMode])
  const [facts,setFacts]=useState(blankFacts)
  const [inspection,setInspection]=useState<{clauses:number,dates:{date:string,context:string}[]}|null>(null)
  function resetFacts(){setFacts(blankFacts);setInspection(null);setProblem('')}
  function updateFact(k:string,value:string){setFacts({...facts,[k]:value,confirmed:false})}
  const [retry,setRetry]=useState(0)
  const [analyses, setAnalyses] = useState<Map<string, AnalysisState>>(new Map());
  const [activeAnalysisId, setActiveAnalysisId] = useState<string | null>(null);
  const [inputType, setInputType] = useState<InputType>('question');
  const [ragMode, setRagMode] = useState<RAGMode>('agentic');
  const [questionInput, setQuestionInput] = useState(DEMO_QUESTION);
  const [contractInput, setContractInput] = useState(DEMO_CONTRACT);
  const checking=inputType==='contract' && !!contractInput.trim() && !inspection && !problem
  useEffect(()=>{
    if(inputType!=='contract'||!contractInput.trim()||inspection){
      return
    }
    const controller=new AbortController()
    const timer=setTimeout(async()=>{
      try {
        const res=await fetch(API_BASE+'/inspect-contract',{method:'POST',signal:controller.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({input_type:'contract',input_data:contractInput})})
        const data=await res.json()
        if(!res.ok)throw Error(data.detail)
        if(controller.signal.aborted)return
        setFacts({...blankFacts,...data.suggestions,confirmed:false})
        setInspection(data)
        setProblem('')
      }catch{
        if(!controller.signal.aborted)setProblem('Could not extract details. Retry or enter them manually.')
      }
    },350)
    return ()=>{clearTimeout(timer);controller.abort()}
  },[inputType,contractInput,inspection,retry])
  const [isHealthy, setIsHealthy] = useState(false);

  const streams = useRef(new Map<string, EventSource>());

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
    const open = streams.current
    return () => {
      open.forEach(stream=>stream.close())
      open.clear()
    };
  }, []);

  const startAnalysis = async () => {
    const inputData = inputType === 'question' ? questionInput : contractInput;
    if (!inputData.trim()) {
      alert('Please enter a question or select a contract');
      return;
    }

    const analysisId = crypto.randomUUID();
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
        body: JSON.stringify({ input_type: inputType, input_data: inputData, rag_mode: ragMode, model_mode: modelMode, facts:inputType==='contract'?{...facts,agreement:facts.agreement||null,receipt:facts.receipt||null,paid:facts.paid||null}:{} }),
      });

      if (!res.ok) {
        const info = await res.json().catch(() => null)
        throw new Error(info?.detail ? JSON.stringify(info.detail) : 'No response from the API. Check the backend on port 8001.')
      }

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
      setActiveAnalysisId(current => current === analysisId ? actualId : current);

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

    const es = new EventSource(`${API_BASE}/analyze/${analysisId}/events`);
    streams.current.set(analysisId, es);

    // Listen for specific event types
    const eventTypes = [
      'stage_start', 'stage_complete', 'stage_skip', 'stage_error',
      'tool_call', 'retrieval_result', 'verification_result',
      'llm_generation', 'report_generated', 'final_answer', 'error'
    ];

    eventTypes.forEach(type => {
      es.addEventListener(type, (event) => {
        try {
          if (!event.data) return;
          const data: WorkflowEvent = JSON.parse(event.data);
          setAnalyses(prev => {
            const next = new Map(prev);
            const analysis = next.get(analysisId);
            if (analysis) {
              const newEvents = [...analysis.events, data];
              const stage = data.stage;

              let progress = analysis.progress;
              const stages = inputType === 'question' ? STAGES : CONTRACT_STAGES;
              const stageIndex = stages.findIndex(s => s.id === stage);
              if (stageIndex >= 0) {
                progress = ((stageIndex + 1) / stages.length) * 100;
              }
              next.set(analysisId, {
                ...analysis,
                events: newEvents,
                preview: data.metadata?.preview ?? analysis.preview,
                currentStage: stage,
                progress,
                status: type === 'error' ? 'failed' : 'running',
                error: type === 'error' ? data.message : null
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
      streams.current.delete(analysisId);
      pollResults(analysisId);
    };
  };

  const pollResults = async (analysisId: string) => {
    let failures = 0;
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/analyze/${analysisId}/result`);
        if (!res.ok) throw new Error('Unable to read the analysis result')
        const data: AnalysisResult = await res.json();
        failures = 0
        if (data.status !== 'completed' && data.status !== 'failed') {
          if (data.preview) setAnalyses(prev=>{
            const next=new Map(prev)
            const entry=next.get(analysisId)
            if(entry) next.set(analysisId,{...entry,preview:data.preview})
            return next
          })
          setTimeout(poll, 2000)
          return
        }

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
      } catch {
        if (++failures < 3) {
          setTimeout(poll, 3000)
          return
        }
        setAnalyses(prev => {
          const next = new Map(prev)
          const entry = next.get(analysisId)
          if (entry && !entry.result) next.set(analysisId, {...entry,status:'failed',error:'Lost connection to the analysis. Check the backend window and try again.'})
          return next
        })
      }
    };
    poll();
  };

  const activeAnalysis = activeAnalysisId ? analyses.get(activeAnalysisId) : null;
  const pending = [...analyses.values()].filter(a=>a.status==='starting'||a.status==='running')
  const duplicate = pending.some(a=>a.inputType===inputType && a.inputData.trim()===(inputType==='question'?questionInput:contractInput).trim())
  const stages = (activeAnalysis?.inputType ?? inputType) === 'question' ? STAGES : CONTRACT_STAGES;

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
                  onChange={() => {setModelMode(m=>m==='cloud'?'local':m); setInputType('question')}}
                />
                <span>🔍 Legal Question</span>
              </label>
              <label className={`mode-btn ${inputType === 'contract' ? 'active' : ''}`}>
                <input
                  type="radio"
                  name="inputType"
                  value="contract"
                  checked={inputType === 'contract'}
                  onChange={() => {setModelMode(m=>m==='cloud'?'local':m); setInputType('contract')}}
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
            {inputType==='question' && <LawPicker choose={q=>{setQuestionInput(q);setModelMode(m=>m==='cloud'?'local':m)}}/>}
            {inputType==='question' && <label className="law-picker">Try a sample question
              <select className="input-select" value="" disabled={busy} onChange={e=>{
                setQuestionInput(e.target.value)
                setModelMode(m=>m==='cloud'?'local':m)
              }}>
                <option value="">Choose an example</option>
                {examples.map(([question])=><option key={question} value={question}>{question}</option>)}
              </select>
            </label>}
            <label className="law-picker">Answer mode
              <select className="input-select" value={modelMode} disabled={busy} onChange={e=>setModelMode(e.target.value)}>
                <option value="local">Local Ollama · qwen3:4b</option>
                <option value="retrieval">Retrieval only</option>
                <option value="cloud">Configured cloud provider</option>
              </select>
            </label>
            <p role="status">{modelMode==='local'?ollama:modelMode==='cloud'?'Sends your input and evidence to the external provider.':'No model calls.'}</p>
            {inputType==='contract' && modelMode==='local' && <p>Qwen reviews clause excerpts in batches of up to 12. The report shows which clauses received AI notes.</p>}
            {inputType === 'question' ? (
              <textarea
                value={questionInput}
                onChange={(e) => setQuestionInput(e.target.value)}
                placeholder="Enter your legal question..."
                rows={4}
                className="input-textarea"
              />
            ) : (
              <fieldset className="review-form" disabled={busy}>
                <label>Contract
                  <select className="input-select" value={source} onChange={e=>{
                    setSource(e.target.value); setContractInput(e.target.value==='sample'?DEMO_CONTRACT:e.target.value==='example'?'Agreement between Buyer and Supplier.\nClause 1: The buyer’s rights expire after six months.\nClause 2: The client must pay each invoice within 45 days of receipt.':'')
                    resetFacts()
                  }}>
                    <option value="sample">Sample service agreement</option>
                    <option value="example">Expiry and payment example</option>
                    <option value="custom">Upload or paste text</option>
                  </select>
                </label>
                {source==='example' && <p>{contractInput}</p>}
                {source==='custom' && <>
                  <input aria-label="Upload contract" className="file-input" type="file" accept=".txt,.pdf,.docx" disabled={busy}
                    onChange={async e=>{
                      const file=e.target.files?.[0]; if(!file)return
                      const form=new FormData();form.append('file',file)
                      setBusy(true);resetFacts();setContractInput('')
                      try{
                        const res=await fetch(API_BASE+'/upload-contract',{method:'POST',body:form})
                        const data=await res.json()
                        if(!res.ok)throw Error(data.detail)
                        setContractInput(data.content)
                      }catch(err){setProblem(String(err))}finally{setBusy(false)}
                    }}/>
                  <textarea className="input-textarea" aria-label="Full contract text" rows={6} value={contractInput}
                    placeholder="Paste full contract text" onChange={e=>{setContractInput(e.target.value);resetFacts()}}/>
                </>}
                {checking && <p role="status">Reading contract details…</p>}
                {problem && !inspection && contractInput.trim() && <button type="button" onClick={()=>{setProblem('');setRetry(n=>n+1)}}>Retry extraction</button>}
                <fieldset disabled={checking} style={{border:0,padding:0,minWidth:0}}>
                {problem && <p role="alert">{problem}</p>}
                {inspection && <>
                  <strong>{inspection.clauses} clauses found</strong><p>Review the suggested details. Missing or ambiguous dates stay blank.</p>
                  <details><summary>Date suggestions ({inspection.dates.length})</summary>
                    <small>Numeric dates use day/month/year. Check the surrounding text.</small>
                    {inspection.dates.map((d,i)=><p key={i}><b>{d.date}</b> {d.context}</p>)}
                  </details>
                </>}
                <label>Parties<input className="input-select" value={facts.parties} onChange={e=>updateFact('parties',e.target.value)}/></label>
                <label>Governing jurisdiction<select className="input-select" value={facts.jurisdiction} onChange={e=>updateFact('jurisdiction',e.target.value)}>
                  <option>Unknown</option><option>India</option><option>Other</option>
                </select></label>
                <label>Agreement type<select className="input-select" value={facts.guarantee} onChange={e=>updateFact('guarantee',e.target.value)}>
                  <option value="unknown">Unconfirmed</option><option value="ordinary">Ordinary agreement</option><option value="bank">Institutional guarantee</option>
                </select></label>
                {(['agreement','receipt','paid'] as const).map((k,i)=><label key={k}>{['Agreement date','Invoice receipt date','Payment date'][i]}
                  <input type="date" className="input-select" value={facts[k]} onChange={e=>updateFact(k,e.target.value)}/>
                </label>)}
                <label><input type="checkbox" checked={facts.confirmed} onChange={e=>setFacts({...facts,confirmed:e.target.checked})}/> I checked the facts above for this contract.</label>
                <small>Leave uncertain facts blank. Confirm the details above to enable dated Section 28 checks. Payment dates apply to one invoice.</small>
                </fieldset>
              </fieldset>
            )}
          </div>

          <div className="panel-section">
            <button
              onClick={startAnalysis}
              disabled={busy || (inputType==='contract' && (checking || !contractInput.trim())) || duplicate || pending.length>=2}
              className="start-btn"
            >
              {duplicate ? 'Analysis running…' : pending.length>=2 ? 'Two analyses running…' :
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
                const event = [...activeAnalysis.events].reverse().find(e => e.stage === stage.id);
                const status = activeAnalysis.result?.stage_status?.[stage.id] ?? event?.status ?? (activeAnalysis.status==='completed'?'skipped': (idx === 0 && activeAnalysis.status !== 'idle' ? 'running' : 'pending'));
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

              {activeAnalysis.result.error && <p role="alert">{activeAnalysis.result.error}</p>}
              {activeAnalysis.result.assessment && <section className="generation-info">
                <strong>{activeAnalysis.result.assessment.profile} · Review priorities</strong>
                <span>{Object.entries(activeAnalysis.result.assessment.counts).map(([key,n])=>key+' '+n).join(' · ')}</span>
                {activeAnalysis.result.assessment.conflicts.map(c=><p key={c.field}><b>Possible conflict in {c.field.toLowerCase()}</b> — {c.detail}</p>)}
                <span>Topics not detected — {activeAnalysis.result.assessment.missing.join(', ')||'None on this checklist'}</span>
                <small>Check the full document and annexes. Topics may be optional. Review priority does not determine validity.</small>
              </section>}
              {activeAnalysis.result.findings?.map(r=><details key={r.number} className="finding">
                <summary>{r.label || 'Clause '+r.number} · {r.priority} priority</summary>
                {r.actions?.map(action=><p key={action}><b>Review action</b> — {action}</p>)}
                {r.ai_note && <p><b>AI note for review</b> {r.ai_note}</p>}
                <p>Page {r.page}, offsets {r.start}–{r.end}</p>
                {r.issues.map(i=><p key={i.topic}><b>{i.topic}</b> {i.reason}</p>)}
                <p>{r.obligations.join(' ')}</p>
                <p>{r.references.join(', ')}</p>
                {r.candidates.map(id=><button key={id} onClick={async()=>{
                  const res=await fetch(API_BASE+'/sources/'+id)
                  if(res.ok){const doc=await res.json();setReading(doc)}
                }}>{r.candidate_titles[id]}</button>)}
                <details><summary>Original clause</summary><p>{r.text}</p></details>
              </details>)}
              {reading && <dialog open className="source-reader"><button onClick={()=>setReading(null)}>Close</button><h3>{reading.title}</h3><p>{reading.body}</p><a href={reading.url} target="_blank" rel="noreferrer">Source</a></dialog>}
              <div className="tab-content">
                {activeAnalysis.result.generation && (activeAnalysis.inputType==='question' || activeAnalysis.result.generation.status!=='Local research') && (
                  <div className="generation-info">
                    <strong>{activeAnalysis.result.generation.status}</strong>
                    {activeAnalysis.result.generation.model && <span>{activeAnalysis.result.generation.model} · Finish {activeAnalysis.result.generation.finish_reason} · Budget {activeAnalysis.result.generation.max_tokens} tokens</span>}
                    <span>{activeAnalysis.result.verification_result?.summary}</span>
                  </div>
                )}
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
          ) : activeAnalysis?.preview && activeAnalysis.status === 'running' ? (
            <div className="tab-content">
              <div className="generation-info" role="status">
                <strong>Local answer ready</strong>
                <span>{activeAnalysis.preview.verification.summary}</span>
                <span>{activeAnalysis.preview.note}</span>
              </div>
              <FinalAnswer preview answer={activeAnalysis.preview.answer} evidence={[]} verification={null} />
            </div>
          ) : activeAnalysis?.status === 'failed' ? (
            <div className="error-state">
              <h3>Analysis Failed</h3>
              <pre>{activeAnalysis.error}</pre>
            </div>
          ) : (
            <div className="empty-state">
              <p role="status">{activeAnalysis?.events.at(-1)?.message || 'Results will appear here after analysis completes'}</p>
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
