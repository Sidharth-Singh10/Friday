import { memo, useState, useSyncExternalStore } from "react";
import { ChevronDown, ScrollText, X } from "lucide-react";

const levels = ["error","warn","info","debug","trace"];
const clock = new Intl.DateTimeFormat(undefined,{hourCycle:"h23",hour:"2-digit",
  minute:"2-digit",second:"2-digit",fractionalSecondDigits:3});

function severity({level,type,message}) {
  const explicit = String(level).toLowerCase().replace(/^warning$/, "warn");
  if (levels.includes(explicit)) return explicit;
  if (type==="error" || type.endsWith("_failed")) return "error";
  if (/_(stale|invalidated|unavailable)$/.test(type) || type==="discarded") return "warn";
  if (type.endsWith("_stderr") || type==="voice_stdout") {
    if (/error\b|exception\b|\bfatal\b|traceback/i.test(message)) return "error";
    if (/warning\b|\bwarn\b/i.test(message)) return "warn";
    if (/\bdebug\b/i.test(message)) return "debug";
  }
  if (["caption_word","partial","delta"].includes(type)) return "trace";
  if (["candidate","followups","endpoint_candidate","speech_buffer","cache_reason"].includes(type)) return "debug";
  return "info";
}

// Keep the session in memory. Only notify a mounted log viewer, in batches,
// so high-frequency speech events don't re-render the workspace.
let entries = [];
const knownTypes = new Set();
let sequence = 0;
let timer;
const subscribers = new Set();
function notify() {
  timer = null;
  subscribers.forEach(fn=>fn());
}
function subscribe(fn) {
  subscribers.add(fn);
  return ()=>subscribers.delete(fn);
}
export function logEvent(event) {
  knownTypes.add(event.type);
  entries.push({id:++sequence, at:Date.now(), level:severity(event), type:event.type, event});
  if (subscribers.size && !timer) timer = setTimeout(notify,120);
}
export function clearLogs() {
  entries = [];
  knownTypes.clear();
  clearTimeout(timer);
  notify();
}

export function captureLogs() {
  const failure = e=>logEvent({type:"runtime_error",level:"error",
    message:e.message || String(e.reason),stack:e.error?.stack || e.reason?.stack});
  window.addEventListener("error",failure);
  window.addEventListener("unhandledrejection",failure);
  const originals = {};
  for (const method of ["log","info","debug","warn","error","trace"]) {
    originals[method] = console[method];
    console[method] = (...args)=>{
      originals[method].apply(console,args);
      const message = args.map(value=>{
        try {
          if (value instanceof Error) return value.stack || value.message;
          return typeof value==="object" ? JSON.stringify(value) : String(value);
        } catch { return "[Unserializable value]"; }
      }).join(" ");
      logEvent({type:"console",level:method==="log"?"info":method,message});
    };
  }
  logEvent({type:"app_ready",message:"Friday interface ready"});
  return ()=>{
    window.removeEventListener("error",failure);
    window.removeEventListener("unhandledrejection",failure);
    Object.assign(console,originals);
  };
}

const LogLine = memo(function LogLine({row}) {
  const [expanded,setExpanded] = useState(false);
  const {event,level,at,type} = row;
  const preview = event.message ?? event.text ?? event.name ?? event.topic ?? event.answer ?? event.status ??
    (event.index!=null ? `Word ${event.index+1}` : event.turn_ms!=null ? `${event.turn_ms} ms` : event.model);
  return <details className="logLine" onToggle={e=>setExpanded(e.currentTarget.open)}>
    <summary>
      <div><time>{clock.format(at)}</time><strong data-level={level}>{level}</strong><ChevronDown size={14}/></div>
      <code>{type}</code>
      {preview!=null && <span>{String(preview)}</span>}
    </summary>
    {expanded && <pre>{JSON.stringify(event,null,2)}</pre>}
  </details>;
});

const pageSize = 75;
function LogList({level,type,reset,count}) {
  const [limit,setLimit] = useState(pageSize);
  const matching = level || type ? entries.filter(row=>
    (!level || row.level===level) && (!type || row.type===type)) : entries;
  return <>
    <div className="logStats">
      <span>{matching.length} of {count} · This session</span>
      <button disabled={!count} onClick={clearLogs}>Clear logs</button>
    </div>
    <div className="logFeed">
      {!matching.length && <div className="empty">
        <p>{count ? "No logs match these filters." : "Waiting for events…"}</p>
        {(level || type) && <button onClick={reset}>Reset filters</button>}
      </div>}
      {matching.slice(-limit).reverse().map(row=><LogLine key={row.id} row={row}/>)}
      {matching.length>limit && <button className="older" onClick={()=>setLimit(n=>n+pageSize)}>
        Show older logs
      </button>}
    </div>
  </>;
}

export function LogsPanel({filters,setFilters,close}) {
  const {level,type} = filters;
  const count = useSyncExternalStore(subscribe,()=>entries.length,()=>0);
  const types = [...knownTypes].sort();
  if (type && !types.includes(type)) types.push(type);
  const reset = ()=>setFilters({level:"",type:""});
  return <div className="logsPanel">
    <div className="panelHead">
      <ScrollText size={20}/><h2>Logs</h2>
      <button className="tool" aria-label="Close logs" onClick={close}><X size={20}/></button>
    </div>
    <div className="logFilters">
      <label>Level<select value={level} onChange={e=>setFilters({level:e.target.value,type})}>
        <option value="">All levels</option>
        {levels.map(name=><option value={name} key={name}>{name.toUpperCase()}</option>)}
      </select></label>
      <label>Type<select value={type} onChange={e=>setFilters({level,type:e.target.value})}>
        <option value="">All types</option>
        {types.map(name=><option key={name}>{name}</option>)}
      </select></label>
    </div>
    <LogList key={`${level}:${type}`} level={level} type={type} reset={reset} count={count}/>
  </div>;
}
