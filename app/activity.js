import { memo } from "react";
import { Activity, ChevronDown, X } from "lucide-react";

// The engine serializes replies. A candidate is only a lookup, never proof of use.
export function track(rows, event) {
  const current = rows[0];
  if (event.type === "clear") return [];
  if (event.type === "transcript" || event.type === "typed") {
    return [{question:event.text, at:event.at, typed:event.type==="typed",
      endpoint:event.since_voice_ms}, ...rows.slice(0,49)];
  }
  if (!current || current.end) return rows;
  let patch;
  switch (event.type) {
    case "candidate":
      patch = {score:event.score, reference:event.reference, topic:event.topic, predicted:event.predicted,
        preloaded:event.preloaded, verification:event.verification};
      break;
    case "study_stale": patch = {note:"Expired sources skipped"}; break;
    case "cache_reason": patch = {note:event.message}; break;
    case "study_queued": patch = {queued:event.topic}; break;
    case "study_invalidated": patch = {note:"Changed sources skipped"}; break;
    case "study_unavailable": patch = {note:"Study lookup unavailable"}; break;
    case "route": patch = {route:event.name, routed:event.turn_ms}; break;
    case "delta":
      if (current.first != null) return rows;
      patch = {first:event.turn_ms};
      break;
    case "speech_buffer": patch = {audio:event.turn_ms}; break;
    case "answered": patch = {...event.trace, end:"Complete", total:event.turn_ms}; break;
    case "error": patch = {end:"Failed",note:event.message}; break;
    case "interrupted": case "stopped": patch = {end:"Interrupted"}; break;
    default: return rows;
  }
  return [{...current,...patch}, ...rows.slice(1)];
}

const routes = {
  cached:["Cache hit","Prepared audio"],
  text:["Text cache hit","Local answer"],
  adapt:["Prepared context","Sources + OpenCode"],
  live:["No cache used","Live OpenCode"],
  planner:["Local command","Study planner"],
};
const ms = n => n >= 1000 ? `${(n/1000).toFixed(2)} s` : `${n} ms`;

const clock = new Intl.DateTimeFormat(undefined,{hour:"numeric",minute:"2-digit",second:"2-digit"});
const Turn = memo(function Turn({row, latest}) {
  const [label, method] = routes[row.route] || [row.end ? "Route unknown" : "Processing…"];
  const cached = row.route === "cached";
  const steps = [
    ["Answer path",method],
    ["Study pack",row.topic],
    ["Audio cache",cached ? row.predicted ? "Rolling memory" : row.preloaded ? "Preloaded" : "Saved clip" : null],
    ["Match score",row.score != null && row.score.toFixed(3)],
    ["Verification",row.verification],
    ["After speech",row.endpoint != null && ms(row.endpoint)],
    ["Route selected",row.routed != null && ms(row.routed)],
    [row.typed ? "First model text" : "First text",row.first != null && ms(row.first)],
    ["Audio ready",row.audio != null && ms(row.audio)],
    [row.end,row.total != null ? ms(row.total) : row.end && "—"],
  ];
  return <details open={latest} className="turn">
    <summary>
      <small>{row.typed ? "Keyboard" : "Voice"} · {clock.format(row.at)}<ChevronDown size={16}/></small>
      <strong>{row.question}</strong>
      <span data-route={row.route}>{label}</span>
      {row.end && row.end!=="Complete" && <em> · {row.end}</em>}
    </summary>
    <dl>{steps.map(([key,value])=>value && <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
    {row.reference && <p>{cached || row.route==="adapt" || row.route==="text" ? "Source" : "Candidate only"}: {row.reference}</p>}
    {row.note && <p>{row.note}</p>}
    {row.queued && <p>Queued for idle study: {row.queued}</p>}
  </details>;
});

export function ActivityPanel({rows,open,close}) {
  return <aside id="activity" aria-label="Query activity" inert={!open}>
    <div className="panelHead">
      <Activity size={20}/><h2>Query activity</h2>
      <button className="tool" aria-label="Close activity" onClick={close}><X size={20}/></button>
    </div>
    {!rows.length ? <p>Ask Friday a question to see the cache decision, answer path and timing here.</p> :
      <><p>Last 50 queries this session. Voice timings start at transcription; model timing starts at generation.</p>
      {rows.map((row,i)=><Turn key={row.at} row={row} latest={i===0}/>)}</>}
  </aside>;
}
