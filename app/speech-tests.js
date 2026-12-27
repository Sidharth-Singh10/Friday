import { useState } from "react";

const db = value=>Math.max(-80,Math.min(0,Math.round(20*Math.log10(value || .0001))));

export function detection({adaptive,threshold,manualDb}) {
  return {adaptive,threshold:adaptive ? threshold : 10**(manualDb/20)};
}

export function Sensitivity({prefs,update}) {
  const {manualDb,adaptive} = prefs;
  return <div className="thresholdControl">
    <label>Adaptive detection<input type="checkbox" role="switch" checked={adaptive}
      onChange={e=>update({adaptive:e.target.checked})}/></label>
    <label className="thresholdSlider">
      <span>Manual threshold <strong>{manualDb} dBFS</strong></span>
      <input type="range" aria-label="Manual threshold" min="-70" max="-20" step="1"
        value={manualDb} aria-valuetext={`${manualDb} dBFS`}
        onChange={e=>update({manualDb:Number(e.target.value),adaptive:false})}/>
      <span>−70 · More sensitive <span>−20 · Less sensitive</span></span>
    </label>
    {adaptive && <small>Moving the slider switches to manual detection.</small>}
  </div>;
}

function Level({meter}) {
  const level = db(meter?.rms);
  const threshold = db(meter?.threshold);
  return <div className="testLevel">
    <div>Mic level <span>{meter ? `${level} dBFS` : "—"}</span></div>
    <div role="meter" aria-label="Microphone level" aria-valuemin={-80} aria-valuemax={0}
      aria-valuenow={level} aria-valuetext={`${level} dBFS`}
      style={{"--level":`${(level+80)*1.25}%`,"--gate":`${(threshold+80)*1.25}%`}}/>
    <small>{meter ? `Detection threshold: ${threshold} dBFS` : "Waiting for microphone input"}</small>
  </div>;
}

export function SpeechTests({prefs,save,configure,running,start,stop,warmStage,AudioSettings,SpokenCaption}) {
  const [mode,setMode] = useState("stt");
  const [options,setOptions] = useState({...prefs,echo:true,suppression:true});
  const [cal,setCal] = useState(null);
  const [saved,setSaved] = useState(false);
  const [text,setText] = useState("Hello! What is attention?");
  const [meter,setMeter] = useState(null);
  const [state,setState] = useState({});
  const [history,setHistory] = useState([]);
  const stt = mode==="stt";
  const wake = mode==="wake_test";
  const update = changes=>{
    setOptions(old=>({...old,...changes}));
    setSaved(false);
    if ("microphone" in changes || "echo" in changes || "suppression" in changes) setCal(null);
  };
  const patch = data=>setState(old=>({...old,...data}));
  function adjust(changes) {
    update(changes);
    if (running) configure(detection({...options,...changes})).catch(err=>patch({error:String(err)}));
  }
  function calibrate() {
    setCal({busy:true});
    setState({status:"Listening"});
    configure({calibrate:true}).catch(err=>setCal({error:String(err)}));
  }
  function receive(e) {
    switch(e.type) {
      case "standby": patch({status:"Standby"}); break;
      case "wake_paused": patch({status:"Microphone paused"}); break;
      case "wake_retry": patch({status:"Reconnecting…"}); break;
      case "wake_detected": patch({hit:`Detected “${e.phrase}” · ${e.verify_ms} ms verification`}); break;
      case "wake_rejected": patch({hit:"Candidate rejected"}); break;
      case "input_level": setMeter(e); break;
      case "calibration": setCal(e); break;
      case "microphone_open": patch({status:"Listening"}); break;
      case "listening": setState({status:"Hearing",detection:e.detection_ms}); break;
      case "partial": patch({status:"Transcribing",partial:e.text,first:e.first_ms}); break;
      case "transcript":
        setHistory(old=>[e,...old.slice(0,49)]);
        patch({status:"Listening",partial:"",quiet:e.quiet_ms});
        break;
      case "error":
      case "discarded": patch({error:e.message,status:stt?"Listening":""}); break;
      case "worker_exit": setCal(null);patch({error:"Voice worker exited. Try again."}); break;
      case "speech_buffer": patch({status:"Playing",buffer:e.turn_ms}); break;
      case "caption_word": patch({word:e.index}); break;
      case "synthesis_complete": patch({speed:e.speed,duration:e.audio_ms}); break;
      case "stopped": setCal(old=>old?.busy ? null : old);setMeter(null);patch({status:"",word:undefined}); break;
    }
  }
  function run() {
    if (running) return stop();
    const {microphone,speakers,echo,suppression} = options;
    setState({});
    setMeter(null);
    start({microphone:microphone || null,speakers:speakers || null,...detection(options),
      test:wake ? {mode,wake:prefs.wake} : stt ? {mode,echo,suppression} : {mode,text:text.trim()}},receive);
  }
  return <section className="speechTests">
    <div className="testSwitch">
      {["stt","tts","wake_test"].map(key=><button key={key} disabled={running} aria-pressed={mode===key}
        onClick={()=>{setMode(key);setState({});setMeter(null);}}>
        {key==="wake_test"?"Wake words":key==="stt"?"STT · Microphone":"TTS · Speaker"}
      </button>)}
    </div>
    {!running && <p>{wake?`Say ${prefs.wake.phrases.join(" or ")}. Local detection only, no replies.`:stt?"Start listening to see the meter and calibrate your mic.":"Type what Friday should read aloud. The mic stays off."}</p>}
    <fieldset disabled={running} hidden={stt && running}>
      <AudioSettings mode={wake?"stt":mode} prefs={options} update={update}/>
      {wake ? null : stt ? <>
        <details>
          <summary>Audio processing</summary>
          {[["echo","Echo cancellation"],["suppression","Noise suppression"]].map(([key,name])=>{
            const unavailable = key==="suppression" && !options.echo;
            return <label key={key}>{name}<input type="checkbox" role="switch" disabled={unavailable}
              checked={!unavailable && options[key]} onChange={e=>update({[key]:e.target.checked})}/></label>;
          })}
        </details>
      </> : <textarea aria-label="Text to speak" rows={3} maxLength={500} value={text}
        onChange={e=>{setText(e.target.value);setState({});}}/>}
    </fieldset>
    <div className="testActions">
      <button className="primary" disabled={!running && mode==="tts" && !text.trim()} onClick={run}>
        {running?"Stop":stt || wake?"Start listening":state.speed?"Replay":"Speak"}
      </button>
      <span role="status">{running ? cal?.busy ? "Measuring… Stay quiet for 3 seconds." : state.status || warmStage || "Starting…" : "Stopped"}</span>
    </div>
    {stt && running && <Level meter={meter}/>}
    {stt && <>
      <fieldset disabled={cal?.busy || (running && !meter)}>
        <Sensitivity prefs={options} update={adjust}/>
        <div className="thresholdActions">
          <button disabled={!running} onClick={calibrate}>Auto-calibrate</button>
          <button disabled={saved} onClick={()=>{
            save({adaptive:options.adaptive,manualDb:options.manualDb});
            setSaved(true);
          }}>{saved?"Saved as default":"Save as default"}</button>
        </div>
      </fieldset>
      {cal?.error && <p role="alert">{cal.error}</p>}
      {cal?.recommended_db!=null && <div className="recommendation">
        <span role="status">Room noise: {cal.noise_db} dBFS<br/>Recommended: {cal.recommended_db} dBFS</span>
        <button disabled={(running && !meter) || (!options.adaptive && options.manualDb===cal.recommended_db)}
          onClick={()=>adjust({adaptive:false,manualDb:cal.recommended_db})}>
          {!options.adaptive && options.manualDb===cal.recommended_db ? "Applied" : "Apply"}
        </button>
      </div>}
    </>}
    {state.error && <p role="alert">{state.error}</p>}
    {wake ? <p role="status">{state.hit}</p> : stt ? <>
      {state.partial && <p className="captionPreview">{state.partial}</p>}
      {state.detection && <small>Gate {state.detection} ms · First text {state.first ?? "—"} ms · End pause {state.quiet ?? "—"} ms</small>}
      {!!history.length && <>
        <button className="clear" onClick={()=>setHistory([])}>Clear transcripts</button>
        <ol>{history.map((item,i)=><li key={history.length-i}>{item.text}
          <small>{item.first_ms} ms to first text · {item.quiet_ms} ms pause</small></li>)}</ol>
      </>}
    </> : <>
      {running && <div className="excerpt"><SpokenCaption text={text.trim()} word={state.word}/></div>}
      {state.buffer!=null && <small>First audio buffer {state.buffer} ms
        {state.speed && ` · ${state.speed}× real time · ${(state.duration/1000).toFixed(2)} s audio`}</small>}
    </>}
  </section>;
}
