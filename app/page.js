"use client";

import { memo, useEffect, useEffectEvent, useLayoutEffect, useReducer, useRef, useState, useSyncExternalStore } from "react";
import { ActivityPanel, track } from "./activity";
import { captureLogs, clearLogs, logEvent, LogsPanel } from "./logs";
import { SpeechTests, Sensitivity, detection } from "./speech-tests";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  ArrowLeft, ArrowUp, BookOpen, Check, ChevronRight, CircleStop, Clock3,
  History, Keyboard, Mic, Plus, Settings2, Square, Trash2, X, Captions, Activity, ScrollText,
} from "lucide-react";
import { animate } from "./particles";
import { paintDust } from "./dust";
import "./friday.css";

const captionFonts = ["Georgia","Space Grotesk","Manrope","IBM Plex Mono"];
const defaults = { model:"opencode-go/deepseek-v4.1-flash#low", threshold:.008, captionFont:"Georgia",
  detail:"medium", companion:false,
  alwaysOn:false, wake:{phrases:["hey friday","hi friday"],threshold:.25,timeout:8,acknowledge:true},
  captions:true, motion:true, remember:false, topic:"", microphone:"", speakers:"", adaptive:true, manualDb:-42 };
const states = {
  standby:"Standby", wake_active:"Hearing", wake_waiting:"Hearing", wake_ack:"Yes, boss!",
  wake_paused:"Microphone paused", wake_retry:"Reconnecting microphone…",
  loading:"Starting", microphone_open:"Ready", listening:"Listening",
  transcript:"Thinking", speech_buffer:"Speaking", interrupted:"Ready",
  answered:"Ready", stopped:"Sleeping", error:"Ready", discarded:"Ready",
};

async function request(data) {
  const {action,text,topic,model} = data;
  logEvent({type:action,action,text,topic,model,status:"started"});
  try {
    const result = await sendRequest(data);
    logEvent({type:action,status:"complete",trace:result?.trace,answer:result?.answer,
      count:Array.isArray(result) ? result.length : undefined});
    return result;
  } catch (error) {
    logEvent({type:action,level:"error",message:String(error)});
    throw error;
  }
}

async function voiceCommand(type,options) {
  logEvent({type,...options});
  try {
    await invoke(type,options);
  } catch (error) {
    logEvent({type,level:"error",message:String(error)});
    throw error;
  }
}

async function sendRequest(data) {
  const reply = isTauri() ? await invoke("desktop_request",{data}) :
    await fetch("/api/friday",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(data)}).then(r => {
        if (!r.ok) throw Error("Open Friday on this computer in the desktop app or at localhost.");
        return r.json();
      });
  if (reply.error) throw Error(reply.error);
  return reply.result;
}

function AudioSettings({prefs,update,mode}) {
  const [devices,setDevices] = useState(null);
  const [failed,setFailed] = useState(false);
  const [refresh,setRefresh] = useState(0);
  useEffect(()=>{
    let active = true;
    request({action:"audio_devices"}).then(result=>{
      if (active) setDevices(result);
    }).catch(()=>{if (active) setFailed(true);});
    return ()=>{active=false;};
  },[refresh]);

  return <>
    {[["microphone","Input microphone"],["speakers","Output speakers"]].map(([key,label])=>{
      if (mode && key!==(mode==="stt"?"microphone":"speakers")) return null;
      const options = devices?.[key] || [];
      const selected = options.find(item=>item.id===prefs[key]);
      return <label key={key}>{label}
        <select value={prefs[key]} title={selected?.label} disabled={!devices && !failed}
          onChange={e=>update({[key]:e.target.value})}>
          <option value="">System default</option>
          {prefs[key] && !selected && <option disabled value={prefs[key]}>
            {devices ? "Device unavailable" : "Saved device"}
          </option>}
          {options.map(item=><option key={item.id} value={item.id}>{item.label}</option>)}
        </select>
      </label>;
    })}
    {failed && <p role="alert">Couldn’t load audio devices. Check your desktop audio service.</p>}
    <button className="clear" disabled={!devices && !failed}
      onClick={()=>{setDevices(null);setFailed(false);setRefresh(n=>n+1);}}>
      {devices || failed ? "Refresh audio devices" : "Loading audio devices…"}
    </button>
  </>;
}

function StudyEntries({entries,error}) {
  if (!entries) return <p role="status">{error || "Loading questions…"}</p>;
  return entries.map(e=><details key={e.question}>
    <summary>{e.question}</summary><p>{e.answer}</p>
    <small>{e.status} · {e.reference}</small>
  </details>);
}

function Tool({icon:Icon,label,...props}) {
  return <button type="button" className="tool" title={label} aria-label={label} {...props}>
    <Icon aria-hidden="true" size={21} strokeWidth={1.65}/>
  </button>;
}

const mark = <svg width="34" height="34" viewBox="-18 -18 36 36" aria-hidden="true">
    {Array.from({length:24},(_,i)=><path key={i} transform={`rotate(${15*i})`}
      d={`M0 5.5 L0 ${i%3 ? 13.2 : 16.8}`} stroke="currentColor" strokeWidth="1.45" strokeLinecap="round"/>)}
  </svg>;

// Only captions and an open history panel need intermediate voice updates.
function createStream() {
  let current = null;
  const listeners = new Set();
  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    read: () => current,
    publish(value) {
      current = value;
      listeners.forEach(listener => listener());
    },
  };
}

function SpokenCaption({text,word}) {
  const viewport = useRef(null);
  const active = useRef(null);
  useLayoutEffect(()=>{
    const box = viewport.current;
    function follow() {
      if (!active.current) return;
      const line = active.current.getBoundingClientRect();
      const frame = box.getBoundingClientRect();
      if (line.bottom > frame.bottom || line.top < frame.top) {
        box.scrollTop += line.top-frame.top-(frame.height-line.height)/2;
      }
    }
    follow();
    const resize = new ResizeObserver(follow);
    resize.observe(box);
    return ()=>resize.disconnect();
  },[word]);

  return <span className="spoken" ref={viewport} aria-hidden="true">
    {text.match(/\S+\s*/gu)?.map((part,i)=>
      <b key={i} ref={i===word ? active : null}
        data-cue={i===word ? "now" : i<word ? "past" : "next"}>{part}</b>)}
  </span>;
}

function Prompt({stream,latest,status,headline,show}) {
  const live = useSyncExternalStore(stream.subscribe,stream.read,stream.read);
  const caption = live?.body || (["Hearing","Standby","Yes, boss!","Microphone paused","Reconnecting microphone…"].includes(status) ? "" : latest?.body);
  return caption && status!=="Sleeping" ?
    <button className="excerpt" onClick={()=>show("Conversation history")}
      aria-label={live?.who ? `${status}: ${caption}` : undefined}>
      <small>{status || latest?.who}</small>
      {live?.who ? <SpokenCaption text={caption} word={status==="Speaking" ? live.word : undefined}/> :
        <span>{caption}</span>}
    </button> : <h1>{headline}</h1>;
}

const clock = new Intl.DateTimeFormat(undefined,{hour:"2-digit",minute:"2-digit"});
const Message = memo(function Message({message}) {
  return <article>
    <small>{message.who} · {clock.format(message.at)}</small>
    <p>{message.body}</p>
  </article>;
});

const HistoryList = memo(function HistoryList({messages,stream}) {
  const live = useSyncExternalStore(stream.subscribe,stream.read,stream.read);
  const items = live?.who ? [...messages.slice(-99),live] : messages;
  return items.slice().reverse().map(message=>
    <Message key={message.id} message={message}/>);
});

function Composer({visible,busy,ask,close}) {
  const [text,setText] = useState("");
  if (!visible) return null;
  async function submit(e) {
    e.preventDefault();
    const question = text.trim();
    if (!question || busy) return;
    setText("");
    if (!await ask(question)) setText(draft=>draft || question);
  }
  return <form className="composer" onSubmit={submit}>
    <Tool icon={X} label="Close keyboard" onClick={close}/>
    <input autoFocus value={text} onChange={e=>setText(e.target.value)}
      onKeyDown={e=>{if(e.key==="Escape")close();}}
      maxLength={3000} placeholder="Message Friday…" aria-label="Message Friday"/>
    <button className="send" disabled={!text.trim() || busy} aria-label="Send"><ArrowUp/></button>
  </form>;
}

export default function Page() {
  const stage = useRef(null), dust = useRef(null), dialog = useRef(null);
  const [phase, setPhase] = useState("");
  const [voice, setVoice] = useState(false);
  const [warmStage,setWarmStage] = useState("");
  const activation = useRef(null);
  const diagnostic = useRef(null);
  const stoppingTest = useRef(false);
  const [testing,setTesting] = useState(false);
  const [desktop, setDesktop] = useState(false);
  const [error, setError] = useState("");
  const [panel, setPanel] = useState("");
  const [typing, setTyping] = useState(false);
  const [stream] = useState(createStream);
  const sequence = useRef(0);
  const [messages, setMessages] = useState([]);
  const [activity, setActivity] = useState(false);
  const [drawer,setDrawer] = useState("Query activity");
  const [filters,setFilters] = useState({level:"",type:""});
  const [rows, record] = useReducer(track, []);
  const [prefs, setPrefs] = useState(defaults);
  const [library, setLibrary] = useState(null);
  const libraryRequest = useRef(0);
  const [selected, setSelected] = useState(null);
  const [learning, setLearning] = useState("");
  const [studyError, setStudyError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [login,setLogin] = useState(null);
  const restored = useRef(false);
  const changeWake = patch=>update({wake:{...prefs.wake,...patch}});
  const busy = testing || phase==="Starting" || phase==="Stopping" || phase==="Thinking" || phase==="Speaking";
  const latest = messages.at(-1);
  const savedHistory = prefs.remember ? messages : null;
  const update = patch => setPrefs(prev=>({...prev,...patch}));
  const add = (who,body,at=Date.now(),id=sequence.current++) =>
    setMessages(prev=>[...prev.slice(-99),{who,body,at,id}]);
  const show = name => {
    setPanel(name);
    dialog.current.showModal();
    dialog.current.scrollTop = 0;
  };
  async function close() {
    const node = dialog.current;
    if (!node.open || node.hasAttribute("data-closing")) return;
    if (diagnostic.current) stopTest();
    // Keep the native modal and its contents in place through the exit, including in WebKit.
    node.setAttribute("data-closing", "");
    await Promise.allSettled(node.getAnimations().map(animation=>animation.finished));
    node.close();
    node.removeAttribute("data-closing");
  }

  const workspace = useRef(null);
  const positions = useRef([]);
  const restoreKeyboard = useRef(false);
  useLayoutEffect(()=>{
    if (!typing && restoreKeyboard.current) {
      workspace.current.querySelector(".controls .tool")?.focus({preventScroll:true});
      restoreKeyboard.current = false;
    }
  },[typing]);
  const [compact,setCompact] = useState(false);
  useEffect(()=>{
    const screen = matchMedia("(max-width:620px)");
    const resize = () => setCompact(screen.matches);
    resize();
    screen.addEventListener("change",resize);
    return ()=>screen.removeEventListener("change",resize);
  },[]);
  const covered = compact && activity;
  function inspect(open,name=drawer) {
    if (activity===open && name===drawer) return;
    setDrawer(name);
    const main = workspace.current;
    // Measure the current visual positions, including any interrupted movement.
    positions.current = [...main.querySelectorAll(".brand, nav > *, .stage, .console")].map(node=>
      [node,node.getBoundingClientRect()]);
    setActivity(open);
  }
  useLayoutEffect(()=>{
    const main = workspace.current;
    if (!positions.current.length) return;
    main.querySelector(activity ? "#activity button" : `nav [aria-label="${drawer}"]`).focus({preventScroll:true});
    const style = getComputedStyle(main);
    const duration = Number(style.getPropertyValue("--slide-ms"));
    const easing = style.getPropertyValue("--ease-drawer");
    // Resize the canvases once, then move only composited surfaces.
    for (const [node] of positions.current) {
      node.getAnimations().find(a=>a.id==="workspace-shift")?.cancel();
    }
    const moves = positions.current.map(([node,before])=>{
      const after = node.getBoundingClientRect();
      const x = before.left - after.left + (before.width - after.width)/2;
      const scale = node===stage.current && after.width ? before.width/after.width : 1;
      return [node,x,scale];
    });
    if (duration) for (const [node,x,scale] of moves) {
      if (!x && scale===1) continue;
      node.animate([{transform:`translateX(${x}px) scale(${scale})`},{transform:"none"}],
        {duration,easing,id:"workspace-shift"});
    }
    positions.current = [];
  },[activity,drawer]);

  useEffect(captureLogs,[]);
  const companionChannel = useRef(null);
  const publishCompanion = useEffectEvent(()=>{
    if (!prefs.companion) {
      companionChannel.current?.postMessage(null);
      return;
    }
    const live = stream.read();
    companionChannel.current?.postMessage({
      phase,voice,testing,motion:prefs.motion,alwaysOn:prefs.alwaysOn,
      caption:prefs.captions && live?.who && live.word!=null ?
        live.body.trim().split(/\s+/).slice(Math.max(0,live.word-3),live.word+1).join(" ") : "",
    });
  });
  const companionAction = useEffectEvent(action=>{
    if (action==="ready") return publishCompanion();
    if (action==="hide") return update({companion:false});
    if (action!=="talk" || testing || typing || phase==="Stopping") return;
    if (voice && prefs.alwaysOn) {
      if (phase==="Standby") invoke("companion",{action:"wake"}).catch(err=>setError(String(err)));
      else if (phase==="Thinking" || phase==="Speaking") voiceCommand("interrupt_voice").catch(err=>setError(String(err)));
      return;
    }
    toggle();
  });
  useEffect(()=>{
    if (!desktop) return;
    const channel = new BroadcastChannel("friday-companion");
    companionChannel.current=channel;
    channel.onmessage=e=>companionAction(e.data);
    const unsubscribe = stream.subscribe(()=>publishCompanion());
    return ()=>{unsubscribe();channel.close();companionChannel.current=null;};
  },[desktop,stream]);
  useEffect(()=>{
    if (desktop && loaded) publishCompanion();
  },[desktop,loaded,phase,voice,testing,prefs.companion,prefs.motion,prefs.captions,prefs.alwaysOn]);
  useEffect(()=>{
    if (!desktop || !loaded) return;
    invoke("companion",{action:prefs.companion?"show":"hide"}).catch(err=>{
      setError(String(err));
      if (prefs.companion) setPrefs(p=>({...p,companion:false}));
    });
  },[desktop,loaded,prefs.companion]);
  useEffect(() => {
    const dispose = paintDust(dust.current);
    try {
      const saved = JSON.parse(localStorage.getItem("friday.settings") || "{}");
      delete saved.avatar;
      setPrefs({...defaults,...saved});
      if (saved.remember) {
        const history = JSON.parse(localStorage.getItem("friday.history") || "[]");
        setMessages(history.slice(-100).map(message=>({...message,id:sequence.current++})));
      }
    } catch { setError("Could not restore your settings.");logEvent({type:"storage",level:"error",message:"Restore failed"}); }
    setLoaded(true);
    return dispose;
  }, []);
  useEffect(()=>{
    if (loaded) return animate(stage.current, prefs.detail);
  }, [loaded, prefs.detail]);
  useEffect(()=>{
    if (!loaded) return;
    try {
      localStorage.setItem("friday.settings",JSON.stringify(prefs));
    } catch { setError("Local storage is unavailable.");logEvent({type:"storage",level:"error",message:"Settings save failed"}); }
  },[loaded,prefs]);
  useEffect(()=>{
    if (!loaded) return;
    try {
      if (savedHistory) localStorage.setItem("friday.history",JSON.stringify(savedHistory));
      else localStorage.removeItem("friday.history");
    }
    catch { setError("Local storage is unavailable.");logEvent({type:"storage",level:"error",message:"History save failed"}); }
  },[loaded,savedHistory]);
  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false, unsubscribe;
    listen("voice", ({payload:e}) => {
      if (disposed) return;
      if (e.type==="input_level") {
        diagnostic.current?.(e);
        return;
      }
      logEvent(e);
      if (e.type==="hide_companion") {setPrefs(p=>({...p,companion:false}));return;}
      if (e.type==="tray_stop") {setPrefs(p=>({...p,alwaysOn:false}));return;}
      if (e.type==="warming") {setWarmStage(e.message);return;}
      if (e.type==="warmed" || e.type==="preload_failed") {setWarmStage("");return;}
      if (e.type==="startup" || e.type==="ready") return;
      if (diagnostic.current) {
        diagnostic.current(e);
        if (e.type==="stopped" || e.type==="worker_exit") {
          diagnostic.current=null;
          setTesting(false);
        }
        return;
      }
      if (e.type==="worker_exit") {
        setWarmStage("");
        if (activation.current===null) return;
        e = {type:"stopped"};
        setError("The speech worker exited. Click the microphone to restart it.");
      }
      if (e.type==="microphone_open" && activation.current!==null) {
        const duration = Math.round(performance.now()-activation.current);
        logEvent({type:"startup",stage:"Voice activation",duration_ms:duration,
          message:`Click to first microphone frame: ${duration} ms`});
      }
      if (["voice_stderr","desktop_stderr","voice_stdout"].includes(e.type)) return;
      const live = stream.read();
      if (e.type==="caption_word") {
        if (live?.who) stream.publish({...live,word:e.index});
        return;
      }
      if (e.type==="partial") {
        if (!live?.who) {
          if (!live) setPhase(prev=>prev==="Stopping" ? prev : "Transcribing");
          stream.publish({body:e.text});
        }
        return;
      }
      if (e.type==="delta") {
        if (live?.who) {
          stream.publish({...live,body:live.body+e.text});
          return;
        }
        stream.publish({who:"Friday",body:e.text,at:Date.now(),id:sequence.current++});
      } else if (live && ["answered","interrupted","error","stopped","listening","transcript","discarded"].includes(e.type)) {
        if (live.who) add(live.who,live.body,live.at,live.id);
        stream.publish(null);
      }
      record({...e,at:Date.now()});
      if (e.type==="error" || e.type==="discarded") setError(e.message);
      if (e.type==="listening") setError("");
      if (e.type==="transcript") add("You",e.text);
      if (e.type==="wake_active" || e.type==="wake_paused" || e.type==="standby") stream.publish(null);
      if (e.type==="wake_active" || e.type==="microphone_open") setError("");
      if (e.type==="stopped") {activation.current=null;setVoice(false);setPrefs(p=>({...p,alwaysOn:false}));}
      if (e.type==="study_ready") setPrefs(p=>({...p,topic:e.topic}));
      if (e.type==="study_failed") setError(`Could not prepare ${e.topic}.`);
      if (states[e.type]) setPhase(prev=>prev==="Stopping" && e.type!=="stopped" ? prev : states[e.type]);
    }).then(stop=>{
      if (disposed) return stop();
      unsubscribe=stop;
      setDesktop(true);
      invoke("login_start").then(setLogin).catch(err=>setError(String(err)));
      voiceCommand("prepare_voice").catch(()=>setWarmStage(""));
    })
      .catch(reason=>{setError(String(reason));logEvent({type:"voice_listener",level:"error",message:String(reason)});});
    const leave = ()=>{
      if (activation.current!==null || diagnostic.current) invoke("stop_voice").catch(()=>{});
    };
    window.addEventListener("pagehide",leave);
    return ()=>{disposed=true;unsubscribe?.();window.removeEventListener("pagehide",leave);};
  },[]);

  async function startTest(options,receive) {
    if (diagnostic.current || voice || busy) return;
    stoppingTest.current=false;
    diagnostic.current=receive;
    setTesting(true);
    try {
      await voiceCommand("start_voice",options);
    } catch (err) {
      diagnostic.current=null;
      setTesting(false);
      receive({type:"error",message:String(err)});
    }
  }
  function stopTest() {
    if (!diagnostic.current || stoppingTest.current) return;
    stoppingTest.current=true;
    voiceCommand("stop_voice").catch(err=>{
      diagnostic.current?.({type:"error",message:String(err)});
      diagnostic.current=null;
      setTesting(false);
    });
  }

  async function toggle(always=false) {
    if (phase==="Stopping" || (!voice && busy)) return;
    if (!desktop) return show("Voice mode");
    setError("");
    setPhase(voice?"Stopping":"Starting");
    try {
      if (voice) await voiceCommand("stop_voice");
      else {
        activation.current = performance.now();
        setTyping(false);
        setVoice(true);
        await voiceCommand("start_voice",{model:prefs.model,topic:prefs.topic || null,...detection(prefs),
          test:always===true ? {mode:"wake",wake:prefs.wake} : null,
          microphone:prefs.microphone || null,speakers:prefs.speakers || null});
        update({alwaysOn:always===true});
      }
    } catch (reason) {
      if (!voice) {activation.current=null;update({alwaysOn:false});}
      setError(String(reason));setVoice(voice);setPhase(voice?"Ready":"");
    }
  }

  const resumeWake = useEffectEvent(()=>{if (prefs.alwaysOn && !voice) toggle(true);});
  useEffect(()=>{
    if (!desktop || !loaded || restored.current) return;
    restored.current=true;
    resumeWake();
  },[desktop,loaded]);

  const onKey = useEffectEvent(e=>{
      if (e.repeat || dialog.current.open || e.target.closest("input,textarea,select")) return;
      if (e.code==="Space" && !covered && !typing && !e.target.closest("button,summary")) {e.preventDefault();toggle();}
      if (e.key==="Escape" && activity) inspect(false);
      else if (e.key==="Escape" && voice && busy) voiceCommand("interrupt_voice").catch(err=>setError(String(err)));
  });
  useEffect(()=>{
    const key = e => {
      if (["Enter"," ","Escape"].includes(e.key)) workspace.current.dataset.keyboard = "";
      onKey(e);
    };
    window.addEventListener("keydown",key);
    return ()=>window.removeEventListener("keydown",key);
  },[]);

  async function keyboard() {
    if (dialog.current.open) await close();
    setTyping(true);setError("");setPhase("");
  }
  async function ask(question) {
    setError("");setPhase("Thinking");add("You",question);
    const start = performance.now();
    record({type:"typed",text:question,at:Date.now()});
    try {
      const {answer,trace}=await request({action:"ask",text:question,model:prefs.model,topic:prefs.topic,
        history:messages.slice(-4).map(({who,body})=>({who,body}))});
      record({type:"answered",trace,turn_ms:Math.round(performance.now()-start)});
      add("Friday",answer);
      return true;
    } catch (err) {
      record({type:"error",message:String(err)});
      setError(String(err));
      return false;
    }
    finally {setPhase("");}
  }
  async function loadLibrary() {
    const version = ++libraryRequest.current;
    setStudyError("");
    try {
      const items = await request({action:"library"});
      if (version===libraryRequest.current) setLibrary(items);
    } catch (err) {
      if (version===libraryRequest.current) setStudyError(String(err));
    }
  }
  async function openTopic(item) {
    const selection = {...item};
    setSelected(selection);
    try {
      const entries = await request({action:"library_entries",id:item.id});
      setSelected(current=>current===selection ? {...selection,entries} : current);
    } catch (err) {
      setSelected(current=>current===selection ? {...selection,error:String(err)} : current);
    }
  }
  async function learn(e) {
    e.preventDefault();
    const topic = e.currentTarget.elements.topic.value.trim();
    if (!topic || learning) return;
    e.currentTarget.reset();
    setLearning(topic);setStudyError("");
    try {
      await request({action:"learn",text:topic,model:prefs.model});
      await loadLibrary();
    } catch (err) {setStudyError(String(err));}
    finally {setLearning("");}
  }
  const status = phase==="Ready" ? "Listening" : phase==="Listening" ? "Hearing" :
    phase==="Starting" ? warmStage || "Opening microphone…" : phase;
  const headline = status || (typing ? "Ask Friday" : "How can I help?");
  return (
    <main ref={workspace} className={activity?"inspecting":""} data-motion={prefs.motion}
      data-caption-font={prefs.captionFont}
      onPointerDownCapture={e=>delete e.currentTarget.dataset.keyboard}>
      <canvas className="dust" ref={dust} aria-hidden="true"/>
      <header inert={covered}>
        <div className="brand">{mark}Friday</div>
        <nav aria-label="Workspace">
          <Tool icon={BookOpen} label="Study library" data-busy={!!learning}
            onClick={()=>{setSelected(null);show("Study library");loadLibrary();}}/>
          <Tool icon={History} label="Conversation history" onClick={()=>show("Conversation history")}/>
          {[[Activity,"Query activity"],[ScrollText,"Logs"]].map(([icon,name])=>
            <Tool key={name} icon={icon} label={name} aria-controls="activity" aria-expanded={activity && drawer===name}
              onClick={()=>inspect(!activity || drawer!==name,name)}/>)}
          <span className="separator"/>
          <Tool icon={Settings2} label="Settings" onClick={()=>show("Settings")}/>
        </nav>
      </header>
      <section className="presence" aria-label="Friday" inert={covered}>
        <div className="stage" ref={stage} data-phase={phase==="Transcribing"?"Listening":phase} data-motion={prefs.motion}>
          <canvas aria-hidden="true"/>
          <button className="face" disabled={phase==="Stopping" || (!voice && busy)}
            aria-label={voice?"End voice session":"Toggle Friday sleep mode"}
            onClick={()=>voice ? toggle() : !busy && setPhase(phase==="Sleeping"?"":"Sleeping")}>
            <span className="eyes" aria-hidden="true"><i/><i/></span>
          </button>
        </div>
      </section>
      <section className="console" inert={covered}>
        <div className="prompt" role="status">
          {error ? <p className="error">{error}</p> : phase==="Starting" ? <h1>{status}</h1> : prefs.captions || !voice ?
            <Prompt stream={stream} latest={latest} status={status} headline={headline} show={show}/> :
            <h1>{headline}</h1>}
        </div>
        <Composer visible={typing} busy={busy || voice} ask={ask}
          close={()=>{restoreKeyboard.current=true;setTyping(false);}}/>
        {!typing && <div className="controls">
          {voice && busy ? <Tool icon={Square} label="Interrupt response" disabled={phase!=="Speaking" && phase!=="Thinking"}
            onClick={()=>voiceCommand("interrupt_voice").catch(err=>setError(String(err)))}/> :
            <Tool icon={Keyboard} label="Type a message" disabled={voice || busy} onClick={keyboard}/>}
          <button className="mic" aria-label={voice?"Stop voice mode":"Start voice mode"} aria-pressed={voice}
            disabled={phase==="Stopping" || (!voice && busy)} onClick={toggle}>
            {voice?<CircleStop size={31}/>:<Mic size={31} strokeWidth={1.8}/>}
          </button>
          <Tool icon={Captions} label={prefs.captions?"Hide captions":"Show captions"}
            aria-pressed={prefs.captions} onClick={()=>update({captions:!prefs.captions})}/>
        </div>}
        <div className="hint">{typing ? "Enter to send" : phase==="Standby" ?
          `Say ${prefs.wake.phrases.map(p=>p==="hi friday"?"“Hi Friday”":"“Hey Friday”").join(" or ")} · Tap to stop` : voice ? "Tap to end voice mode" :
          <>Tap to talk <span>or press <kbd>Space</kbd></span></>}</div>
      </section>
      <div className="shade" aria-hidden="true" onClick={()=>inspect(false)}/>
      <aside id="activity" aria-label={drawer} inert={!activity}>
        {drawer==="Logs" ? activity && <LogsPanel filters={filters} setFilters={setFilters} close={()=>inspect(false)}/> :
          <ActivityPanel rows={rows} close={()=>inspect(false)}/>}
      </aside>
      <dialog ref={dialog} aria-labelledby="panelTitle" closedby="any"
        onCancel={e=>{e.preventDefault();close();}}
        onClose={e=>{if (!e.currentTarget.open) {if (diagnostic.current) stopTest();setPanel("");setSelected(null);}}}>
        <div className="panelHead">
          {selected && panel==="Study library" && <Tool icon={ArrowLeft} label="Back to library" onClick={()=>setSelected(null)}/>}
          {panel==="Speech tests" && <Tool icon={ArrowLeft} label="Back to settings" onClick={()=>{stopTest();setPanel("Settings");}}/>}
          <h2 id="panelTitle">{panel}</h2><Tool icon={X} label="Close" onClick={close}/>
        </div>
        {panel==="Voice mode" && <>
          <p>Friday uses your desktop microphone and local speech models. Open the desktop app to talk, or use the keyboard here.</p>
          <button className="primary" onClick={keyboard}>Type a message</button>
        </>}
        {panel==="Speech tests" && <SpeechTests prefs={prefs} running={testing} warmStage={warmStage}
          save={update} configure={data=>invoke("configure_detection",data)}
          start={startTest} stop={stopTest} AudioSettings={AudioSettings} SpokenCaption={SpokenCaption}/>}
        {panel==="Settings" && <>
          {desktop && <>
            <label>Desktop companion<input type="checkbox" role="switch" checked={prefs.companion}
              onChange={e=>update({companion:e.target.checked})}/></label>
            {prefs.companion && <p>Drag Friday to move. Click to talk, double-click to open the app, or right-click to hide.</p>}
            <label>Always On<input type="checkbox" role="switch" checked={prefs.alwaysOn}
              disabled={phase==="Stopping" || (voice ? !prefs.alwaysOn : busy)}
              onChange={e=>toggle(e.target.checked)}/></label>
            <details>
              <summary>Wake phrases &amp; startup</summary>
              <p>Always On keeps the microphone open in the tray. Stop it to edit wake settings. Listening pauses when Linux reports a locked session.</p>
              {defaults.wake.phrases.map(phrase=><label key={phrase}>{phrase==="hey friday"?"Hey Friday":"Hi Friday"}
                <input type="checkbox" role="switch" checked={prefs.wake.phrases.includes(phrase)}
                  disabled={voice || (prefs.wake.phrases.length===1 && prefs.wake.phrases.includes(phrase))}
                  onChange={e=>changeWake({phrases:e.target.checked?[...prefs.wake.phrases,phrase]:prefs.wake.phrases.filter(p=>p!==phrase)})}/>
              </label>)}
              <label>Reply “Yes, boss!”<input type="checkbox" role="switch" checked={prefs.wake.acknowledge}
                disabled={voice} onChange={e=>changeWake({acknowledge:e.target.checked})}/></label>
              <label>Wake sensitivity · {Math.round(100-100*prefs.wake.threshold)}%
                <input type="range" min="40" max="90" step="5" disabled={voice} value={100-100*prefs.wake.threshold}
                  onChange={e=>changeWake({threshold:(100-Number(e.target.value))/100})}/></label>
              <label>Wait for speech · {prefs.wake.timeout} s<input type="range" min="3" max="20" disabled={voice}
                value={prefs.wake.timeout} onChange={e=>changeWake({timeout:Number(e.target.value)})}/></label>
              <label>Start Friday on login<input type="checkbox" role="switch" checked={!!login} disabled={login===null}
                onChange={e=>invoke("login_start",{enabled:e.target.checked}).then(setLogin).catch(err=>setError(String(err)))}/></label>
            </details>
          </>}
          {desktop && <button className="row" disabled={voice || busy} onClick={()=>{setPanel("Speech tests");dialog.current.scrollTop=0;}}>
            <Mic size={18}/><span>Speech tests<small>{voice || busy ? "Finish the current session first" : "Test transcription and playback locally"}</small></span><ChevronRight size={18}/>
          </button>}
          <label>Particle detail
            <select value={prefs.detail} onChange={e=>update({detail:e.target.value})}>
              <option value="low">Low · 48k</option>
              <option value="medium">Medium · 108k</option>
              <option value="high">High · 240k</option>
              <option value="ultra">Ultra · 480k</option>
            </select>
          </label>
          <label>OpenCode model
            <select value={prefs.model} onChange={e=>update({model:e.target.value})}>
              <option value={defaults.model}>DeepSeek V4.1 Flash</option>
              <option value="opencode-go/deepseek-v4.1-flash-fast#low">DeepSeek V4.1 Flash Fast</option>
            </select>
          </label>
          <AudioSettings prefs={prefs} update={update}/>
          <Sensitivity prefs={prefs} update={update}/>
          {voice && <p>Voice changes take effect next session.</p>}
          <label>Caption font
            <select value={prefs.captionFont} onChange={e=>update({captionFont:e.target.value})}>
              {captionFonts.map(font=><option key={font} value={font}>
                {font==="Georgia" ? "Georgia (default)" : font}
              </option>)}
            </select>
          </label>
          <p className="captionPreview" aria-label="Caption preview">What would you like to explore?</p>
          <label>System font
            <select disabled><option>Default</option></select>
          </label>
          {[["captions","Live captions"],["motion","Animate Friday"],["remember","Save history on this device"]].map(([key,label])=>
            <label key={key}>{label}<input type="checkbox" role="switch" checked={prefs[key]}
              onChange={e=>update({[key]:e.target.checked})}/></label>)}
        </>}
        {panel==="Conversation history" && <>
          {!messages.length ? <div className="empty"><Clock3/><p>Your conversation will appear here.</p></div> :
            <><button className="clear" disabled={busy} onClick={()=>{setMessages([]);record({type:"clear"});clearLogs();setError("");}}>
              <Trash2 size={15}/> Clear local history</button>
            <HistoryList messages={messages} stream={stream}/></>}
        </>}
        {panel==="Study library" && (selected ? <>
          <h3>{selected.name}</h3>
          {!selected.builtIn && <button className="primary" onClick={()=>{update({topic:prefs.topic===selected.name?"":selected.name});close();}}>
            {prefs.topic===selected.name?"Deselect topic":"Use for new conversations"}</button>}
          <StudyEntries entries={selected.entries} error={selected.error}/>
        </> : <>
          <form className="learn" onSubmit={learn}>
            <input name="topic" aria-label="Study topic" required maxLength={120} placeholder="What should Friday learn?"/>
            <button className="send" disabled={!!learning} aria-label="Prepare topic"><Plus/></button>
          </form>
          <p role="status">{studyError || (learning ? `Preparing ${learning}…` : library ? "Prepare a topic with OpenCode and public sources." : "Loading library…")}</p>
          {library?.map(item=><button key={item.id} className="row" onClick={()=>openTopic(item)}>
            <BookOpen size={18}/><span>{item.name}<small>{item.count} questions</small></span>
            {prefs.topic===item.name?<Check size={18}/>:<ChevronRight size={18}/>}
          </button>)}
        </>)}
      </dialog>
    </main>
  );
}
