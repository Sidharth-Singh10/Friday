"use client";

import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { animate } from "../particles";
import "../friday.css";
import "./widget.css";

export default function Companion() {
  const stage = useRef(null);
  const channel = useRef(null);
  const click = useRef(null);
  const [state,setState] = useState(null);
  useEffect(()=>{
    const bus = new BroadcastChannel("friday-companion");
    channel.current=bus;
    bus.onmessage=e=>setState(e.data);
    bus.postMessage("ready");
    return ()=>{bus.close();clearTimeout(click.current);};
  },[]);
  const active = !!state;
  useEffect(()=>{
    if (active) return animate(stage.current,"companion");
  },[active]);
  const {phase,voice,testing,caption,alwaysOn,motion} = state || {};
  const label = testing ? "Speech test" : !voice ? "Click to talk" :
    phase==="Ready" || phase==="Hearing" ? "Listening" :
    phase==="Listening" ? "Hearing" : phase;
  function tap(e) {
    clearTimeout(click.current);
    if (e.detail===2) invoke("companion",{action:"open"});
    else click.current=setTimeout(()=>channel.current.postMessage("talk"),260);
  }
  return <div className="mini">
    <div className="stage" ref={stage} data-phase={phase==="Hearing"?"Listening":phase} data-motion={motion}>
      <canvas aria-hidden="true"/>
      <button className="face" aria-label="Friday · Click to talk, double-click to open, drag to move"
        onPointerDown={e=>{
          if (e.button!==0 || !e.isPrimary) return;
          const face=e.currentTarget;
          function move(event) {
            if (Math.hypot(event.clientX-e.clientX,event.clientY-e.clientY)<5) return;
            face.removeEventListener("pointermove",move);
            clearTimeout(click.current);
            invoke("companion",{action:"drag"});
          }
          face.addEventListener("pointermove",move);
          face.addEventListener("lostpointercapture",()=>face.removeEventListener("pointermove",move),{once:true});
        }}
        onClick={tap} onContextMenu={e=>{e.preventDefault();channel.current.postMessage("hide");}}>
        <span className="eyes" aria-hidden="true"><i/><i/></span>
      </button>
    </div>
    <div className="miniStatus" data-quiet={!voice || (alwaysOn && phase==="Standby")} role="status">
      {caption || label}
    </div>
  </div>;
}
