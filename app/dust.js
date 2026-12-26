// Seed the dust once so individual grains drift continuously between frames.
export function paintDust(canvas) {
  const ctx = canvas.getContext("2d");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const workspace = canvas.parentElement;
  const events = new AbortController();
  const options = {signal:events.signal};
  let w, h, stars, frame, last, skipped = false, time = 0;

  function draw() {
    ctx.clearRect(0,0,w,h);
    ctx.fillStyle = "#ffda91";
    for (const star of stars) {
      const phase = star.phase + time * star.speed;
      const x = star.x + 12*Math.sin(phase);
      const y = (star.y + h - (time*star.speed*25)%h)%h;
      ctx.globalAlpha = star.light * (.72 + .28*Math.sin(phase*3));
      ctx.fillRect(x,y,star.size,star.size);
    }

  }

  function tick(now) {
    // Ambient motion needs fewer updates than the interactive face.
    if (now-last >= 1000/30 - 1) {
      time += Math.min(now-last,100)/1000;
      last = now;
      draw();
    }
    frame = requestAnimationFrame(tick);
  }

  function sync() {
    cancelAnimationFrame(frame);
    if (!w || !h || skipped || document.hidden) return;
    draw();
    if (reduced.matches || workspace.dataset.motion==="false") return;
    last = performance.now();
    frame = requestAnimationFrame(tick);
  }

  const resize = new ResizeObserver(()=>{
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    const ratio = Math.min(devicePixelRatio,1.5);
    canvas.width = w*ratio;
    canvas.height = h*ratio;
    ctx.scale(ratio,ratio);
    let seed = 17;
    const random = () => ((seed = Math.imul(seed,1664525) + 1013904223 >>> 0)/4294967296);
    stars = Array.from({length:Math.min(w*h/1400,1800)},()=>({
      x:random()*w, y:random()*h, phase:random()*Math.PI*2,
      speed:.08 + random()*.26, size:.65 + random()**6*1.45, light:.18 + random()**4*.65,
    }));
    sync();
  });
  const settings = new MutationObserver(sync);
  settings.observe(workspace,{attributes:true,attributeFilter:["data-motion"]});
  reduced.addEventListener("change",sync,options);
  document.addEventListener("visibilitychange",sync,options);
  canvas.addEventListener("contentvisibilityautostatechange",event=>{
    skipped = event.skipped;
    sync();
  },options);
  resize.observe(canvas);
  return ()=>{
    events.abort();
    resize.disconnect();
    settings.disconnect();
    cancelAnimationFrame(frame);
  };
}
