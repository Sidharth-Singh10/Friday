// Positions use a 500-unit square, with the origin at the center of the cloud.
function grains(count) {
  const data = new Float32Array(count * 4);
  let seed = 731;
  const random = () => ((seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296);
  for (let i = 0; i < count; i++) {
    const a = random() * Math.PI * 2;
    const radius = Math.pow(random(), .63);
    const height = Math.sin(a) * radius;
    const upper = Math.max(0, -height);
    const spread = random() ** 9 * 100 + 8;
    const x = Math.cos(a) * radius * 132 * (1 - .39 * upper)
      + 65 * upper ** 2 + (random() - .5) * spread;
    const y = height * (137 + 42 * upper) + (random() - .5) * spread;
    data.set([x, y, random(), random() ** 4 * .7 + .04], i * 4);
  }
  return data;
}

const vertex = `
  attribute vec4 grain;
  uniform vec4 pose;
  uniform vec4 motion;
  uniform float pixels;
  uniform float detail;
  varying float alpha;
  void main() {
    vec2 p = grain.xy;
    float phase = grain.z * 67.;
    float t = motion.x;
    float tip = smoothstep(0., 180., -p.y);
    float lift = fract(grain.z * 157.);
    float fuzz = pow(lift, 8.);
    float depth = sin(phase) * .42;
    p.x += tip * (16.*sin(t*.8) + 9.*cos(p.y*.045+t) - pose.z*.35);
    p.y += tip * 6.*cos(t*1.3+phase*.04);
    p += (3.+fuzz*59.) * vec2(sin(phase+t*1.3),cos(phase*3.+t));
    p += pose.zw * depth;
    p *= 1. + .021*sin(t*1.9) + motion.y * (.18+lift*.8);
    p.y = mix(p.y, p.y*.75+22., motion.z);
    p -= motion.w * vec2(tip + fuzz, 0.);
    alpha = grain.w * (1.-.55*fuzz) * (1.-.64*motion.z)
          * (.78+.22*sin(phase+t*2.)) * (1.-.3*tip);
    gl_Position = vec4((pose.xy+p)*vec2(.004,-.004),0.,1.);
    float size = pixels*(.65+grain.w*1.08);
    gl_PointSize = max(1.,size);
    if (detail < 1.) alpha *= min(1.,max(detail,size)*max(detail,size));
  }`;

const fragment = `
  precision mediump float;
  uniform vec3 tint;
  varying float alpha;
  void main() {
    float r = length(gl_PointCoord-.5);
    gl_FragColor = vec4(tint,alpha*(1.-smoothstep(.1,.53,r)));
  }`;

function renderer(canvas, count) {
  const dots = grains(count);
  const scaleDetail = Math.sqrt(108000 / count);
  const gl = canvas.getContext("webgl", { alpha: true, antialias: false, depth: false });
  if (!gl) {
    // A static grain field still follows the face on machines without WebGL.
    const ctx = canvas.getContext("2d");
    const stamp = document.createElement("canvas");
    stamp.width = stamp.height = 500;
    const ink = stamp.getContext("2d");
    ink.fillStyle = "#ffd17a";
    for (let i = 0; i < dots.length; i += 4) {
      ink.globalAlpha = dots[i + 3] * .32 * scaleDetail;
      ink.fillRect(250 + dots[i], 250 + dots[i + 1], scaleDetail, scaleDetail);
    }
    return {
      draw(x, y, dx, dy, t, pulse, rest) {
        const scale = canvas.width / 500;
        ctx.setTransform(scale, 0, 0, scale, 0, 0);
        ctx.clearRect(0, 0, 500, 500);
        ctx.globalAlpha = 1 - .6 * rest;
        const w = 500 + pulse * 150;
        ctx.drawImage(stamp, 250 + x - w / 2, 250 + y - w / 2, w, w);
      },
      dispose() {},
    };
  }
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.uniform3f(gl.getUniformLocation(program, "tint"), 1, .82, .48);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, dots, gl.STATIC_DRAW);
  const attr = gl.getAttribLocation(program, "grain");
  gl.enableVertexAttribArray(attr);
  gl.vertexAttribPointer(attr, 4, gl.FLOAT, false, 0, 0);
  const [pose, motion, pixels] = ["pose", "motion", "pixels"].map(key => gl.getUniformLocation(program, key));
  gl.uniform1f(gl.getUniformLocation(program, "detail"), scaleDetail);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  return {
    draw(x, y, dx, dy, t, pulse, rest, trail) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(pixels, canvas.width / 500 * scaleDetail);
      gl.uniform4f(pose, x, y, dx, dy);
      gl.uniform4f(motion, t, pulse, rest, trail);
      gl.drawArrays(gl.POINTS, 0, count);
    },
    dispose() {
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
    },
  };
}

export function animate(stage, detail) {
  const canvas = stage.querySelector("canvas");
  const face = stage.querySelector("button");
  const eyes = face.firstElementChild;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const events = new AbortController();
  const on = (target, name, fn) => target.addEventListener(name, fn, {signal: events.signal});
  const count = detail === "companion" ? 20000 : detail === "low" ? 48000 : detail === "high" ? 240000 : detail === "ultra" ? 480000 : 108000;
  let scene = renderer(canvas, count);
  let x = 0, y = 0, vx = 0, vy = 0, gazeX = 0, gazeY = 0;
  let pointerX = 0, pointerY = 0, press, moved = false, pendingPointer;
  let time = 0, pulse = 0, rest = 0, last = 0, frame, skipped = false;
  function request() {
    if (!frame && !document.hidden && !skipped) frame = requestAnimationFrame(draw);
  }
  function draw(now) {
    frame = 0;
    if (detail==="companion" && now-last<32) return request();
    if (pendingPointer) {
      updatePointer(pendingPointer);
      pendingPointer = null;
    }
    const dt = Math.min(.034, (now - last) / 1000);
    last = now;
    const phase = stage.dataset.phase;
    const sleep = phase === "Sleeping";
    const thinking = phase === "Thinking" || phase === "Starting";
    const still = reduced.matches || stage.dataset.motion === "false";
    if (still) pointerX = pointerY = vx = vy = 0;
    rest = still ? Number(sleep) : rest + (Number(sleep) - rest) * (1 - Math.exp(-dt * 9));
    if (!still) time += dt * (1 - rest);
    const drag = press && moved;
    const tx = drag ? pointerX : (1 - rest) * Math.tanh(pointerX / 260) * 37;
    const ty = drag ? pointerY : (1 - rest) * Math.tanh(pointerY / 260) * 29;
    const damp = Math.exp(-dt * 11);
    vx = (vx + (tx - x) * dt * 120) * damp;
    vy = (vy + (ty - y) * dt * 120) * damp;
    x = still ? 0 : x + vx * dt;
    y = still ? 0 : y + vy * dt;
    const bob = still ? 0 : Math.sin(time * 1.65) * 8 * (1 - rest);
    const f = still ? 1 : 1 - Math.exp(-dt * 12);
    gazeX += (Math.tanh((pointerX - x) / 180) * 29 * (1 - rest) - gazeX) * f;
    gazeY += (Math.tanh((pointerY - y) / 180) * 18 * (1 - rest) - gazeY) * f;
    const blink = still ? 1 : Math.min(1, Math.abs(time % 4.7 - 3.6) * 9);
    pulse = still ? 0 : pulse * Math.exp(-dt * 6);
    const speech = phase === "Speaking" ? .11 + .07 * Math.sin(time * 13) + .04 * Math.sin(time * 19) : 0;
    const focus = phase === "Listening" ? -.1 : 0;
    const sway = thinking ? Math.sin(time * 4) * 18 : 0;
    const openness = thinking ? .65 : phase === "Listening" ? 1.15 : 1;
    const open = Math.max(.09, blink * (1-rest) * openness);
    scene.draw(x, y + bob, gazeX, gazeY, time, still ? 0 : pulse + speech + focus,
      rest, still ? 0 : vx * .04 + sway);
    const eyeX = x + gazeX;
    const eyeY = y + bob + gazeY + (thinking ? 5 : 22) + rest * 12;
    eyes.style.transform = `translate(${eyeX / 5}cqw,${eyeY / 5}cqw) scaleY(${open})`;
    if (!still && (!sleep || rest < .999 || drag)) request();
  }
  const resize = new ResizeObserver(() => {
    const ratio = detail === "low" ? 1 : detail === "ultra" ? 3 : 2;
    canvas.width = canvas.height = Math.round(stage.clientWidth * Math.min(devicePixelRatio, ratio));
    request();
  });
  resize.observe(stage);
  const state = new MutationObserver(request);
  state.observe(stage, { attributes: true, attributeFilter: ["data-phase","data-motion"] });
  on(window,"pointermove",e => {
    if (press && press.id !== e.pointerId) return;
    // Detect drags immediately, even if release precedes the next paint.
    if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) > 5) moved = true;
    if (reduced.matches || stage.dataset.motion === "false") return;
    pendingPointer = e;
    request();
  });
  function updatePointer(e) {
    const r = stage.getBoundingClientRect();
    if (!r.width) return;
    const clamp = n => Math.max(-70, Math.min(70, n));
    if (press && moved) {
      pointerX = clamp(press.left + (e.clientX - press.x) * 500 / r.width);
      pointerY = clamp(press.top + (e.clientY - press.y) * 500 / r.width);
    } else {
      pointerX = (e.clientX - r.left) * 500 / r.width - 250;
      pointerY = (e.clientY - r.top) * 500 / r.width - 250;
    }
  }
  on(face,"pointerdown",e => {
    if (e.button !== 0 || !e.isPrimary) return;
    face.setPointerCapture(e.pointerId);
    press = {id:e.pointerId,x:e.clientX,y:e.clientY,left:x,top:y};
    moved = false;
    pulse = .18;
    request();
  });
  function release() {
    press = null;
    pendingPointer = null;
    pointerX = pointerY = 0;
    request();
  }
  on(face,"lostpointercapture",release);
  on(window,"blur",release);
  on(document,"pointerout",e => { if (!e.relatedTarget && !press) release(); });
  on(face,"click",e => {
    if (moved && e.detail) e.stopPropagation();
    else pulse = .42;
    moved = false;
    request();
  });
  on(document,"visibilitychange",request);
  on(reduced,"change",request);
  on(stage,"contentvisibilityautostatechange",e => {
    skipped = e.skipped;
    if (!skipped) request();
  });
  on(canvas,"webglcontextlost",e => { e.preventDefault(); skipped = true; });
  on(canvas,"webglcontextrestored",() => { scene = renderer(canvas, count); skipped = false; request(); });
  request();
  return () => {
    events.abort();
    resize.disconnect();
    state.disconnect();
    cancelAnimationFrame(frame);
    scene.dispose();
  };
}
