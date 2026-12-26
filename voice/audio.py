"""PipeWire/Pulse local I/O. Audio is never sent to OpenCode."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
import subprocess
from time import monotonic

import numpy as np
import soundfile as sf

from provider import terminate


def pactl(*args):
    return subprocess.check_output(["pactl", *args], text=True, timeout=5).strip()


def device_label(item):
    label = item.get("description") or item["name"]
    controller = item.get("properties", {}).get("device.description")
    if controller and label.startswith(controller + " "):
        return f"{label[len(controller)+1:]} — {controller}"
    return label


def devices(kind):
    items = json.loads(pactl("-f", "json", "list", kind))
    return [{"id": item["name"], "label": device_label(item)}
            for item in items
            if not item["name"].startswith("friday_")
            and not item["name"].endswith(".monitor")
            and item.get("properties", {}).get("device.class") != "monitor"]


def audio_routes(mic, speakers):
    routes = []
    for kind, name, label, option in (
        ("sources", mic, "microphone", "source_master"),
        ("sinks", speakers, "speakers", "sink_master"),
    ):
        if not name:
            continue
        if not any(item["id"] == name for item in devices(kind)):
            raise ValueError(f"Selected {label} unavailable. Choose another device in Settings.")
        routes.append(f"{option}={name}")
    return routes


@asynccontextmanager
async def microphone(input_device=None, output_device=None):
    prefix = f"friday_{os.getpid()}"
    module = pactl("load-module", "module-echo-cancel", f"source_name={prefix}_in",
                   f"sink_name={prefix}_out", "aec_method=webrtc", 'aec_args="noise_suppression=1"',
                   *audio_routes(input_device, output_device))
    try:
        mic = await asyncio.create_subprocess_exec(
            "parec", "--raw", "--format=float32le", "--channels=1", "--rate=16000",
            "--latency-msec=30", "--process-time-msec=10", f"--device={prefix}_in",
            stdout=asyncio.subprocess.PIPE, limit=16000)
        try:
            yield mic.stdout, prefix+"_out"
        finally:
            await terminate(mic)
    finally:
        pactl("unload-module", module)


class Player:
    """Pace synthesis by consumed samples; kill the sink client on barge-in."""
    def __init__(self, sink, path, rate):
        self.sink, self.path, self.rate = sink, path, rate
        self.process = self.file = None
        self.end = 0

    async def __aenter__(self):
        if self.path:
            self.file = sf.SoundFile(self.path, "w", samplerate=self.rate, channels=1, format="WAV")
        else:
            self.process = await asyncio.create_subprocess_exec(
                "pacat", "--playback", "--raw", "--format=float32le", "--channels=1",
                f"--rate={self.rate}", "--latency-msec=40", f"--device={self.sink}",
                stdin=asyncio.subprocess.PIPE)
        return self

    async def write(self, pcm):
        if self.file:
            self.file.write(pcm)
        else:
            self.process.stdin.write(np.asarray(pcm,dtype="<f4").tobytes())
            await self.process.stdin.drain()
        self.end = max(self.end, monotonic()) + len(pcm)/self.rate
        await asyncio.sleep(max(0,self.end-monotonic()-.32))

    async def __aexit__(self, exc, *_):
        if self.file:
            self.file.close()
        elif self.process:
            try:
                if exc is None:
                    self.process.stdin.close()
                    if await asyncio.wait_for(self.process.wait(), 3):
                        raise RuntimeError("Audio output failed")
            finally:
                await terminate(self.process)
