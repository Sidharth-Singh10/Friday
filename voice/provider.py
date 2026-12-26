"""OpenCode v2: use its authenticated local service, never export provider credentials."""
import asyncio
import json
from pathlib import Path

DEFAULT_MODEL = "opencode-go/deepseek-v4.1-flash#low"
ROOT = Path(__file__).resolve().parent
TRACE_EVENTS = ("session.execution.started", "session.step.started", "session.step.first-token",
                "session.reasoning.started", "session.text.started", "session.step.ended")


async def terminate(process):
    if process.returncode is None:
        try:
            process.terminate()
            await asyncio.wait_for(process.wait(), 1)
        except TimeoutError:
            process.kill()
            await process.wait()
        except ProcessLookupError:
            pass


async def api(method, path, body=None, *, timeout=12):
    args = ["opencode", "api", method, path]
    if body is not None:
        args.extend(["--data", json.dumps(body)])
    proc = await asyncio.create_subprocess_exec(*args, cwd=ROOT, stdout=asyncio.subprocess.PIPE)
    try:
        raw, _ = await asyncio.wait_for(proc.communicate(), timeout)
        if proc.returncode:
            raise RuntimeError(f"OpenCode request failed: {method} {path}")
        result = json.loads(raw or b"{}")
        return result.get("data", result) if isinstance(result, dict) else result
    finally:
        await terminate(proc)


class Conversation:
    def __init__(self, model, trace=None):
        provider, sep, name = model.partition("/")
        name, _, variant = name.partition("#")
        if not sep or not name or not provider:
            raise ValueError("Use provider/model or provider/model#variant")
        self.model = {"id": name, "providerID": provider}
        if variant:
            self.model["variant"] = variant
        self.session = None
        self.events = None
        self.trace = trace

    async def open(self):
        result = await api("post", "/api/session", {
            "location": {"directory": str(ROOT)}, "agent": "friday-voice",
            "title": "Friday voice", "model": self.model,
            "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
        })
        self.session = result["id"]
        types = ["session.text.delta", "session.execution.succeeded",
                 "session.execution.interrupted", "session.execution.failed", "session.retry.scheduled"]
        if self.trace:
            types.extend(TRACE_EVENTS)
        self.events = await asyncio.create_subprocess_exec(
            "opencode", "api", "get", "/api/event?types=" + "&types=".join(types),
            cwd=ROOT, stdout=asyncio.subprocess.PIPE)
        connected = await asyncio.wait_for(self.event(), 8)
        if connected["type"] != "server.connected":
            raise RuntimeError("OpenCode event stream did not connect")

    async def event(self):
        async for line in self.events.stdout:
            if line.startswith(b"data:"):
                event = json.loads(line[5:])
                if event["type"] == "server.connected" or event.get("data", {}).get("sessionID") == self.session:
                    return event
        raise RuntimeError("OpenCode event stream closed")

    async def generate(self, text):
        complete = False
        try:
            if self.session is None:
                await self.open()
            await api("post", f"/api/session/{self.session}/prompt", {"text": text})
            if self.trace:
                self.trace("ack", None)
            while True:
                event = await asyncio.wait_for(self.event(), 30)
                kind = event["type"]
                if self.trace:
                    self.trace(kind, event)
                if kind == "session.text.delta":
                    yield event["data"]["delta"]
                elif kind == "session.execution.succeeded":
                    complete = True
                    return
                elif self.trace and kind in TRACE_EVENTS:
                    continue
                else:
                    raise RuntimeError(f"OpenCode {kind}: check model access and usage limits")
        finally:
            if not complete:
                await self.close(interrupt=True)

    async def close(self, interrupt=False):
        sid, self.session = self.session, None
        if self.events is not None:
            await terminate(self.events)
            self.events = None
        if sid:
            path = f"/api/session/{sid}"
            try:
                if interrupt:
                    await api("post", path+"/interrupt")
            finally:
                await api("patch", path, {"archived": True})
