"""Time desktop worker lifecycle; discards mic frames without transcribing them."""
import asyncio
import json
from pathlib import Path
from time import monotonic


async def run():
    start = monotonic()
    proc = await asyncio.create_subprocess_exec(
        "bash", str(Path(__file__).resolve().parents[1]/"voice"/"run.sh"),
        "--live", "--resident", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)

    async def until(kind, since):
        while line := await asyncio.wait_for(proc.stdout.readline(), 90):
            event = json.loads(line)
            if event["type"] in ("preload_failed","error"):
                raise RuntimeError(event["message"])
            if event["type"] == "startup":
                print(event["message"],flush=True)
            if event["type"] == kind:
                print(kind,round((monotonic()-since)*1000),"ms",flush=True)
                return
        raise RuntimeError("Worker exited")

    try:
        await until("warmed",start)
        for _ in range(3):
            start = monotonic()
            proc.stdin.write(b"{}\n")
            await until("microphone_open",start)
            start = monotonic()
            proc.stdin.write(b"stop\n")
            await until("stopped",start)
            await asyncio.sleep(1)
    finally:
        proc.stdin.close()
        await proc.wait()


if __name__=="__main__":
    asyncio.run(run())
