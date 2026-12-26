"""Profile OpenCode server events without recording generated text or reasoning."""
import asyncio
import json
from pathlib import Path
import sys
import time

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent/"voice"))
from provider import Conversation, DEFAULT_MODEL, api
from engine import split_phrase

questions = [
    "Why divide the dot product by the square root of the key dimension?",
    "What is an attention head?",
    "Why mask future tokens?",
]

async def main():
    label = sys.argv[1]
    dest = base/"results"/f"provider-{label}.json"
    result = {"model":DEFAULT_MODEL, "cli_ms":[], "sessions":[]}
    for _ in range(3):
        t = time.monotonic()
        await api("get","/api/info")
        result["cli_ms"].append(round(1000*(time.monotonic()-t)))
    print("Local info", result["cli_ms"],flush=True)
    if label == "stateless":
        result["requests"] = []
        for i,prompt in enumerate(questions):
            t = time.monotonic()
            reply = await api("post","/api/experimental/generate/text",{
                "model": Conversation(DEFAULT_MODEL).model,
                "prompt": "Answer in one or two short spoken sentences. "+prompt,
            })
            ms = round(1000*(time.monotonic()-t))
            assert isinstance(reply.get("text"),str) and reply["text"].strip(),list(reply)
            result["requests"].append(dict(question=i,complete_ms=ms,chars=len(reply["text"])))
            dest.write_text(json.dumps(result,indent=2))
            print(result["requests"][-1],flush=True)
        return

    def trace(kind,event):
        key = kind.removeprefix("session.")
        row.setdefault(key,round((time.monotonic()-start)*1000))
        if event:
            row.setdefault(key+"_server",round(event["created"]-wall))
        if key=="step.ended":
            row["tokens"] = event["data"].get("tokens")
        if key=="step.started":
            row["model"] = event["data"].get("model")

    for prompts in [questions, questions[::-1]]:
        chat = Conversation(DEFAULT_MODEL, trace)
        try:
            t = time.monotonic()
            await chat.open()
            session = dict(open_ms=round(1000*(time.monotonic()-t)), turns=[])
            result["sessions"].append(session)
            for prompt in prompts:
                row = {"question": questions.index(prompt)}
                wall = time.time()*1000
                start = time.monotonic()
                text = ""
                async for chunk in chat.generate(prompt):
                    text += chunk
                    if split_phrase(text)[0]:
                        row.setdefault("phrase_ms",round(1000*(time.monotonic()-start)))
                assert text.strip()
                row.setdefault("phrase_ms",round(1000*(time.monotonic()-start)))
                session["turns"].append(row)
                dest.write_text(json.dumps(result,indent=2))
                print(row,flush=True)
        finally:
            await chat.close()

asyncio.run(main())
