"""Durable, single-worker study queue for the live voice session."""
import asyncio
import json
import re
from time import monotonic

from study import ROOT, Study, eligible, topic_path
from topics import prepare,save


def command(text):
    text = " ".join(text.lower().replace("’","'").split()).rstrip(".!?")
    text = re.sub(r"^(?:hey )?friday,? ", "", text)
    if text in ("study status","preparation status","what are you preparing"):
        return "status",""
    if text in ("cancel preparation","cancel study preparation","stop preparing"):
        return "cancel",""
    match = re.fullmatch(
        r"(?:please )?(?:(?:i'm|i am|im) (?:planning|going) to (?:learn|study|read about)"
        r"|prepare (?:a lesson on|a study pack (?:on|for)|to teach me)|let's study)"
        r" (?:about )?(.+?)(?: (?:tomorrow|tonight|next week|later))?",text)
    if not match:
        return None
    topic = match[1].strip(" ,")
    if (topic in {"tomorrow","tonight","next week","later","about"}
            or not 2<=len(topic)<=120 or not any(c.isalpha() for c in topic)
            or re.search(r"\b(?:not|actually|instead|sorry|wait|i mean|never mind|cancel)\b",topic)):
        return None
    return "prepare",topic


class Planner:
    def __init__(self,engine,emit,path=None):
        self.engine,self.emit = engine,emit
        self.path = path or ROOT/"study-queue.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"queue":[]}
        self.task = None
        self.warmed = None
        self.seen = {}
        self.idle_since = monotonic()
        self.changed = asyncio.Event()
        self.changed.set()

    def persist(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        save(self.path,self.state)
        self.changed.set()

    def handle(self,action,topic):
        queue = self.state["queue"]
        if action=="status":
            if queue:
                more = f" There are {len(queue)} topics in the queue." if len(queue)>1 else ""
                return f"I'm preparing {queue[0]}."+more
            return self.state.get("last","No study topics are queued.")
        if action=="cancel":
            if not queue:
                return "No study topics are queued."
            if self.task:
                self.task.cancel()
            self.state["last"] = f"I stopped preparing {queue.pop(0)}."
            self.persist()
            return self.state["last"]
        if topic in queue:
            return f"{topic} is already in the queue."
        if len(queue)>=5:
            return "The study queue is full. Please cancel a topic first."
        queue.append(topic)
        self.persist()
        self.emit("study_queued",topic=topic)
        return f"I'll prepare {topic} when we're not talking."

    def busy(self):
        response = self.engine.response
        return self.engine.listening or (response is not None and not response.done())

    def observe(self,text):
        """Only repeated, short definition topics enter the existing idle queue."""
        match = re.fullmatch(r"(?:what (?:is|are)|explain|define) ([a-z]+(?: [a-z]+){0,4})",
                             text.lower().strip().rstrip("?.!"))
        if not match:
            return
        topic = match[1]
        if re.search(r"\b(i|we|me|my|our|you|your|his|her|their|this|that|it|not|actually|instead|sorry|password|address|email|account)\b",topic):
            return
        if len(self.seen)>=64 and topic not in self.seen:
            return
        self.seen[topic] = self.seen.get(topic,0)+1
        if self.seen[topic]==2 and not self.state["queue"] and 2<=len(topic)<=120:
            self.handle("prepare",topic)

    async def idle(self):
        while self.busy() or monotonic()-self.idle_since<3:
            if self.busy():
                self.idle_since = monotonic()
            await asyncio.sleep(.2)

    async def build(self,topic):
        from freshness import needs_refresh,refresh_if_due
        await self.idle()
        self.emit("study_started",topic=topic)
        existing = topic_path(topic)/"pack.json"
        if existing.exists() and needs_refresh(topic):
            await refresh_if_due(topic,idle=self.idle,model=self.engine.args.model)
            if needs_refresh(topic):
                raise ValueError("Topic remains out of date")
        else:
            legacy = existing.exists() and any("verification" not in e
                                               for e in json.loads(existing.read_text())["entries"])
            await prepare(topic,idle=self.idle,model=self.engine.args.model,recheck=legacy)
        await self.idle()
        pack = await self.index(topic)
        count = await self.warm(pack)
        await self.idle()
        if not pack.current():
            raise ValueError("Pack changed during preparation")
        self.engine.activate(pack)
        if not self.engine.args.explicit_study:
            self.engine.args.study = "preview"
        self.state["active"] = topic
        self.emit("study_ready",topic=topic,questions=len(pack.entries),eligible=count)

    async def index(self,topic):
        library = getattr(self.engine,"library",None)
        shared = library.packs[0] if library and library.packs else None
        return await asyncio.to_thread(Study,topic,shared=shared)

    async def warm(self,pack,limit=2):
        approved = [e for e in pack.entries if eligible(e,pack.source_hash)]
        for entry in approved[:limit]:
            if pack.path(entry).exists():
                continue
            await self.idle()
            if not pack.current():
                break
            try:
                await self.engine.warm_clip(pack,entry)
            except Exception as error:
                self.emit("study_audio_failed",message=str(error))
        self.warmed = pack
        return len(approved)

    async def maintain(self):
        from freshness import needs_refresh,refresh_if_due
        library = getattr(self.engine,"library",None)
        if library:
            await self.warm(library.social,4)
        pack = self.engine.study
        if not pack or not pack.topic:
            return
        if not needs_refresh(pack.topic):
            if pack is not self.warmed and self.engine.args.study=="preview":
                await self.warm(pack)
        else:
            await self.idle()
            if self.state["queue"]:
                return
            if await refresh_if_due(pack.topic,idle=self.idle,model=self.engine.args.model):
                updated = await self.index(pack.topic)
                await self.warm(updated)
                await self.idle()
                if self.engine.study is pack and updated.current():
                    self.engine.activate(updated)
                    self.emit("study_refreshed",topic=pack.topic)

    async def run(self):
        queue = self.state["queue"]
        while True:
            if not queue:
                self.changed.clear()
                try:
                    await self.maintain()
                except Exception as error:
                    self.emit("refresh_failed",message=str(error))
                try:
                    await asyncio.wait_for(self.changed.wait(),300)
                except TimeoutError:
                    pass
                continue
            topic = queue[0]
            self.task = asyncio.create_task(self.build(topic))
            try:
                await self.task
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                continue
            except Exception as error:
                self.state["last"] = f"I couldn't finish preparing {topic}. Ask me to try again."
                self.emit("study_failed",topic=topic,message=str(error))
            else:
                self.state["last"] = f"{topic} is ready."
            finally:
                self.task = None
            if queue and queue[0]==topic:
                queue.pop(0)
            self.persist()
