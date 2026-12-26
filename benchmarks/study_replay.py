"""Development fixtures, not the held-out precision gate."""
import json
from pathlib import Path
import sys
from time import perf_counter

base = Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/"voice"))
from study import Study

pack = Study()
cases = [(q,e["id"]) for q,e in pack.questions]
cases.extend([
    ("Hey Friday, why use multiple attention heads?", "heads"),
    ("Could you please tell me why do we mask future tokens?", "mask"),
    ("Please explain scaled dot-product attention.", "formula"),
    ("Can you compare additive attention and dot-product attention?", "additive"),
    ("How does encoder-decoder attention work, please?", "cross"),
    ("Friday, could you tell me why do transformers need positional encoding?", "position"),
])
cases.extend((text,None) for text in [
    "why divide the dot product by the square root of the key dimension instead of the dimension itself",
    "why not divide the dot product by the square root of the key dimension",
    "why divide the dot product by the square root of the key dimension actually explain masking instead",
    "why divide the dot product by the square root of the value dimension",
    "why divide the dot product by eight",
    "what if the key dimension is sixty four",
    "derive the formula for scaled dot product attention",
    "what is the variance after scaling",
    "how does softmax work",
    "explain that denominator",
    "what time is it",
    "why use multiple attention heads actually explain the mask instead",
    "why should we not mask future tokens",
    "why do we mast future tokens",
    "why do we mask past tokens",
    "how many attention heads did the big transformer use",
    "why use multiple attention heads instead of grouped query attention",
    "what is the point of multi head attention",
    "how does multi head attention work in vision transformers",
    "please explain scaled dot product attention with a numerical example",
    "how does decoder self attention work",
    "how does encoder decoder attention work without an encoder",
    "why do transformers need rotary positional encoding",
    "do all transformer layers share feed forward weights",
    "could you tell me why not use multiple attention heads",
])
typed = len(cases)
for clip in json.loads((base/"results/adaptive.json").read_text()):
    for event in clip["events"]:
        if event["kind"]=="transcript":
            expected = {"tech-2":"scale","ask-scale":"scale","ask-heads":"heads"}.get(clip["clip"])
            cases.append((event["text"],expected))
rows = []
for question,expected in cases:
    t = perf_counter()
    entry,score,direct,pcm = pack.lookup(question)
    rows.append(dict(question=question,expected=expected,candidate=entry["id"],
                     score=round(score,3),ms=round((perf_counter()-t)*1000,2),
                     playback=entry["id"] if direct and pcm is not None else None))
(base/"results/study-expanded.json").write_text(json.dumps(rows,indent=2))
print(typed,"typed cases;",len(rows)-typed,"recorded transcripts")
errors = [r for r in rows if r["expected"]!=r["playback"]]
print(len(rows),"cases,",len(errors),"mismatches",errors)
assert not errors
