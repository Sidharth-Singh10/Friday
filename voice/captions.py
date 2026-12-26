"""Estimate word onsets in PCM sample coordinates, independent of model tokens."""
import asyncio
import json
import re
from contextlib import suppress

import numpy as np


def weight(word):
    # Match the spoken expansions in engine.synthesize, keeping one display word.
    word = word.replace("√dₖ", "square root of d sub k").replace("QKᵀ", "Q K transpose")
    letters = re.sub(r"\W", "", word)
    if not letters:
        return .1
    syllables = len(re.findall(r"[aeiouy]+", letters.lower()))
    if letters.isupper() or letters.isdigit():
        syllables = len(letters)
    return .45 + .55 * max(1, syllables) + .15 * len(letters)


def word_starts(text, samples, rate):
    """Distribute pronunciation weights over voiced 10 ms frames, snapping to dips."""
    words = text.split()
    if not words or not len(samples):
        return []
    step = rate // 100
    frames = np.pad(samples, (0, -len(samples) % step)).reshape(-1, step)
    levels = np.max(np.abs(frames), axis=1)
    voiced = np.flatnonzero(levels > .01)
    if not len(voiced):
        return []
    weights = [weight(word) for word in words]
    # Anchor sentence starts to real pauses so estimates cannot drift across
    # sentences. In particular, a short greeting can precede a long silence.
    anchors = [(0, 0)]
    pauses = [j for j in range(1,len(voiced)) if voiced[j]-voiced[j-1] >= 15]
    for i, word in enumerate(words[:-1],1):
        if not word.rstrip("\"'”)]").endswith((".", "?", "!")):
            continue
        expected = len(voiced)*sum(weights[:i])/sum(weights)
        nearby = [j for j in pauses if j>anchors[-1][1] and abs(j-expected)<65]
        if nearby:
            anchors.append((i,min(nearby,key=lambda j:abs(j-expected))))
    anchors.append((len(words),len(voiced)))
    starts = []
    for (i,a),(j,b) in zip(anchors,anchors[1:]):
        starts.extend(segment(words[i:j],weights[i:j],voiced[a:b],levels,step))
    return starts


def segment(words, weights, voiced, levels, step):
    scale = len(voiced) / sum(weights)
    starts = [int(voiced[0]) * step]
    position = 0
    for i, duration in enumerate(weights[:-1]):
        position += duration * scale
        target = min(len(voiced)-1, round(position))
        radius = min(12, int(.4 * scale * min(duration, weights[i+1])))
        def cost(j):
            frame = voiced[j]
            gap = frame - voiced[j-1] if j else 1
            pause_bonus = .25 if gap >= 6 and words[i].endswith((".", ",", "!", "?")) else 0
            return abs(j-target)*.01 + min(float(levels[frame]), .12) - pause_bonus
        best = min(range(max(0,target-radius), min(len(voiced),target+radius+1)), key=cost)
        starts.append(max(starts[-1], int(voiced[best]) * step))
    return starts


def clip_starts(path, text, samples, rate, *, refresh=False):
    """WAV names already include answer, voice and source revision."""
    sidecar = path.with_suffix(".words.json") if path else None
    key = [2, rate, len(samples)]
    if sidecar and not refresh:
        try:
            revision, starts = json.loads(sidecar.read_text())
            if (revision == key and isinstance(starts, list) and len(starts)==len(text.split())
                    and all(type(n) is int and 0<=n<len(samples) for n in starts)
                    and starts == sorted(starts)):
                return starts
        except (OSError, ValueError, TypeError):
            pass
    starts = word_starts(text, samples, rate)
    if sidecar:
        with suppress(OSError):
            sidecar.write_text(json.dumps([key, starts]))
    return starts


async def play_blocks(player, pcm, starts, base, offset=0, index=0):
    for pos in range(0, len(pcm), 960):
        block = pcm[pos:pos+960]
        while index < len(starts) and starts[index] < offset+pos+len(block):
            player.cue(max(0, starts[index]-offset-pos), base+index)
            index += 1
        await player.write(block)
    return index


async def speak(player, text, chunks, base):
    # Synthesis runs ahead by at most one phrase. Do not wait for alignment
    # before playing the first chunk, or hold the voice stream during playback.
    ready = asyncio.Queue()
    starts = []
    async def produce():
        samples = []
        try:
            async for chunk in chunks:
                samples.append(chunk)
                ready.put_nowait(chunk)
            if samples:
                starts[:] = word_starts(text, np.concatenate(samples), player.rate)
        finally:
            ready.put_nowait(None)

    async with asyncio.TaskGroup() as group:
        group.create_task(produce())
        offset = index = 0
        while (chunk := await ready.get()) is not None:
            if not starts and index==0:
                onset = np.flatnonzero(abs(chunk)>.01)
                if len(onset):
                    starts.append(offset+int(onset[0]))
            index = await play_blocks(player, chunk, starts, base, offset, index)
            offset += len(chunk)
