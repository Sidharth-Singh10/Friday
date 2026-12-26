"""Resolve local checkpoints without importing CUDA in retrieval-only processes."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

HUB = Path.home()/".cache/huggingface/hub"
FILES = ("config.json","tokenizer.json","model.safetensors","default-voice.safetensors")


@dataclass(frozen=True)
class Checkpoint:
    name: str
    folder: Path
    speaker: Path | None = None


# Pin the successful choice for the lifetime of the worker, including fallback.
active = None


def snapshot(size):
    root = HUB/f"models--gradium--phonon-{size}m-en"
    folders = sorted((root/"snapshots").glob("*"))
    if (root/"refs/main").is_file():
        revision = (root/"refs/main").read_text().strip()
        folders.sort(key=lambda p:p.name!=revision)
    return next((p for p in folders if all((p/name).is_file() for name in FILES)),None)


def candidates():
    override = os.getenv("FRIDAY_PHONON")
    if override:
        return [Checkpoint("custom",Path(override).expanduser())]
    large,small = snapshot(40),snapshot(31)
    choices = []
    if large:
        speaker = small/"default-voice.safetensors" if small else None
        choices.append(Checkpoint("40m",large,speaker))
    if small:
        choices.append(Checkpoint("31m",small))
    if not choices:
        raise FileNotFoundError("Install Phonon 40M or 31M English, or set FRIDAY_PHONON.")
    return choices


def voice_revision():
    selected = active or candidates()[0]
    files = sorted(p for p in selected.folder.iterdir() if p.is_file())
    if selected.speaker:
        files.append(selected.speaker)
    # Preserve the original 31M key so fallback can play existing prepared WAVs.
    prefix = f"phonon-{selected.name}-en-default-24000-speed1-ptts0.10.2"
    return prefix + str([(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size) for p in files])


def load(factory):
    global active
    choices = candidates()
    for index,choice in enumerate(choices):
        voice = None
        try:
            voice = factory(str(choice.folder),device="cuda",lang="en")
            if choice.speaker:
                voice.add_voice("default",str(choice.speaker))
            voice.synth("Ready.")
        except Exception as error:
            if index+1 == len(choices):
                raise
            print(f"Warning: Phonon {choice.name} unavailable ({error}); trying 31M.",file=sys.stderr)
            continue
        active = choice
        return voice
