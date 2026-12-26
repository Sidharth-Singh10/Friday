"""Source freshness policy and bounded background refresh for topic packs."""
import asyncio
import json
import os
import re
from datetime import datetime, timedelta, timezone
from tempfile import NamedTemporaryFile

import study
import topics

# Short, conservative lifetimes. Fast-changing topics are refreshed first;
# time-sensitive topics always expire within half a day.
CATEGORY_TTL = {
    "time_sensitive": timedelta(hours=12),
    "fast_moving": timedelta(days=7),
    "standard": timedelta(days=14),
    "evergreen": timedelta(days=60),
}

TIME_SENSITIVE = re.compile(
    r"\b(?:latest|current|currently|today|tonight|tomorrow|yesterday|breaking|news|"
    r"headlines?|weather|forecast|stock|stocks|share price|prices?|inflation|"
    r"interest rates?|elections?|polls?|politics|political|sports?|scores?|fixtures?|"
    r"standings|box office|trending|this (?:week|month|year))\b")
FAST_MOVING = re.compile(
    r"\b(?:ai|artificial intelligence|machine learning|deep learning|llms?|"
    r"generative ai|software|programming|javascript|python|react|rust|"
    r"cryptocurrency|crypto|bitcoin|ethereum|startups?|technology|tech)\b")
EVERGREEN = re.compile(
    r"\b(?:mathematics?|maths?|algebra|geometry|calculus|statistics|probability|"
    r"physics|chemistry|biology|astronomy|cosmology|geology|plate tectonics|"
    r"evolution|genetics|history|philosophy|literature|grammar|linguistics)\b")

STATE_FILE = "freshness.json"
RETRY_BASE = timedelta(minutes=15)
RETRY_MAX = timedelta(hours=24)
REFRESH_WINDOW = timedelta(hours=24)
MAX_ATTEMPTS = 4

_INVALID = object()


def _time(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stamp = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        return None
    return stamp.astimezone(timezone.utc)


def _now(now=None):
    if now is None:
        now = _utcnow()
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def _utcnow():
    return datetime.now(timezone.utc)


def topic_category(name, *, now=None):
    """Classify a topic name into a refresh-lifetime category."""
    now = _now(now)
    text = " ".join(str(name).casefold().split())
    years = "|".join(str(year) for year in range(now.year - 1, now.year + 3))
    if TIME_SENSITIVE.search(text) or re.search(r"\b(?:" + years + r")\b", text):
        return "time_sensitive"
    if FAST_MOVING.search(text):
        return "fast_moving"
    if EVERGREEN.search(text):
        return "evergreen"
    return "standard"


def _explicit_expiry(pack, material):
    """Return the earliest explicit expiry, None if absent, or _INVALID."""
    found = []
    for document in (material, pack):
        if "expires_at" not in document:
            continue
        expiry = _time(document["expires_at"])
        if expiry is None:
            return _INVALID
        found.append(expiry)
    return min(found) if found else None


def needs_refresh(name, *, now=None):
    """Return True when a topic pack is missing, invalid, or past its deadline.

    A pack is usable only when its research material exists, matches the
    SHA-256 recorded in pack.json, and has a timezone-aware fetch timestamp.
    Explicit ``expires_at`` values may shorten a lifetime but never extend it.
    """
    now = _now(now)
    folder = study.topic_path(name)
    try:
        pack = json.loads((folder / "pack.json").read_bytes())
    except (OSError, ValueError, TypeError):
        return True
    if not isinstance(pack, dict):
        return True
    revision = pack.get("research_sha256")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        return True
    try:
        raw = (folder / (revision + ".json")).read_bytes()
        if study.digest(raw) != revision:
            return True
        material = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return True
    if not isinstance(material, dict):
        return True
    fetched = _time(material.get("fetched"))
    if fetched is None or fetched > now:
        return True
    category = topic_category(name, now=now)
    deadline = fetched + CATEGORY_TTL[category]
    explicit = _explicit_expiry(pack, material)
    if explicit is _INVALID:
        return True
    if explicit is not None:
        deadline = min(deadline, explicit)
    return now >= deadline


def _blank_state():
    return {"version": 1, "attempts": [], "failures": 0, "retry_after": None,
            "last_attempt": None, "last_success": None, "last_error": None}


def _load_state(path):
    state = _blank_state()
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return state
    if not isinstance(raw, dict) or raw.get("version") != 1:
        return state
    attempts = []
    if isinstance(raw.get("attempts"), list):
        for value in raw["attempts"]:
            stamp = _time(value)
            if stamp is not None:
                attempts.append(stamp)
    failures = raw.get("failures", 0)
    if type(failures) is not int or failures < 0:
        failures = 0
    state.update(attempts=attempts, failures=failures,
                 retry_after=_time(raw.get("retry_after")),
                 last_attempt=_time(raw.get("last_attempt")),
                 last_success=_time(raw.get("last_success")),
                 last_error=raw.get("last_error") if isinstance(raw.get("last_error"), str) else None)
    return state


def _iso(value):
    return value.astimezone(timezone.utc).isoformat() if isinstance(value, datetime) else None


def _write_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "attempts": [_iso(stamp) for stamp in state["attempts"]],
               "failures": state["failures"], "retry_after": _iso(state["retry_after"]),
               "last_attempt": _iso(state["last_attempt"]),
               "last_success": _iso(state["last_success"]), "last_error": state["last_error"]}
    temp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, prefix=".freshness-",
                                delete=False, encoding="utf-8") as file:
            temp = file.name
            json.dump(payload, file, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        temp = None
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass
    finally:
        if temp is not None:
            try:
                os.unlink(temp)
            except OSError:
                pass


def _cooldown(failures):
    exponent = max(0, min(failures - 1, 20))
    return min(RETRY_BASE * (2 ** exponent), RETRY_MAX)


async def refresh_if_due(name, *, idle=None, model=None):
    """Refresh a due topic pack once, with durable failure cooldown.

    Returns True only when topics.prepare completed successfully. Failures are
    recorded and return False. Cancellation persists the cooldown and re-raises.
    Attempts are capped per rolling window so retries cannot run unbounded.
    """
    now = _now()
    folder = study.topic_path(name)
    if not needs_refresh(name, now=now):
        return False
    state_path = folder / STATE_FILE
    state = _load_state(state_path)
    if state["retry_after"] is not None and now < state["retry_after"]:
        return False
    attempts = [stamp for stamp in state["attempts"] if now - stamp < REFRESH_WINDOW]
    if len(attempts) >= MAX_ATTEMPTS:
        return False
    failures = state["failures"] + 1
    attempts.append(now)
    reserved = {"attempts": attempts, "failures": failures,
                "retry_after": now + _cooldown(failures), "last_attempt": now,
                "last_success": state["last_success"], "last_error": None}
    # Persist the cooldown before awaiting so crash or cancellation cannot
    # bypass the retry bound.
    try:
        _write_state(state_path, reserved)
    except OSError:
        return False
    try:
        await topics.prepare(name, refresh=True, idle=idle, model=model)
    except asyncio.CancelledError:
        reserved["last_error"] = "cancelled"
        try:
            _write_state(state_path, reserved)
        except OSError:
            pass
        raise
    except Exception as error:
        reserved["last_error"] = (type(error).__name__ + ": " + str(error))[:500]
        try:
            _write_state(state_path, reserved)
        except OSError:
            pass
        return False
    completed = dict(reserved, failures=0, retry_after=None, last_attempt=now,
                     last_success=_now(_utcnow()), last_error=None)
    try:
        _write_state(state_path, completed)
    except OSError:
        pass
    return True
