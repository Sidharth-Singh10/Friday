"""Local follow-up prediction for a prepared study pack.

``predict(pack, question, answer, recent)`` is synchronous and deterministic.
It uses only the supplied pack and turn history: the pack's existing entries,
question embeddings/index, and its ``embed`` callable.  Candidate entries are
scored by:

* semantic similarity to the current question and answer (``pack.index``),
* lexical topic continuity with the current answer/question using pack-wide
  IDF weights (so specific terms such as "softmax" or "projection" outweigh
  ubiquitous terms such as "attention"),
* light pack-order, page, source and explicit topic transitions,
* conversational depth, inferred from the number of recent turns and whether
  the current question is definitional or explanatory/comparative,
* recency-weighted affinity with recent turns.

The current entry, entries already asked in ``recent``, and entries with the
same intent (duplicate phrasings/near-identical question vectors) are
excluded.  If the current question and answer are not relevant to the pack
(neither weak embedding similarity nor enough shared topic terms), ``predict``
returns an empty list instead of guessing a follow-up; recent on-topic turns
do not override a current off-topic/changed-intent turn.  There is no network
access, file I/O, disk cache or persistent user profile.  Embedding work is
one bounded batch per call (plus one bounded fallback batch only when the pack
lacks usable question vectors).

Example with a Study-like pack exposing ``entries``, ``embed``, ``questions``
and ``index`` (the outputs below are from the installed attention pack)::

    >>> predict(pack,
    ...         "why divide the dot product by the key dimension",
    ...         "Larger key dimensions can make dot products so large that softmax "
    ...         "gives tiny gradients. Dividing by the square root of the key "
    ...         "dimension keeps the scores on a more consistent scale.",
    ...         [])
    ['formula', 'variance', 'additive']

    >>> predict(pack,
    ...         "what is scaled dot product attention",
    ...         "Multiply queries and keys, then apply softmax.",
    ...         [("why divide the dot product by the key dimension",
    ...           "Scale scores so softmax gradients stay stable.")])
    ['variance', 'additive', 'cross']

    >>> predict(pack, "what's the weather like tomorrow?", "I can't check.", [])
    []

The second call excludes both the current entry and the recent entry.  When
the history is a few explanatory turns deep, the depth term nudges detailed
follow-ups ahead of definitional ones.  Out-of-scope turns abstain.
"""
from __future__ import annotations

import math
import re

import numpy as np

MAX_SUGGESTIONS = 3
MAX_RECENT = 6
MAX_EMBED_ENTRIES = 32
MAX_QUESTIONS_PER_ENTRY = 3
MAX_CONTEXT_TOKENS = 120
MAX_ENTRY_TOKENS = 96
MAX_TEXT_CHARS = 1200

CURRENT_MATCH_FLOOR = 0.58
RECENT_MATCH_FLOOR = 0.62
SAME_INTENT_COSINE = 0.96
SAME_INTENT_TOKENS = 0.90

# Out-of-scope abstention: the current turn must have at least weak semantic
# or lexical relevance to some pack entry before any follow-up is suggested.
PACK_RELEVANCE_SIMILARITY = 0.53
PACK_RELEVANCE_LEXICAL = 0.40

_WORD = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    "a an the and or but if then than that this these those of to in on at for "
    "from by with about as into like through during before after above below "
    "between out off over under again further once here there when where why "
    "how all any both each few more most other some such no nor not only own "
    "same so too very can will just should now is are was were be been being "
    "have has had having do does did doing would could may might must what "
    "which who whom whose i you he she it we they me him her us them my your "
    "his its our their am s t please friday hey tell explain want know "
    "something anything thing things".split()
)

_DEEP_CUES = frozenset(
    "why how compare comparison difference differ differs derive derives prove "
    "proof variance vary varies assume assumption assumptions grow grows "
    "growth gradient gradients limiting limitation mechanism detail details "
    "deeper work works happen happens cause causes instead".split()
)
_SHALLOW_CUES = frozenset(
    "what who when where which define definition basic basics simple simply "
    "briefly overview".split()
)
_DEPTH_MARKERS = frozenset(
    "compare comparison difference differ differs variance vary varies assume "
    "assumption assumptions derive proves prove proof grow grows growth "
    "limiting limitation instead".split()
)


def normalize(text):
    """Remove conversational framing like Study.normalize (no I/O)."""
    if not isinstance(text, str):
        return ""
    text = " ".join(text.lower().strip().rstrip("?.!").split())
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    text = re.sub(r"^(?:hey )?friday,? ", "", text)
    text = re.sub(r"^please,? ", "", text)
    text = re.sub(
        r"^(?:can|could|would) you (?:please )?(?:tell me |explain to me |(?=explain |compare ))",
        "",
        text,
    )
    return re.sub(r",? please$", "", text)


def _stem(word):
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokens(text, limit=MAX_CONTEXT_TOKENS):
    """Deterministic topic tokens without question words or framing."""
    if not isinstance(text, str):
        return []
    out = []
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS:
            continue
        if len(word) < 2 and not word.isdigit():
            continue
        out.append(_stem(word))
        if len(out) >= limit:
            break
    return out


def _all_tokens(text):
    """Tokens including question words, used only for depth/cue detection."""
    if not isinstance(text, str):
        return set()
    return set(_WORD.findall(text.lower()))


def _clip(text):
    if not isinstance(text, str):
        return ""
    return text.strip()[:MAX_TEXT_CHARS]


def _unit_rows(values):
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return None
    if not np.all(np.isfinite(matrix)):
        return None
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def _embed(pack, texts):
    """Call pack.embed once for a bounded batch; return unit rows or None."""
    embed = getattr(pack, "embed", None)
    if not callable(embed) or not texts:
        return None
    try:
        raw = embed(list(texts))
    except Exception:
        return None
    try:
        matrix = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if matrix.ndim == 1:
        if len(texts) != 1:
            return None
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[0] != len(texts) or matrix.shape[1] == 0:
        return None
    if not np.all(np.isfinite(matrix)):
        return None
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


def _pair(pair):
    """Read a (question, answer) pair defensively."""
    if isinstance(pair, (tuple, list)):
        question = pair[0] if len(pair) > 0 else ""
        answer = pair[1] if len(pair) > 1 else ""
        return (
            question if isinstance(question, str) else "",
            answer if isinstance(answer, str) else "",
        )
    if isinstance(pair, dict):
        question = pair.get("question", "")
        answer = pair.get("answer", "")
        return (
            question if isinstance(question, str) else "",
            answer if isinstance(answer, str) else "",
        )
    return "", ""


def _meta(entry, key):
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        value = " ".join(value.lower().split())
        return value or None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _entry_depth(norm_questions, answer):
    """Rough intrinsic depth of an entry, inferred from its wording."""
    joined = " ".join(norm_questions)
    words = _all_tokens(joined)
    score = 0.42
    if any(q.startswith(("what is ", "what are ", "what does ", "define ")) for q in norm_questions):
        score -= 0.14
    if "why" in words or "how" in words:
        score += 0.08
    if words & _DEPTH_MARKERS:
        score += 0.20
    answer_words = len(answer.split())
    score += max(-0.06, min(0.12, (answer_words - 25) / 100.0))
    return max(0.05, min(0.95, score))


def _conversation_depth(question, recent):
    """0..1 estimate of how deep into the topic the conversation is."""
    current = _all_tokens(question)
    cue = 0.0
    if current & _SHALLOW_CUES:
        cue -= 0.13
    if current & _DEEP_CUES:
        cue += 0.17
    if len(_tokens(question, limit=80)) >= 10:
        cue += 0.05
    # The latest two user questions carry a little of the current stance.
    recent_cues = set()
    for pair in recent[-2:]:
        q, _ = _pair(pair)
        recent_cues |= _all_tokens(q)
    if recent_cues & _DEEP_CUES:
        cue += 0.08
    turns = min(len(recent), 5) / 5.0 * 0.45
    return max(0.0, min(1.0, 0.12 + turns + cue))


class _Entry:
    __slots__ = (
        "id",
        "order",
        "data",
        "questions",
        "question_set",
        "question_token_sets",
        "tokens",
        "token_set",
        "idf",
        "idf_norm",
        "rows",
        "depth",
        "page",
        "topic",
        "section",
        "source",
        "reference",
    )

    def __init__(self, entry, order):
        self.id = entry["id"]
        self.order = order
        self.data = entry
        raw_questions = entry.get("questions")
        if isinstance(raw_questions, (list, tuple)):
            self.questions = [
                normalize(q) for q in raw_questions if isinstance(q, str) and q.strip()
            ]
        else:
            self.questions = []
        self.questions = [q for q in self.questions if q]
        self.question_set = set(self.questions)
        self.question_token_sets = []
        for question in self.questions:
            tokens = set(_tokens(question, limit=40))
            if tokens:
                self.question_token_sets.append(tokens)
        answer = entry.get("answer") if isinstance(entry.get("answer"), str) else ""
        reference = entry.get("reference") if isinstance(entry.get("reference"), str) else ""
        parts = list(self.questions) + [_clip(answer), _clip(reference)]
        collected = []
        seen = set()
        for part in parts:
            for token in _tokens(part, limit=MAX_ENTRY_TOKENS):
                if token not in seen:
                    seen.add(token)
                    collected.append(token)
                if len(collected) >= MAX_ENTRY_TOKENS:
                    break
            if len(collected) >= MAX_ENTRY_TOKENS:
                break
        self.tokens = collected
        self.token_set = set(collected)
        self.idf = {}
        self.idf_norm = 0.0
        self.rows = []
        self.depth = _entry_depth(self.questions, _clip(answer))
        self.page = _meta(entry, "page")
        self.topic = _meta(entry, "topic") or _meta(entry, "category")
        self.section = _meta(entry, "section")
        self.source = _meta(entry, "source")
        self.reference = _meta(entry, "reference")


def _load_entries(pack):
    from study import eligible
    raw = getattr(pack, "entries", None)
    if not isinstance(raw, (list, tuple)):
        return []
    entries = []
    seen = set()
    for order, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        eid = entry.get("id")
        if not isinstance(eid, str) or not eid or eid in seen:
            continue
        # Unreviewed drafts are not useful direct-playback predictions.
        if hasattr(pack,"source_hash") and not eligible(entry,pack.source_hash):
            continue
        if not hasattr(pack,"source_hash") and entry.get("verified") is False:
            continue
        seen.add(eid)
        entries.append(_Entry(entry, order))
    return entries


def _build_matrix(pack, entries):
    """Assemble normalized vectors for entry question rows with bounded work."""
    by_id = {entry.id: entry for entry in entries}
    norm_q_to_id = {}
    for entry in entries:
        for question in entry.questions:
            norm_q_to_id.setdefault(question, entry.id)

    raw_index = getattr(pack, "index", None)
    matrix = _unit_rows(raw_index) if raw_index is not None else None
    base_rows = matrix.shape[0] if matrix is not None else 0
    questions = getattr(pack, "questions", None)

    if base_rows:
        mapped = False
        if isinstance(questions, (list, tuple)) and len(questions) == base_rows:
            for row, item in enumerate(questions):
                eid = None
                qtext = None
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    qtext, owner = item[0], item[1]
                    if isinstance(owner, dict):
                        eid = owner.get("id")
                    elif isinstance(owner, str):
                        eid = owner
                elif isinstance(item, str):
                    qtext = item
                if not isinstance(eid, str) and isinstance(qtext, str):
                    eid = norm_q_to_id.get(normalize(qtext))
                if eid in by_id:
                    by_id[eid].rows.append(row)
                    mapped = True
        if not mapped and len(entries) == base_rows:
            # Some minimal packs store one embedding per entry in pack order.
            for entry, row in zip(entries, range(base_rows)):
                entry.rows.append(row)

    # Embed only entries lacking usable rows (or all entries when the pack has
    # no index).  One batch, capped by MAX_EMBED_ENTRIES.
    missing = [entry for entry in entries if not entry.rows]
    if missing and callable(getattr(pack, "embed", None)):
        extra_entries = missing[:MAX_EMBED_ENTRIES]
        texts = []
        owners = []
        for entry in extra_entries:
            candidates = entry.questions[:MAX_QUESTIONS_PER_ENTRY]
            if not candidates:
                answer = entry.data.get("answer")
                if isinstance(answer, str) and answer.strip():
                    candidates = [normalize(_clip(answer))]
            for text in candidates:
                if text:
                    texts.append(_clip(text))
                    owners.append(entry)
        if texts:
            vectors = _embed(pack, texts)
            if vectors is not None:
                if matrix is None:
                    matrix = vectors
                    next_row = 0
                elif vectors.shape[1] == matrix.shape[1]:
                    matrix = np.vstack((matrix, vectors))
                    next_row = base_rows
                else:
                    next_row = None
                if next_row is not None:
                    for offset, entry in enumerate(owners):
                        entry.rows.append(next_row + offset)

    if matrix is None:
        return None
    used = sorted({row for entry in entries for row in entry.rows})
    if not used:
        return None
    remap = {old: new for new, old in enumerate(used)}
    matrix = matrix[used]
    for entry in entries:
        entry.rows = [remap[row] for row in entry.rows]
    return matrix


def _max_row_similarity(matrix, rows, vector):
    if matrix is None or not rows or vector is None:
        return None
    return float(np.max(matrix[np.asarray(rows, dtype=np.intp)] @ vector))


def _max_pair_similarity(matrix, entries_a, entries_b):
    if matrix is None:
        return 0.0
    rows_a = [row for entry in entries_a for row in entry.rows]
    rows_b = [row for entry in entries_b for row in entry.rows]
    if not rows_a or not rows_b:
        return 0.0
    left = matrix[np.asarray(rows_a, dtype=np.intp)]
    right = matrix[np.asarray(rows_b, dtype=np.intp)]
    return float(np.max(left @ right.T))


def _token_cosine(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / math.sqrt(len(a) * len(b))


def _same_intent(a, b, matrix):
    if a.id == b.id:
        return True
    if a.question_set & b.question_set:
        return True
    for qa in a.question_token_sets:
        for qb in b.question_token_sets:
            if _token_cosine(qa, qb) >= SAME_INTENT_TOKENS:
                return True
    if _max_pair_similarity(matrix, [a], [b]) >= SAME_INTENT_COSINE:
        return True
    return False


def predict(pack, question, answer, recent=None):
    """Return up to three likely next entry IDs, best first.

    Parameters
    ----------
    pack:
        Study-like object exposing ``entries`` and ``embed(list[str])``;
        ``index`` and ``questions`` are used when present.
    question, answer:
        The just-finished pair.  ``answer`` may be ``None`` or empty.
    recent:
        List of ``(question, answer)`` pairs, oldest to latest, excluding the
        current pair.

    The returned list is fresh, contains no duplicate IDs, and excludes the
    current entry, entries asked in ``recent``, and entries whose intent is
    equivalent to one of those.  No pack data or global state is mutated.
    """
    entries = _load_entries(pack)
    if not entries:
        return []
    by_id = {entry.id: entry for entry in entries}
    matrix = _build_matrix(pack, entries)

    q_norm = normalize(question)
    q_clip = _clip(q_norm)
    answer_text = _clip(answer) if isinstance(answer, str) else ""

    if recent is None:
        raw_recent = []
    elif isinstance(recent, (list, tuple)):
        raw_recent = list(recent)
    else:
        try:
            raw_recent = list(recent)
        except TypeError:
            raw_recent = []
    window = raw_recent[-MAX_RECENT:]
    recent_pairs = []
    for pair in window:
        q, a = _pair(pair)
        recent_pairs.append((q, a, normalize(q)))

    # One bounded embedding call for the current question/answer and recent
    # questions (at most 2 + MAX_RECENT texts).
    texts = [q_clip]
    if answer_text:
        texts.append(answer_text)
    for q, _, qn in recent_pairs:
        texts.append(_clip(qn or q))
    vectors = _embed(pack, texts)
    q_vector = vectors[0] if vectors is not None else None
    cursor = 1
    a_vector = None
    if answer_text:
        a_vector = vectors[cursor] if vectors is not None else None
        cursor += 1
    recent_vectors = []
    for idx in range(len(recent_pairs)):
        recent_vectors.append(vectors[cursor + idx] if vectors is not None else None)

    # Map exact reviewed phrasings and unambiguous exact answers to entries.
    norm_q_to_id = {}
    norm_answer_to_id = {}
    duplicate_answers = set()
    for entry in entries:
        for q in entry.questions:
            norm_q_to_id.setdefault(q, entry.id)
        raw_answer = entry.data.get("answer")
        if isinstance(raw_answer, str) and raw_answer.strip():
            key = normalize(raw_answer)
            if key in norm_answer_to_id:
                duplicate_answers.add(key)
            else:
                norm_answer_to_id[key] = entry.id
    for key in duplicate_answers:
        norm_answer_to_id.pop(key, None)

    def resolve(question_text, question_vec, answer_text=None, floor=CURRENT_MATCH_FLOOR):
        qn = normalize(question_text)
        if qn in norm_q_to_id:
            return norm_q_to_id[qn]
        if answer_text:
            an = normalize(answer_text)
            if an in norm_answer_to_id:
                return norm_answer_to_id[an]
        best_id, best_score = None, None
        if matrix is not None and question_vec is not None:
            for entry in entries:
                if not entry.rows:
                    continue
                sim = _max_row_similarity(matrix, entry.rows, question_vec)
                if sim is not None and (best_score is None or sim > best_score):
                    best_id, best_score = entry.id, sim
        if best_id is not None and best_score is not None and best_score >= floor:
            return best_id
        return None

    current_id = resolve(question, q_vector, answer_text, CURRENT_MATCH_FLOOR)
    if current_id not in by_id:
        current_id = None
    current_entry = by_id.get(current_id)

    recent_entries = []
    recent_ids = set()
    for idx, (q, a, qn) in enumerate(recent_pairs):
        rid = resolve(q, recent_vectors[idx], a, RECENT_MATCH_FLOOR)
        if rid in by_id:
            recent_ids.add(rid)
            recent_entries.append(by_id[rid])

    avoid_ids = set(recent_ids)
    if current_id:
        avoid_ids.add(current_id)
    avoid_entries = [entry for entry in entries if entry.id in avoid_ids]

    # IDF over eligible entries for lexical topic continuity.
    df = {}
    for entry in entries:
        for token in sorted(entry.token_set):
            df[token] = df.get(token, 0) + 1
    total = len(entries)
    idf = {
        token: math.log((total + 1.0) / (count + 1.0)) + 1.0
        for token, count in df.items()
    }
    for entry in entries:
        entry.idf = {
            token: idf[token] for token in sorted(entry.token_set) if token in idf
        }
        entry.idf_norm = math.sqrt(sum(value * value for _, value in sorted(entry.idf.items())))

    # Current context weights: answer terms dominate, question terms support.
    context_weights = {}
    for token in sorted(set(_tokens(q_norm, limit=60))):
        context_weights[token] = context_weights.get(token, 0.0) + 0.65 * idf.get(token, 1.0)
    answer_tokens = _tokens(answer_text, limit=MAX_CONTEXT_TOKENS)
    if answer_tokens:
        for token in sorted(set(answer_tokens)):
            context_weights[token] = context_weights.get(token, 0.0) + idf.get(token, 1.0)
    elif current_entry is not None:
        for token in sorted(current_entry.token_set):
            context_weights[token] = context_weights.get(token, 0.0) + idf.get(token, 1.0)
    context_norm = math.sqrt(sum(value * value for _, value in sorted(context_weights.items())))

    def lexical_similarity(entry):
        if not context_norm or not entry.idf_norm or not context_weights:
            return 0.0
        shared = set(context_weights) & set(entry.idf)
        dot = sum(context_weights[token] * entry.idf[token] for token in sorted(shared))
        return dot / (context_norm * entry.idf_norm)

    current_depth = _conversation_depth(q_norm, window)
    target_depth = 0.25 + 0.55 * current_depth
    lex_weight = 0.16 + 0.12 * current_depth

    recent_affinity_vectors = []
    count_recent = len(recent_pairs)
    for idx, vec in enumerate(recent_vectors):
        if vec is not None:
            weight = 0.5 ** max(0, count_recent - 1 - idx)
            recent_affinity_vectors.append((weight, vec))

    # General out-of-scope abstention guard: relevance is judged from the
    # current turn only, so recent on-topic history cannot rescue an off-topic
    # or changed-intent question.  Either weak semantic similarity or strong
    # lexical topic overlap with some pack entry is enough to continue.
    pack_similarity = 0.0
    if matrix is not None:
        if q_vector is not None:
            pack_similarity = max(pack_similarity, float(np.max(matrix @ q_vector)))
        if a_vector is not None:
            pack_similarity = max(pack_similarity, float(np.max(matrix @ a_vector)))
    pack_lexical = max((lexical_similarity(entry) for entry in entries), default=0.0)
    if pack_similarity < PACK_RELEVANCE_SIMILARITY and pack_lexical < PACK_RELEVANCE_LEXICAL:
        return []

    current_tokens = set(_tokens(q_norm, limit=60))
    recent_checks = [
        (pair[2], set(_tokens(pair[2], limit=40)), recent_vectors[i])
        for i, pair in enumerate(recent_pairs)
        if pair[2]
    ]

    def excluded(entry):
        if entry.id in avoid_ids:
            return True
        if any(_same_intent(entry, other, matrix) for other in avoid_entries):
            return True
        # Equivalent intent to the exact current wording, even if the current
        # question did not map cleanly to one entry.
        if q_norm and q_norm in entry.question_set:
            return True
        if current_tokens and any(
            _token_cosine(current_tokens, tokens) >= SAME_INTENT_TOKENS
            for tokens in entry.question_token_sets
        ):
            return True
        if q_vector is not None:
            sim = _max_row_similarity(matrix, entry.rows, q_vector)
            if sim is not None and sim >= SAME_INTENT_COSINE:
                return True
        # Recent questions that did not resolve to an entry can still rule out
        # a candidate with the same intent.
        for qn, q_tokens, vec in recent_checks:
            if qn in entry.question_set:
                return True
            if q_tokens and any(
                _token_cosine(q_tokens, tokens) >= SAME_INTENT_TOKENS
                for tokens in entry.question_token_sets
            ):
                return True
            if vec is not None:
                sim = _max_row_similarity(matrix, entry.rows, vec)
                if sim is not None and sim >= SAME_INTENT_COSINE:
                    return True
        return False

    eligible = [entry for entry in entries if not excluded(entry)]
    if not eligible:
        return []

    scored = []
    for entry in eligible:
        sem_q = _max_row_similarity(matrix, entry.rows, q_vector)
        sem_a = _max_row_similarity(matrix, entry.rows, a_vector)
        if sem_q is not None and sem_a is not None:
            semantic = 0.65 * sem_q + 0.35 * sem_a
        elif sem_q is not None:
            semantic = sem_q
        elif sem_a is not None:
            semantic = sem_a
        else:
            semantic = 0.0

        recent_affinity = 0.0
        for weight, vec in recent_affinity_vectors:
            sim = _max_row_similarity(matrix, entry.rows, vec)
            if sim is not None:
                recent_affinity = max(recent_affinity, weight * max(0.0, sim))

        lexical = lexical_similarity(entry)

        transition = 0.0
        if current_entry is not None:
            delta = entry.order - current_entry.order
            if delta == 1:
                transition += 0.040
            elif delta == -1:
                transition += 0.012
            elif delta == 2:
                transition += 0.012
            elif delta == -2:
                transition += 0.004
            if entry.page and current_entry.page and entry.page == current_entry.page:
                transition += 0.030
            if entry.topic and current_entry.topic and entry.topic == current_entry.topic:
                transition += 0.030
            if (
                entry.section
                and current_entry.section
                and entry.section == current_entry.section
            ):
                transition += 0.025
            if entry.source and current_entry.source and entry.source == current_entry.source:
                transition += 0.015
            if (
                entry.reference
                and current_entry.reference
                and entry.reference == current_entry.reference
            ):
                transition += 0.020

        depth_fit = max(0.0, min(1.0, 1.0 - abs(entry.depth - target_depth) / 0.60))
        score = (
            0.58 * semantic
            + lex_weight * lexical
            + 0.07 * recent_affinity
            + 0.10 * depth_fit
            + transition
        )
        scored.append((score, entry.order, entry.id))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))

    chosen = []
    chosen_entries = []
    for _, _, eid in scored:
        if len(chosen) >= MAX_SUGGESTIONS:
            break
        entry = by_id[eid]
        if any(_same_intent(entry, other, matrix) for other in chosen_entries):
            continue
        chosen.append(eid)
        chosen_entries.append(entry)
    return chosen
