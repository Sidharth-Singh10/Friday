"""Development evaluation for Phase 5 follow-up prediction.

Run with the existing speech environment, for example:

    ~/.cache/friday-eou/.venv/bin/python benchmarks/followups.py

This script only calls the local CPU Study index and prediction.predict. It does
not open a microphone, synthesize or play audio, call a hosted provider, or use
the GPU. A prediction is a preload hint, never permission to speak or play.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "voice"))

from study import Study  # noqa: E402


def load_fixtures(path, valid_ids):
    data = json.loads(path.read_text())
    cases = data["cases"]
    seen = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"Invalid or duplicate fixture id: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            raise ValueError(f"{case_id}: question must be a non-empty string")
        if not isinstance(case.get("answer"), str) or not case["answer"].strip():
            raise ValueError(f"{case_id}: answer must be a non-empty string")
        recent = case.get("recent")
        if not isinstance(recent, list):
            raise ValueError(f"{case_id}: recent must be a list")
        for pair in recent:
            if (not isinstance(pair, list) or len(pair) != 2
                    or not all(isinstance(x, str) for x in pair)):
                raise ValueError(f"{case_id}: each recent item must be [question, answer]")
        expected = case.get("expected")
        if expected is not None and expected not in valid_ids:
            raise ValueError(f"{case_id}: unknown expected entry id {expected!r}")
    return data


def validate_prediction(value, valid_ids, case_id):
    if not isinstance(value, list):
        raise TypeError(f"{case_id}: predict must return a list, got {type(value).__name__}")
    if len(value) > 3:
        raise ValueError(f"{case_id}: predict returned {len(value)} ids; maximum is 3")
    for entry_id in value:
        if not isinstance(entry_id, str):
            raise TypeError(f"{case_id}: prediction ids must be strings, got {entry_id!r}")
        if entry_id not in valid_ids:
            raise ValueError(f"{case_id}: prediction returned unknown entry id {entry_id!r}")
    if len(set(value)) != len(value):
        raise ValueError(f"{case_id}: prediction returned duplicate ids: {value!r}")
    return value


def naive_predict(pack, question, answer, recent, threshold=0.65):
    """Naive baseline: retrieve from the current question only.

    Ignores the current answer and all recent turns, and returns up to three
    entry ids whose best MiniLM question similarity is at least threshold.
    """
    vector = pack.embed([question])[0]
    scores = pack.index @ vector
    best = {}
    for score, (_, entry) in zip(scores, pack.questions):
        entry_id = entry["id"]
        best[entry_id] = max(float(score), best.get(entry_id, -1.0))
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return [entry_id for entry_id, score in ranked[:3] if score >= threshold]


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def summarize(rows, prefix):
    prefix = "naive_" if prefix=="naive" else ""
    target = [row for row in rows if row["expected"] is not None]
    no_target = [row for row in rows if row["expected"] is None]
    hits1 = sum(row[prefix+"hit1"] for row in target)
    hits3 = sum(row[prefix+"hit3"] for row in target)
    reciprocal = sum(1.0 / row[prefix+"rank"] for row in target
                     if row[prefix+"rank"] is not None)
    false_positives = sum(bool(row[prefix+"predicted"]) for row in no_target)
    return {
        "target_count": len(target),
        "hit1": hits1,
        "hit1_rate": hits1 / len(target) if target else None,
        "hit3": hits3,
        "hit3_rate": hits3 / len(target) if target else None,
        "mrr": reciprocal / len(target) if target else None,
        "no_target_count": len(no_target),
        "false_positives": false_positives,
        "false_positive_rate": false_positives / len(no_target) if no_target else None,
        "empty_exact": len(no_target) - false_positives,
    }


def pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path,
                        default=BASE / "fixtures" / "followups.json")
    parser.add_argument("--json", action="store_true",
                        help="Print machine-readable JSON instead of the text report.")
    args = parser.parse_args()

    try:
        from prediction import predict
    except ImportError as error:
        raise SystemExit(
            "Could not import prediction.predict from voice/prediction.py. "
            f"Run with the project speech environment after the Phase 5 implementation exists. ({error})"
        )

    started = perf_counter()
    pack = Study()
    study_ms = (perf_counter() - started) * 1000
    valid_ids = {entry["id"] for entry in pack.entries}
    fixture_data = load_fixtures(args.fixtures, valid_ids)
    cases = fixture_data["cases"]

    def run_case(case, warmup=False):
        recent = [tuple(pair) for pair in case["recent"]]
        t0 = perf_counter()
        try:
            predicted = predict(pack, case["question"], case["answer"], recent)
        except Exception as error:
            raise RuntimeError(f"{case['id']}: predict failed: {error}") from error
        elapsed_ms = (perf_counter() - t0) * 1000
        if not warmup:
            validate_prediction(predicted, valid_ids, case["id"])
        naive = naive_predict(pack, case["question"], case["answer"], recent)
        expected = case["expected"]
        rank = predicted.index(expected) + 1 if expected in predicted else None
        naive_rank = naive.index(expected) + 1 if expected in naive else None
        return {
            "id": case["id"],
            "category": case["category"],
            "expected": expected,
            "predicted": predicted,
            "naive_predicted": naive,
            "rank": rank,
            "naive_rank": naive_rank,
            "hit1": rank == 1,
            "hit3": rank is not None and rank <= 3,
            "naive_hit1": naive_rank == 1,
            "naive_hit3": naive_rank is not None and naive_rank <= 3,
            "ms": elapsed_ms,
            "question": case["question"],
            "answer": case["answer"],
            "recent": case["recent"],
            "rationale": case.get("rationale", ""),
        }

    # One neutral warm-up call keeps model/index warm-up out of the latency
    # numbers without priming any fixture case.
    warmup = {
        "id": "warmup",
        "category": "warmup",
        "recent": [],
        "question": "what is attention",
        "answer": "Attention mixes values using query-key weights.",
        "expected": None,
    }
    run_case(warmup, warmup=True)
    rows = [run_case(case) for case in cases]

    model = summarize(rows, "predict")
    naive = summarize(rows, "naive")
    latencies = [row["ms"] for row in rows]
    latency = {
        "median_ms": statistics.median(latencies),
        "p95_ms": percentile(latencies, 0.95),
        "max_ms": max(latencies),
        "mean_ms": statistics.fmean(latencies),
        "study_init_ms": study_ms,
        "warmup_excluded": 1,
    }

    target_misses3 = [row for row in rows
                      if row["expected"] is not None and not row["hit3"]]
    target_misses1 = [row for row in rows
                      if row["expected"] is not None and row["hit3"] and not row["hit1"]]
    false_positives = [row for row in rows
                       if row["expected"] is None and row["predicted"]]

    categories = {}
    for row in rows:
        bucket = categories.setdefault(row["category"], {
            "target_count": 0, "hit1": 0, "hit3": 0,
            "no_target_count": 0, "false_positives": 0,
        })
        if row["expected"] is None:
            bucket["no_target_count"] += 1
            bucket["false_positives"] += bool(row["predicted"])
        else:
            bucket["target_count"] += 1
            bucket["hit1"] += row["hit1"]
            bucket["hit3"] += row["hit3"]

    if args.json:
        print(json.dumps({
            "fixtures": str(args.fixtures),
            "pack_entries": len(pack.entries),
            "pack_version": pack.version,
            "cases": len(rows),
            "model": model,
            "naive": naive,
            "latency": latency,
            "categories": categories,
            "misses_top3": target_misses3,
            "misses_top1": target_misses1,
            "false_positives": false_positives,
        }, indent=2))
        return

    lines = [
        "Phase 5 follow-up prediction — development evaluation",
        f"Pack: {fixture_data.get('pack', 'voice/attention.json')} "
        f"({len(pack.entries)} entries, version {pack.version[:12]})",
        f"Fixtures: {len(rows)} cases "
        f"({model['target_count']} target, {model['no_target_count']} no-target)",
        "",
        "Target cases (next study-pack entry is labeled):",
        f"  predict: hit@1 {model['hit1']}/{model['target_count']} "
        f"({pct(model['hit1_rate'])}), hit@3 {model['hit3']}/{model['target_count']} "
        f"({pct(model['hit3_rate'])}), MRR {model['mrr']:.3f}",
        f"  naive current-question retrieval (MiniLM top-3, score >= 0.65, ignores answer/recent): "
        f"hit@1 {naive['hit1']}/{naive['target_count']} "
        f"({pct(naive['hit1_rate'])}), hit@3 {naive['hit3']}/{naive['target_count']} "
        f"({pct(naive['hit3_rate'])}), MRR {naive['mrr']:.3f}",
        "",
        "No-target cases (off-topic, changed intent, closing):",
        f"  predict: false positives {model['false_positives']}/{model['no_target_count']} "
        f"({pct(model['false_positive_rate'])}), empty-exact {model['empty_exact']}/{model['no_target_count']}",
        f"  naive: false positives {naive['false_positives']}/{naive['no_target_count']} "
        f"({pct(naive['false_positive_rate'])}), empty-exact {naive['empty_exact']}/{naive['no_target_count']}",
        "",
        f"CPU latency (predict, warm, one warm-up excluded): median {latency['median_ms']:.2f} ms, "
        f"p95 {latency['p95_ms']:.2f} ms, max {latency['max_ms']:.2f} ms, "
        f"mean {latency['mean_ms']:.2f} ms; Study init {latency['study_init_ms']:.1f} ms",
        "",
        "Per category:",
    ]
    for name in sorted(categories):
        bucket = categories[name]
        if bucket["target_count"]:
            lines.append(
                f"  {name}: hit@1 {bucket['hit1']}/{bucket['target_count']}, "
                f"hit@3 {bucket['hit3']}/{bucket['target_count']}"
            )
        else:
            lines.append(
                f"  {name}: false positives {bucket['false_positives']}/{bucket['no_target_count']}"
            )

    lines.extend(["", f"Top-3 misses (target not returned): {len(target_misses3)}"])
    for row in target_misses3:
        lines.append(
            f"  - {row['id']} [{row['category']}] expected={row['expected']} "
            f"predicted={row['predicted']} | Q: {row['question']}"
        )
    lines.extend(["", f"Top-1 misses (target in top-3 but not first): {len(target_misses1)}"])
    for row in target_misses1:
        lines.append(
            f"  - {row['id']} [{row['category']}] expected={row['expected']} "
            f"predicted={row['predicted']} | Q: {row['question']}"
        )
    lines.extend(["", f"No-target false positives: {len(false_positives)}"])
    for row in false_positives:
        lines.append(
            f"  - {row['id']} [{row['category']}] predicted={row['predicted']} "
            f"| Q: {row['question']}"
        )
    lines.extend([
        "",
        "Note: these are hand-labeled development fixtures, not a held-out precision gate. "
        "A prediction is only a preload hint; it is never permission to speak or play audio. "
        "No hosted calls, GPU work, microphone, or audio playback were used.",
    ])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
