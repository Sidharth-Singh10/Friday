"""Deterministic tests for local follow-up prediction with a fake study pack."""
import copy
import re
import unittest

import numpy as np

from prediction import normalize, predict


def make_entry(eid, questions, answer, **extra):
    entry = {
        "id": eid,
        "verified": True,
        "questions": list(questions),
        "answer": answer,
    }
    entry.update(extra)
    return entry


class FakePack:
    """Minimal Study-like pack with fixed, repeatable question embeddings."""

    def __init__(self, entries, vectors, dim=8):
        self.entries = entries
        self.dim = dim
        self.vectors = {
            normalize(text): np.asarray(vec, dtype=np.float32)
            for text, vec in vectors.items()
        }
        self.calls = []
        self.questions = [
            (normalize(question), entry)
            for entry in entries
            for question in entry.get("questions", [])
            if isinstance(question, str)
        ]
        self.index = self._raw_embed([q for q, _ in self.questions])
        self.calls.clear()

    def _raw_embed(self, texts):
        rows = []
        for text in texts:
            key = normalize(text)
            if key in self.vectors:
                vector = np.array(self.vectors[key], dtype=np.float32)
            else:
                vector = np.zeros(self.dim, dtype=np.float32)
                for index, token in enumerate(re.findall(r"[a-z0-9]+", text.lower())):
                    seed = 0
                    for char in token:
                        seed = (seed * 131 + ord(char)) % 9973
                    vector[(seed + index) % self.dim] += 1.0 / (1 + index)
            norm = float(np.linalg.norm(vector))
            rows.append(vector / norm if norm else vector)
        return np.asarray(rows, dtype=np.float32)

    def embed(self, texts):
        self.calls.append(list(texts))
        return self._raw_embed(texts)


def semantic_pack():
    entries = [
        make_entry(
            "scale",
            ["why divide the dot product by the key dimension"],
            "Scale scores to keep softmax gradients stable.",
        ),
        make_entry(
            "formula",
            ["what is scaled dot product attention"],
            "Multiply queries and keys then apply softmax.",
        ),
        make_entry(
            "variance",
            ["what is the variance of the dot product"],
            "Each product has variance one so the sum grows with key dimension.",
        ),
        make_entry(
            "softmax",
            ["what does softmax do"],
            "Softmax turns scores into weights that sum to one.",
        ),
        make_entry(
            "heads",
            ["why use multiple attention heads"],
            "Different heads focus on different positions and features.",
        ),
        make_entry(
            "combine",
            ["how are attention heads combined"],
            "Join the outputs of each head and apply a linear projection.",
        ),
        # Paraphrase with a nearly identical embedding: same intent as scale.
        make_entry(
            "scale-dup",
            ["why divide dot products by the square root of the key dimension"],
            "Scale scores to keep softmax gradients stable.",
        ),
        # Explicitly unreviewed draft: must never be suggested for preloading.
        dict(
            make_entry(
                "draft",
                ["what is an unreviewed draft"],
                "A draft answer that is not reviewed yet.",
            ),
            verified=False,
        ),
    ]
    vectors = {
        "why divide the dot product by the key dimension": [0.45, 0.85, 0.15, 0.10, 0.05, 0.05],
        "what is scaled dot product attention": [0.50, 0.20, 0.15, 0.80, 0.10, 0.05],
        "what is the variance of the dot product": [0.42, 0.35, 0.82, 0.10, 0.05, 0.05],
        "what does softmax do": [0.45, 0.15, 0.10, 0.45, 0.75, 0.05],
        "why use multiple attention heads": [0.35, 0.05, 0.05, 0.10, 0.05, 0.92],
        "how are attention heads combined": [0.40, 0.10, 0.05, 0.20, 0.10, 0.65],
        "why divide dot products by the square root of the key dimension": [
            0.449,
            0.850,
            0.149,
            0.10,
            0.05,
            0.05,
        ],
        "what is an unreviewed draft": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
        "scale scores to keep softmax gradients stable.": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "multiply queries and keys then apply softmax.": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "each product has variance one so the sum grows with key dimension.": [
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        "softmax turns scores into weights that sum to one.": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "different heads focus on different positions and features.": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
        "join the outputs of each head and apply a linear projection.": [
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
    }
    return FakePack(entries, vectors, dim=6)


class PredictionTests(unittest.TestCase):
    def test_semantic_follow_up_and_same_intent(self):
        pack = semantic_pack()
        result = predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep softmax gradients stable.",
            [],
        )
        self.assertEqual(result[:2], ["variance", "formula"])
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result), len(set(result)))
        self.assertNotIn("scale", result)
        self.assertNotIn("scale-dup", result)
        self.assertNotIn("draft", result)

    def test_deterministic_and_does_not_mutate_pack(self):
        pack = semantic_pack()
        before = copy.deepcopy(pack.entries)
        first = predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep softmax gradients stable.",
            [],
        )
        second = predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep softmax gradients stable.",
            [],
        )
        self.assertEqual(first, second)
        self.assertEqual(pack.entries, before)
        # Current question + answer only; index was already supplied.
        self.assertEqual(len(pack.calls), 2)
        for call in pack.calls:
            self.assertLessEqual(len(call), 2)

    def test_avoids_current_recent_and_same_intent_runs(self):
        pack = semantic_pack()
        recent = [
            ("why divide the dot product by the key dimension",
             "Scale scores to keep softmax gradients stable."),
            ("what is the variance of the dot product",
             "Each product has variance one so the sum grows with key dimension."),
        ]
        result = predict(
            pack,
            "what is scaled dot product attention",
            "Multiply queries and keys then apply softmax.",
            recent,
        )
        self.assertEqual(result[0], "softmax")
        self.assertEqual(len(result), len(set(result)))
        self.assertLessEqual(len(result), 3)
        for blocked in ("scale", "scale-dup", "variance", "formula", "draft"):
            self.assertNotIn(blocked, result)

    def test_answer_terms_drive_topic_transition(self):
        current = make_entry(
            "current",
            ["why use multiple attention heads"],
            "Join each head output with a linear projection and combine the values.",
        )
        near = make_entry(
            "near",
            ["what is scaled dot product attention"],
            "Multiply queries and keys, then apply weights.",
        )
        grounded = make_entry(
            "grounded",
            ["how are attention heads joined and combined"],
            "A projection combines the head output values into one representation.",
        )
        far = make_entry(
            "far",
            ["why mask future tokens"],
            "Masking sets future scores to negative infinity.",
        )
        entries = [current, near, grounded, far]
        vectors = {
            current["questions"][0]: [1, 0, 0, 0],
            current["answer"]: [1, 0, 0, 0],
            near["questions"][0]: [0.78, 0.62, 0, 0],
            grounded["questions"][0]: [0.68, 0, 0.73, 0],
            far["questions"][0]: [0, 0, 0, 1],
            near["answer"]: [0, 0, 0, 1],
            grounded["answer"]: [0, 0, 0, 1],
            far["answer"]: [0, 0, 0, 1],
        }
        pack = FakePack(entries, vectors, dim=4)
        result = predict(
            pack, current["questions"][0], current["answer"], []
        )
        # `near` is a closer generic neighbor, but the current answer names
        # join/combine/projection/head/output, so the grounded follow-up ranks first.
        self.assertEqual(result[0], "grounded")
        self.assertIn("near", result)
        self.assertNotIn("current", result)

    def test_conversation_depth_switches_definitional_to_detail(self):
        current = make_entry(
            "current",
            ["what is current topic"],
            "It is the one.",
        )
        basic = make_entry(
            "basic",
            ["what is token framework basics overview"],
            "It is the one.",
        )
        advanced = make_entry(
            "advanced",
            ["why compare token variance assumptions"],
            "It is the one.",
        )
        entries = [current, basic, advanced]
        deep_recent = [
            ("why explain detail one", "Because one."),
            ("why explain detail two", "Because two."),
            ("why compare detail three", "Because three."),
            ("why examine detail four", "Because four."),
        ]
        question = "what is a neutrino"
        answer = "It is the one."
        vectors = {
            current["questions"][0]: [1, 0, 0, 0],
            basic["questions"][0]: [0.8, 0.6, 0, 0],
            advanced["questions"][0]: [0.8, 0, 0.6, 0],
            # Current wording matches `current` exactly, while both candidates
            # are equally similar to it and equally unrelated lexically.
            "what is a neutrino": [1, 0, 0, 0],
            "why compare neutrino variance assumptions": [1, 0, 0, 0],
            answer: [1, 0, 0, 0],
            "what is current topic": [1, 0, 0, 0],
        }
        for i in range(4):
            vectors[deep_recent[i][0]] = [0, 0, 0, 1]
            vectors[deep_recent[i][1]] = [0, 0, 0, 1]
        pack = FakePack(entries, vectors, dim=4)
        shallow = predict(
            pack, question, answer, []
        )
        deep = predict(
            pack,
            "why compare neutrino variance assumptions",
            answer,
            deep_recent,
        )
        self.assertEqual(shallow[0], "basic")
        self.assertEqual(deep[0], "advanced")
        self.assertNotIn("current", shallow)
        self.assertNotIn("current", deep)

    def test_metadata_transition_tie_break(self):
        current = make_entry("current", ["what is current"], "Answer.", page=5)
        same_page = make_entry("same-page", ["what is same"], "Answer.", page=5)
        other_page = make_entry("other", ["what is other"], "Answer.", page=6)
        entries = [current, other_page, same_page]
        vectors = {
            current["questions"][0]: [1, 0, 0, 0],
            same_page["questions"][0]: [0.7, 0.7, 0, 0],
            other_page["questions"][0]: [0.7, 0, 0.7, 0],
            "what is current": [1, 0, 0, 0],
            "answer.": [0, 1, 0, 0],
        }
        pack = FakePack(entries, vectors, dim=4)
        result = predict(pack, "what is current", "Answer.", [])
        # `other` is one position later (+0.040), while same-page is two
        # positions later (+0.012) plus the same-page transition (+0.030),
        # which outweighs the adjacent-order bonus.
        self.assertEqual(result[0], "same-page")
        self.assertIn("other", result)

    def test_empty_recent_and_bounded_history(self):
        pack = semantic_pack()
        result = predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep softmax gradients stable.",
            None,
        )
        self.assertEqual(result[:2], ["variance", "formula"])
        # A long history is capped; the oldest entries are not passed to embed.
        many_recent = [
            (f"what is old question {i}", "answer") for i in range(12)
        ]
        pack.calls.clear()
        predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep softmax gradients stable.",
            many_recent,
        )
        self.assertEqual(len(pack.calls), 1)
        self.assertLessEqual(len(pack.calls[0]), 2 + 6)
        self.assertEqual(pack.calls[0][0], "why divide the dot product by the key dimension")
        self.assertFalse(any("old question 0" in text for text in pack.calls[0]))
        self.assertTrue(any("old question 11" in text for text in pack.calls[0]))

    def test_empty_pack_and_all_recent(self):
        self.assertEqual(predict(FakePack([], {}, dim=4), "q", "a", []), [])
        entries = [
            make_entry("one", ["what is one"], "First."),
            make_entry("two", ["what is two"], "Second."),
        ]
        pack = FakePack(
            entries,
            {
                "what is one": [1, 0, 0, 0],
                "what is two": [0, 1, 0, 0],
                "what is one today": [1, 0, 0, 0],
            },
            dim=4,
        )
        result = predict(
            pack,
            "what is one today",
            "First.",
            [("what is one", "First."), ("what is two", "Second.")],
        )
        self.assertEqual(result, [])
        # Malformed history and missing answer are tolerated.
        self.assertLessEqual(
            len(predict(pack, "what is one", None, [("", None), object()])), 2
        )

    def test_abstains_for_out_of_scope_current_turn(self):
        pack = semantic_pack()
        on_topic_recent = [
            ("why divide the dot product by the key dimension",
             "Scale scores to keep softmax gradients stable."),
            ("why use multiple attention heads",
             "Different heads focus on different positions and features."),
        ]
        zero = [0, 0, 0, 0, 0, 0]
        pack.vectors.update({
            normalize("what's the weather like tomorrow"): np.asarray(zero, dtype=np.float32),
            normalize("I can't check live weather here."): np.asarray(zero, dtype=np.float32),
            normalize("can you recommend a good pizza place nearby"): np.asarray(zero, dtype=np.float32),
            normalize("I don't have local recommendations."): np.asarray(zero, dtype=np.float32),
        })
        # Off-topic current turn abstains even with on-topic history.
        self.assertEqual(
            predict(
                pack,
                "what's the weather like tomorrow",
                "I can't check live weather here.",
                on_topic_recent,
            ),
            [],
        )
        # Changed intent also abstains.
        self.assertEqual(
            predict(
                pack,
                "can you recommend a good pizza place nearby",
                "I don't have local recommendations.",
                on_topic_recent,
            ),
            [],
        )

    def test_abstention_allows_answer_grounded_reference_followup(self):
        heads = make_entry(
            "heads",
            ["why use multiple attention heads"],
            "Different heads focus on different positions and features.",
        )
        combine = make_entry(
            "combine",
            ["how are attention heads combined"],
            "The model joins each head output and applies a linear projection.",
        )
        pack = FakePack(
            [heads, combine],
            {
                heads["questions"][0]: [1, 0, 0, 0],
                combine["questions"][0]: [0.2, 1, 0, 0],
                heads["answer"]: [1, 0, 0, 0],
                # Current question is lexically/semantically weak on its own,
                # but the answer strongly overlaps the combine entry topic.
                "how are they combined": [0, 0, 0, 1],
                "the model joins each head output with a linear projection": [
                    0,
                    0,
                    0,
                    1,
                ],
            },
            dim=4,
        )
        result = predict(
            pack,
            "how are they combined",
            "The model joins each head output with a linear projection.",
            [(heads["questions"][0], heads["answer"])],
        )
        self.assertEqual(result, ["combine"])

    def test_pack_without_index_falls_back_to_bounded_embedding(self):
        entries = [
            make_entry(
                "scale",
                ["why divide the dot product by the key dimension"],
                "Scale scores to keep gradients stable.",
            ),
            make_entry(
                "formula",
                ["what is scaled dot product attention"],
                "Multiply queries and keys, then apply softmax.",
            ),
            make_entry(
                "variance",
                ["what is the variance of the dot product"],
                "Variance grows with key dimension.",
            ),
        ]
        pack = FakePack(entries, {}, dim=4)
        del pack.index
        del pack.questions
        vectors = {
            "why divide the dot product by the key dimension": [1, 0, 0, 0],
            "what is scaled dot product attention": [0.7, 0, 0.7, 0],
            "what is the variance of the dot product": [0.85, 0.5, 0, 0],
            "scale scores to keep gradients stable.": [1, 0, 0, 0],
        }
        pack.vectors = {
            normalize(text): np.asarray(vec, dtype=np.float32)
            for text, vec in vectors.items()
        }
        result = predict(
            pack,
            "why divide the dot product by the key dimension",
            "Scale scores to keep gradients stable.",
            [],
        )
        self.assertEqual(result[:2], ["variance", "formula"])
        # One bounded batch for missing entry questions + one for the turn.
        self.assertEqual(len(pack.calls), 2)
        self.assertLessEqual(len(pack.calls[0]), 32 * 3)
        self.assertLessEqual(len(pack.calls[1]), 2)


if __name__ == "__main__":
    unittest.main()
