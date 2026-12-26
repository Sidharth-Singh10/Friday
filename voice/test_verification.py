import copy
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import verification


def source(title, url, *passages):
    return {"title": title, "url": url, "passages": list(passages)}


def entry(identifier, answer, url, title, passage, verified=False):
    return {
        "id": identifier,
        "questions": ["What does the cited source state?"],
        "answer": answer,
        "reference": title,
        "source": url,
        "evidence": passage,
        "verified": verified,
    }


def model_supports(identifier, refs, stance="supports"):
    def passage(ref):
        if isinstance(ref, tuple):
            return {"ref": ref[0], "stance": ref[1], "reason": "Mock assessment."}
        return {"ref": ref, "stance": stance, "reason": "Mock assessment."}
    return {"assessments": [{
        "id": identifier,
        "passages": [passage(ref) for ref in refs],
    }]}


class VerificationTests(IsolatedAsyncioTestCase):
    async def test_supported_requires_independent_corroboration(self):
        wiki_url = "https://en.wikipedia.org/w/index.php?oldid=123"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        independent_text = "Self-attention lets transformer models weigh input tokens."
        sources = [
            source("Transformer", wiki_url, cited_text),
            source("Attention study", "https://doi.org/10.1000/abc", independent_text),
        ]
        item = entry("q1", cited_text, wiki_url, "Transformer", cited_text)
        original = copy.deepcopy(item)
        response = model_supports("q1", ["s0.0", "s1.0"])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response) as generate:
            result = await verification.verify_entries([item], sources, "test/model")
        generate.assert_awaited_once()
        self.assertIsNot(result, [item])
        self.assertIsNot(result[0], item)
        self.assertEqual(item, original)
        self.assertNotIn("verification", item)
        self.assertIs(result[0]["verified"], False)
        self.assertEqual(result[0]["questions"], item["questions"])
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "supported")
        self.assertGreaterEqual(verdict["confidence"], 0.0)
        self.assertLessEqual(verdict["confidence"], 1.0)
        self.assertTrue(verdict["reasons"])
        self.assertEqual({e["source"] for e in verdict["evidence"]},
                         {wiki_url, "https://doi.org/10.1000/abc"})
        independent = [e for e in verdict["evidence"] if e["source"] != wiki_url]
        self.assertEqual(len(independent), 1)
        self.assertTrue(independent[0]["independent"])

    async def test_wikipedia_mirror_is_not_independent_and_verified_unchanged(self):
        wiki_url = "https://en.wikipedia.org/w/index.php?oldid=123"
        mirror_url = "https://www.wikiwand.com/en/Transformer"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        mirror_text = "Transformer models rely on self-attention to weigh input tokens."
        sources = [
            source("Transformer", wiki_url, cited_text),
            source("Transformer - Wikipedia", mirror_url, mirror_text),
        ]
        item = entry("q1", cited_text, wiki_url, "Transformer", cited_text, verified=True)
        response = model_supports("q1", ["s0.0", "s1.0"])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "uncertain")
        self.assertIs(result[0]["verified"], True)
        self.assertTrue(any(
            "mirror" in reason.casefold() or "dependent" in reason.casefold()
            or "independent" in reason.casefold()
            for reason in verdict["reasons"]
        ))
        mirror_evidence = [e for e in verdict["evidence"] if e["source"] == mirror_url]
        self.assertTrue(mirror_evidence)
        self.assertFalse(mirror_evidence[0]["independent"])

    async def test_duplicate_text_on_unrelated_domains_is_not_independent(self):
        first_url = "https://example.org/guides/attention"
        second_url = "https://mirror-notes.net/articles/attention-copy"
        passage = ("Self-attention compares every token in a sequence with every other token "
                   "so that contextual representations can be built.")
        near_duplicate = ("Self-attention compares every token in a sequence with every "
                          "other token so contextual representations can be built.")
        sources = [
            source("Guide", first_url, passage),
            source("Notes", second_url, near_duplicate),
        ]
        item = entry("q1", passage, first_url, "Guide", passage)
        response = model_supports("q1", ["s0.0", "s1.0"])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "uncertain")
        self.assertTrue(any(
            "duplicate" in reason.casefold() or "independent" in reason.casefold()
            for reason in verdict["reasons"]
        ))

    async def test_numeric_mismatch_is_contradicted_without_model_call(self):
        url = "https://en.wikipedia.org/w/index.php?oldid=321"
        promised = "The model uses 8 attention heads."
        cited_text = "The model uses 6 attention heads."
        sources = [source("Model", url, cited_text)]
        item = entry("q1", promised, url, "Model", cited_text)
        with patch("topics.generate", new_callable=AsyncMock) as generate:
            result = await verification.verify_entries([item], sources, "test/model")
        generate.assert_not_awaited()
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "contradicted")
        self.assertLessEqual(verdict["confidence"], 1.0)
        self.assertTrue(any(
            "numeric" in reason.casefold() or "conflict" in reason.casefold()
            for reason in verdict["reasons"]
        ))
        self.assertEqual(verdict["evidence"][0]["stance"], "contradicts")

    async def test_unit_mismatch_is_contradicted(self):
        url = "https://doi.org/10.1000/bridge"
        promised = "The bridge is 5 km long."
        cited_text = "The bridge is 5 miles long."
        sources = [source("Bridge study", url, cited_text)]
        item = entry("q1", promised, url, "Bridge study", cited_text)
        with patch("topics.generate", new_callable=AsyncMock) as generate:
            result = await verification.verify_entries([item], sources, "test/model")
        generate.assert_not_awaited()
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "contradicted")
        self.assertTrue(any("unit" in reason.casefold() for reason in verdict["reasons"]))

    async def test_conflicting_independent_numeric_evidence_fails_closed(self):
        cited_url = "https://en.wikipedia.org/w/index.php?oldid=111"
        other_url = "https://doi.org/10.1000/heads"
        answer = "The model uses 8 attention heads."
        cited_text = "The model uses 8 attention heads."
        other_text = "The model uses 6 attention heads in this configuration."
        sources = [
            source("Attention", cited_url, cited_text),
            source("Heads paper", other_url, other_text),
        ]
        item = entry("q1", answer, cited_url, "Attention", cited_text)
        response = model_supports("q1", ["s0.0", "s1.0"])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "uncertain")
        self.assertTrue(any(
            "conflict" in reason.casefold() or "numeric" in reason.casefold()
            for reason in verdict["reasons"]
        ))

    async def test_unsupported_assumption_blocks_supported(self):
        cited_url = "https://en.wikipedia.org/w/index.php?oldid=222"
        other_url = "https://doi.org/10.1000/falling"
        answer = "Assuming no air resistance, objects fall at the same rate."
        cited_text = "In a vacuum, objects fall at the same rate."
        other_text = "Without drag, objects fall at the same rate."
        sources = [
            source("Falling bodies", cited_url, cited_text),
            source("Drag study", other_url, other_text),
        ]
        item = entry("q1", answer, cited_url, "Falling bodies", cited_text)
        response = model_supports("q1", ["s0.0", "s1.0"])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "uncertain")
        self.assertTrue(any("assumption" in reason.casefold() for reason in verdict["reasons"]))

    async def test_citation_validation_fails_closed_without_model(self):
        url = "https://en.wikipedia.org/w/index.php?oldid=333"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        sources = [source("Transformer", url, cited_text)]
        bad_entries = [
            entry("q1", cited_text, "https://example.org/not-in-sources", "Transformer", cited_text),
            entry("q2", cited_text, url, "Wrong title", cited_text),
            entry("q3", cited_text, url, "Transformer", "A fabricated passage that is not present."),
            entry("q4", cited_text, url, "Transformer", ""),
        ]
        with patch("topics.generate", new_callable=AsyncMock) as generate:
            result = await verification.verify_entries(bad_entries, sources, "test/model")
        generate.assert_not_awaited()
        for item in result:
            verdict = item["verification"]
            self.assertEqual(verdict["status"], "uncertain")
            self.assertLess(verdict["confidence"], 0.2)
            self.assertTrue(any("citation" in reason.casefold() for reason in verdict["reasons"]))
            self.assertEqual(verdict["evidence"], [])

    async def test_model_failure_and_malformed_response_fail_closed(self):
        url = "https://en.wikipedia.org/w/index.php?oldid=444"
        other_url = "https://doi.org/10.1000/support"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        other_text = "Self-attention lets transformer models weigh input tokens."
        sources = [
            source("Transformer", url, cited_text),
            source("Study", other_url, other_text),
        ]
        item = entry("q1", cited_text, url, "Transformer", cited_text)
        for effect in (TimeoutError("slow"), {"assessments": []}, None):
            with self.subTest(effect=type(effect).__name__):
                mock = AsyncMock()
                if isinstance(effect, Exception):
                    mock.side_effect = effect
                else:
                    mock.return_value = effect
                with patch("topics.generate", mock):
                    result = await verification.verify_entries([item], sources, "test/model")
                verdict = result[0]["verification"]
                self.assertEqual(verdict["status"], "uncertain")
                self.assertLessEqual(verdict["confidence"], 0.4)
                self.assertTrue(any(
                    "fail" in reason.casefold() or "model" in reason.casefold()
                    for reason in verdict["reasons"]
                ))
                mock.assert_awaited_once()

    async def test_model_contradiction_is_contradicted(self):
        url = "https://en.wikipedia.org/w/index.php?oldid=555"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        sources = [source("Transformer", url, cited_text)]
        item = entry("q1", cited_text, url, "Transformer", cited_text)
        response = model_supports("q1", [("s0.0", "contradicts")])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "contradicted")
        self.assertTrue(any("contradict" in reason.casefold() for reason in verdict["reasons"]))
        self.assertEqual(verdict["evidence"][0]["stance"], "contradicts")

    async def test_only_cited_and_conflicting_independent_evidence_is_uncertain(self):
        cited_url = "https://en.wikipedia.org/w/index.php?oldid=666"
        other_url = "https://doi.org/10.1000/other"
        cited_text = "Transformer models use self-attention to weigh input tokens."
        other_text = "Transformer models do not use self-attention to weigh input tokens."
        sources = [
            source("Transformer", cited_url, cited_text),
            source("Counterpoint", other_url, other_text),
        ]
        item = entry("q1", cited_text, cited_url, "Transformer", cited_text)
        response = model_supports("q1", [("s0.0", "supports"), ("s1.0", "contradicts")])
        with patch("topics.generate", new_callable=AsyncMock, return_value=response):
            result = await verification.verify_entries([item], sources, "test/model")
        verdict = result[0]["verification"]
        self.assertEqual(verdict["status"], "uncertain")
        self.assertTrue(any("conflict" in reason.casefold() for reason in verdict["reasons"]))

    async def test_model_calls_are_bounded_to_two_per_pack(self):
        url = "https://en.wikipedia.org/w/index.php?oldid=777"
        passages = [f"Fact number {i} says alpha component {i} uses beta mechanism {i}." for i in range(25)]
        sources = [source("Facts", url, *passages)]
        entries = [
            entry(f"q{i}", passages[i], url, "Facts", passages[i])
            for i in range(25)
        ]
        response = {"assessments": []}
        with patch("topics.generate", new_callable=AsyncMock, return_value=response) as generate:
            result = await verification.verify_entries(entries, sources, "test/model")
        self.assertEqual(generate.await_count, 2)
        self.assertEqual(len(result), 25)
        self.assertTrue(all("verification" in item for item in result))
        self.assertTrue(all(
            item["verification"]["status"] == "uncertain" for item in result
        ))
        self.assertTrue(any(
            "budget" in reason.casefold()
            for item in result for reason in item["verification"]["reasons"]
        ))
