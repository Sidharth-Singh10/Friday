import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from library import Library, decision


class LibraryTests(unittest.TestCase):
    def test_cross_topic_ambiguity_blocks_playback(self):
        a, b = Mock(topic=None), Mock(topic="other")
        a.embed.return_value = [[1.]]
        a.lookup.return_value = ({"id":"a"}, .99, True, b"audio")
        b.lookup.return_value = ({"id":"b"}, .94, False, None)
        with patch("library.needs_refresh", return_value=False), patch("library.ConversationPack") as social:
            social.return_value.lookup.return_value = None
            entry, _, direct, pcm = Library([a,b]).lookup("example")
        self.assertFalse(direct)
        self.assertIsNone(pcm)
        self.assertIn("competing",entry["_reason"])
        b.embed.assert_not_called()

    def test_rejection_reasons(self):
        self.assertEqual(decision("actually not that",.97,False,{} )[0],"live")
        self.assertEqual(decision("question",.91,False,{"verification":{"status":"contradicted"}})[0],"live")
        self.assertEqual(decision("question",.87,False,{})[0],"adapt")
        self.assertEqual(decision("question",.2,False,{})[0],"live")
        self.assertEqual(decision("what is soft max",.55,False,{"answer":"Apply softmax."})[0],"adapt")

    def test_learning_is_bounded_and_skips_personal_questions(self):
        from planner import Planner
        planner = SimpleNamespace(seen={},handle=Mock(),state={"queue":[]})
        for text in ["what is my address", "what is photosynthesis","what is photosynthesis"] * 2:
            Planner.observe(planner,text)
        planner.handle.assert_called_once_with("prepare","photosynthesis")
