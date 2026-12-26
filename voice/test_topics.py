import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import topics


class TopicTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch("study.ROOT",Path(directory)))
        async def unchecked(entries,*args):
            return entries
        self.enterContext(patch("topics.assess",unchecked))
        self.sources = [{"title":"Example","url":"https://example.org",
                         "passages":["This is the supporting passage."]}]
        self.card = dict(question="What is an example?",answer="An illustrative case.",
                         source=0,passage=0,verified=True)

    def test_untrusted_drafts(self):
        entries = topics.cards([dict(self.card,source=-1),dict(self.card,passage=3),
                                self.card,self.card],self.sources)
        self.assertEqual(len(entries),1)
        self.assertFalse(entries[0]["verified"])
        self.assertEqual(entries[0]["evidence"],self.sources[0]["passages"][0])

    async def test_resume_refresh_and_review(self):
        plan = {"searches":["example"]}
        reply = {"cards":[self.card]}
        with patch("topics.collect",return_value=self.sources) as collect, \
             patch("topics.generate",side_effect=[plan,TimeoutError(),reply,plan,TimeoutError(),reply]):
            with self.assertRaises(TimeoutError):
                await topics.prepare("Example")
            path = await topics.prepare("example")
            await topics.prepare(" EXAMPLE ")
            collect.assert_called_once()
            version = topics.digest(path.read_bytes())[:12]
            topics.review("example",version+":q1")
            reviewed = path.read_bytes()
            with self.assertRaises(TimeoutError):
                await topics.prepare("example",refresh=True)
            self.assertEqual(path.read_bytes(),reviewed)
            await topics.prepare("example")
            self.assertFalse(json.loads(path.read_text())["entries"][0]["verified"])
            with self.assertRaises(ValueError):
                topics.review("example",topics.digest(reviewed)[:12]+":q1")
