import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import desktop


class LibraryTests(unittest.TestCase):
    def test_summary_and_selected_pack(self):
        with tempfile.TemporaryDirectory() as root, patch.object(desktop, "ROOT", Path(root)):
            topic = Path(root)/"topics"/"example"/"pack.json"
            topic.parent.mkdir(parents=True)
            entry = {"questions":["Q"], "answer":"A", "verified":True, "reference":"R"}
            topic.write_text(json.dumps({"section":"Example", "entries":[entry]}))
            items = asyncio.run(desktop.request({"action":"library"}))
            self.assertTrue(items[0]["builtIn"])
            self.assertFalse(any("entries" in item for item in items))
            self.assertEqual(items[1]["count"], 1)
            query = {"action":"library_entries", "id":items[1]["id"]}
            self.assertEqual(asyncio.run(desktop.request(query)), [
                {"question":"Q", "answer":"A", "status":"reviewed", "reference":"R"}])
            topic.unlink()
            with self.assertRaises(ValueError):
                asyncio.run(desktop.request(query))


if __name__ == "__main__":
    unittest.main()
