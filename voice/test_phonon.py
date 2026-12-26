import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import phonon_models as models


class PhononTests(unittest.TestCase):
    def setUp(self):
        hub = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(models,"HUB",hub))
        self.enterContext(patch.object(models,"active",None))
        self.enterContext(patch.dict(os.environ,FRIDAY_PHONON=""))
        self.small = self.install(31)
        self.large = self.install(40)

    def install(self,size):
        folder = models.HUB/f"models--gradium--phonon-{size}m-en/snapshots/v1"
        folder.mkdir(parents=True)
        for name in ("config.json","model.safetensors","tokenizer.json","default-voice.safetensors"):
            (folder/name).write_bytes(b"model")
        return folder

    def test_selects_large_with_original_speaker(self):
        before = models.voice_revision()
        factory = Mock()
        voice = models.load(factory)
        factory.assert_called_once_with(str(self.large),device="cuda",lang="en")
        voice.add_voice.assert_called_once_with("default",str(self.small/"default-voice.safetensors"))
        self.assertEqual(before,models.voice_revision())
        (self.small/"default-voice.safetensors").write_bytes(b"new speaker")
        self.assertNotEqual(before,models.voice_revision())

    def test_failed_warmup_uses_small_cache(self):
        large_revision = models.voice_revision()
        broken,small = Mock(),Mock()
        broken.synth.side_effect = RuntimeError("warmup failed")
        self.assertIs(models.load(Mock(side_effect=[broken,small])),small)
        self.assertNotEqual(large_revision,models.voice_revision())
        self.assertTrue(models.voice_revision().startswith("phonon-31m"))

    def test_incomplete_download_and_explicit_override(self):
        (self.large/"tokenizer.json").unlink()
        self.assertTrue(models.voice_revision().startswith("phonon-31m"))
        (self.large/"tokenizer.json").write_bytes(b"ok")
        os.environ["FRIDAY_PHONON"] = str(self.small)
        factory = Mock()
        models.load(factory)
        factory.assert_called_once_with(str(self.small),device="cuda",lang="en")
