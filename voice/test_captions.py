import asyncio
import unittest

import numpy as np

from captions import word_starts, speak
from audio import Player


class CaptionTests(unittest.IsolatedAsyncioTestCase):
    async def test_interruption_cancels_queued_words(self):
        player = Player(None,None,24000)
        events = []
        player.on_word = events.append
        player.schedule_word(.01,2)
        await player.__aexit__(asyncio.CancelledError)
        await asyncio.sleep(.02)
        self.assertEqual(events, [])

    def test_pauses_and_repeated_words(self):
        samples = np.repeat([0., .2, 0., .2, 0.], 4800)
        first, second = word_starts("Hello, hello!", samples, 24000)
        self.assertEqual(first, 4800)
        self.assertEqual(second, 14400)

    def test_silence_and_short_final_block(self):
        self.assertEqual(word_starts("Hello", np.zeros(23), 24000), [])
        self.assertEqual(word_starts("Hello", np.ones(23), 24000), [0])

    def test_sentence_anchor_beats_duration_estimate(self):
        samples = np.repeat([.2, 0., .2], [12000, 9600, 24000])
        starts = word_starts("Hi! What can I do for you?",samples,24000)
        self.assertEqual(starts[1],21600)

    async def test_audio_starts_before_generation_finishes(self):
        first_write = asyncio.Event()
        events = []
        class Output:
            rate = 24000
            async def write(self, pcm):
                first_write.set()
                await asyncio.sleep(0)
            def cue(self, offset, index):
                events.append(index)
        async def chunks():
            yield np.ones(4800)
            await asyncio.wait_for(first_write.wait(), 1)
            yield np.ones(4800)
        await speak(Output(), "one two", chunks(), 5)
        self.assertEqual(events, [5, 6])
