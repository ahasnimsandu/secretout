import unittest

import numpy as np

from lipspeak.align import MouthAligner, resample_to_25fps, to_model_input
from lipspeak.model import ctc_greedy_decode
from lipspeak.segmenter import SpeechSegmenter

MEAN_FACE = "assets/20words_mean_face.npy"


class TestResample(unittest.TestCase):
    def test_resample_25fps(self):
        crops = np.arange(2 * 30 * 10, dtype=np.uint8).reshape(30, 10, 2)  # 30 frames
        stamps = np.arange(30) / 30.0  # 30 fps, 1 s
        out = resample_to_25fps(crops, stamps)
        self.assertEqual(out.shape[1:], (10, 2))
        self.assertEqual(len(out), 25)

    def test_resample_short(self):
        crops = np.zeros((1, 4, 4), dtype=np.uint8)
        out = resample_to_25fps(crops, np.array([0.0]))
        self.assertEqual(len(out), 1)


class TestNormalize(unittest.TestCase):
    def test_shape_and_range(self):
        crops = np.full((7, 96, 96), 108, dtype=np.uint8)  # ~0.421*255 -> ~0
        x = to_model_input(crops)
        self.assertEqual(x.shape, (7, 88, 88))
        self.assertLess(abs(float(x.mean())), 0.5)
        self.assertEqual(x.dtype, np.float32)


class TestDecode(unittest.TestCase):
    def test_collapse_and_blank(self):
        vocab = ["<blank>", "A", "B", "C", "D", "<eos>"]
        # frames: A A blank B B A <eos> -> repeats collapse, <eos> dropped
        ids = [1, 1, 0, 2, 2, 1, 5]
        logits = np.full((len(ids), len(vocab)), -10.0, dtype=np.float32)
        logits[np.arange(len(ids)), ids] = 0.0
        self.assertEqual(ctc_greedy_decode(logits, vocab), "ABA")

    def test_word_boundary(self):
        vocab = ["<blank>", "▁HE", "LL", "O", "<eos>"]
        ids = [1, 2, 3]
        logits = np.full((len(ids), len(vocab)), -10.0, dtype=np.float32)
        logits[np.arange(len(ids)), ids] = 0.0
        self.assertEqual(ctc_greedy_decode(logits, vocab), "HELLO")


class TestAligner(unittest.TestCase):
    def test_identity_on_mean_face(self):
        aligner = MouthAligner(MEAN_FACE)
        stable = aligner.stable_reference
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        frame[:, :, 1] = 128
        out = aligner.align_sequence([frame], [stable])
        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (1, 96, 96))

    def test_interpolates_missing(self):
        aligner = MouthAligner(MEAN_FACE)
        stable = aligner.stable_reference
        frame = np.full((256, 256, 3), 60, dtype=np.uint8)
        out = aligner.align_sequence([frame] * 3, [stable, None, stable])
        self.assertEqual(out.shape, (3, 96, 96))

    def test_all_missing(self):
        aligner = MouthAligner(MEAN_FACE)
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        self.assertIsNone(aligner.align_sequence([frame] * 3, [None, None, None]))


class TestSegmenter(unittest.TestCase):
    def _run(self, apertures, fps=25):
        seg = SpeechSegmenter()
        done = []
        for i, ap in enumerate(apertures):
            seg_ts = i / fps
            fin = seg.update(seg_ts, ap, f"crop{i}")
            if fin:
                done.append(fin)
        return seg, done

    def test_quiet_never_fires(self):
        seg, done = self._run([0.01] * 100)
        self.assertEqual(done, [])
        self.assertFalse(seg.speaking)

    def test_speech_detected(self):
        # alternate closed/open quickly for 2 s like talking
        talking = [0.02 if i % 2 == 0 else 0.20 for i in range(50)]
        seg, done = self._run([0.01] * 10 + talking + [0.01] * 30)
        self.assertTrue(done, "expected at least one segment")
        start, end = done[0]
        self.assertGreater(end - start, 1.0)

    def test_flush_closes_open(self):
        talking = [0.02 if i % 2 == 0 else 0.20 for i in range(50)]
        seg, _ = self._run(talking)
        self.assertTrue(seg.speaking)
        tail = seg.flush(60 / 25)
        self.assertIsNotNone(tail)


if __name__ == "__main__":
    unittest.main()
