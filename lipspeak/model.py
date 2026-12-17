"""ONNX visual-speech-recognition model wrapper + CTC decoding."""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort

from .align import to_model_input

MAX_FRAMES = 500  # 20 s at 25 fps, limit of the exported position table


class LipReader:
    def __init__(self, onnx_path: str, tokens_path: str, threads: int = 0):
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.vocab = self._load_vocab(tokens_path)

    @staticmethod
    def _load_vocab(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("tokens") or data.get("vocab") or list(data.values())
        return [str(t) for t in data]

    def log_probs(self, crops96: np.ndarray) -> np.ndarray:
        """crops96: uint8 [T, 96, 96] -> [T, vocab] log-probabilities."""
        x = to_model_input(crops96)[:MAX_FRAMES]
        video = x[None, None]  # [1, 1, T, 88, 88]
        return self.session.run([self.output_name], {self.input_name: video})[0]

    def transcribe(self, crops96: np.ndarray) -> str:
        if crops96 is None or len(crops96) == 0:
            return ""
        return self.decode(self.log_probs(crops96))

    def decode(self, log_probs: np.ndarray) -> str:
        return ctc_greedy_decode(log_probs, self.vocab)


def ctc_greedy_decode(log_probs: np.ndarray, vocab) -> str:
    """Greedy CTC: argmax, collapse repeats, drop blank (0) and <eos> (last)."""
    blank = 0
    eos = len(vocab) - 1
    ids, prev = [], None
    for i in log_probs.argmax(-1):
        i = int(i)
        if i != prev and i not in (blank, eos):
            ids.append(i)
        prev = i
    text = "".join(vocab[i] for i in ids).replace("▁", " ").strip()
    return text
