"""Speech-to-text for audio inputs: faster-whisper on CPU (int8)."""
from __future__ import annotations

import time


class ASR:
    def __init__(self, model: str = "base"):
        self.model_name = model
        self._model = None          # loaded on first use

    def transcribe(self, path: str) -> tuple[str, float, float]:
        """-> (transcript, latency_s, avg_logprob). avg_logprob is whisper's own confidence (closer to 0 = surer)."""
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        if self._model is None:
            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        segments = list(self._model.transcribe(path, language="en")[0])
        n = sum(len(s.tokens) for s in segments) or 1
        logprob = sum(s.avg_logprob * len(s.tokens) for s in segments) / n
        return " ".join(s.text.strip() for s in segments), time.perf_counter() - t0, logprob
