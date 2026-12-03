import importlib
import importlib.util
import unittest

import numpy as np


def _implicit_available():
    if (
        importlib.util.find_spec("librosa") is None
        or importlib.util.find_spec("torchaudio") is None
    ):
        return False
    try:
        importlib.import_module("perth.perth_net.perth_net_implicit.perth_watermarker")
    except Exception:
        return False
    return True


@unittest.skipUnless(
    _implicit_available(), "PerthImplicitWatermarker dependencies not installed"
)
class TestImplicitWatermarkLength(unittest.TestCase):
    """Issue #12: the watermarked signal must have exactly the input's length."""

    @classmethod
    def setUpClass(cls):
        from perth.perth_net.perth_net_implicit.perth_watermarker import (
            PerthImplicitWatermarker,
        )

        cls.wm = PerthImplicitWatermarker()

    def _check(self, sample_rate, n):
        rng = np.random.default_rng(0)
        t = np.arange(n) / sample_rate
        audio = (
            0.3 * np.sin(2 * np.pi * 220 * t) + 0.01 * rng.standard_normal(n)
        ).astype(np.float32)
        out = self.wm.apply_watermark(audio, sample_rate=sample_rate)
        self.assertEqual(out.shape, audio.shape, f"sr={sample_rate} n={n}")

    def test_native_rate_odd_lengths(self):
        sr = self.wm.perth_net.hp.sample_rate
        for n in (sr + 1, sr + 257, 3 * sr - 7):
            self._check(sr, n)

    def test_resampled_rates(self):
        for sr, n in ((16000, 16001), (24000, 36017), (48000, 48000 + 123)):
            self._check(sr, n)

    def test_watermark_still_detected(self):
        sr = self.wm.perth_net.hp.sample_rate
        rng = np.random.default_rng(1)
        n = 2 * sr + 333
        t = np.arange(n) / sr
        audio = (
            0.3 * np.sin(2 * np.pi * 330 * t) + 0.01 * rng.standard_normal(n)
        ).astype(np.float32)
        out = self.wm.apply_watermark(audio, sample_rate=sr)
        self.assertGreater(
            float(np.mean(self.wm.get_watermark(out, sample_rate=sr, round=False))), 0.5
        )


if __name__ == "__main__":
    unittest.main()
