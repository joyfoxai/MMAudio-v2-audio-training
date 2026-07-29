import tempfile
import unittest
from pathlib import Path

import torch
import torchaudio

from training.loop_audio_to_duration import process_audio_file


class LoopAudioToDurationTest(unittest.TestCase):

    def test_loops_short_audio_to_target_duration(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_dir = tmp_path / "input"
            output_dir = tmp_path / "output"
            input_dir.mkdir()

            sample_rate = 16_000
            source = torch.linspace(-0.5, 0.5, sample_rate * 5).unsqueeze(0)
            source_path = input_dir / "cat_001.wav"
            output_path = output_dir / "cat_001.wav"
            torchaudio.save(source_path, source, sample_rate)

            process_audio_file(source_path, output_path, target_seconds=8.2, sample_rate=sample_rate)

            waveform, actual_rate = torchaudio.load(output_path)
            self.assertEqual(actual_rate, sample_rate)
            self.assertEqual(waveform.shape, (1, int(sample_rate * 8.2)))
            torch.testing.assert_close(waveform[:, :source.shape[1]], source, atol=1e-4, rtol=1e-4)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
