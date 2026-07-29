import tempfile
import unittest
import os
from pathlib import Path

os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

from train import has_ema_checkpoints


class TrainEmaCheckpointDetectionTest(unittest.TestCase):

    def test_empty_or_missing_folder_has_no_ema_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.assertFalse(has_ema_checkpoints(Path(tmp_dir) / "missing"))
            self.assertFalse(has_ema_checkpoints(Path(tmp_dir)))

    def test_non_empty_folder_has_ema_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = Path(tmp_dir) / "ema.pt"
            checkpoint.write_text("checkpoint", encoding="utf-8")

            self.assertTrue(has_ema_checkpoints(tmp_dir))


if __name__ == "__main__":
    unittest.main()
