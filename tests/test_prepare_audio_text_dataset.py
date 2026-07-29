import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
import torchaudio

from training.prepare_audio_text_dataset import prepare_dataset


class PrepareAudioTextDatasetTest(unittest.TestCase):

    def test_flattens_nested_audio_and_writes_unique_caption_ids(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_root = tmp_path / "input"
            output_audio_dir = tmp_path / "audio"
            captions_tsv = tmp_path / "captions.tsv"
            sample_rate = 16_000

            for animal, caption in (("cat", "a cat meowing"), ("dog", "a dog barking")):
                animal_dir = input_root / animal
                animal_dir.mkdir(parents=True)
                torchaudio.save(animal_dir / "001.wav",
                                torch.zeros(1, sample_rate * 2),
                                sample_rate)
                (animal_dir / "001.txt").write_text(caption, encoding="utf-8")

            prepare_dataset(input_root,
                            output_audio_dir,
                            captions_tsv,
                            target_seconds=8.2,
                            sample_rate=sample_rate)

            self.assertTrue((output_audio_dir / "cat_001.wav").exists())
            self.assertTrue((output_audio_dir / "dog_001.wav").exists())
            df = pd.read_csv(captions_tsv, sep="\t")
            self.assertEqual(df.to_dict("records"), [
                {
                    "id": "cat_001",
                    "caption": "a cat meowing"
                },
                {
                    "id": "dog_001",
                    "caption": "a dog barking"
                },
            ])


if __name__ == "__main__":
    unittest.main()
