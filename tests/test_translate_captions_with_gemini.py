import tempfile
import unittest
from pathlib import Path

import pandas as pd

from training.translate_captions_with_gemini import (build_prompt, strip_wrapping_quotes,
                                                     translate_captions)


class FakeGeminiClient:

    def __init__(self):
        self.prompts = []

    def polish_caption(self, caption: str) -> str:
        self.prompts.append(caption)
        return f"English: {caption}"


class TranslateCaptionsWithGeminiTest(unittest.TestCase):

    def test_build_prompt_preserves_meaning_constraint(self):
        prompt = build_prompt("猫猫正在警告对方，发出威慑性的声音。")

        self.assertIn("Do not add", prompt)
        self.assertIn("sound caption", prompt)
        self.assertIn("猫猫正在警告对方", prompt)

    def test_strip_wrapping_quotes(self):
        self.assertEqual(strip_wrapping_quotes('"a cat meowing"'), "a cat meowing")
        self.assertEqual(strip_wrapping_quotes("'a dog barking'"), "a dog barking")

    def test_translates_caption_column_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_tsv = tmp_path / "captions.tsv"
            output_tsv = tmp_path / "captions_en.tsv"
            pd.DataFrame([{
                "id": "cat_001",
                "caption": "猫猫发出警告声。"
            }, {
                "id": "dog_001",
                "caption": "狗狗兴奋地叫。"
            }]).to_csv(input_tsv, sep="\t", index=False)

            client = FakeGeminiClient()
            translate_captions(input_tsv, output_tsv, client, resume=False)

            df = pd.read_csv(output_tsv, sep="\t")
            self.assertEqual(df["id"].tolist(), ["cat_001", "dog_001"])
            self.assertEqual(df["caption"].tolist(),
                             ["English: 猫猫发出警告声。", "English: 狗狗兴奋地叫。"])


if __name__ == "__main__":
    unittest.main()
