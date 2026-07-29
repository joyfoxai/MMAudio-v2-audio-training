import argparse
import os
import time
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm


class CaptionPolisher(Protocol):

    def polish_caption(self, caption: str) -> str:
        ...


def build_prompt(caption: str) -> str:
    return (
        "Translate and polish the following pet audio caption into natural English.\n"
        "Keep the original meaning unchanged. Do not add details, species, emotions, or events "
        "that are not present in the source. Make it a concise sound caption suitable for "
        "text-to-audio training. Return only the English caption, with no quotes and no notes.\n\n"
        f"Source caption: {caption}"
    )


def strip_wrapping_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1].strip()
    return text


class GeminiCaptionPolisher:

    def __init__(self, *, model: str, sleep_seconds: float = 0.0):
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "Missing Gemini SDK. Install it with: .venv/bin/python -m pip install google-genai"
            ) from exc

        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is not set")

        self.client = genai.Client()
        self.model = model
        self.sleep_seconds = sleep_seconds

    def polish_caption(self, caption: str) -> str:
        response = self.client.models.generate_content(model=self.model,
                                                       contents=build_prompt(caption))
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)
        return strip_wrapping_quotes(response.text)


def validate_input(df: pd.DataFrame) -> None:
    missing = {"id", "caption"} - set(df.columns)
    if missing:
        raise ValueError(f"Input TSV missing required columns: {sorted(missing)}")


def translate_captions(input_tsv: Path,
                       output_tsv: Path,
                       client: CaptionPolisher,
                       *,
                       resume: bool = True,
                       save_every: int = 10) -> None:
    df = pd.read_csv(input_tsv, sep="\t", dtype={"id": str})
    validate_input(df)

    if resume and output_tsv.exists():
        out_df = pd.read_csv(output_tsv, sep="\t", dtype={"id": str})
        validate_input(out_df)
        translated_by_id = dict(zip(out_df["id"], out_df["caption"]))
    else:
        translated_by_id = {}

    rows = []
    output_tsv.parent.mkdir(parents=True, exist_ok=True)

    for index, row in tqdm(list(df.iterrows()), desc="Translating captions"):
        audio_id = str(row["id"])
        if audio_id in translated_by_id and str(translated_by_id[audio_id]).strip():
            translated = translated_by_id[audio_id]
        else:
            translated = client.polish_caption(str(row["caption"]))

        rows.append({"id": audio_id, "caption": translated})

        if save_every > 0 and (index + 1) % save_every == 0:
            pd.DataFrame(rows).to_csv(output_tsv, sep="\t", index=False)

    pd.DataFrame(rows).to_csv(output_tsv, sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate and polish MMAudio captions.tsv into English with Gemini."
    )
    parser.add_argument("--input_tsv", type=Path, required=True)
    parser.add_argument("--output_tsv", type=Path, required=True)
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--sleep_seconds", type=float, default=0.0)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    client = GeminiCaptionPolisher(model=args.model, sleep_seconds=args.sleep_seconds)
    translate_captions(args.input_tsv,
                       args.output_tsv,
                       client,
                       resume=not args.no_resume,
                       save_every=args.save_every)
    print(f"Wrote translated captions to {args.output_tsv}")


if __name__ == "__main__":
    main()
