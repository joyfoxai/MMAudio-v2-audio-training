import argparse
from pathlib import Path

import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

from training.loop_audio_to_duration import SUPPORTED_EXTENSIONS, loop_to_num_samples


def make_id(input_root: Path, audio_path: Path) -> str:
    relative = audio_path.relative_to(input_root).with_suffix("")
    return "_".join(relative.parts)


def load_caption(audio_path: Path) -> str:
    caption_path = audio_path.with_suffix(".txt")
    if not caption_path.exists():
        raise FileNotFoundError(f"Missing caption file: {caption_path}")
    return caption_path.read_text(encoding="utf-8").strip()


def iter_audio_files(input_root: Path) -> list[Path]:
    return sorted(path for path in input_root.rglob("*")
                  if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)


def process_audio(input_path: Path, output_path: Path, *, target_seconds: float,
                  sample_rate: int) -> None:
    waveform, source_rate = torchaudio.load(input_path)
    waveform = waveform.mean(dim=0, keepdim=True)

    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)

    target_samples = int(round(target_seconds * sample_rate))
    waveform = loop_to_num_samples(waveform, target_samples)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(output_path, waveform, sample_rate)


def prepare_dataset(input_root: Path, output_audio_dir: Path, captions_tsv: Path, *,
                    target_seconds: float, sample_rate: int) -> None:
    audio_files = iter_audio_files(input_root)
    rows = []
    seen_ids = set()

    for audio_path in tqdm(audio_files, desc="Preparing audio"):
        audio_id = make_id(input_root, audio_path)
        if audio_id in seen_ids:
            raise ValueError(f"Duplicate output id: {audio_id}")
        seen_ids.add(audio_id)

        caption = load_caption(audio_path)
        if not caption:
            raise ValueError(f"Empty caption: {audio_path.with_suffix('.txt')}")

        output_path = output_audio_dir / f"{audio_id}.wav"
        process_audio(audio_path, output_path, target_seconds=target_seconds, sample_rate=sample_rate)
        rows.append({"id": audio_id, "caption": caption})

    captions_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(captions_tsv, sep="\t", index=False)
    print(f"Prepared {len(rows)} audio files in {output_audio_dir}")
    print(f"Wrote captions to {captions_tsv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare nested audio + same-name txt captions for MMAudio audio-text training."
    )
    parser.add_argument("--input_root", type=Path, required=True)
    parser.add_argument("--output_audio_dir", type=Path, required=True)
    parser.add_argument("--captions_tsv", type=Path, required=True)
    parser.add_argument("--target_seconds", type=float, default=8.2)
    parser.add_argument("--sample_rate", type=int, default=44_100)
    args = parser.parse_args()

    if args.target_seconds <= 0:
        raise ValueError("--target_seconds must be positive")
    if args.sample_rate <= 0:
        raise ValueError("--sample_rate must be positive")

    prepare_dataset(args.input_root,
                    args.output_audio_dir,
                    args.captions_tsv,
                    target_seconds=args.target_seconds,
                    sample_rate=args.sample_rate)


if __name__ == "__main__":
    main()
