import argparse
import math
from pathlib import Path

import torch
import torchaudio


SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3"}


def loop_to_num_samples(waveform: torch.Tensor, num_samples: int) -> torch.Tensor:
    if waveform.shape[-1] == 0:
        raise ValueError("Audio file is empty")
    repeats = math.ceil(num_samples / waveform.shape[-1])
    return waveform.repeat(1, repeats)[:, :num_samples]


def process_audio_file(
    input_path: Path,
    output_path: Path,
    *,
    target_seconds: float,
    sample_rate: int,
) -> None:
    waveform, source_rate = torchaudio.load(input_path)
    waveform = waveform.mean(dim=0, keepdim=True)

    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)

    target_samples = int(round(target_seconds * sample_rate))
    waveform = loop_to_num_samples(waveform, target_samples)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(output_path, waveform, sample_rate)


def iter_audio_files(input_dir: Path) -> list[Path]:
    return sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Loop wav/flac files to a fixed duration for MMAudio training."
    )
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--target_seconds", type=float, default=8.2)
    parser.add_argument("--sample_rate", type=int, default=16_000)
    parser.add_argument("--output_ext", choices=["wav", "flac"], default="wav")
    args = parser.parse_args()

    if args.target_seconds <= 0:
        raise ValueError("--target_seconds must be positive")
    if args.sample_rate <= 0:
        raise ValueError("--sample_rate must be positive")

    audio_files = iter_audio_files(args.input_dir)
    print(f"Found {len(audio_files)} audio files in {args.input_dir}")

    for input_path in audio_files:
        output_path = args.output_dir / f"{input_path.stem}.{args.output_ext}"
        process_audio_file(
            input_path,
            output_path,
            target_seconds=args.target_seconds,
            sample_rate=args.sample_rate,
        )

    print(f"Saved looped audio files to {args.output_dir}")


if __name__ == "__main__":
    main()
