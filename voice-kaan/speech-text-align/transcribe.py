from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from src.utils.transcribe import Transcriber


@dataclass
class Args:
    device: str
    batch_size: int
    compute_type: str
    data_dir_path: Path
    year: str


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="Transcribe audio files")
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to use"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch")
    parser.add_argument(
        "--compute_type",
        type=str,
        default="int8",
        help="Compute type, change to 'int8' if low on GPU mem (may reduce accuracy)",
    )
    parser.add_argument(
        "--data_dir_path",
        type=str,
        default="./data",
        help="Data directory path",
    )
    parser.add_argument("--year", type=str, default="2020", help="Year")

    args = parser.parse_args()
    return Args(
        device=args.device,
        batch_size=args.batch_size,
        compute_type=args.compute_type,
        data_dir_path=Path(args.data_dir_path),
        year=args.year,
    )


def main():
    args = parse_args()
    device: str = args.device
    batch_size: int = args.batch_size  # reduce if low on GPU mem
    compute_type: str = args.compute_type
    data_dir_path: Path = args.data_dir_path
    year: str = args.year

    # Transcriber object - using medium for RAM constraints
    print(f"Loading Whisper medium model on {device} with compute_type={compute_type}...")
    print("Note: First run will download model from HuggingFace")
    transcriber = Transcriber("medium", device, compute_type=compute_type)
    print("Model loaded successfully!")

    # Get the path to the recordings directory
    recordings_dir_path = data_dir_path / "recordings_v2" / year
    whisper_transcript_dir = Path("data/whisper_transcripts_v2") / year

    whisper_transcript_dir.mkdir(parents=True, exist_ok=True)

    # Get all the audio files (mp3 and wav)
    recording_files = list(recordings_dir_path.glob("*.mp3")) + list(recordings_dir_path.glob("*.wav"))

    # Transcribe the audio files
    print(f"\nFound {len(recording_files)} audio file(s) to transcribe")
    for recording_file in tqdm(recording_files, desc="Transcribing"):
        try:
            # Handle both .mp3 and .wav extensions
            json_name = recording_file.stem + ".json"
            result_json_file = whisper_transcript_dir / json_name
            if result_json_file.exists():
                print(f"Skipping (already exists): {result_json_file}")
                continue

            print(f"\nTranscribing: {recording_file.name}")
            # Transcribe
            result = transcriber.get_results(
                recording_file, batch_size=batch_size
            )
            print(f"Transcription complete! Saving to: {result_json_file}")

            # Write the transcriptions to a JSON file
            with open(result_json_file, "w") as f:
                json.dump(result, f, indent=4)
            print(f"✓ Saved successfully")
        except RuntimeError as runtimeerr:
            print(f"Error transcribing {recording_file}: {runtimeerr}")
            continue


if __name__ == "__main__":
    main()
