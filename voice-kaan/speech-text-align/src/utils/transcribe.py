"""Transcribe module to transcribe audio data."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import whisperx

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np


class Transcriber:
    """Transcriber class to transcribe audio data."""

    def __init__(
        self, model_name: str, device: str, compute_type: str = "float16"
    ) -> None:
        """Initializes the Transcriber class."""
        self.model = whisperx.load_model(
            model_name, device, compute_type=compute_type
        )
        self.model_a, self.metadata = whisperx.load_align_model(
            language_code="en", device=device
        )
        self.device: str = device

    def load_audio(self, audio_file_path: Path) -> np.ndarray:
        """Loads an audio file."""
        return whisperx.load_audio(audio_file_path)

    def transcribe(
        self, audio: np.ndarray, language: str = "en", batch_size: int = 32
    ) -> dict:
        """Function to transcribe audio data."""
        return self.model.transcribe(
            audio, language=language, batch_size=batch_size
        )

    def align_results(self, result: dict, audio: np.ndarray) -> dict:
        """Aligns the transcriptions to the audio."""
        return whisperx.align(
            result["segments"],
            self.model_a,
            self.metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

    def write_transcriptions(
        self, transcription: dict, json_file_path: Path
    ) -> None:
        """Writes transcriptions to a JSON file."""
        with json_file_path.open("w", encoding="utf-8") as json_file:
            json.dump(transcription, json_file)

    def get_results(
        self, audio_file_path: Path, language: str = "en", batch_size: int = 32
    ) -> dict:
        """Gets the results of the transcription."""
        print(f"  Loading audio: {audio_file_path.name}")
        audio: np.ndarray = self.load_audio(audio_file_path)
        print(f"  Audio loaded. Duration: {len(audio)/16000:.1f}s. Starting transcription...")
        result: dict = self.transcribe(
            audio, language=language, batch_size=batch_size
        )
        print(f"  Transcription done! Aligning words to timestamps...")
        result: dict = self.align_results(result, audio)
        print(f"  Alignment complete!")
        return result
