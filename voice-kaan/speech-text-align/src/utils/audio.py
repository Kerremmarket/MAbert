"""
Audio utility functions.
"""

from typing import List, Tuple
from pathlib import Path

from pydub import AudioSegment

from src.utils.general import time_to_ms


def cut_audio_at_intervals(
    input_file_path: Path,
    output_prefix: str,
    intervals: List[Tuple[int, int]],
    audio_dir_path: Path,
) -> None:
    """
    Cut the audio file based on the given start and end times.
    :param input_file_path: Path to the input audio file.
    :param output_prefix: Prefix for the output audio files.
    :param intervals: List of tuples containing the start and end times in seconds.
    :param audio_dir_path: Path to the directory where the output audio files will be saved.
    """
    # Create the audio directory if it doesn't exist
    if not audio_dir_path.exists():
        audio_dir_path.mkdir(parents=True)

    # Load the audio file
    audio: AudioSegment = AudioSegment.from_file(input_file_path)

    for i, (start_time, end_time) in enumerate(intervals, 1):
        # Convert time strings to milliseconds
        start_ms: int = time_to_ms(start_time)
        end_ms: int = time_to_ms(end_time)

        # Cut the audio based on start and end times
        cut_audio = audio[start_ms:end_ms]

        # Create output file path
        output_file_path = audio_dir_path / f"{output_prefix}_segment_{i}.mp3"

        # Export the cut audio to a new file
        cut_audio.export(output_file_path, format="mp3")  # Change the format if needed
