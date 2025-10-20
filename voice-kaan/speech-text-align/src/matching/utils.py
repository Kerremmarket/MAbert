"""Utility functions for the matching module."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Callable

import Levenshtein as Lev
import pandas as pd

START_SEARCHING_FROM_BEFORE = 2

@dataclass
class PersonSpeech:
    """PersonSpeech dataclass."""

    person: str
    title: str
    # PDF sentences
    sentences: list[str]  # Fix sentences check if it is segments??
    tokenized_sentences: list[str]
    joined_sentence: str

    # Estimated speech from the whisper transcript
    estimated_speech: pd.DataFrame | dict | None = None
    matched_sentences: list[list[str]] = None

    intra_paragraph_match: list[dict] = field(default_factory=list)

    # Create a df from the matched sentences
    def get_matched_df(self) -> pd.DataFrame:
        """Create a df from the matched sentences."""
        if self.matched_sentences is None:
            not_available = "Matched sentences are not available."
            raise ValueError(not_available)
        return pd.DataFrame(
            self.matched_sentences,
            columns=[
                "pdf_sentence",
                "whisper_sentence",
                "lev_distance",
                "start",
                "end",
                "estimated_words",
                "person",
                "title",
            ],
        )

    def to_dict(self) -> dict:
        """Convert the dataclass to a dictionary."""
        # Assuming `columns_to_include` is a list of the column names
        # you want to include
        columns_to_include = ["text"]

        estimated_speech_copy = self.estimated_speech.copy()
        self.estimated_speech = self.estimated_speech[
            columns_to_include
        ].to_dict()
        return_data = asdict(self)
        self.estimated_speech = estimated_speech_copy
        return return_data

@dataclass
class SpeechAlignmentPointers:
    """SpeechAlignmentPointers dataclass."""

    # Pointers
    pdf_speech = 0
    whisper_transcript_text = 0
    whisper_speech_start = 0
    whisper_speech_end = 0


@dataclass
class SpeechState:
    """SpeechState dataclass."""

    min_lev: float = field(
        default=math.inf
    )  # Minimum Levenshtein distance in the current pdf speech
    new_speech: bool = field(default=True)
    estimated_speech_list: list = field(default_factory=list)
    no_increase_counter: int = field(
        default=0
    )  # No increase in the similarity counter

    # Pointers
    pointers: SpeechAlignmentPointers = field(
        default_factory=SpeechAlignmentPointers
    )

    def reset(self) -> None:
        """Reset the speech state."""
        self.min_lev = math.inf
        self.new_speech = True
        self.estimated_speech_list = []
        self.no_increase_counter = 0
        # Update the pointers
        self.pointers.pdf_speech += 1
        self.pointers.whisper_transcript_text = (
            self.pointers.whisper_speech_end + 1 - START_SEARCHING_FROM_BEFORE
        )

def find_pair_whisper_transcript(
    pdf_path: Path, year_info: int, group_info: int
) -> Path:
    """Find the whisper transcript path for a given pdf path."""
    company_name = pdf_path.stem.split("FQ")[0].strip()
    call_date_string = pdf_path.stem.split("EARNINGS CALL")[1].strip()
    call_date = datetime.strptime(call_date_string, "%b %d, %Y")
    date_string = call_date.strftime("%Y-%m-%d")

    stem = f"{company_name}_Audio Transcript_{date_string}"

    whisper_output_path = Path(f"data/audio/{year_info}/{group_info}/") / stem

    all_files = list(whisper_output_path.parent.glob("*"))

    # Filter the files using a case-insensitive comparison
    matching_files = [
        file
        for file in all_files
        if str(file).lower().startswith(str(whisper_output_path).lower())
    ]

    for file in matching_files:
        whisper_output_path = Path(file)

    return whisper_output_path


def get_pdf_year_info(pdf_path: Path) -> int:
    """Get the year info from the pdf path."""
    return int(pdf_path.parts[2])


def get_pdf_group_info(pdf_path: Path) -> int:
    """Get the group info from the pdf path."""
    return int(pdf_path.parts[3])

class DistanceFunction(Enum):
    """DistanceFunction enum."""

    ORIGINAL_LEV = "original_lev"
    NORMALIZED_LEV = "normalized_lev"
    LEV_DISTANCE_WEIGHTS = "lev_distance_weights"

def get_distance_function(
    distance_function_name: DistanceFunction, **kwargs: tuple | str
) -> Callable:
    """Get the distance function based on the provided name."""
    distance_function: Callable
    if distance_function_name == DistanceFunction.ORIGINAL_LEV:
        distance_function = Lev.distance
    elif distance_function_name == DistanceFunction.NORMALIZED_LEV:
        distance_function = normalized_levenshtein_distance
    elif distance_function_name == DistanceFunction.LEV_DISTANCE_WEIGHTS:
        weights = kwargs.get("weights", None)
        if weights is None:
            weight_not_provided_error = "Weights must be provided."
            raise ValueError(weight_not_provided_error)
        distance_function = partial(Lev.distance, weights=(0, 1, 0))
    else:
        invalid_distance_function_name = (
            f"Invalid distance function name: {distance_function_name}"
        )
        raise ValueError(invalid_distance_function_name)
    return distance_function


def normalized_levenshtein_distance(s0: str, s1: str) -> float:
    """Normalized Levenshtein distance."""
    return Lev.distance(s0, s1) / max(len(s0), len(s1))
