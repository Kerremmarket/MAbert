"""Align the pdf and whisper transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import Levenshtein as Lev
import numpy as np

from src.utils.general import remove_punctuation

from .utils import PersonSpeech, SpeechAlignmentPointers, SpeechState

if TYPE_CHECKING:
    import pandas as pd

START_SEARCHING_FROM_BEFORE = 2
SEARCH_WINDOW = 10
NO_INCREASE_COUNTER_THRESHOLD = 2  # Adjust this value as needed


def paragraphwise_matching(
    *,
    distance_function: Callable,
    whisper_df: pd.DataFrame,
    pdf_output: list[dict],
) -> list[PersonSpeech]:
    """Paragraphwise matching of the pdf and whisper transcript."""
    data: list[PersonSpeech] = []

    # Initialize the speech state
    speech_state = SpeechState()

    # Loop
    while speech_state.pointers.pdf_speech < len(pdf_output):
        # Get the current speech
        # Make the necessary checks
        if speech_state.new_speech:
            # Break if the pdf speech is finished
            if speech_state.pointers.pdf_speech >= len(pdf_output):
                break

            current_speech: PersonSpeech = initialize_new_speech(
                pdf_output, speech_state.pointers
            )
            num_sentences = len(
                current_speech.tokenized_sentences
            )  # Maybe you can check sentences/segments

            # Skip the single sentence speeches
            if num_sentences == 1:
                speech_state.reset()
                continue

            speech_state.pointers.whisper_transcript_text = (
                search_for_speech_beggining(
                    whisper_df,
                    current_speech.joined_sentence,
                    speech_state.pointers.whisper_transcript_text,
                )
            )
            speech_state.pointers.whisper_speech_start = (
                speech_state.pointers.whisper_transcript_text
            )

            current_speech_len_chars = len(current_speech.joined_sentence)
            speech_state.new_speech = False

        # Get the current row from the whisper transcript
        row = whisper_df.iloc[speech_state.pointers.whisper_transcript_text]

        # Current
        current_text: str = row["text"]
        current_text = current_text.strip()
        speech_state.estimated_speech_list.append(current_text)
        estimated_speech = " ".join(speech_state.estimated_speech_list)

        # Calculate distance
        lev_distance = distance_function(
            current_speech.joined_sentence.strip().lower(),
            estimated_speech.strip().lower(),
        )

        # If the Levenshtein distance is less than the minimum
        # then update the minimum and the speech end pointer
        # This means that the pdf speech has still not finished
        if lev_distance < speech_state.min_lev:
            speech_state.min_lev = lev_distance
            speech_state.pointers.whisper_speech_end = (
                speech_state.pointers.whisper_transcript_text
            )
            speech_state.no_increase_counter = 0

        # If not then increase the no increase counter
        elif len(estimated_speech) > current_speech_len_chars:
            speech_state.no_increase_counter += 1

        speech_state.pointers.whisper_transcript_text += 1

        # If the criteria for the speech to be estimated is met
        if speech_is_estimated(
            speech_state.no_increase_counter,
            NO_INCREASE_COUNTER_THRESHOLD,
            estimated_speech,
            current_speech_len_chars,
        ):
            # Finalize the current speech
            current_speech, estimated_speech = finalize_current_speech(
                speech_state.pointers,
                whisper_df,
                current_speech,
                speech_state.estimated_speech_list,
            )
            data.append(current_speech)

            # Reset the variables
            speech_state.reset()

        # Break if the whisper transcript is finished
        if speech_state.pointers.whisper_transcript_text >= len(whisper_df):
            break

    return data


def speech_is_estimated(
    no_increase_counter: int,
    threshold: int,
    estimated_speech: str,
    current_speech_len_chars: int,
) -> bool:
    """Check if the speech is estimated according to the conditions.

    Check if no_increase_counter exceeds the threshold and
    estimated_speech is longer than current_speech_len_chars.

    Parameters:
    no_increase_counter (int): The current counter for no increase.
    threshold (int): The threshold for the no_increase_counter.
    estimated_speech (str): The estimated speech string.
    current_speech_len_chars (int):
    The length of the current speech in characters.

    Returns:
    bool: True if conditions are met, False otherwise.
    """
    return (
        no_increase_counter >= threshold
        and len(estimated_speech) > current_speech_len_chars
    )


def initialize_new_speech(
    pdf_output: list[dict], pointers: SpeechAlignmentPointers
) -> PersonSpeech:
    """Initialize a new speech."""
    return PersonSpeech(
        person=pdf_output[pointers.pdf_speech]["person"],
        title=pdf_output[pointers.pdf_speech]["title"],
        sentences=pdf_output[pointers.pdf_speech]["sentences"],
        tokenized_sentences=pdf_output[pointers.pdf_speech][
            "tokenized_sentences"
        ],
        joined_sentence=pdf_output[pointers.pdf_speech]["joined_sentence"],
    )


def finalize_current_speech(
    pointers: SpeechAlignmentPointers,
    whisper_df: pd.DataFrame,
    current_speech: PersonSpeech,
    estimated_speech_list: list[str],
) -> tuple[PersonSpeech, str]:
    """Finalize the estimated speech for the current speech."""
    speech_len = pointers.whisper_speech_end - pointers.whisper_speech_start + 1
    estimated_speech = " ".join(estimated_speech_list[:speech_len])
    current_speech.estimated_speech = whisper_df.iloc[
        pointers.whisper_speech_start : pointers.whisper_speech_end + 1
    ]
    return current_speech, estimated_speech


def search_for_speech_beggining(
    whisper_df: pd.DataFrame,
    current_speech: str,
    whisper_transcript_text_pointer: int,
    distance_function: Callable = Lev.distance,
) -> int:
    """Search for the speech beginning in the whisper transcript.

    This function searches for the beginning of
    the speech in the whisper transcript with
    a certain window size. The window size is defined by
    the SEARCH_WINDOW variable.
    Also it starts searching from the whisper_transcript_text_pointer.
    """
    # Get the current speech
    distances = []

    # Iterate over the whisper transcript
    for i in range(
        whisper_transcript_text_pointer,
        whisper_transcript_text_pointer + SEARCH_WINDOW,
    ):
        if i + 1 >= len(whisper_df):
            break
        row = whisper_df.iloc[i]
        next_row = whisper_df.iloc[i + 1]
        # Current
        current_text = row["text"]
        next_text = next_row["text"]
        estimated_text: str = current_text + " " + next_text
        estimated_text = remove_punctuation(estimated_text.strip())

        check_pdf_speech = remove_punctuation(current_speech)[
            : len(estimated_text)
        ]

        # Calculate the distance
        distance = distance_function(
            check_pdf_speech.lower(), estimated_text.lower()
        ) / len(estimated_text)
        distances.append(distance)

    return np.argmin(distances) + whisper_transcript_text_pointer
