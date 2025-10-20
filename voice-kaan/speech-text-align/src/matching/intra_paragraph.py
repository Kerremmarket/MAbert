"""Intra-Paragraph Similarity."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd
from nltk import sent_tokenize
from rapidfuzz import fuzz

from src.utils.general import remove_punctuation, seconds_to_hms

if TYPE_CHECKING:
    from src.matching.parapgraph_wise import PersonSpeech

SIMILARITY_THRESHOLD = 70
# A variable to represent average duration between successive words
AVG_DURATION = 0.5


def intra_paragraph(data: list[PersonSpeech]) -> pd.DataFrame:
    """Intra-paragraph matching."""
    total_sentences = 0
    for person_speech in data:
        estimated_speech_str = " ".join(person_speech.estimated_speech["text"])
        whisper_tokenized_sentences: list[str] = sent_tokenize(
            estimated_speech_str
        )
        total_sentences += len(whisper_tokenized_sentences)
        estimated_speech_no_punc = remove_punctuation(estimated_speech_str)

        estimated_speech_words_split = estimated_speech_no_punc.split()
        estimated_speech_words_df = pd.concat(
            [
                pd.DataFrame(word)
                for word in person_speech.estimated_speech["words"]
            ],
            ignore_index=True,
        )
        for sentence in person_speech.tokenized_sentences:
            sentence_no_punc = remove_punctuation(sentence)
            match_result = find_most_similar_sequence(
                estimated_speech_no_punc.lower(), sentence_no_punc.lower()
            )
            best_match, best_score, best_start_index, best_end_index = (
                match_result
            )
            if best_start_index is None or best_end_index is None:
                logging.debug("No match found")
                logging.debug(sentence)
                continue

            matched_segment = " ".join(
                estimated_speech_words_split[
                    best_start_index : best_end_index + 1
                ]
            )
            matched_segment_df = estimated_speech_words_df.iloc[
                best_start_index : best_end_index + 1
            ]

            # Call the function in the main code
            start_time, end_time = process_estimated_speech_time(
                estimated_speech_words_df, best_start_index, best_end_index
            )

            person_speech.intra_paragraph_match.append(
                {
                    "orig": sentence_no_punc,
                    "best_match": best_match,
                    "score": best_score,
                    "sentence_start": start_time,
                    "sentence_end": end_time,
                    "matched_segment": matched_segment,
                    "matched_segment_df": matched_segment_df,
                }
            )

    return data


def process_estimated_speech_time(
    estimated_speech_words_df: pd.DataFrame, start_idx: int, end_idx: int
) -> tuple[str, str]:
    """Get the start and end time of the estimated speech."""
    start_time = estimated_speech_words_df.iloc[start_idx]["start"]
    end_time = estimated_speech_words_df.iloc[end_idx]["end"]

    # If the start time is not available, take the previous end time
    if pd.isna(start_time):
        start_time = estimated_speech_words_df.iloc[start_idx - 1]["end"]
        # If still not available, return None
        start_time = None if pd.isna(start_time) else start_time + AVG_DURATION

    # If the end time is not available, take the next start time
    # Check if the df has not ended
    if pd.isna(end_time) and end_idx + 1 < len(estimated_speech_words_df):
        end_time = estimated_speech_words_df.iloc[end_idx + 1]["start"]
        # If still not available, return None
        end_time = None if pd.isna(end_time) else end_time - AVG_DURATION

    # Convert the start and end time to hms format
    if start_time is not None and not pd.isna(start_time):
        start_time = seconds_to_hms(start_time)

    if end_time is not None and not pd.isna(end_time):
        end_time = seconds_to_hms(end_time)

    return start_time, end_time


def find_most_similar_sequence(
    paragraph: str, target_phrase: str
) -> tuple[str, int, int, int]:
    """Find the most similar phrase to the target phrase in a paragraph."""
    # Preprocess the paragraph and target phrase
    paragraph_tokens = paragraph.split()
    target_tokens = target_phrase.split()
    target_length = len(target_tokens)

    best_match = None
    best_score = 0
    best_start_index = None
    best_end_index = None

    # Sliding window approach
    for i in range(len(paragraph_tokens) - target_length + 1):
        window = paragraph_tokens[i : i + target_length]
        window_str = " ".join(window)

        # Calculate similarity
        score = fuzz.ratio(target_phrase, window_str)

        if score > best_score:
            best_score = score
            best_match = window_str
            best_start_index = i
            best_end_index = i + target_length - 1

    return best_match, best_score, best_start_index, best_end_index
