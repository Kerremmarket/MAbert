from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import Levenshtein as Lev
import numpy as np
import pandas as pd
from nltk import sent_tokenize

from src.utils.general import remove_punctuation, seconds_to_hms
from src.utils.pdf import PDFExtractor


# Sentencewise
# TODO: Create a mechanism that does not appear in the pdf
def main() -> None:
    """Main function to align the pdf and whisper transcript."""
    pdf_path = Path("data/sampledata/2014/1")
    pdf_path = (
        pdf_path / "WATERS CORPORATION FQ2 2014 EARNINGS CALL JUL 22, 2014.pdf"
    )
    group_info = get_pdf_group_info(pdf_path)
    year_info = get_pdf_year_info(pdf_path)

    whisper_output_path = find_pair_whisper_transcript(
        pdf_path, year_info, group_info
    )

    # Extract the pdf transcript and metadata
    pdf_extractor = PDFExtractor(
        pdf_path, font_group=group_info, year=year_info
    )
    pdf_output, _ = pdf_extractor.extract_transcript_and_metadata(
        join_sentences=True, tokenize_sentences=True
    )

    # Read the whisper_output json file
    with whisper_output_path.open("r", encoding="utf-8") as f:
        whisper_output: dict = json.load(f)

    # Conver segments to a df
    whisper_df = pd.DataFrame(whisper_output["segments"])
    distance_function = get_distance_function("normalized")
    data: list[PersonSpeech] = paragraphwise_matching(
        distance_function=distance_function,
        whisper_df=whisper_df,
        pdf_output=pdf_output,
    )

    with Path("data.json").open("w", encoding="utf-8") as f:
        json.dump([speech.to_dict() for speech in data], f, indent=4)

    data = intra_paragraph_matching(data)
    result_df = None
    for speech in data:
        matched_df = speech.get_matched_df()
        if result_df is None:
            result_df = matched_df
        else:
            result_df = pd.concat([result_df, matched_df])
    result_df.to_csv("result2.csv", index=False)
    logging.info("Obtained Data")

def intra_paragraph_matching(
    data: list[PersonSpeech],
) -> list[PersonSpeech]:
    """Intra-paragraph matching of the pdf and whisper transcript."""
    for speech in data:
        speech_person = speech.person
        speech_title = speech.title
        # Tokenize
        estimated_speech_str = " ".join(speech.estimated_speech["text"])
        whisper_tokenized_sentences: list[str] = sent_tokenize(
            estimated_speech_str
        )
        matched_sentences = []

        # Word List
        word_list = pd.concat(
            [pd.DataFrame(x) for x in speech.estimated_speech["words"]],
            ignore_index=True,
        )
        for pdf_sentence in speech.tokenized_sentences:
            min_lev = float("inf")
            matched_j = 0  # Matched index

            # Iterate over the whisper transcript
            for j, whisper_sentence in enumerate(whisper_tokenized_sentences):
                pdf_sentence: str
                whisper_sentence: str

                cropped_whisper_sentence = remove_punctuation(
                    whisper_sentence.strip().lower()
                )

                cropped_pdf_sentence = remove_punctuation(
                    pdf_sentence.strip().lower()
                )

                if cropped_pdf_sentence > cropped_whisper_sentence:
                    if j + 1 >= len(whisper_tokenized_sentences):
                        continue
                    next_whisper_sentence = whisper_tokenized_sentences[j + 1]
                    # Concat the next whisper sentence
                    cropped_whisper_sentence += " " + remove_punctuation(
                        next_whisper_sentence.strip().lower()
                    )

                cropped_whisper_sentence = cropped_whisper_sentence[
                    : len(cropped_pdf_sentence)
                ]

                # Calculate the Levenshtein distance
                lev_distance = Lev.distance(
                    remove_punctuation(
                        cropped_whisper_sentence.strip().lower()
                    ),
                    remove_punctuation(pdf_sentence.strip().lower()),
                )
                lev_distance /= len(cropped_pdf_sentence)

                if lev_distance < min_lev:
                    min_lev = lev_distance
                    matched_whisper_sentence = whisper_sentence
                    matched_j = j

            # Take the word times from the word list
            # Assuming `words` is your list of words and `sentence` is your sentence
            words_string = " ".join(word_list["word"]).strip()
            sentence = matched_whisper_sentence.strip()

            # For both the words_string and the sentence delete the punctuation
            words_string = remove_punctuation(words_string)
            sentence = remove_punctuation(sentence)
            # Also put | between the words
            words_string = words_string.replace(" ", "|")
            sentence = sentence.replace(" ", "|")

            start_index = words_string.find(sentence)
            if start_index != -1:
                # The sentence was found in the words string
                start_word_index = words_string[:start_index].count("|")
                end_word_index = start_word_index + sentence.count("|")

                # Get the start and end time
                start_time = word_list.iloc[start_word_index]["start"]
                end_time = word_list.iloc[end_word_index]["end"]

                if pd.isna(end_time) and end_word_index + 1 < len(word_list):
                    end_time = word_list.iloc[end_word_index + 1].get("start")

                if pd.isna(start_time):
                    start_time = word_list.iloc[start_word_index - 1].get("end")

                if start_time is not None and not pd.isna(start_time):
                    start_time = seconds_to_hms(start_time)

                if end_time is not None and not pd.isna(end_time):
                    end_time = seconds_to_hms(end_time)

                # Also from start_word_index to end_word_index
                # create estimated words
                estimated_words = word_list.iloc[
                    start_word_index : end_word_index + 1
                ]["word"].tolist()
            else:
                start_time = None
                end_time = None
                estimated_words = None
            matched_sentences.append(
                [
                    pdf_sentence,
                    matched_whisper_sentence,
                    min_lev,
                    start_time,
                    end_time,
                    estimated_words,
                    speech_person,
                    speech_title,
                ]
            )

            whisper_tokenized_sentences.pop(matched_j)
            if len(whisper_tokenized_sentences) == 0:
                break

        speech.matched_sentences = matched_sentences

    return data