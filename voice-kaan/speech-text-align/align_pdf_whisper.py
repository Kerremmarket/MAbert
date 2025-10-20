"""Align the pdf and whisper transcript."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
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

START_SEARCHING_FROM_BEFORE = 2
SEARCH_WINDOW = 10
NO_INCREASE_COUNTER_THRESHOLD = 2  # Adjust this value as needed


@dataclass
class SpeechAlignmentPointers:
    """SpeechAlignmentPointers dataclass."""

    # Pointers
    pdf_speech_pointer = 0
    whisper_transcript_text_pointer = 0
    whisper_speech_start_pointer = 0
    whisper_speech_end_pointer = 0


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
                "title"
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


def paragraphwise_matching(
    *,
    distance_function: Callable,
    whisper_df: pd.DataFrame,
    pdf_output: list[str],
) -> list[PersonSpeech]:
    """Paragraphwise matching of the pdf and whisper transcript."""
    data: list[PersonSpeech] = []

    # Variables
    min_lev = float(
        "inf"
    )  # Minimum Levenshtein distance in the current pdf speech

    # Lists
    new_speech = True
    estimated_speech_list = []
    lev_distance_list = []

    #
    no_increase_counter = 0  # No increase in the similarity counter

    # Pointers
    pointers = SpeechAlignmentPointers()

    # Loop
    while pointers.pdf_speech_pointer < len(pdf_output):
        # Get the current speech
        # Make the necessary checks
        if new_speech:
            if pointers.pdf_speech_pointer >= len(pdf_output):
                break

            current_speech: PersonSpeech = PersonSpeech(
                person=pdf_output[pointers.pdf_speech_pointer]["person"],
                title=pdf_output[pointers.pdf_speech_pointer]["title"],
                sentences=pdf_output[pointers.pdf_speech_pointer]["sentences"],
                tokenized_sentences=pdf_output[pointers.pdf_speech_pointer][
                    "tokenized_sentences"
                ],
                joined_sentence=pdf_output[pointers.pdf_speech_pointer][
                    "joined_sentence"
                ],
            )
            num_sentences = len(
                current_speech.tokenized_sentences
            )  # Maybe you can check sentences/segments
            if num_sentences == 1:
                pointers.pdf_speech_pointer += 1
                new_speech = True
                no_increase_counter = 0
                min_lev = float("inf")
                pointers.whisper_transcript_text_pointer += (
                    1  # TODO: Check here
                )
                continue  # Skip the single sentence speeches

            pointers.whisper_transcript_text_pointer = (
                search_for_speech_beggining(
                    whisper_df,
                    current_speech.joined_sentence,
                    pointers.whisper_transcript_text_pointer,
                )
            )
            pointers.whisper_speech_start_pointer = (
                pointers.whisper_transcript_text_pointer
            )

            current_speech_len_chars = len(current_speech.joined_sentence)
            new_speech = False

        # Get the current row from the whisper transcript
        row = whisper_df.iloc[pointers.whisper_transcript_text_pointer]

        # Current
        current_text: str = row["text"]
        current_text = current_text.strip()
        estimated_speech_list.append(current_text)
        estimated_speech = " ".join(estimated_speech_list)

        # Calculate distance
        lev_distance = distance_function(
            current_speech.joined_sentence.strip().lower(),
            estimated_speech.strip().lower(),
        )

        lev_distance_list.append(lev_distance)

        # If the Levenshtein distance is less than the minimum
        # then update the minimum and the speech end pointer
        # This means that the pdf speech has still not finished
        if lev_distance < min_lev:
            min_lev = lev_distance
            pointers.whisper_speech_end_pointer = (
                pointers.whisper_transcript_text_pointer
            )
            no_increase_counter = 0

        # If not then increase the no increase counter
        elif len(estimated_speech) > current_speech_len_chars:
            no_increase_counter += 1

        pointers.whisper_transcript_text_pointer += 1

        # If the no_increase_counter is greater than the threshold and
        # the length of the estimated speech is greater than the current speech
        if (
            no_increase_counter >= NO_INCREASE_COUNTER_THRESHOLD
            and len(estimated_speech) > current_speech_len_chars
        ):
            # Estimate the speech
            speech_len = (
                pointers.whisper_speech_end_pointer
                - pointers.whisper_speech_start_pointer
                + 1
            )
            estimated_speech = " ".join(estimated_speech_list[:speech_len])
            current_speech.estimated_speech = whisper_df.iloc[
                pointers.whisper_speech_start_pointer : pointers.whisper_speech_end_pointer
                + 1
            ]
            data.append(current_speech)

            # Increase the pdf speech pointer
            pointers.pdf_speech_pointer += 1
            new_speech = True
            no_increase_counter = 0
            min_lev = float("inf")

            # Reset the variables
            estimated_speech_list = []

            # Fix here
            pointers.whisper_transcript_text_pointer = (
                pointers.whisper_speech_end_pointer
                + 1
                - START_SEARCHING_FROM_BEFORE
            )

        if pointers.whisper_transcript_text_pointer >= len(whisper_df):
            break

    return data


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


def normalized_levenshtein_distance(s0: str, s1: str) -> float:
    """Normalized Levenshtein distance."""
    return Lev.distance(s0, s1) / max(len(s0), len(s1))


def get_distance_function(
    distance_function_name: str, **kwargs: dict
) -> Callable:
    """Get the distance function based on the provided name."""
    distance_function: Callable
    if distance_function_name == "original":
        distance_function = Lev.distance
    elif distance_function_name == "normalized":
        distance_function = normalized_levenshtein_distance
    elif distance_function_name == "lev_distance_weights":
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


def search_for_speech_beggining(
    whisper_df: pd.DataFrame,
    current_speech: str,
    whisper_transcript_text_pointer: int,
) -> int:
    """Search for the speech beginning in the whisper transcript.

    This function searches for the beginning of
    the speech in the whisper transcript with
    a certain window size. The window size is defined by
    the SEARCH_WINDOW variable.
    Also it starts searching from the whisper_transcript_text_pointer.
    """
    # Get the current speech
    lev_distances = []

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
        # TODO: Pass a distance function here
        lev_distance = Lev.distance(
            check_pdf_speech.lower(), estimated_text.lower()
        ) / len(estimated_text)
        lev_distances.append(lev_distance)

    return np.argmin(lev_distances) + whisper_transcript_text_pointer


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


if __name__ == "__main__":
    main()
