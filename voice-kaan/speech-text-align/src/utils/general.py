# Standard library imports
import shutil
import string
import time
from difflib import SequenceMatcher
from typing import List
from pathlib import Path

# Third party imports
import nltk
from nltk import word_tokenize, sent_tokenize
import spacy
from Levenshtein import ratio as levenshtein_ratio

import pandas as pd

from src.utils.decorators import deprecated

# Local Imports

# Check if punkt is installed
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

# Check if "en_core_web_sm" is installed
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print(
        "en_core_web_sm not installed.\n",
        "If you want to use functions with spacy",
        "please run `python -m spacy download en_core_web_sm`",
    )


def seconds_to_hms(seconds: float) -> str:
    """
    Convert seconds to hours, minutes, and seconds
    """
    return (
        time.strftime("%H:%M:%S", time.gmtime(seconds))
        + "."
        + str(seconds).split(".")[1][:3]
    )


def seconds_to_ms(seconds: float) -> str:
    """Convert seconds to minutes and seconds with milliseconds."""
    return (
        time.strftime("%M:%S", time.gmtime(seconds))
        + "."
        + str(seconds).split(".")[1][:3]
    )


def time_to_ms(time_str: str) -> int:
    """Convert 'mm:ss.SS' to milliseconds."""
    minutes, seconds = map(float, time_str.split(":"))
    milliseconds = int((seconds % 1) * 1000)  # Extract centiseconds
    seconds = int(seconds)
    return minutes * 60 * 1000 + seconds * 1000 + milliseconds


@deprecated("This function is deprecated.")
def similar(
    seq1: str, seq2: str, threshold: float = 0.9, print_score: bool = False
) -> bool:
    score = SequenceMatcher(a=seq1.lower(), b=seq2.lower()).ratio()

    if print_score:
        print(score)

    return score > threshold


@deprecated("This function is deprecated.")
def similar2(a, b):
    """Checks if two strings are similar.

    Args:
        a (str): First string
        b (str): Second string

    Returns:
        (integer): # TODO: What does this return?
    """
    return SequenceMatcher(None, a, b).ratio()


def remove_punctuation(
    input_string: str, exceptions: list[str] | None = None
) -> str:
    """Removes punctuation from a string."""
    if exceptions is None:
        punctuations = string.punctuation
    else:
        for exception in exceptions:
            punctuations = string.punctuation.replace(exception, "")

    translator = str.maketrans("", "", punctuations)

    return input_string.translate(translator)


def align_text(model, audio_path, transcript):
    """Aligns text with audio TODO: May use this function! Return"""
    result = model.align(audio_path, transcript, language="en")
    return result


@deprecated("This function is deprecated.")
def preprocess_text(text: str) -> str:
    """Preprocesses text before alignment"""
    text = text.replace("\n", " ")
    # TODO Add more preprocessing

    return text


def tokenize_sentences(text: str) -> list[str]:
    """Tokenize sentences using spacy

    Args:
        text (str): Text to tokenize

    Returns:
        list: List of sentences
    """
    doc = nlp(text)
    return [sent.text for sent in doc.sents]


def expand_sentences(
    df: pd.DataFrame, column_name: str = "sentences"
) -> pd.DataFrame:
    """Expands the dataframe by tokenizing the sentences in the given column

    Args:
        df (pd.DataFrame): Dataframe to expand
        column_name (str): Name of the column to tokenize (should be a column with sentences)

    Returns:
        pd.DataFrame: Expanded dataframe
    """
    df_expanded = df.assign(
        sentence=df[column_name].apply(tokenize_sentences)
    ).explode(column_name)
    return df_expanded


def create_word_timestamps(
    result: dict, csv_path: Path = None, mode="stable-ts"
):
    if mode == "stable-ts":
        raise NotImplementedError(
            "This function is not implemented for stable-ts"
        )
        # Create an empty dataframe
        segments = result["segments"]
        df = pd.DataFrame(columns=["word", "start", "end"])

        if not isinstance(result, dict):
            result = result.to_dict()

        # Iterate over segments and words
        for segment in segments:
            for word_info in segment["words"]:
                word = word_info["word"]
                start = word_info["start"]
                end = word_info["end"]

                start = seconds_to_ms(start)
                end = seconds_to_ms(end)
                # Add word to the dataframe
                df.loc[len(df)] = [word, start, end]
                # df = df.append({"word": word, "start": start, "end": end}, ignore_index=True)

    elif mode == "whisperx":
        word_segments = result["word_segments"]
        df = pd.DataFrame(word_segments)
        df["start"] = df["start"].apply(seconds_to_ms)
        df["end"] = df["end"].apply(seconds_to_ms)

    if csv_path:
        df.to_csv(csv_path, index=False)

    return df


@deprecated("This function is deprecated.")
def create_sentence_timestamps(result, model, csv_path=None):
    """TODO: Old Function!"""
    # Get Tokenizer
    tokenizer = get_tokenizer(model)

    # Convert to dict if necessary
    if not isinstance(result, dict):
        result = result.to_dict()

    # Create Sentences Dataframe
    sentences = nltk.sent_tokenize(result["text"])
    sentence_df = pd.DataFrame(columns=["sentence", "start", "end"])

    # Create Words Dataframe
    word_df = create_word_timestamps(result)
    word_df = word_df[word_df["word"] != ""]
    word_df["word"] = word_df.apply(
        lambda x: remove_punctuation(x["word"], exceptions=["%"]), axis=1
    )
    word_df["word"] = word_df["word"].apply(lambda x: x.strip())

    # Add a simple row to the sentence_df
    current_idx = 0

    for i, sentence in enumerate(sentences):
        # Get the words in the sentence
        tokens = tokenizer.encode(sentence)
        tokens = [t for t in tokens if t < tokenizer.eot]
        _, (words, _), _ = split_word_tokens([dict(tokens=tokens)], tokenizer)

        # Remove punctuation and empty words
        words = list(
            map(
                lambda x: remove_punctuation(x, exceptions=["%"]).strip(), words
            )
        )
        words = [word for word in words if not word.isspace() and word != ""]

        # Get the start and the end of the current sentence
        start = word_df.loc[current_idx]["start"]
        end = word_df.loc[current_idx + len(words) - 1]["end"]
        current_idx += len(words)

        sentence_df.loc[i] = [sentence, start, end]

    if csv_path:
        sentence_df.to_csv(csv_path, index=False)

    return sentence_df


def copy_json_files(
    source_dir_path: Path, dest_dir_path: Path, create_zip: bool = True
) -> None:
    """
    Copies all JSON files from a source directory to a destination directory.
    TODO: Implement with glob

    Parameters:
    source_dir (str): The path of the source directory from which JSON files are to be copied.
    dest_dir (str): The path of the destination directory where JSON files are to be copied.

    Returns:
    None

    If the source directory does not exist, a message is printed and the function returns.
    If the destination directory does not exist, it is created.
    For each JSON file in the source directory,
    the file is copied to the destination directory and a message is printed.
    """
    # Check if the source directory exists
    if not source_dir_path.exists():
        print(f"Source directory '{source_dir_path}' does not exist.")
        return

    # Check if the destination directory exists, if not, create it
    if not dest_dir_path.exists():
        dest_dir_path.mkdir(parents=True, exist_ok=True)

    # Iterate over files in the source directory
    for filename in source_dir_path.iterdir():
        if filename.suffix == ".json":
            # Full path of source file
            source_file = filename
            # Full path of destination file
            dest_file = dest_dir_path / filename.name
            # Copy the file to the destination directory
            shutil.copy2(source_file, dest_file)
            print(f"Copied '{filename.name}' to '{dest_dir_path}'")

    if create_zip:
        shutil.make_archive(dest_dir_path.name, "zip", dest_dir_path)
        print(f"Created '{dest_dir_path}.zip'")


# @deprecated("This function is deprecated. Use process_transcript instead.")
def process_transcript(result: dict, tokenizer=None):
    """Processes the transcript and returns a dataframe.

    With the sentences and their start and end intervals

    Args:
        result (dict): The result of the alignment

    Returns:
        pd.DataFrame: Dataframe with the sentences and their start and end times
    """
    word_segments = result["word_segments"]
    # Obtain the transcripts from segments
    transcript = " ".join([segment["text"] for segment in result["segments"]])

    # Convert result files word segments to a df
    df = pd.DataFrame(word_segments)

    # Apply seconds_to_ms to start and end columns, if NaN, leave as NaN
    df["start"] = df["start"].apply(lambda x: seconds_to_ms(x) if x == x else x)
    df["end"] = df["end"].apply(lambda x: seconds_to_ms(x) if x == x else x)

    # Split transcript into sentences from transcript
    transcript_sentences = sent_tokenize(transcript)

    # Sentence df to return
    sentence_df = pd.DataFrame(columns=["sentence", "start", "end"])

    current_idx = 0
    count = 0

    # Get the start and end times for each sentence
    for i, sentence in enumerate(transcript_sentences):
        try:
            # Remove punctuation from the sentence
            sentence_without_punctuation = remove_punctuation(sentence)

            # Tokenize the sentence
            if tokenizer:
                tokenized_sentence = tokenizer.encode(
                    sentence_without_punctuation
                )
                tokenized_sentence = tokenizer.split_to_word_tokens(
                    tokenized_sentence
                )[0]
                tokenized_sentence = [
                    word.strip() for word in tokenized_sentence
                ]
            else:
                tokenized_sentence = word_tokenize(sentence_without_punctuation)

            # Estimate sentence length
            sentence_length = len(tokenized_sentence)

            # Get the start and end times for the sentence
            sentence_start = df.loc[current_idx].start

            similarity = 0
            current_idx = current_idx + sentence_length - 1

            # TODO: Robustness Parameter
            # To be more robust start from the current index minus a parameter
            robustness_parameter = 2
            current_idx = max(0, current_idx - robustness_parameter)

            # Check the similarity between the last word in the sentence and the end word
            while True:
                # Find the most similar word
                end_word = df.loc[current_idx]
                similarity = levenshtein_ratio(
                    tokenized_sentence[-1], remove_punctuation(end_word.word)
                )

                # Testing code
                # print(tokenized_sentence[-1], remove_punctuation(end_word.word),
                # "\tsimilarity:", round(similarity, 2))

                # Check similarity
                if similarity > 0.8:
                    break

                current_idx += 1
            # Put a limit in the number of iterations
            # TODO: Make it more robust, estimate sentence length

            sentence_end = df.loc[current_idx].end

            sentence_df.loc[i] = [sentence, sentence_start, sentence_end]
        except Exception as e:
            print("Error:", e)
            count += 1
            print(f"Error at sentence {i}")
            print(f"Current index: {current_idx}")
            print(f"Sentence length: {sentence_length}")
            print(f"Current start: {df.loc[current_idx].start}")
            print(
                f"Current end: {df.loc[current_idx + sentence_length - 1].end}"
            )

    return sentence_df


def list_files_by_type(
    data_dir_path: Path, file_types: list[str]
) -> list[Path]:
    """List files in a directory based on the given file types.

    :param data_dir_path: Path to the directory containing the files.
    :param file_types: List of file types to search for.
    :return: List of files with the given file types.
    """
    files: list[Path] = []

    # Iterate over file types
    for file_type in file_types:
        files.extend(list(data_dir_path.glob(f"*.{file_type}")))

    return files
