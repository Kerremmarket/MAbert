"""Main file for intra-paragraph matching."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import parselmouth
import spacy
from parselmouth.praat import call
from tqdm import tqdm

from src.audio.praat import get_formant_values
from src.matching.intra_paragraph import intra_paragraph
from src.matching.parapgraph_wise import paragraphwise_matching
from src.matching.utils import (
    DistanceFunction,
    PersonSpeech,
    get_distance_function,
)

SEGMENT_SIMILARITY_THRESHOLD = 0.8


def main() -> None:
    """Main script."""
    data_path = Path("data/example_data")
    nlp = spacy.load("en_core_web_sm")
    speech_output_path = Path("speech_output.json")
    tqdm_bar = tqdm(list(data_path.glob("2012")))
    # Iterate over the data path and
    # find the whisper_output and pdf_output files.
    for year in tqdm_bar:
        # Check if the year is a directory
        if not year.is_dir():
            continue

        # Iterate over the year directory and
        # find the whisper_output and pdf_output files
        for file in year.iterdir():
            if "Audio Transcript" in file.name and file.suffix == ".json":
                # If Audio Transcript is in the name,
                # it is the whisper_output file
                whisper_output_path = file
            elif file.suffix == ".json":
                # If the file is a json file, it is the pdf_output file
                pdf_path = file
            elif file.suffix == ".mp3":
                # If the file is a mp3 file, it is the audio file
                audio_path = file

        # Read the pdf_output json file
        # This is the json file which is obtained by converting the pdf to text
        # TODO: Create something like pdf_to_text.py to convert the pdf to text
        with pdf_path.open("r", encoding="utf-8") as f:
            pdf_output: list[dict] = json.load(f)

        # Neccessary preprocessing for the pdf_output
        # for the paragraphwise matching
        for i, speech in enumerate(pdf_output):
            joined_sentence = " ".join(speech["sentences"])
            doc = nlp(joined_sentence)
            splitted_sentence = [sent.text for sent in doc.sents]
            # Sentence tokenization
            pdf_output[i]["tokenized_sentences"] = splitted_sentence
            # Join the sentences to a single string
            pdf_output[i]["joined_sentence"] = joined_sentence

        # Read the whisper_output json file
        with whisper_output_path.open("r", encoding="utf-8") as f:
            whisper_output: dict = json.load(f)

        # Conver segments to a df
        whisper_df = pd.DataFrame(whisper_output["segments"])
        # Get the distance function for the paragraphwise matching
        # TODO: Fix here, connect this to a config file
        distance_function_name = DistanceFunction.NORMALIZED_LEV
        distance_function = get_distance_function(distance_function_name)
        # Perform paragraphwise matching
        # Where we match the whole speeches of each person completely,
        # not sentence-wise. The speech may contain multiple paragraphs.
        # Output is a list of PersonSpeech objects
        data: list[PersonSpeech] = paragraphwise_matching(
            distance_function=distance_function,
            whisper_df=whisper_df,
            pdf_output=pdf_output,
        )

        # Save the data to a json file
        with speech_output_path.open("w", encoding="utf-8") as f:
            json.dump([speech.to_dict() for speech in data], f, indent=4)

        # Intra-paragraph matching, where we match the segments of the speeches.
        data = intra_paragraph(data)
        # Clean the data
        data = clean_data(data)
        # Create the final df
        result_df = create_final_df(data)
        # Create a new row at the and add the similarity stats
        result_df = add_sound_data(result_df, audio_file=audio_path)
        similarity_stats = get_similarity_stats(data)
        similarity_stats_df = pd.DataFrame([similarity_stats])
        # Add the similarity stats to the result_df
        result_df = pd.concat(
            [result_df, similarity_stats_df], ignore_index=True
        )
        # Save the result_df to a csv file
        result_df.to_csv(data_path / "result.csv", index=False)


def get_sound_data_from_praat(
    sound: parselmouth.Sound, start_time: float, end_time: float
) -> dict:
    """Get sound data from Praat for a given time interval."""
    # Load the sound file
    # Extract the intensity and pitch
    intensity = sound.to_intensity()
    pitch = sound.to_pitch()
    # Get the intensity values within the specified time range
    intensity_values = call(
        intensity, "Get mean", start_time, end_time, "energy"
    )
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0)
    pulses = call([sound, pitch], "To PointProcess (cc)")
    voice_report = call(
        [sound, pitch, pulses],
        "Voice report",
        0.0,
        0.0,
        75,
        600,
        1.3,
        1.6,
        0.03,
        0.45,
    ).split(chr(10))
    # _, f1_values, f2_values, f3_values = get_formant_values(sound)

    data = {}
    # # Get the mean of each formant and add it to the data
    # for i, formant_values in enumerate([f1_values, f2_values, f3_values]):
    #     if len(formant_values) == 0:
    #         mean_formant = 0
    #     else:
    #         mean_formant = sum(formant_values) / len(formant_values)
    #     data[f"f{i+1}"] = mean_formant

    for line in voice_report:
        if ":" in line:
            parts = line.split(":")
            if parts[1] == "":
                continue
            feature: str = parts[0].strip().replace("'", "")
            if feature.startswith("From"):
                continue
            value = parts[1].strip().replace("'", "")
            data[feature] = value

    return data
    pitch_values = call(pitch, "Get mean", start_time, end_time, "Hertz")

    return {"sound_intensity": intensity_values, "sound_pitch": pitch_values}


def add_sound_data(result_df: pd.DataFrame, audio_file: Path) -> pd.DataFrame:
    """Add sound data to the result df."""
    # Initialize new columns in the result_df
    sound = parselmouth.Sound(str(audio_file))
    total_duration = sound.get_total_duration()
    # Iterate through each row of the result_df
    for idx, row in tqdm(list(result_df.iterrows())):
        # Check if the sentence_start and sentence_end columns are not empty
        if pd.isnull(row["sentence_start"]) or pd.isnull(row["sentence_end"]):
            continue
        start_time = time_to_seconds(row["sentence_start"])
        end_time = time_to_seconds(row["sentence_end"])
        start_time = max(0, start_time)
        end_time = min(total_duration, end_time)
        sound_part = sound.extract_part(
            from_time=start_time, to_time=end_time, preserve_times=True
        )
        # Get the sound data from Praat
        try:
            sound_data = get_sound_data_from_praat(
                start_time=start_time, end_time=end_time, sound=sound_part
            )
        except parselmouth.PraatError as e:
            print(f"Error in Praat: {e}")
            sound_data = {}

        for key, value in sound_data.items():
            result_df.at[idx, key] = value

    return result_df


def create_final_df(data: list[PersonSpeech]) -> pd.DataFrame:
    """Create the final df."""
    result_df = pd.DataFrame(
        columns=[
            "orig",
            "best_match",
            "score",
            "sentence_start",
            "sentence_end",
            "person",
            "title",
            "matched_segment",
        ]
    )
    for person_speech in data:
        if person_speech.intra_paragraph_match is None:
            continue
        for matched_segment in person_speech.intra_paragraph_match:
            new_row = pd.DataFrame(
                {
                    "orig": [matched_segment["orig"]],
                    "best_match": [matched_segment["best_match"]],
                    "score": [matched_segment["score"]],
                    "sentence_start": [matched_segment["sentence_start"]],
                    "sentence_end": [matched_segment["sentence_end"]],
                    "person": [person_speech.person],
                    "title": [person_speech.title],
                    "matched_segment": [matched_segment["matched_segment"]],
                }
            )

            result_df = pd.concat([result_df, new_row], ignore_index=True)

    return result_df


def get_similarity_stats(data: list[PersonSpeech]) -> dict:
    """Get similarity stats."""
    all_similarities = []
    for person_speech in data:
        if person_speech.intra_paragraph_match is None:
            continue
        for matched_segment in person_speech.intra_paragraph_match:
            similarity = matched_segment["score"]
            all_similarities.append(similarity)

    # Return the average and the number of values that are over the threshold
    avg_similarity = sum(all_similarities) / len(all_similarities)
    over_threshold = len(
        [sim for sim in all_similarities if sim > SEGMENT_SIMILARITY_THRESHOLD]
    )
    return {"avg_similarity": avg_similarity, "over_threshold": over_threshold}


def clean_data(data: list[PersonSpeech]) -> list[PersonSpeech]:
    """Clean the data."""
    for person_speech in data:
        if person_speech.intra_paragraph_match is None:
            continue
        person_speech.title = fix_title(person_speech)

    return data


def fix_title(person_speech: PersonSpeech) -> str:
    """Fix the title.

    Specific function to fix the title of the person_speech object.
    Only implemented for the operator. TODO: Implement for other titles.
    """
    if person_speech.person.lower() == "operator":
        return "Operator"
    return person_speech.title


def time_to_seconds(time_str: str) -> float:
    """Convert time string in HH:MM:SS.sss format to seconds."""
    parts = time_str.split(":")
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    return hours * 3600 + minutes * 60 + seconds


if __name__ == "__main__":
    main()
