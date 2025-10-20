from __future__ import annotations

import contextlib
import io
import json
import os
import string
from datetime import datetime
from pathlib import Path

import librosa
import soundfile as sf
import pandas as pd
import parselmouth
import spacy
from parselmouth.praat import call
from tqdm import tqdm
try:
    from wurlitzer import sys_pipes  # type: ignore
except Exception:  # Fallback when wurlitzer is unavailable (e.g., Windows)
    class sys_pipes:  # type: ignore
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

from src.matching.intra_paragraph import intra_paragraph
from src.matching.parapgraph_wise import paragraphwise_matching
from src.matching.utils import (
    DistanceFunction,
    PersonSpeech,
    get_distance_function,
)
from src.utils.pdf import PDFExtractor

SEGMENT_SIMILARITY_THRESHOLD = 0.8
nlp = spacy.load("en_core_web_sm")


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


def get_sound_data_from_praat(
    sound: parselmouth.Sound, start_time: float, end_time: float
) -> dict:
    """Get sound data from Praat for a given time interval."""
    data = {}

    # Suppress output by redirecting stdout and stderr
    with (
        open(os.devnull, "w") as devnull,
        contextlib.redirect_stdout(devnull),
        contextlib.redirect_stderr(devnull),
    ):
        try:
            # Extract the intensity and pitch
            intensity = sound.to_intensity()
            pitch = sound.to_pitch()
            # Get the intensity values within the specified time range
            intensity_values = call(
                intensity, "Get mean", start_time, end_time, "energy"
            )
            data["sound_intensity"] = intensity_values

            harmonicity = call(
                sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0
            )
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

            # Get the mean pitch
            pitch_values = call(
                pitch, "Get mean", start_time, end_time, "Hertz"
            )
            data["sound_pitch"] = pitch_values

        except ZeroDivisionError as e:
            print(f"ZeroDivisionError occurred: {e}")
            # Handle the error or set default values
            data["sound_intensity"] = 0
            data["sound_pitch"] = 0
        except Exception as e:
            print(f"An error occurred: {e}")
            # Handle other exceptions or re-raise
            raise

    return data


def extract_pdf(pdf_path: Path, year: int, group: int) -> None:
    """Extracts the pdf transcript and metadata."""
    # Extract the pdf transcript and metadata
    pdf_extractor = PDFExtractor(pdf_path, font_group=group, year=year)
    pdf_output, _ = pdf_extractor.extract_transcript_and_metadata(
        join_sentences=True, tokenize_sentences=True
    )
    return pdf_output


def read_font_info(year, pdf_font_info_dir):
    """Read and classify font info from a CSV."""
    pdf_font_info_year_path = pdf_font_info_dir / f"output_{year}.csv"
    return pd.read_csv(pdf_font_info_year_path, index_col=0)


def get_pdf_group_info(pdf_path, font_info_df):
    """Get the group info from the pdf."""
    # TODO: Fix this
    try:
        row = font_info_df.loc[pdf_path.stem]
        return int(row["Group"]) if not pd.isnull(row["Group"]) else 1
    except KeyError:
        return 1


def get_pdf_output(pdf_path, year, pdf_font_info_dir):
    """Get the pdf output."""
    font_info_df = read_font_info(
        year=year, pdf_font_info_dir=pdf_font_info_dir
    )
    group_idx = get_pdf_group_info(pdf_path=pdf_path, font_info_df=font_info_df)
    return extract_pdf(pdf_path=pdf_path, year=year, group=group_idx)


def get_sound_data_from_praat_old(
    sound: parselmouth.Sound, start_time: float, end_time: float
) -> dict:
    """Get sound data from Praat for a given time interval."""
    # Load the sound file
    # Extract the intensity and pitch
    intensity = sound.to_intensity()
    pitch = sound.to_pitch()
    # Get the intensity values within the specified time range
    intensity_values = call(
        intensity,
        "Get mean",
        start_time,
        end_time,
        "energy",
        capture_output=True,
    )
    harmonicity = call(
        sound, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0, capture_output=True
    )
    pulses = call([sound, pitch], "To PointProcess (cc)", capture_output=True)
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
        capture_output=True,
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


def final_func_old(year):
    # Whisper JSON dir and pdf output dir for the specific year
    whisper_output_dir = audio_data_dir / str(year) / "extracted_transcript"
    audio_dir = audio_data_dir / str(year) / "recordings"
    result_dir = audio_data_dir / str(year) / "result"
    result_dir.mkdir(exist_ok=True)
    pdf_year_dir = pdf_data_dir / str(year)

    # Iterate through the dir
    for whisper_transcript_file in tqdm(whisper_output_dir.glob("*.json")):
        try:
            result_path = result_dir / f"{whisper_transcript_file.stem}.csv"
            if result_path.exists():
                continue
            # Get the audio path
            audio_path = (audio_dir / whisper_transcript_file.name).with_suffix(
                ".mp3"
            )
            if not audio_path.exists():
                print(f"No audio found for {audio_path}")
                continue
            # Get the pdf path
            # Split the name
            parts = whisper_transcript_file.stem.split("_Audio Transcript_")

            # The first part is the company name, the second part is the date string
            company_name = remove_punctuation(
                parts[0].upper(), exceptions=["-"]
            ).split()
            company_name = "*" + "*".join(company_name)
            date_string = parts[1].split("_")[0]

            # Convert the date string back to a datetime object
            call_date = datetime.strptime(date_string, "%Y-%m-%d")

            # Format the call_date_string
            call_date_string = call_date.strftime("%b %d, %Y").upper()
            pdf_paths = tuple(
                pdf_year_dir.glob(f"{company_name}*{call_date_string}*.pdf")
            )
            if len(pdf_paths) == 0:
                print(f"No pdf found for {company_name} on {call_date_string}")
                continue

            if len(pdf_paths) > 1:
                print(
                    f"Multiple pdfs found for {company_name} on {call_date_string}"
                )
                continue

            # Get the pdf path
            pdf_path = pdf_paths[0]
            pdf_output = get_pdf_output(
                pdf_path=pdf_path,
                year=year,
                pdf_font_info_dir=pdf_font_info_dir,
            )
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
            with whisper_transcript_file.open("r", encoding="utf-8") as f:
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
            result_df.to_csv(result_path, index=False)

        except Exception as e:
            print(f"Error processing {whisper_transcript_file}: {e}")


@contextlib.contextmanager
def suppress_output():
    """Suppress all output, including that from C extensions."""
    with (
        io.StringIO() as buf,
        contextlib.redirect_stdout(buf),
        contextlib.redirect_stderr(buf),
    ):
        with sys_pipes():
            yield


def final_func(
    year: int,
    whisper_output_dir: Path,
    pdf_data_dir: Path,
    result_dir: Path,
    audio_pdf_match_df: pd.DataFrame,
    pdf_font_info_dir: Path,
):
    # Whisper JSON dir and pdf output dir for the specific year
    num_nan_pdfs = 0
    # Whisper JSON dir and pdf output dir for the specific year

    # Create the result dir
    result_dir.mkdir(exist_ok=True)

    # Filter the ones that has this year
    df_year = audio_pdf_match_df[audio_pdf_match_df["Year"] == year]
    # Iterate through each row
    for index, row in tqdm(list(df_year.iterrows())):
        try:
            audio_file_name = Path(row["File Name"])
            audio_file_path = Path(
                f"./data/recordings/{year}/{audio_file_name}"
            )
            if not audio_file_path.exists():
                print(
                    f"Audio file {audio_file_path} does not exist for year {year}"
                )
                continue

            whisper_transcript_file_path = (
                whisper_output_dir / audio_file_path.name
            ).with_suffix(".json")

            if not whisper_transcript_file_path.exists():
                print(
                    f"Whisper transcript file {whisper_transcript_file_path} does not exist."
                )

            result_path = (
                result_dir / f"{whisper_transcript_file_path.stem}.csv"
            )
            if result_path.exists():
                continue

            # Get the PDF File Name
            pdf_file_name = row["PDF File Name"]
            # Check if pdf_file_name is nan
            if pd.isna(pdf_file_name):
                print(
                    f"PDF file name is nan for the transcript {audio_file_path.name}."
                )
                print(f"Year: {year}")
                num_nan_pdfs += 1
                continue

            # Get the PDF File Path
            pdf_file_path: Path = pdf_data_dir / pdf_file_name
            # Check if pdf_file_path exists
            if not pdf_file_path.exists():
                print(
                    f"PDF file {pdf_file_path} does not exist for year {year}"
                )
                continue

            # Check if the audio is 16kHz, if not convert it
            # If it is pass the iteration
            y, sr = librosa.load(audio_file_path, sr=None)
            if sr != 16000:
                y_resampled = librosa.resample(y, sr, 16000)
                audio_file_path = audio_file_path.with_suffix(".wav")
                sf.write(str(audio_file_path), y_resampled, 16000)

            # Get the pdf path
            pdf_output = get_pdf_output(
                pdf_path=pdf_file_path,
                year=year,
                pdf_font_info_dir=pdf_font_info_dir,
            )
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
            with whisper_transcript_file_path.open("r", encoding="utf-8") as f:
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
            # Intra-paragraph matching, where we match the segments of the speeches.
            data = intra_paragraph(data)
            # Clean the data
            data = clean_data(data)
            # Create the final df
            result_df = create_final_df(data)
            # Create a new row at the and add the similarity stats
            with suppress_output():
                result_df = add_sound_data(
                    result_df, audio_file=audio_file_path
                )
            similarity_stats = get_similarity_stats(data)
            similarity_stats_df = pd.DataFrame([similarity_stats])
            # Add the similarity stats to the result_df
            result_df = pd.concat(
                [result_df, similarity_stats_df], ignore_index=True
            )

            print("Saving:", result_path)
            # Save the result_df to a csv file
            result_df.to_csv(result_path, index=False)

        # Error Handling
        except FileNotFoundError as file_error:
            print(
                f"Error processing {whisper_transcript_file_path}: {file_error}"
            )
        except UnboundLocalError as unbound_error:
            print(f"Error processing {pdf_file_path}: {unbound_error}")
        except ZeroDivisionError as zero_error:
            print(f"Error processing {pdf_file_path}, zero error: {zero_error}")
        except ValueError as value_error:
            print(
                f"Error processing {pdf_file_path}, value error: {value_error}"
            )


# def process_year(year):
#     final_func(year=year)


def pdf_extraction_worker(
    year: int, pdf_data_dir: Path, pdf_font_info_dir: Path
) -> None:
    # Read Audio - PDF Match.xlsx file
    audio_pdf_match_file_path = Path("./data/Audio - PDF Match.xlsx")
    audio_pdf_match_df = pd.read_excel(audio_pdf_match_file_path)

    # Merge the columns named "File Name" and "Recordings Path"
    # to make them a single path for each row.
    audio_pdf_match_df["Full Path"] = (
        audio_pdf_match_df["Recordings Path"].astype(str)
        + "/"
        + audio_pdf_match_df["File Name"].astype(str)
    )
    # Parse the data column which is in this
    # format "2012-10-25"  to extract the year

    # Assuming 'df' is your DataFrame and
    # the column with the date is named 'Date'
    # You can replace 'Date' with the actual column name if it's different.
    audio_pdf_match_df["Year"] = pd.to_datetime(
        audio_pdf_match_df["Date"]
    ).dt.year

    # Filter the ones that has this year
    df_year = audio_pdf_match_df[audio_pdf_match_df["Year"] == year]
    print(len(df_year))
    # Iterate through each row
    num_nan_pdfs = 0

    # i = 0
    # j = 0
    for _, row in tqdm(list(df_year.iterrows())):
        audio_file_path = Path(row["Full Path"])
        # result_file_path = Path(
        #     f"./data/final_result/2021/{audio_file_path.stem}.csv"
        # )
        # if result_file_path.exists():
        #     i += 1
        # else:
        #     j += 1
        # continue
        # Get the PDF File Name
        pdf_file_name = row["PDF File Name"]
        # Check if pdf_file_name is nan
        if pd.isna(pdf_file_name):
            print(
                f"PDF file name is nan for the transcript {audio_file_path.name}."
            )
            print(f"Year: {year}")
            num_nan_pdfs += 1
            continue

        # Get the PDF File Path
        pdf_file_path: Path = pdf_data_dir / pdf_file_name
        # Check if pdf_file_path exists
        if not pdf_file_path.exists():
            print(f"PDF file {pdf_file_path} does not exist for year {year}")
            break
        # Get the pdf path

        font_info_df = read_font_info(
            year=year, pdf_font_info_dir=pdf_font_info_dir
        )
        group_idx = get_pdf_group_info(
            pdf_path=pdf_file_path, font_info_df=font_info_df
        )
        pdf_extractor = PDFExtractor(
            pdf_file_path, font_group=group_idx, year=year
        )
        pdf_transcript, pdf_metadata = (
            pdf_extractor.extract_transcript_and_metadata(
                join_sentences=True, tokenize_sentences=True
            )
        )
        print(pdf_transcript, pdf_metadata)
        break
    # print(i, j)


def main() -> None:
    """Main function."""
    # Read Audio - PDF Match.xlsx file
    audio_pdf_match_file_path = Path("./data/Audio - PDF Match.xlsx")

    # pdf_extraction_worker(
    #     year=2021,
    #     pdf_data_dir=Path("./data/pdf_data"),
    #     pdf_font_info_dir=Path("./data/PDF_FONT_INFO_V2/CSV"),
    # )
    # return
    audio_pdf_match_df = pd.read_excel(audio_pdf_match_file_path)

    # Merge the columns named "File Name" and "Recordings Path"
    # to make them a single path for each row.
    # audio_pdf_match_df["Full Path"] = (
    #     audio_pdf_match_df["Recordings Path"].astype(str)
    #     + "/"
    #     + audio_pdf_match_df["File Name"].astype(str)
    # )
    # Parse the data column which is in this
    # format "2012-10-25"  to extract the year

    # Assuming 'df' is your DataFrame and
    # the column with the date is named 'Date'
    # You can replace 'Date' with the actual column name if it's different.
    audio_pdf_match_df["Year"] = pd.to_datetime(
        audio_pdf_match_df["Date"]
    ).dt.year

    final_func(
        2021,
        Path(f"./data/whisper_transcripts/{2021}"),
        Path("./data/pdf_data"),
        Path(f"./data/final_result/{2021}"),
        audio_pdf_match_df,
        Path("./data/pdf_font_info"),
    )
    #
    # pdf_font_info_dir = Path("/content/drive/MyDrive/ECC/PDF Data/PDF_FONT_INFO_V2/CSV")
    # audio_data_dir = Path("/content/drive/MyDrive/ECC/AUDIO")
    #

    # prompt: How many script can I run simultaneously, is it the same as the number of cores, if so how can I see the number of cores

    # Check the number of CPU cores

    # multiprocessing.cpu_count()

    # # Run the get_pdf_output in parallel for different parameter values
    # # Assuming you want to process years 2018 to 2022
    # # years = list(range(2019, 2024))
    # years = [2021, 2022]
    # # Create a pool of worker processes
    # pool = multiprocessing.Pool()

    # # Process each year in parallel
    # pool.map(process_year, years)

    # # Close the pool and wait for all processes to finish
    # pool.close()
    # pool.join()


if __name__ == "__main__":
    # pdf_font_info_dir = Path("data/pdf_font_info")
    # pdf_extraction_worker(
    #     year=2021,
    #     pdf_data_dir=Path("data/pdf_data"),
    #     pdf_font_info_dir=pdf_font_info_dir,
    # )
    main()
