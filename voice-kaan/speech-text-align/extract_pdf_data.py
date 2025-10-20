from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.utils.pdf import PDFExtractor


def read_font_info(year, pdf_font_info_dir):
    """Read and classify font info from a CSV."""
    pdf_font_info_year_path = pdf_font_info_dir / f"output_{year}.csv"
    return pd.read_csv(pdf_font_info_year_path, index_col=0)


def get_pdf_group_info(pdf_path, font_info_df):
    """Get the group info from the pdf."""
    # TODO: Fix this
    row = font_info_df.loc[pdf_path.stem]
    return int(row["Group"]) if not pd.isnull(row["Group"]) else 1


def get_pdf_output(pdf_path, year, pdf_font_info_dir):
    """Get the pdf output."""
    font_info_df = read_font_info(
        year=year, pdf_font_info_dir=pdf_font_info_dir
    )
    group_idx = get_pdf_group_info(pdf_path=pdf_path, font_info_df=font_info_df)
    return extract_pdf(pdf_path=pdf_path, year=year, group=group_idx)


def extract_pdf(pdf_path: Path, year: int, group: int) -> None:
    """Extracts the pdf transcript and metadata."""
    # Extract the pdf transcript and metadata
    pdf_extractor = PDFExtractor(pdf_path, font_group=group, year=year)
    pdf_output, metadata = pdf_extractor.extract_transcript_and_metadata(
        join_sentences=True, tokenize_sentences=True
    )
    return pdf_output, metadata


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
            # Get the pdf path
            pdf_output, pdf_metadata = get_pdf_output(
                pdf_path=pdf_file_path,
                year=year,
                pdf_font_info_dir=pdf_font_info_dir,
            )
        # Error Handling
        except FileNotFoundError as file_error:
            print(
                f"Error processing {whisper_transcript_file_path}: {file_error}"
            )
        except UnboundLocalError as unbound_error:
            print(f"Error processing {pdf_file_path}: {unbound_error}")
        except ZeroDivisionError as zero_error:
            print(f"Error processing {pdf_file_path}, zero error: {zero_error}")
        # except KeyError as key_error:
        #     print(f"Error processing {pdf_file_path}, key error: {key_error}")


def main():
    audio_pdf_match_file_path = Path("./data/Audio - PDF Match.xlsx")
    audio_pdf_match_df = pd.read_excel(audio_pdf_match_file_path)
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


if __name__ == "__main__":
    main()
