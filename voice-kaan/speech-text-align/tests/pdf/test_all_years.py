"""Test Script for PDFExtractor class"""

import sys
from pathlib import Path
import os

from tqdm import tqdm

# Get the current working directory
cwd = os.getcwd()

# Add the parent directory of the current working directory to the Python import path
sys.path.insert(0, "/Users/kaankale/Desktop/Projects/speech-text-align")

# Now you can import your module
from src.utils.pdf import PDFExtractor  # pylint: disable=wrong-import-position
from tests.pdf.font_dicts import font_dicts  # pylint: disable=wrong-import-position


def main():
    """Main Script"""
    sample_data_dir_path = (
        "/Users/kaankale/Desktop/Projects/speech-text-align/data/sampledata"
    )
    output_dir_path = "data/pdf_extraction_sample_outputs"

    for year in tqdm(range(2012, 2020)):
        for group in range(1, 3):
            year_str: str = str(year)
            group_str: str = str(group)

            print(f"Processing {year} - {group}")
            year_group_dir_path = Path(sample_data_dir_path) / year_str / group_str

            # List all the files in the directory and iterate, it is a Path object
            for file_path in year_group_dir_path.iterdir():
                # Create sample_outputs/year/group directory if it does not exist
                output_group_dir_path = Path(output_dir_path) / year_str / group_str
                output_group_dir_path.mkdir(parents=True, exist_ok=True)
                if file_path.suffix == ".pdf":
                    font_dict = font_dicts[year_str][group_str]
                    extract_and_save_pdf(file_path, font_dict, output_group_dir_path)

def main2():
    file_path = Path("data/sampledata/2019/2/UNITED AIRLINES HOLDINGS, INC. FQ4 2018 EARNINGS CALL JAN 16, 2019.pdf")
    font_dict = font_dicts["2019"]["2"]
    output_path = Path("data/pdf_extraction_sample_outputs/2019/2")
    extract_and_save_pdf(file_path, font_dict, output_path)
    
def extract_and_save_pdf(file_path: Path, font_dict: dict, output_path: Path) -> None:
    pdf_extractor = PDFExtractor(file_path, font_dict)

    df = pdf_extractor.get_sentence_tokenized_transcript()
    output_path = output_path / file_path.with_suffix(".csv").name
    # Check if the output file already exists
    if output_path.exists():
        print(f"Output file already exists: {output_path}")
    else:
        df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main2()
