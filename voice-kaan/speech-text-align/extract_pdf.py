"""Extract text from a PDF file using the PDFExtractor class."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils.pdf import PDFExtractor


def main() -> None:
    """Main script."""
    pdf_path = Path(
        "data/sampledata/2021/1/Baxter International Inc."
        "_Earnings Call_2021-02-04_English.pdf"
    )
    pdf_path = Path(
        "data/sampledata/2017/1/Walmart Inc."
        "_Earnings Call_2017-11-16_English.pdf"
    )
    pdf_path = Path(
        "data/sampledata/2022/1/Whirlpool Corporation_Earnings Call"
        "_2022-10-21_English.pdf"
    )
    group_info = get_pdf_group_info(pdf_path)
    year_info = get_pdf_year_info(pdf_path)

    # Extract the pdf transcript and metadata
    pdf_extractor = PDFExtractor(
        pdf_path, font_group=group_info, year=year_info
    )
    pdf_output, _ = pdf_extractor.extract_transcript_and_metadata(
        join_sentences=True, tokenize_sentences=True
    )
    with pdf_path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(pdf_output, f, indent=4)


def get_pdf_year_info(pdf_path: Path) -> int:
    """Get the year info from the pdf path."""
    return int(pdf_path.parts[2])


def get_pdf_group_info(pdf_path: Path) -> int:
    """Get the group info from the pdf path."""
    return int(pdf_path.parts[3])


if __name__ == "__main__":
    main()
