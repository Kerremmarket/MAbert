"""Main file for intra-paragraph matching."""

from __future__ import annotations

import logging
from pathlib import Path

from src.utils.pdf import PDFExtractor


def main() -> None:
    """Main script."""
    pdf_path = Path(
        "data/sampledata/2023/1/QUEST DIAGNOSTICS INCORPORATED FQ2 2023 EARNINGS CALL JUL 26, 2023.pdf"
    )
    pdf_path = Path(
        "data/sampledata/2020/2/W. R. BERKLEY CORPORATION FQ4 2019 EARNINGS CALL JAN 28, 2020.pdf"
    )
    group_info = get_pdf_group_info(pdf_path)
    year_info = get_pdf_year_info(pdf_path)
    # Extract the pdf transcript and metadata
    pdf_extractor = PDFExtractor(
        pdf_path, font_group=group_info, year=year_info
    )
    df = pdf_extractor.get_sentence_tokenized_transcript()
    df.to_csv("result.csv", index=False)


def get_pdf_year_info(pdf_path: Path) -> int:
    """Get the year info from the pdf path."""
    return int(pdf_path.parts[2])


def get_pdf_group_info(pdf_path: Path) -> int:
    """Get the group info from the pdf path."""
    return int(pdf_path.parts[3])


if __name__ == "__main__":
    main()
