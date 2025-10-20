from __future__ import annotations

import logging


from pathlib import Path

import pdfplumber
from pypdf import PdfReader, PdfWriter
from tqdm import tqdm


def main() -> None:
    pass


def split_pdf_files(pdf_path: Path, output_dir: Path) -> None:
    """Splits the unified pdf file into separate pdf files.

    Each containing a different company's data

    Args:
        pdf_path (str): Path to the pdf file
        output_dir (str): Path to the directory to save the
        splitted pdf files
    """
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages
        len_pages: int = len(pages)
        # Initialize the company_data list
        company_data: list[dict] = []
        company_data = []
        idx: int = len_pages - 1
        while True:
            page = pages[idx]
            lines: list = page.extract_text_lines()

            # TODO: Why do we use such a loop?
            for j in range(3, 0, -1):
                possible_page_number = lines[-j]["text"].split()[-1].strip()
                # Check if the last word is a number
                if possible_page_number.isdigit():
                    page_number = possible_page_number
            # If the page number is 1, do not add it to the company_data
            if page_number == "1":
                pass
            else:
                company_data.append({"idx": idx, "text": lines[0]["text"]})
            idx -= int(page_number)
            # If the idx is -1, break the loop
            if idx == -1:
                break

    # Change print statements with logging
    logging.info("Saving PDF!")

    ###
    for i, data in enumerate(tqdm(company_data)):
        text_data: str = data["text"]
        text_data = text_data.replace("/", "-")
        output_filename = output_dir / f"{text_data}.pdf"
        # Determine the start index
        if i == len(company_data) - 1:
            start = 0
        else:
            start = company_data[i + 1]["idx"] + 1

        end: int = data["idx"]

        # Save the pdf
        pdf_reader = PdfReader(pdf_path)
        pdf_writer = (
            PdfWriter()
        )  # we want to reset this when starting a new pdf
        for idx in range(start, end + 1):
            pdf_writer.add_page(pdf_reader.pages[idx])
        with output_filename.open("wb") as out:
            pdf_writer.write(out)


if __name__ == "__main__":
    main()
