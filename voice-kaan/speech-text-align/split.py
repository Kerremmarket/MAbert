from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING

import pandas as pd
import pdfplumber
from pypdf import PdfReader, PdfWriter
from tqdm import tqdm

if TYPE_CHECKING:
    from pathlib import Path


def split_pdf_files(pdf_path: Path, output_dir: Path) -> None:
    """Splits a unified PDF file into separate PDF files.

    Splits a unified PDF file into separate PDF files
    each containing data for a different company.

    This method takes a single, unified PDF file that contains
    data for multiple companies and splits it
    into individual PDF files. Each new PDF file corresponds to a different
    company's data as determined by the structure of the original PDF.
    The method saves these split PDF files to a specified output directory.

    The method identifies the start and end pages for each company's data
    based on the page numbers and text content extracted from each page.
    It then writes these pages to separate PDF files named after
    the company names (or other distinguishing text).

    Args:
        pdf_path (Path): The path to the unified PDF file
        that needs to be split.
        output_dir (Path): The directory where the split
        PDF files will be saved. Each file will be named based on the
        company's name or other identifying text extracted from the PDF content.

    Workflow:
        1. Open the PDF file using pdfplumber and extract the pages.
        2. Initialize an empty list to store data for
        each company's PDF (company_data).
        3. Start from the last page and iterate backwards
        to identify company-specific sections:
        a. Extract text lines from each page and look for
        page numbers near the end of the text.
        b. If a valid page number is found and it's not "1",
        store the page index and company identifier text.
        4. Continue until all sections are identified or
        the start of the PDF is reached.
        5. Use the PyPDF2 library to create new PDF files for each company:
        a. For each identified section, determine the start and end pages.
        b. Create a new PDF writer and add the relevant pages.
        c. Save the new PDF file in the specified output directory.

    Notes:
        - This function assumes that the last few lines of
        each page contain the page number.
        - The method employs a reverse iteration starting from
        the last page of the PDF to determine
        the boundaries of each company's data section.
        This approach is necessary because
        the format of the last page often varies,
        making it challenging to consistently identify or extract page numbers.
        By starting from the end and working backwards,
        the method can reliably locate the first page of each company's section.
        This process continues iteratively until
        the start of the PDF is reached,
        ensuring that all company-specific sections are accurately
        identified and separated.
        - It uses `tqdm` to display a progress bar for the
        file splitting process.

    Raises:
        FileNotFoundError: If the specified PDF file or output
        directory does not exist.
        ValueError: If the PDF content cannot be parsed or
        if the page numbering format is unexpected.
    """
    # This can be changed to a different value if the page number
    # is not at the end
    check_page_number_from = 3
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

            # Check the last n lines for possible page numbers
            for j in range(check_page_number_from, 0, -1):
                possible_page_number: str = (
                    lines[-j]["text"].split()[-1].strip()
                )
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


def match_pdf_excel(
    pdf_path: Path,
    xls_path: Path,
    pdf_correct_dict: dict[str, str] | None = None,
) -> None:
    """Matches company names extracted from a PDF.

    Matches company names extracted from a PDF
    with those listed in an Excel file.
    This function reads a PDF file and an Excel file
    to match company names between the two.
    It extracts company names from the PDF file by
    analyzing the text content and page structure,
    then compares these names against a list of
    company names found in a specified column of the Excel file.
    The function stores the matching company names in a dictionary,
    where the keys are company names from the
    PDF and the values are the corresponding names from the Excel file.

    If a pre-existing dictionary is provided via the
    `pdf_correct_dict` parameter, the function will update
    it with new matches. Otherwise, it initializes a new dictionary
    for this purpose.

    Args:
        pdf_path (Path): The path to the PDF file containing company
        data to be matched.
        xls_path (Path): The path to the Excel file that contains a
        list of company names to match against.
        pdf_correct_dict (dict[str, str] | None, optional): An optional
        dictionary to store the matched company names.
        If not provided, an empty dictionary is initialized. Default is None.

    Workflow:
        1. Open the PDF file using pdfplumber to extract text and
        identify company names.
        2. Start from the last page and iterate backwards to find
        the sections of each company's data:
           a. For each page, extract lines of text and attempt
           to identify a page number near the end.
           b. If a valid page number is found (and is not "1"),
           the company name and page index are recorded.
           c. Repeat the process in reverse until
           all relevant sections are identified.
        3. Read the Excel file using pandas and locate
        the section labeled "Transcript Information".
        4. Extract company names listed under
        the "Transcript Information" header.
        5. Use regular expressions to clean and normalize
        the company names from both the PDF and Excel file.
        6. Compare and match the names, updating
        the `pdf_correct_dict` with each match found.

    Notes:
        - The function assumes a specific structure in both
        the PDF and Excel files, where company names
          and relevant text are located in predictable positions.
        - The loop uses a reverse iteration approach similar
        to `split_pdf_files` to handle varying formats
          and ensure accuracy in identifying sections.

    Raises:
        FileNotFoundError: If the specified PDF or Excel file does not exist.
        ValueError: If the PDF or Excel content cannot be parsed or
        if unexpected data formats are encountered.

    Returns:
        dict[str, str]: A dictionary mapping company names from
        the PDF to their corresponding names in the Excel file.

    Example:
        >>> pdf_path = Path("/path/to/unified.pdf")
        >>> xls_path = Path("/path/to/company_list.xlsx")
        >>> matches = YourClass.match_pdf_excel(pdf_path, xls_path)
        >>> print(matches)
        {'company_name_from_pdf': 'company_name_from_excel', ...}
    """
    if pdf_correct_dict is None:
        pdf_correct_dict = {}
    check_page_number_from = 3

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

            for j in range(check_page_number_from, 0, -1):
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

    company_data = company_data[::-1]
    df = pd.read_excel(xls_path)

    # Find the cell in the first column that
    # has Transcript Information in it, then get the company names under it
    transcript_info = df[df.iloc[:, 0] == "Transcript Information"]
    company_names = df.iloc[transcript_info.index[0] + 1 :, 0]
    company_names = company_names.dropna()

    # Split and get the first part from this -> "Q*Earnings Call",
    # * can be anything
    # How can I do this kind of fuzzy split?

    for i, company_name_ in enumerate(company_names):
        company_name = (
            re.split(r"\s*Q\d\s\d+", company_name_)[0].rsplit(",", 1)[0].lower()
        )
        with contextlib.suppress(IndexError):
            pdf_correct_dict[
                company_data[i]["text"].rsplit("FQ", 1)[0].strip().lower()
            ] = company_name

    return pdf_correct_dict
