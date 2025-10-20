from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pdfplumber
from pandas.core.indexes.base import InvalidIndexError
from tqdm import tqdm


def extract_column_data(df, marker, column_index):
    """Extracts data from a specified column in a DataFrame starting after a marker row.

    Parameters:
        df (pd.DataFrame): The DataFrame to extract data from.
        marker (str): The marker string to identify the starting point.
        column_index (int): The index of the column to extract data from.

    Returns:
        pd.Series: A pandas Series containing the extracted data.
    """
    marker_rows = df[df.iloc[:, column_index] == marker]
    if marker_rows.empty:
        logging.error(
            f"Marker '{marker}' not found in column {column_index + 1}."
        )
        return pd.Series(dtype=object)

    start_index = marker_rows.index[0] + 1
    data = df.iloc[start_index:, column_index].dropna().reset_index(drop=True)
    logging.info(f"Extracted {len(data)} entries for '{marker}'.")
    return data


def load_excel_data(xls_path):
    """Loads data from an Excel file.

    Parameters:
        xls_path (str): The path to the Excel file.

    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    try:
        df = pd.read_excel(xls_path)
        logging.info(f"Excel file '{xls_path}' loaded successfully.")
        return df
    except FileNotFoundError:
        logging.exception(f"File '{xls_path}' not found.")
        return pd.DataFrame()
    except Exception as e:
        logging.exception(f"An error occurred while reading '{xls_path}': {e}")
        return pd.DataFrame()


def process_data(df, pdf_path):
    """Processes the DataFrame to extract company names and publication dates,
    checks for duplicates, and removes them.

    Parameters:
        df (pd.DataFrame): The DataFrame containing the data.
        pdf_path (str): The path to the associated PDF (for logging purposes).

    Returns:
        pd.DataFrame: The cleaned DataFrame with duplicates removed.
    """
    if df.empty:
        logging.error("The DataFrame is empty. Exiting processing.")
        return pd.DataFrame()

    # Extract company names and publication dates
    company_names = extract_column_data(df, "Transcript Information", 0)
    publication_dates = extract_column_data(df, "Publication Date", 1)

    # Validate data lengths
    if len(company_names) != len(publication_dates):
        logging.warning(
            f"Mismatch in data lengths: {len(company_names)} company names vs "
            f"{len(publication_dates)} publication dates.\nPDF Path: {pdf_path}"
        )
        # Optionally, handle the mismatch (e.g., truncate the longer list)
        min_length = min(len(company_names), len(publication_dates))
        company_names = company_names.iloc[:min_length]
        publication_dates = publication_dates.iloc[:min_length]
        logging.info(f"Data truncated to {min_length} entries each.")

    # Create combined DataFrame
    data = pd.DataFrame(
        {"Company Name": company_names, "Publication Date": publication_dates}
    )
    logging.info(f"Combined DataFrame created with {len(data)} entries.")

    # Identify duplicates
    duplicates = data[
        data.duplicated(subset=["Company Name", "Publication Date"], keep=False)
    ]
    if not duplicates.empty:
        logging.info(
            f"Found {duplicates['Company Name'].nunique()} duplicate entries. Removing duplicates."
        )
        print("Duplicate rows based on Company Name and Publication Date:")
        print(
            duplicates.sort_values(
                ["Company Name", "Publication Date"]
            ).to_string(index=False)
        )
        # Remove duplicates, keeping the first occurrence
        data = data.drop_duplicates(
            subset=["Company Name", "Publication Date"], keep="first"
        ).reset_index(drop=True)
        logging.info(f"Duplicates removed. {len(data)} unique entries remain.")
    else:
        logging.info(
            "No duplicates found based on Company Name and Publication Date."
        )

    return data


def abbreviation_handler(company_name):
    """Handles common abbreviations in company names and replaces them with full forms.

    Abbreviations handled:
    - "Co." -> "Company"
    - "Inc." -> "Incorporated"
    - "&" -> "and"
    - "Ltd." -> "Limited"
    - "Corp." -> "Corporation"
    - "Mfg." -> "Manufacturing"
    - "Intl." -> "International"
    """
    # Define a dictionary of abbreviations and their replacements
    abbreviations = {
        r"\bCo\.": "Company",
        r"\bInc\.": "Incorporated",
        r"\bLtd\.": "Limited",
        r"\bCorp\.": "Corporation",
        r"\bMfg\.": "Manufacturing",
        r"\bIntl\.": "International",
        r"\b&": "and",
    }
    if pd.isnull(company_name):  # Check if the company name is NaN
        return ""
    # Loop over the abbreviations and replace them in the company name (case-insensitive)
    for abbreviation, full_form in abbreviations.items():
        # Print debugging statement to check what part is being replaced
        company_name = re.sub(
            abbreviation, full_form, company_name, flags=re.IGNORECASE
        )

    return company_name


def parse_fq_standard(text):
    """Matches the standard fiscal quarter earnings call pattern with an optional year for the date.

    Pattern:
    COMPANY_NAME FQX YYYY EARNINGS CALL MONTH DAY, YEAR (Optional Year for the date)

    Examples:
    - YUM! BRANDS, INC. FQ4 2022 EARNINGS CALL FEB 08, 2023
    - WESTINGHOUSE AIR BRAKE TECHNOLOGIES CORPORA... FQ4 2022 EARNINGS CALL FEB 15,
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FQ\s*(\d+)\s*(\d{4})\s*EARNINGS CALL\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_quarter": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6) if match.group(6) else None,
        }
    return None


def parse_fy_standard(text):
    """Matches the fiscal year earnings call pattern with optional year.

    Pattern:
    COMPANY_NAME FY YYYY EARNINGS CALL MONTH DAY, YEAR (Optional Year)

    Examples:
    - ALLIANT ENERGY CORPORATION FY 2022 EARNINGS CALL FEB 24, 2023
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FY\s*(\d{4})\s*EARNINGS CALL\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_year": match.group(2),
            "month": match.group(3),
            "day": match.group(4),
            "date_year": match.group(5) if match.group(5) else None,
        }
    return None


def parse_fq_pre_recorded(text):
    """Matches the fiscal quarter pre-recorded earnings call pattern with optional year.

    Pattern:
    COMPANY_NAME FQX YYYY PRE RECORDED EARNINGS CALL MONTH DAY, YEAR (Optional Year)

    Examples:
    - THE J. M. SMUCKER COMPANY FQ3 2023 PRE RECORDED EARNINGS CALL FEB 28, 2023
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FQ\s*(\d+)\s*(\d{4})\s*PRE RECORDED EARNINGS CALL\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_quarter": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6) if match.group(6) else None,
        }
    return None


def parse_fh_standard(text):
    """Matches the fiscal half earnings call pattern.

    Pattern:
    COMPANY_NAME FHX YYYY EARNINGS CALL MONTH DAY, YEAR

    Examples:
    - SNAP-ON INCORPORATED FH1 2020 EARNINGS CALL JUL 31, 2020
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FH\s*(\d+)\s*(\d{4})\s*EARNINGS CALL\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_half": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6) if match.group(6) else None,
        }
    return None


def parse_preliminary_copy(text):
    """Matches the fiscal quarter earnings call with "PRELIMINARY COPY" at the end.

    Pattern:
    COMPANY_NAME FQX YYYY EARNINGS CALL - PRELIMINARY COPY MONTH DAY, YEAR (Optional Year)

    Examples:
    - REGIONS FINANCIAL CORPORATION FQ3 2020 EARNINGS CALL - PRELIMINARY COPY OCT 20, 2020
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FQ\s*(\d+)\s*(\d{4})\s*EARNINGS CALL\s*-\s*PRELIMINARY COPY\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_quarter": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6) if match.group(6) else None,
        }
    return None


def parse_guidance_update(text):
    """Matches the fiscal quarter earnings call with "GUIDANCE/UPDATE" at the end.

    Pattern:
    COMPANY_NAME GUIDANCE/UPDATE MONTH DAY, YEAR (Optional Year)

    Examples:
    - VONTIER CORPORATION GUIDANCE/UPDATE OCT 05, 2020
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*GUIDANCE/UPDATE\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "month": match.group(2),
            "day": match.group(3),
            "date_year": match.group(4) if match.group(4) else None,
        }
    return None


def parse_general(text):
    """A more general fallback parser for cases that don't fit neatly into other categories.
    Attempts to match:
    - COMPANY_NAME MONTH DAY, YEAR (Optional Year)

    Examples:
    - WESTINGHOUSE AIR BRAKE TECHNOLOGIES CORPORA... FQ2 2021 EARNINGS CALL JUL 29
    """
    pattern = (
        r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    )
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "month": match.group(2),
            "day": match.group(3),
            "date_year": match.group(4) if match.group(4) else None,
        }
    return None


def parse_fy_pre_recorded(text):
    """Matches the fiscal year pre-recorded earnings call pattern with an optional year.

    Pattern:
    COMPANY_NAME FY YYYY PRE RECORDED EARNINGS CALL MONTH DAY, YEAR (Optional Year)

    Examples:
    - L3HARRIS TECHNOLOGIES, INC. FY 2022 PRE RECORDED EARNINGS CALL JUL 29, 2022
    """
    pattern = r"([A-Z\s\.,&\+\-\'\/\(\)]+)\s*FY\s*(\d{4})\s*PRE RECORDED EARNINGS CALL\s*([A-Z]{3})\s*(\d{1,2})(?:,\s*(\d{4}))?"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "fiscal_year": match.group(2),
            "month": match.group(3),
            "day": match.group(4),
            "date_year": match.group(5) if match.group(5) else None,
        }
    return None


# General parser class using the enhanced patterns
class EarningsCallParser:
    """A parser class that tries to match earnings call records using different patterns.
    It sequentially applies specific parsing functions until a match is found.
    """

    def __init__(self):
        """Initialize the parser with a list of available parsers."""
        self.parsers = [
            parse_fq_standard,
            parse_fy_standard,
            parse_fh_standard,
            parse_fq_pre_recorded,
            parse_fy_pre_recorded,
            parse_preliminary_copy,
            parse_guidance_update,
            parse_general,
        ]

    def parse(self, text):
        """Tries to parse the given text using available parsers.

        Parameters:
        - text (str): The earnings call record to be parsed.

        Returns:
        - dict: Parsed data if a match is found.
        - None: If no match is found.
        """
        for parser in self.parsers:
            result = parser(text)
            if result:
                return result
        return None


"""### **Excel Name Parser**"""


# Standard earnings call parser
def parse_standard_earnings_call(text):
    """Parses the standard company earnings call details.

    Pattern:
    COMPANY_NAME, QX YYYY Earnings Call, MONTH DAY, YEAR
    """
    pattern = r"([A-Za-z\s\.,&\+\-\'\/\(\)]+),\s*Q(\d)\s*(\d{4})\s*Earnings Call,\s*([A-Za-z]{3})\s*(\d{1,2}),\s*(\d{4})"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "quarter": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6),
        }
    return None


# Pre Recorded earnings call parser
def parse_pre_recorded_earnings_call(text):
    """Parses company earnings call details where "Pre Recorded" is mentioned.

    Pattern:
    COMPANY_NAME, QX YYYY Pre Recorded Earnings Call, MONTH DAY, YEAR
    """
    pattern = r"([A-Za-z\s\.,&\+\-\'\/\(\)]+),\s*Q(\d)\s*(\d{4})\s*Pre Recorded Earnings Call,\s*([A-Za-z]{3})\s*(\d{1,2}),\s*(\d{4})"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "quarter": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6),
        }
    return None


# Half-yearly earnings call parser
def parse_half_year_earnings_call(text):
    """Parses company earnings call details for half-yearly reports.

    Pattern:
    COMPANY_NAME, H1 YYYY Earnings Call, MONTH DAY, YEAR
    """
    pattern = r"([A-Za-z\s\.,&\+\-\'\/\(\)]+),\s*H(\d)\s*(\d{4})\s*Earnings Call,\s*([A-Za-z]{3})\s*(\d{1,2}),\s*(\d{4})"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "half_year": match.group(2),
            "year": match.group(3),
            "month": match.group(4),
            "day": match.group(5),
            "date_year": match.group(6),
        }
    return None


# Parser for calls without a quarter, but still providing year and month-day
def parse_year_month_earnings_call(text):
    """Parses the company earnings call details without a quarter but including year, month, and day.

    Pattern:
    COMPANY_NAME, YYYY Earnings Call, MONTH DAY, YEAR
    """
    pattern = r"([A-Za-z\s\.,&\+\-\'\/\(\)]+),\s*(\d{4})\s*Earnings Call,\s*([A-Za-z]{3})\s*(\d{1,2}),\s*(\d{4})"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "year": match.group(2),
            "month": match.group(3),
            "day": match.group(4),
            "date_year": match.group(5),
        }
    return None


# Parser for calls with Pre Recorded tag, without a quarter
def parse_pre_recorded_no_quarter(text):
    """Parses company earnings call details without a quarter, but with 'Pre Recorded'.

    Pattern:
    COMPANY_NAME, YYYY Pre Recorded Earnings Call, MONTH DAY, YEAR
    """
    pattern = r"([A-Za-z\s\.,&\+\-\'\/\(\)]+),\s*(\d{4})\s*Pre Recorded Earnings Call,\s*([A-Za-z]{3})\s*(\d{1,2}),\s*(\d{4})"
    match = re.match(pattern, text)
    if match:
        return {
            "company_name": match.group(1).strip(),
            "year": match.group(2),
            "month": match.group(3),
            "day": match.group(4),
            "date_year": match.group(5),
        }
    return None


# General parser class for parsing Excel company names and earnings calls
class ExcelCompanyNameParser:
    """A parser class for handling multiple formats of earnings call records from an Excel file."""

    def __init__(self):
        self.parsers = [
            parse_standard_earnings_call,
            parse_pre_recorded_earnings_call,
            parse_half_year_earnings_call,  # Added this for H1 calls
            parse_year_month_earnings_call,
            parse_pre_recorded_no_quarter,
        ]

    def parse(self, text):
        """Tries to parse the given text using the available parsers.

        Parameters:
        - text (str): The earnings call record to be parsed.

        Returns:
        - dict: Parsed data if a match is found.
        - None: If no match is found.
        """
        for parser in self.parsers:
            result = parser(text)
            if result:
                return result
        return None


def parse_ticker_info_flexible(lines: List[str]) -> Dict[str, str]:
    """Parses a list of strings containing company names and ticker symbols for a single company.

    Args:
        lines (List[str]): A list of text lines extracted from a PDF page.

    Returns:
        Dict[str, str]: A dictionary with keys 'company', 'exchange', and 'ticker'.
    """
    # Define regex patterns
    pattern_same_line = re.compile(
        r"^(?P<company>.+?)\s+(?P<exchange>[A-Za-z0-9]+):(?P<ticker>[A-Z0-9\.]+)$",
        re.IGNORECASE,
    )
    pattern_next_line = re.compile(
        r"^(?P<exchange>[A-Za-z0-9]+):(?P<ticker>[A-Z0-9\.]+)$", re.IGNORECASE
    )

    previous_company = None

    for line_number, line in enumerate(lines, start=1):
        stripped_line = line.strip()
        if not stripped_line:
            continue  # Skip empty lines

        # Try to match Pattern 1: Company and Ticker on the same line
        match_same = pattern_same_line.match(stripped_line)
        if match_same:
            company = match_same.group("company").strip()
            exchange = match_same.group("exchange").strip().upper()
            ticker = match_same.group("ticker").strip().upper()
            return {"company": company, "exchange": exchange, "ticker": ticker}

        # Try to match Pattern 2: Ticker on a separate line
        match_next = pattern_next_line.match(stripped_line)
        if match_next and previous_company:
            exchange = match_next.group("exchange").strip().upper()
            ticker = match_next.group("ticker").strip().upper()
            return {
                "company": previous_company,
                "exchange": exchange,
                "ticker": ticker,
            }

        # If the line doesn't match either pattern, assume it's a company name
        previous_company = stripped_line

    return {}  # Return an empty dictionary if no match is found


# Define the updated get_ticker_info_from_pdf_page function
def get_ticker_info_from_pdf_page(
    pdf_page: pdfplumber.page.Page,
) -> Dict[str, str]:
    """Extracts ticker information from a PDF page, handling both cases where
    the ticker is on the same line as the company name and where it's on the next line.

    Args:
        pdf_page (pdfplumber.page.Page): A page object from pdfplumber.

    Returns:
        Dict[str, str]: A list of dictionaries with keys 'company', 'exchange', and 'ticker'.
    """
    try:
        # Extract the full text from the page
        text = pdf_page.extract_text()
        if not text:
            logging.warning("No text found on the PDF page.")
            return []

        # Split the text into individual lines
        lines = text.splitlines()
        if not lines:
            logging.warning("No lines found in the extracted text.")
            return []

        # Parse the lines to extract ticker information
        ticker_info_list = parse_ticker_info_flexible(lines)

        if not ticker_info_list:
            logging.warning("No ticker information found on this page.")

        return ticker_info_list

    except Exception as e:
        logging.exception(
            f"An error occurred while extracting ticker info: {e}"
        )
        return []


def load_pdf_paths(directory: Path) -> list:
    """Retrieves all PDF paths from the specified directory.

    Args:
        directory (Path): The directory containing PDF files.

    Returns:
        list: A list of PDF file paths.
    """
    return list(directory.glob("*.pdf"))


def process_pdf_page(page) -> list:
    """Extracts text lines from a given PDF page.

    Args:
        page (pdfplumber.page.Page): A single page object from the PDF.

    Returns:
        list: A list of extracted text lines.
    """
    return page.extract_text_lines()


def save_ticker_data_to_csv(ticker_data: list, output_path: Path):
    """Saves extracted ticker data to a CSV file.

    Args:
        ticker_data (list): The extracted ticker data.
        output_path (Path): The path where the CSV file will be saved.
    """
    df = pd.DataFrame(ticker_data)
    df.to_csv(output_path, index=False)


class PageNumberNotFoundException(Exception):
    """Exception raised when a page number cannot be found in the PDF page lines."""

    def __init__(self, message="Page number not found"):
        self.message = message
        super().__init__(self.message)


def extract_page_number(lines: list) -> str:
    """Attempts to extract the page number from the last few lines of text.

    Args:
        lines (list): List of extracted text lines from a PDF page.

    Returns:
        str: Extracted page number or raises a PageNumberNotFoundException if not found.
    """
    iterate_from = 3 if len(lines) > 3 else len(lines)
    for j in range(iterate_from, 0, -1):
        line_top = lines[-j]["top"]

        # The page_number should be at the bottom
        if line_top < 600:
            continue

        possible_page_number = lines[-j]["text"].split()[-1].strip()
        if possible_page_number.isdigit():
            return possible_page_number
    raise PageNumberNotFoundException(
        "Page number not found in the last few lines of the page."
    )


def process_pdf_file(pdf_path: Path) -> list:
    """Processes a single PDF file, extracting text and ticker information.

    Args:
        pdf_path (Path): The path to the PDF file.

    Returns:
        list: List of extracted ticker data from the PDF.
    """
    all_data = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages
            len_pages = len(pages)
            idx = len_pages - 1
            while idx >= 0:
                page = pages[idx]
                lines = process_pdf_page(page)

                try:
                    page_number = extract_page_number(lines)
                    if page_number == "1":
                        ticker_info = get_ticker_info_from_pdf_page(page)

                        # Merge the dictionary
                        merged_dict = {
                            **last_page_data,
                            **ticker_info,
                            "first_page_idx": idx,
                        }
                        all_data.append(merged_dict)
                        idx -= 1

                    else:
                        last_page_data = {
                            "last_page_idx": idx,
                            "company_name_from_top": lines[0]["text"],
                        }
                        idx -= int(page_number) - 1
                except PageNumberNotFoundException as e:
                    print(e)
                    idx -= 1
        return all_data[::-1]

    except Exception as e:
        logging.exception(f"An error occurred while processing {pdf_path}: {e}")
        return []


def parse_ticker_info_excel(input_string: str) -> dict:
    """Parses a string containing a company name, stock exchange, and ticker symbol.

    Args:
        input_string (str): A string in the format '(EXCHANGE:TICKER) Company Name'.

    Returns:
        dict: A dictionary containing 'exchange', 'ticker', and 'company' keys.

    Example:
        Input: "(NYSE:MBI) MBIA Inc."
        Output: {'exchange': 'NYSE', 'ticker': 'MBI', 'company': 'MBIA Inc.'}
    """
    # Define the regex pattern
    # pattern = re.compile(r'\((?P<exchange>[A-Z]+):(?P<ticker>[A-Z]+)\)\s+(?P<company>.+)')
    # pattern = re.compile(r'\((?P<exchange>[A-Z]+):(?P<ticker>[A-Z]+(?:\.[A-Z]+)?)\)\s+(?P<company>.+)')
    pattern = re.compile(
        r"\((?P<exchange>[A-Z]+):(?P<ticker>[A-Z]+(?:\.[A-Z]+)?)\)\s+(?P<company>.+?)\s*$"
    )

    # Match the input string
    _match = pattern.match(input_string)

    # If a match is found, return the parsed dictionary
    if _match:
        return {
            "exchange": _match.group("exchange"),
            "ticker": _match.group("ticker"),
            "company": _match.group("company"),
        }

    # If no match is found, return an empty dictionary or raise an error
    return {}


def check_for_double_dots(directory):
    """Checks for files with two dots in the transcript directory."""
    for root, _, files in tqdm(os.walk(directory)):
        for file in files:
            if ".." in file:
                print(f"File with two dots found: {os.path.join(root, file)}")


def match_on_ticker(pdf_df, excel_df):
    """Match PDF and Excel DataFrames based on 'ticker' and 'excel_ticker'.
    Returns matched DataFrame and non-matched PDF and Excel DataFrames.
    """
    matched_df = pd.merge(
        pdf_df, excel_df, left_on="ticker", right_on="excel_ticker", how="inner"
    )
    non_matched_pdf = pdf_df[~pdf_df["ticker"].isin(matched_df["ticker"])]
    non_matched_excel = excel_df[
        ~excel_df["excel_ticker"].isin(matched_df["excel_ticker"])
    ]
    return matched_df, non_matched_pdf, non_matched_excel


def match_on_company(non_matched_pdf, non_matched_excel):
    """Match non-matched PDF and Excel DataFrames based on normalized company names.
    Returns company matched DataFrame and updated non-matched PDF and Excel DataFrames.
    """
    company_matched_df = pd.merge(
        non_matched_pdf,
        non_matched_excel,
        left_on="pdf_normalized_company",
        right_on="excel_normalized_company",
        how="inner",
    )
    non_matched_pdf = non_matched_pdf[
        ~non_matched_pdf["pdf_normalized_company"].isin(
            company_matched_df["pdf_normalized_company"]
        )
    ]
    non_matched_excel = non_matched_excel[
        ~non_matched_excel["excel_normalized_company"].isin(
            company_matched_df["excel_normalized_company"]
        )
    ]
    return company_matched_df, non_matched_pdf, non_matched_excel


def parse_non_matched(
    non_matched_pdf, non_matched_excel, pdf_parser, excel_parser
):
    """Apply parsing functions to non-matched PDF and Excel DataFrames and expand the parsed dictionaries into columns.
    Returns updated non-matched PDF and Excel DataFrames with parsed data.
    """
    # Parse PDF DataFrame
    non_matched_pdf = non_matched_pdf.copy()
    non_matched_pdf["parsed_company_name"] = non_matched_pdf[
        "company_name_from_top"
    ].apply(pdf_parser.parse)
    parsed_pdf_df = pd.json_normalize(non_matched_pdf["parsed_company_name"])
    parsed_pdf_df.columns = [
        "parsed_pdf_" + col for col in parsed_pdf_df.columns
    ]
    non_matched_pdf.reset_index(drop=True, inplace=True)
    parsed_pdf_df.reset_index(drop=True, inplace=True)
    non_matched_pdf = pd.concat([non_matched_pdf, parsed_pdf_df], axis=1)

    # Parse Excel DataFrame
    non_matched_excel = non_matched_excel.copy()
    non_matched_excel["parsed_company_name"] = non_matched_excel[
        "excel_transcript_information"
    ].apply(excel_parser.parse)
    parsed_excel_df = pd.json_normalize(
        non_matched_excel["parsed_company_name"]
    )
    parsed_excel_df.columns = [
        "parsed_excel_" + col for col in parsed_excel_df.columns
    ]
    non_matched_excel.reset_index(drop=True, inplace=True)
    parsed_excel_df.reset_index(drop=True, inplace=True)
    non_matched_excel = pd.concat([non_matched_excel, parsed_excel_df], axis=1)

    return non_matched_pdf, non_matched_excel


def process_file(file_name, pdf_data, excel_data, pdf_parser, excel_parser):
    """Process a single file: match on ticker and company, parse non-matched data.
    Returns matched DataFrames and non-matched PDF and Excel DataFrames.
    """
    pdf_df = pd.DataFrame(pdf_data[file_name])
    excel_df = pd.DataFrame(excel_data[file_name])

    # Match on ticker
    matched_df, non_matched_pdf, non_matched_excel = match_on_ticker(
        pdf_df, excel_df
    )

    # Parse non-matched data
    non_matched_pdf, non_matched_excel = parse_non_matched(
        non_matched_pdf, non_matched_excel, pdf_parser, excel_parser
    )

    if non_matched_pdf.empty or non_matched_excel.empty:
        return matched_df, non_matched_pdf, non_matched_excel

    # Normalize company names
    non_matched_pdf["pdf_normalized_company"] = non_matched_pdf[
        "parsed_pdf_company_name"
    ].apply(abbreviation_handler)
    non_matched_excel["excel_normalized_company"] = non_matched_excel[
        "parsed_excel_company_name"
    ].apply(abbreviation_handler)

    # Match on company name
    company_matched_df, non_matched_pdf, non_matched_excel = match_on_company(
        non_matched_pdf, non_matched_excel
    )

    if not company_matched_df.empty:
        print(company_matched_df)

    # Combine matched DataFrames
    all_matched_df = pd.concat(
        [matched_df, company_matched_df], ignore_index=True
    )

    return all_matched_df, non_matched_pdf, non_matched_excel


def parse_pdf_data():
    transcript_correct_data_dir = Path("./TRANSCRIPTS_CORRECT")
    pdf_paths = load_pdf_paths(transcript_correct_data_dir)

    pdf_data = {}

    for pdf_path in tqdm(pdf_paths):
        try:
            result = process_pdf_file(pdf_path)
            pdf_data[pdf_path.stem] = result
        except IndexError as e:
            print(e)
            print(pdf_path)
        except KeyError as e:
            print(e)
            print(pdf_path)
        except Exception as e:
            print(e)
            print(pdf_path)

        # Save main data as json to the parent of transcript_correct_data_dir
        with open(
            transcript_correct_data_dir.parent / "pdf_data.json", "w"
        ) as f:
            json.dump(pdf_data, f)


def parse_excels():
    # Replace with your transcripts directory path
    transcript_directory = "/content/drive/MyDrive/ECC/TRANSCRIPTS_CORRECT"

    check_for_double_dots(transcript_directory)

    pdf_paths = list(transcript_correct_data_dir.glob("*.pdf"))

    all_excel_data = {}

    for pdf_path in tqdm(pdf_paths):
        try:
            xls_path = pdf_path.with_suffix(".xls")
            df = load_excel_data(xls_path)
            # Extract company names and publication dates
            company_names = extract_column_data(df, "Transcript Information", 0)
            publication_dates = extract_column_data(df, "Publication Date", 1)

            # Validate data lengths
            if len(company_names) != len(publication_dates):
                print("Length Mismatch")
                print(xls_path)

            # Get the column "Related Companies"
            related_companies = extract_column_data(df, "Related Companies", 3)
            # Parse the data
            related_companies = related_companies.apply(
                parse_ticker_info_excel
            ).to_list()
            # Convert it into a DataFrame
            excel_info = pd.DataFrame(related_companies)

            # Add prefix 'excel' to each column
            excel_info.columns = ["excel_" + col for col in excel_info.columns]
            excel_info["excel_transcript_information"] = company_names
            excel_info["excel_publication_date"] = publication_dates
            excel_info = excel_info.to_dict(orient="records")
            all_excel_data[xls_path.stem] = excel_info

        except IndexError as e:
            print(e)
            continue

    # Save main data as json to the parent of transcript_correct_data_dir
    with open(transcript_correct_data_dir.parent / "excel_data.json", "w") as f:
        json.dump(all_excel_data, f)


def main():
    with open("pdf_data.json") as f:
        pdf_data: dict = json.load(f)

    with open("excel_data.json") as f:
        excel_data: dict = json.load(f)

    # For all the items in the pdf_data in all
    # dictionaries, make the "company" key the
    # "company_name_from_first_page"
    for pdf_file, pdf_file_data in tqdm(pdf_data.items()):
        for item in pdf_file_data:
            try:
                item["company_name_from_first_page"] = item.pop("company")
            except KeyError:
                print(f"KeyError in pdf_data {pdf_file}")
    # Initialize the parser classes
    excel_parser = ExcelCompanyNameParser()
    pdf_parser = EarningsCallParser()

    # Initialize accumulators
    all_non_matched_pdf = []
    all_non_matched_excel = []
    all_matched_list = []
    total_non_matched_count = 0

    # Process each file
    for file_name in tqdm(pdf_data):
        try:
            all_matched_df, non_matched_pdf, non_matched_excel = process_file(
                file_name,
                pdf_data,
                excel_data,
                pdf_parser=pdf_parser,
                excel_parser=excel_parser,
            )
            total_non_matched_count += len(non_matched_pdf)

            if not all_matched_df.empty:
                all_matched_df["file_name"] = file_name
                all_matched_list.append(all_matched_df)

            # Accumulate non-matched DataFrames
            if not non_matched_pdf.empty:
                non_matched_pdf["file_name"] = file_name
                all_non_matched_pdf.append(non_matched_pdf)

            if not non_matched_excel.empty:
                non_matched_excel["file_name"] = file_name
                all_non_matched_excel.append(non_matched_excel)

        except KeyError as e:
            print(f"KeyError: {e} in file {file_name}")
        except InvalidIndexError as e:
            print(f"InvalidIndexError: {e} in file {file_name}")

    # Concatenate all non-matched DataFrames
    all_non_matched_pdf_df = (
        pd.concat(all_non_matched_pdf, ignore_index=True)
        if all_non_matched_pdf
        else pd.DataFrame()
    )
    all_non_matched_excel_df = (
        pd.concat(all_non_matched_excel, ignore_index=True)
        if all_non_matched_excel
        else pd.DataFrame()
    )

    all_matched_df = pd.concat(all_matched_list, ignore_index=True)

    all_matched_df.to_csv("matched_data.csv", index=False)
    # Save non-matched DataFrames
    all_non_matched_pdf_df.to_csv("non_matched_pdf.csv", index=False)
    all_non_matched_excel_df.to_csv("non_matched_excel.csv", index=False)

    # Output total non-matched count
    print(f"Total non-matched rows: {total_non_matched_count}")

    len(all_non_matched_pdf_df), len(all_non_matched_excel_df)

    # Load the CSV files
    pdf_data = pd.read_csv("non_matched_pdf.csv")
    excel_data = pd.read_csv("non_matched_excel.csv")

    special_cases = {
        "alphabet inc.": "google inc.",
        "american tower corporation": "american tower corporation (reit)",
        "ashland global holdings inc.": "ashland inc.",
        "baker hughes company": "baker hughes, a ge company",
        "biogen inc.": "biogen idec inc.",
        "broadcom inc.": "broadcom limited",
        "bunge global sa": "bunge limited",
        "cars.com inc.": "cars.com, llc",
        "cboe global markets, inc.": "cboe holdings, inc.",
        "columbia pipeline partners lp": "nisource inc., columbia pipeline partners lp",
        "conagra brands, inc.": "conagra foods, inc.",
        "conocophillips company": "conocophillips",
        "cvs health corporation": "cvs caremark corporation",
        "dell technologies inc.": "dell inc.",
        "dentsply sirona inc.": "dentsply international inc.",
        "expedia group, inc.": "expedia, inc.",
        "federated hermes, inc.": "federated investors, inc.",
        "first horizon corporation": "first horizon national corporation",
        "fossil group, inc.": "fossil, inc.",
        "freeport-mcmoran inc.": "freeport-mcmoran copper & gold inc.",
        "gardner denver holdings, inc.": "gardner denver inc.",
        "hca healthcare, inc.": "hca holdings, inc.",
        "hewlett packard enterprise company": "hp inc., hewlett packard enterprise company",
        "intercontinental exchange, inc.": "intercontinental exchange group, inc.",
        "kinder morgan canada limited": "kinder morgan canada limited, kinder morgan, inc.",
        "carnival corporation": "carnival corporation, carnival plc",
        "dominion energy midstream partners, lp": "dominion energy midstream partners, lp, dominion energy, inc.",
        "dominion energy, inc.": "dominion resources, inc.",
    }

    special_cases = {
        abbreviation_handler(k): abbreviation_handler(v)
        for k, v in special_cases.items()
    }

    # Normalize the special_cases dictionary
    special_cases_normalized = {
        k.strip().lower(): v.strip().lower() for k, v in special_cases.items()
    }

    # Filter out rows with NaN values in critical columns and create copies
    pdf_filtered = pdf_data.dropna(
        subset=[
            "parsed_pdf_year",
            "parsed_pdf_fiscal_quarter",
            "normalized_company",
        ]
    ).copy()
    excel_filtered = excel_data.dropna(
        subset=[
            "parsed_excel_year",
            "parsed_excel_quarter",
            "normalized_company",
        ]
    ).copy()

    # Normalize and map company names for PDF data
    pdf_filtered["normalized_company"] = (
        pdf_filtered["pdf_normalized_company"]
        .str.strip()
        .str.lower()
        .replace(special_cases_normalized)
    )

    # Normalize company names for Excel data
    excel_filtered["normalized_company"] = (
        excel_filtered["excel_normalized_company"].str.strip().str.lower()
    )

    # Ensure the fiscal year and quarter columns are integers for accurate merging
    pdf_filtered["parsed_pdf_year"] = pdf_filtered["parsed_pdf_year"].astype(
        int
    )
    pdf_filtered["parsed_pdf_fiscal_quarter"] = pdf_filtered[
        "parsed_pdf_fiscal_quarter"
    ].astype(int)
    excel_filtered["parsed_excel_year"] = excel_filtered[
        "parsed_excel_year"
    ].astype(int)
    excel_filtered["parsed_excel_quarter"] = excel_filtered[
        "parsed_excel_quarter"
    ].astype(int)

    # Perform the matching based on normalized company names and fiscal year/quarter
    merged_data = pd.merge(
        pdf_filtered,
        excel_filtered,
        left_on=[
            "file_name",
            "parsed_pdf_year",
            "parsed_pdf_fiscal_quarter",
        ],  # "normalized_company",
        right_on=["file_name", "parsed_excel_year", "parsed_excel_quarter"],
        suffixes=("_pdf", "_excel"),
        how="left",
    )

    # Display the merged dataset
    # print(merged_data.head())

    # Optionally, save the merged data to a CSV
    # merged_data.to_csv('matched_data_with_special_cases.csv', index=False)

    # pdf_filtered["normalized_company"].unique(), excel_filtered["normalized_company"].unique()

    # prompt: Create a version of the merged_data where we only keep normalized_company_pdf and normalized_company_excel
    merged_data_filtered = merged_data[
        [
            "company_name_from_top",
            "normalized_company_pdf",
            "excel_transcript_information",
            "normalized_company_excel",
            "file_name",
        ]
    ]
    print(merged_data_filtered)

    merged_data_filtered.to_csv("merged.csv")

    len(merged_data)


if __name__ == "__main__":
    main()
