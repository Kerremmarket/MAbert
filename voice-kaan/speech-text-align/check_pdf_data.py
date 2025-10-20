# Write a code to parse the year from the pdf file name that looks like this:
# data/pdf_data/3M Company_Earnings Call_2012-07-26_English.pdf
# The output should be:
# 2012
from __future__ import annotations

import re
from pathlib import Path


def extract_year(file_path):
    return re.findall(r"\d{4}", file_path.name)[0]


def main():
    with open(
        "file_list.txt", "a"
    ) as f:  # Open in append mode to add each year's data
        for i in range(2012, 2024):
            check_year = str(i)
            data_path = Path("./data/pdf_data")
            pdf_files = list(data_path.glob("*.pdf"))

            year_files = []
            for file in pdf_files:
                year = extract_year(file)
                if year == check_year:
                    year_files.append(file)

            print(i, ":", len(year_files))

            # # Write each year's files to the file list
            # for _pdf_file in year_files:
            #     f.write(f"{_pdf_file.name}\n")


if __name__ == "__main__":
    main()
