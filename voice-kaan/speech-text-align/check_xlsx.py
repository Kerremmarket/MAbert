from __future__ import annotations

import re

import pandas as pd


def extract_year(file_path):
    return re.findall(r"\d{4}", file_path.name)[0]


# def main():
#     audio_pdf_match_file_path = Path("./data/Audio - PDF Match.xlsx")
#     audio_pdf_match_df = pd.read_excel(audio_pdf_match_file_path)
#     # print(
#     #     re.findall(r"\d{4}", audio_pdf_match_df["PDF File Name"].iloc[0])[0]
#     #     if not audio_pdf_match_df["PDF File Name"].empty
#     #     else None
#     # )
#     pdf_years = audio_pdf_match_df["PDF File Name"].apply(
#         lambda x: re.findall(r"\d{4}", x)[0] if not pd.isna(x) else None
#     )
#     # Count the number of 2021s
#     print(pdf_years[pdf_years == "2021"].count())


def main():
    # How to read a multiple sheet excel file
    # https://stackoverflow.com/questions/26521266/using-pandas-to-pd-read-excel-for-multiple-worksheets-of-the-same-workbook
    xls = pd.ExcelFile("./data/Audio - PDF Match.xlsx")
    df1 = pd.read_excel(xls, "Sheet1")
    df2 = pd.read_excel(xls, "Sheet2")
    print(df1.head())
    print(df2)


if __name__ == "__main__":
    main()
