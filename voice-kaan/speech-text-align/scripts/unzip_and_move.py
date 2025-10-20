from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path
from zipfile import ZipFile


def unzip_and_organize(zip_file_path, extract_to, rule_function):
    """Unzips a zip file and organizes .mp3 files into directories based on a rule function.

    :param zip_file_path: Path to the zip file.
    :param extract_to: Directory to extract the zip contents.
    :param rule_function: A function that determines the folder for each .mp3 file.
    """
    # Step 1: Unzip the file
    zip_file_path = Path(zip_file_path)
    extract_to = Path(extract_to)
    with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    print(f"Extracted {zip_file_path} to {extract_to}")

    for file in extract_to.rglob("*.mp3"):
        # Determine the target folder based on the rule function
        target_folder_path = rule_function(file.name)

        # Create the target folder if it doesn't exist
        target_folder_path.mkdir(parents=True, exist_ok=True)

        # Move the file to the target folder
        target_file_path = target_folder_path / file.name
        shutil.move(str(file), str(target_file_path))
        print(f"Moved {file.name} to {target_folder_path}")


# Example rule function
def example_rule_function(file_name):
    """Example rule function to determine folder name based on file name.

    Modify this function to implement your rule.
    """
    year_match = re.search(r"_(\d{4})-\d{2}-\d{2}_", file_name)
    return Path("data/recordings_v2") / year_match.group(1)


def list_files_in_zip(zip_file_path):
    """Lists the file names in a ZIP archive without extracting.

    :param zip_file_path: Path to the zip file.
    :return: List of file names in the ZIP archive.
    """
    with ZipFile(zip_file_path, "r") as zip_ref:
        file_names = zip_ref.namelist()
    return file_names


def main():
    # Usage
    for zip_file_path in Path("data/new_data_arrival/new").rglob("*.zip*"):
        print(f"Processing {zip_file_path}")
        file_names = list_files_in_zip(zip_file_path)
        print(f"Files in the ZIP archive: {file_names}")

        extract_to = Path("data/new_data_arrival/extracted")
        extract_to.mkdir(parents=True, exist_ok=True)
        unzip_and_organize(zip_file_path, extract_to, example_rule_function)


if __name__ == "__main__":
    main()
