from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from tqdm import tqdm


def combine_split_zip(parts_dir, combined_zip_path):
    """Combines split ZIP files into a single ZIP file.

    :param parts_dir: Directory containing the split ZIP parts.
    :param combined_zip_path: Path to the combined ZIP file.
    """
    with open(combined_zip_path, "wb") as combined_zip:
        for part in tqdm(sorted(Path(parts_dir).glob("*.zip.*"))):
            with open(part, "rb") as part_file:
                shutil.copyfileobj(part_file, combined_zip)
    print(f"Combined split ZIP parts into {combined_zip_path}")


def unzip_and_organize(zip_file_path, extract_to, rule_function):
    """Unzips a zip file and organizes .mp3 files into directories based on a rule function.

    :param zip_file_path: Path to the zip file.
    :param extract_to: Directory to extract the zip contents.
    :param rule_function: A function that determines the folder for each .mp3 file.
    """
    zip_file_path = Path(zip_file_path)
    extract_to = Path(extract_to)
    try:
        with zipfile.ZipFile(zip_file_path, "r") as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Extracted {zip_file_path} to {extract_to}")
    except zipfile.BadZipFile:
        print(f"Error: {zip_file_path} is not a valid ZIP file.")
        return

    for file in tqdm(list(extract_to.rglob("*.mp3"))):
        target_folder_path = rule_function(file.name)
        target_folder_path.mkdir(parents=True, exist_ok=True)
        target_file_path = target_folder_path / file.name
        shutil.move(str(file), str(target_file_path))
        print(f"Moved {file.name} to {target_folder_path}")


def example_rule_function(file_name):
    year_match = re.search(r"_(\d{4})-\d{2}-\d{2}_", file_name)
    return Path("data/recordings") / year_match.group(1)


def main():
    parts_dir = "data/new_data_arrival"
    combined_zip_path = "data/new_data_arrival/combined.zip"
    extract_to = "data/new_data_arrival/extracted"

    combine_split_zip(parts_dir, combined_zip_path)
    unzip_and_organize(combined_zip_path, extract_to, example_rule_function)


if __name__ == "__main__":
    main()
