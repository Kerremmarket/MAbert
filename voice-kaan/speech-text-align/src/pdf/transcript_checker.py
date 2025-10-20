"""Transcript Checker class for analyzing the metadata of a transcript."""

from __future__ import annotations

import json
from pathlib import Path
from pprint import pprint

from src.utils.pdf import NO_TITLE_PEOPLE, PDFExtractor, PDFMetadata
from src.utils.pdf_datastructures import Person


class TranscriptChecker:
    """Transcript Checker class for analyzing the metadata of a transcript."""

    def __init__(self, transcript):
        pass

    @staticmethod
    def analyze_metadata(metadata: PDFMetadata):
        """Analyze the metadata of a transcript."""
        people: list[Person] = metadata.people
        num_people: int = len(people)

        num_people_should_have_title: int = 0
        num_people_with_title_from_transcript: int = 0
        num_people_with_title_from_call_participants: int = 0

        for person in people:
            if person.title != "Unknown":
                num_people_with_title_from_transcript += 1

            if person.name.lower() not in NO_TITLE_PEOPLE:
                num_people_should_have_title += 1

        for person in people:
            pprint(
                (person.title, person.name, person.title_from_call_participants)
            )

        print(num_people_with_title_from_transcript)
        print(num_people)
        print(num_people_should_have_title)


def main():
    """Main function for testing the TranscriptChecker class."""
    file_path = Path(
        "data/sampledata/2012/1/SALESFORCE.COM, INC. FQ2 2013 EARNINGS CALL AUG 23, 2012.pdf"
    )

    metadata: PDFMetadata
    pdf_extractor = PDFExtractor(file_path, year=2012, font_group=1)
    transcript, metadata = pdf_extractor.extract_transcript_and_metadata()

    # Save the transcript and metadata to a JSON file
    with open("transcript.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(transcript, indent=4))

    with open("metadata.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(metadata.make_json_serializable(), indent=4))

    pprint(transcript)
    TranscriptChecker.analyze_metadata(metadata)


if __name__ == "__main__":
    main()
