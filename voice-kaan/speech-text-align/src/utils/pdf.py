"""Utility functions for pdf files.

Author: Kaan Kale, 2024
Email: hkaankale1@gmail.com
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd
import pdfplumber
import spacy
from pypdf import PdfReader, PdfWriter
from tqdm import tqdm

from src.utils.font_dicts import FONT_DICTS
from src.utils.pdf_datastructures import FontDict, Person

nlp = spacy.load("en_core_web_sm")

PERSON_EXCEPTION_LIST = [
    "presentation",
    "question and answer",
    "Call Participants",
    "executives",
    "analysts",
]
NO_TITLE_PEOPLE = [
    "operator",
    "unknown attendee",
    "unknown executive",
]

PERSON_SPEECH_IGNORE_LIST = [
    "[Operator Instructions]",
    "[Technical Difficulty]",
]


class Group(Enum):
    """Groups Enum."""

    ANALYSTS = "analysts"
    EXECUTIVES = "executives"
    ATTENDEES = "attendees"


@dataclass
class PDFMetadata:
    """PDF Metadata dataclass to store the metadata of the pdf file."""

    pdf_path: Path
    year: int
    font_group: int
    font_dict: FontDict
    people: list[Person]
    num_words: int

    def make_json_serializable(self) -> dict:
        """Make JSON serializable dictionary from the PDFMetadata object."""
        return {
            "pdf_path": str(self.pdf_path),
            "year": self.year,
            "font_group": self.font_group,
            "font_dict": self.font_dict.__dict__,
            "people": [person.__dict__ for person in self.people],
            "num_words": self.num_words,
        }


class CallParticipantsPageParser:
    """CallParticipantsPageParser class to parse the call participants page.

    Ihich contains the names of the call participants and their titles.
    """

    def __init__(
        self, pages: list, num_pages: int, font_dict: FontDict
    ) -> None:
        """Initialize the CallParticipantsPageParser class."""
        self.num_pages: int = num_pages
        self.pages: list = pages
        self.font_dict: FontDict = font_dict
        self.call_participants_page_idx: int = None
        self.executives_y0: float = None
        self.analysts_y0: float = None
        self.has_attendees: bool = False
        self.attendees_y0: float = None

    def find_call_participants_page_idx(self) -> int:
        """Find the page where the call participants are listed.

        Returns:
            int: Page index where the call participants are listed
        """
        font_size_threshold: int = 16
        # Iterate over pages
        for i in range(1, self.num_pages):
            page = self.pages[i]
            lines: list = page.extract_text_lines()

            # Iterate over line
            for line in lines:
                char_size = line["chars"][0]["size"]
                if (
                    "call participants" in line["text"].lower()
                    and char_size > font_size_threshold
                ):
                    self.call_participants_page_idx = i
                    return i

        # Raise an error if the page is not found
        cp_page_not_found_error = "Call participants page not found!"
        raise ValueError(cp_page_not_found_error)

    def _find_group_y_positions(
        self, call_participants_page_lines: list, group: Group
    ) -> float | None:
        """Find the y0 position of the given group.

        :param call_participants_page: Page where the call participants
        are listed
        :return: y0 positions of the group
        """
        # Iterate over lines
        # Get the bottom position of the line where the analysts and executives
        # are listed
        for line in call_participants_page_lines:
            line_text: str = line["text"]
            if group.value.lower() in line_text.lower():
                return line["bottom"]

        return None

    def find_person_tag_title_from_call_participants_page(
        self, lines: list[dict], person: Person
    ) -> str:
        """Find the tag of the person from the call participants page.

        Args:
            lines (list[dict]): Lines of the call participants page
            person (str): Name of the person

        Returns:
            str: Tag of the person
        """
        if self.analysts_y0 is None or self.executives_y0 is None:
            # Find the y0 positions of the analysts and executives
            analysts_y0 = self._find_group_y_positions(lines, Group.ANALYSTS)
            self.analysts_y0 = analysts_y0

            executives_y0 = self._find_group_y_positions(
                lines, Group.EXECUTIVES
            )
            self.executives_y0 = executives_y0

            # If there are attendees, find their y0 position
            attendees_y0 = self._find_group_y_positions(lines, Group.ATTENDEES)
            if attendees_y0:
                self.has_attendees = True
                self.attendees_y0 = attendees_y0

        x0_threshold: float = 200

        for line_idx, line in enumerate(lines):
            line_text: str = line["text"]

            person_name: str = person.name

            # Check if the person is in the line
            if person_name in line["text"]:
                line_top_pos: float = line["top"]
                person.call_participant_page_top_coord = line_top_pos

                # Get rid of white spaces in the line["text"],
                # not only beginning and end, but also in between
                line_text_wo_spaces = "".join(line_text.split())
                person_name_wo_spaces = "".join(person_name.split())

                # Find which indexes that the person's name is in the line["text"]
                start_index = line_text_wo_spaces.find(person_name_wo_spaces)
                end_index = start_index + len(person_name_wo_spaces)

                person.call_participant_page_string_wo_space = (
                    line_text_wo_spaces[start_index:end_index]
                )

                # Get the x0 position of the person's name
                person_name_x0: float = line["chars"][start_index]["x0"]

                # Make this part another function
                # Get the person title if it does not found in the first phase
                # TODO: Fix here after the testing phase
                # if person.title:
                #     continue
                # else:
                potential_title = self._get_title_from_call_participants(
                    lines, line_idx, person_name_x0, x0_threshold
                )
                if potential_title:
                    person.title_from_call_participants = potential_title

                person.call_participant_page_x_coord = person_name_x0

                if (
                    self.has_attendees
                    and person_name_x0 > x0_threshold
                    and line_top_pos > self.attendees_y0
                ):
                    person.is_attendee = True
                elif (
                    person_name_x0 > x0_threshold
                    or line_top_pos > self.analysts_y0
                ):
                    person.is_analyst = True
                else:
                    person.is_executive = True

    def _get_title_from_call_participants(
        self,
        lines: list[dict],
        line_idx: int,
        person_name_x0: float,
        x0_threshold: float,
    ) -> list[str] | None:
        """Get the title of the person from the call participants page.

        Args:
            lines (list[dict]): Lines of the call participants page
            line_idx (int): Line idx of the person name string
            person_name_x0 (float): x0 position of the person's name
            x0_threshold (float): x0 threshold value,
            where they divide the page into two

        Returns:
            Optional[list[str]]: _description_
        """
        # TODO: This gets the title without spaces, fix that
        # Get the next line
        next_line = lines[line_idx + 1]
        chars: list[dict] = next_line["chars"]
        for char_idx, char in enumerate(chars):
            if (
                char["x0"] == person_name_x0
                and char["fontname"] == self.font_dict.title_font
            ):
                # Find the char that has the same x0 position as the person's name
                if char["x0"] > x0_threshold:
                    title_wo_space = "".join(
                        [char["text"] for char in chars[char_idx:]]
                    )
                else:
                    # Get the chars which has the x0 value less than x0_threshold
                    title_wo_space = "".join(
                        [
                            char["text"]
                            for char in chars
                            if char["x0"] < x0_threshold
                        ]
                    )

                # Get the title with spaces from line["text"],
                # do not use start and end indexes
                next_line_text: str = next_line["text"]
                next_line_text_wo_spaces = "".join(next_line_text.split())

                chars_dict = dict(enumerate(next_line_text))
                # Create a dict and put an id to each char
                chars_dict_wo_space = {
                    idx: char for idx, char in chars_dict.items() if char != " "
                }

                # Find the indexes that has the title_wo_space
                dictionary_start_index = next_line_text_wo_spaces.find(
                    title_wo_space
                )
                dictionary_end_index = (
                    dictionary_start_index + len(title_wo_space) - 1
                )

                # Get the key values from the chars_dict_wo_space dict
                chars_dict_wo_space_keys: list = list(
                    chars_dict_wo_space.keys()
                )
                title_start_idx = chars_dict_wo_space_keys[
                    dictionary_start_index
                ]
                title_end_idx = chars_dict_wo_space_keys[dictionary_end_index]

                # Get the part of the string from next_line_text
                return next_line_text[title_start_idx : title_end_idx + 1]
        return None


class PDFExtractor(CallParticipantsPageParser):
    """PDFExtractor class to extract the entire transcript from the pdf file.

    Several methods are implemented to extract the person speaking and
    the sentences of the speech.
    To use the class, the font dictionary should be provided.

    A tag is whether the person is an analyst or an executive.
    # TODO: Other details can be given in a config file for robustness,
    # such as the lines to ignore, etc.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        font_group: int | None = None,
        year: int | None = None,
    ) -> None:
        """Initialize the PDFExtractor class."""
        if not isinstance(pdf_path, Path):
            if not isinstance(pdf_path, str):
                pdf_path_error = "pdf_path should be a Path object or a string"
                raise TypeError(pdf_path_error)
            pdf_path = Path(pdf_path)

        self.pdf_path = pdf_path

        # Open the pdf file
        self.pdf = pdfplumber.open(pdf_path)
        pages = self.pdf.pages
        self.pages = pages
        num_pages = len(self.pages)
        self.num_pages = num_pages

        # Initialize the year and font group
        self.year = year
        self.font_group = font_group
        self.qna_page_number: int = self.get_pdf_qna_page_number()

        font_dict: dict = FONT_DICTS[str(year)][str(font_group)]
        font_dict: FontDict = FontDict(**font_dict)
        self.font_dict = font_dict

        # TODO: Add the exception list to the class
        self.person_exception_list: list[str] = PERSON_EXCEPTION_LIST
        self.person_speech_ignore_list: list[str] = PERSON_SPEECH_IGNORE_LIST
        self.no_title_people: list[str] = NO_TITLE_PEOPLE

        # Initialize the super CallParticipantsPageParser class explicitly
        CallParticipantsPageParser.__init__(self, pages, num_pages, font_dict)

        # Some important constants
        self.pdf_has_titles: bool = True
        # Ignore last -n lines of the page
        self.lines_to_ignore: int = -2

        # Initialize the y0 positions of the analysts and executives
        self.executives_y0: float = None
        self.analysts_y0: float = None

        # Initialize the people set, that will contain the names of the people
        self.people: set[Person] = set()
        self.call_participants_page_idx: float = None

    def extract_transcript_and_metadata(
        self, **kwargs: dict
    ) -> tuple[list, dict]:
        """Extract Transcript and Metadata from the pdf file."""
        transcript: list = self._extract_transcript()

        tokenize_sentences = kwargs.get("tokenize_sentences", False)
        join_sentences = kwargs.get("join_sentences", False)

        for i, speech in enumerate(transcript):
            joined_sentence = " ".join(speech["sentences"])
            if tokenize_sentences:
                splitted_sentence = self.tokenize_sentences(joined_sentence)
                transcript[i]["tokenized_sentences"] = splitted_sentence
            if join_sentences:
                transcript[i]["joined_sentence"] = joined_sentence

            transcript[i]["is_qna"] = (
                speech["start_page_idx"] >= (self.qna_page_number - 1)
                if self.qna_page_number
                else False
            )

        # Get the number of words in the sentences column
        num_words = 0
        for speech in transcript:
            for sentence in speech["sentences"]:
                sentence: str
                num_words += len(sentence.split())

        # Create a metadata object
        metadata = PDFMetadata(
            pdf_path=self.pdf_path,
            year=self.year,
            font_group=self.font_group,
            font_dict=self.font_dict,
            people=list(self.people),
            num_words=num_words,
        )

        return transcript, metadata

    def get_sentence_tokenized_transcript(
        self,
        start_from: int = 1,
        finish_at: int | None = None,
        transcript: dict | None = None,
    ) -> pd.DataFrame:
        """Extracts the transcript from the pdf file.

        Returns a
        DataFrame with the sentences tokenized using spaCy

        Args:
            start_from (int, optional): The page to start from.
            finish_at (_type_, optional): The page to finish at.
            transcript (dict, optional): Transcript dictionary.

        Returns:
            pd.DataFrame: DataFrame with the sentences tokenized using spaCy
        """
        df: pd.DataFrame
        if transcript is None:
            transcript: list = self._extract_transcript(
                start_from=start_from, finish_at=finish_at
            )

        # Create the dataframe from transcript list
        df = pd.DataFrame(transcript)
        df["sentences"] = df["sentences"].str.join(" ")

        # Apply spaCy tokenizer to the 'Speech' column and explode the DataFrame
        df_expanded = df.assign(
            sentences=df["sentences"].apply(self.tokenize_sentences)
        ).explode("sentences")

        # If the sentence page index is bigger or equal to the QnA page number,
        # assign the sentence to the QnA part
        # -1 since it is number, first is index
        df_expanded["is_qna"] = df_expanded["start_page_idx"].apply(
            lambda x: x >= (self.qna_page_number - 1)
            if self.qna_page_number
            else False
        )

        # From the tags of the people create a column and
        # add to each column whether that person is executive or analyst
        df_expanded["is_executive"] = df_expanded["person"].apply(
            lambda x: any(
                person.is_executive
                for person in list(self.people)
                if person.name == x
            )
        )

        df_expanded["is_analyst"] = df_expanded["person"].apply(
            lambda x: any(
                person.is_analyst
                for person in list(self.people)
                if person.name == x
            )
        )

        df_expanded["is_attendee"] = df_expanded["person"].apply(
            lambda x: any(
                person.is_attendee
                for person in list(self.people)
                if person.name == x
            )
        )

        # Create a column to put the titles obtained
        # from the call participants page
        df_expanded["title_from_call_participants"] = df_expanded[
            "person"
        ].apply(
            lambda x: next(
                (
                    person.title_from_call_participants
                    for person in list(self.people)
                    if person.name == x
                ),
                None,
            )
        )

        # Reset index for a cleaner result
        df_expanded.reset_index(drop=True, inplace=True)

        return df_expanded

    @staticmethod
    def tokenize_sentences(text: str) -> list[str]:
        """Tokenize the sentences using spaCy."""
        doc = nlp(text)
        return [sent.text for sent in doc.sents]

    def _extract_transcript(
        self,
        start_from: int = 1,
        finish_at: int | None = None,
    ) -> list[dict]:
        """Extracts the transcript from the pdf file.

        Args:
            start_from (int, optional): The page to start from. Defaults to 0.
            finish_at (int, optional): The page to finish at. Defaults to None.
            num_sentences (int, optional): (Not implemented)
            Number of sentences to extract for each speech. Defaults to 1.

        Returns:
            list: Dictionary where each key is the id of the speech and
            the value is a dictionary with the person,
            title and sentences of the speech
        """
        # Initialize the transcript dictionary
        transcript = []

        # Initialize the page and line index
        page_idx = start_from - 1
        line_idx = 0

        # Define the finish_at page
        if finish_at is None:
            finish_at = self.num_pages - 1

        # Loop through the pages
        while True:
            person_output = self.find_person(page_idx, line_idx)
            # Check if the document is finished
            if page_idx >= finish_at:
                break

            if person_output is None:
                break

            # Check if the person is found
            page_idx, line_idx, person = person_output
            person_name_page_idx = page_idx

            # Extract page lines
            page_lines = self.get_page_lines(page_idx)

            # TODO: Define these cases
            if line_idx + 4 == len(page_lines):
                potential_title_line = page_lines[line_idx + 1]
                if self._is_title(potential_title_line):
                    title = potential_title_line["text"]
                    page_idx += 1
                    line_idx = 1
                else:
                    title = "Unknown"
                    line_idx += 1
            elif line_idx + 3 == len(page_lines):
                potential_title_line = self.get_page_lines(page_idx + 1)[1]
                if self._is_title(potential_title_line):
                    title = potential_title_line["text"]
                    page_idx += 1
                    line_idx = 2
                else:
                    title = "Unknown"
                    line_idx = 2
                    page_idx += 1
            else:
                potential_title_line = page_lines[line_idx + 1]
                if self._is_title(potential_title_line):
                    title = potential_title_line["text"]
                    line_idx += 2
                else:
                    title = "Unknown"
                    line_idx += 1

            # Extract the sentences of the speech
            person_speech = self.get_person_speech(
                page_idx, line_idx, finish_at=finish_at
            )

            # Check if the person_speech is None
            if person_speech is None:
                return transcript

            sentences, page_idx, line_idx = person_speech

            # Check if sentences list is empty
            if not sentences:
                pass
            else:
                # Add the person to the people set
                person_object = Person(name=person, title=title)
                self.people.add(person_object)

                # Add the person, title and
                # sentences to the transcript dictionary
                transcript.append(
                    {
                        "person": person,
                        "title": title,
                        "sentences": sentences,
                        "start_page_idx": person_name_page_idx,
                    }
                )

        # self.add_tags_to_people()
        return transcript

    def find_person(
        self, page_idx: int, line_idx: int
    ) -> tuple[int, int, str] | None:
        """Starts parsing the pdf from the given page and line index.

        Finds the person speaking by looking for bold text
        When it finds a person, it returns the name of the person and
        the page and line index of the line and terminates the search

        Args:
            page_idx (int): Index of the page to start from
            line_idx (int): Index of the line to start from

        Returns:
            page_idx, line_idx, person (int, int, str):
            Page and line index of the person speaking and the name of the person
        """
        person: str
        page_idx: int
        line_idx: int

        # Search for a person till the end of the document
        while True:
            if page_idx >= self.num_pages:
                return None

            lines: list = self.get_page_lines(page_idx)

            # Loop through the lines
            for idx, line in enumerate(lines[line_idx:], line_idx):
                # If the line is the first line of the page, continue
                # TODO: Be sure about this
                if idx == 0:
                    continue

                # TODO: Make this robust
                # Check if the font is the same as the person font and
                # the x0 is less than 40
                if self._is_person(line):
                    # Get the person
                    person = line["text"]
                    return (page_idx, idx, person)

            line_idx = 0
            page_idx += 1

    def get_person_speech(
        self,
        page_idx: int,
        line_idx: int,
        **kwargs: dict,
    ) -> tuple[list[str], int, int] | None:
        """Starts parsing the pdf from the given page and line index.

        Extracts the sentences of a speech. It then returns the
        sentences and the page and line index of the last sentence

        Args:
            page_idx (int): Index of the page to start from
            line_idx (int): Index of the line to start from
            kwargs (dict): Keyword arguments
        Returns:
            sentences, page_idx, line_idx (list, int, int):
            Extracted sentences of the speech, page and line index of the
            last sentence
        """
        sentences: list = []

        finish_at: int = kwargs.get("finish_at")

        while True:
            # TODO: This part may be fixed and optimized

            # Check if finish_at is not None
            if finish_at is not None:
                # If page_idx has arrived to finish_at page,
                # and the sentences are empty, return None
                if page_idx >= finish_at and not sentences:
                    return None

                # If the page is finished but the sentences are
                # not return the sentences, page and line index
                if page_idx >= finish_at and sentences:
                    return sentences, page_idx, line_idx

            # Extract the text lines
            lines: list = self.get_page_lines(page_idx)

            # Loop through the lines till the end of the page, if the speech
            # has finished, return the sentences, page and line index
            for idx, line in enumerate(
                lines[line_idx : self.lines_to_ignore], line_idx
            ):
                # TODO: Are we sure about lines_to_ignore?
                if self._is_person_speech(line):
                    # Get the sentence
                    sentence: str = line["text"]

                    # Check if the sentence contains the text_delete_list
                    # and delete it
                    for phrase in self.person_speech_ignore_list:
                        if phrase in sentence:
                            sentence = sentence.replace(phrase, "")

                    # Add the sentence to the list
                    sentences.append(sentence)

                else:
                    line_idx = idx
                    return sentences, page_idx, idx

            line_idx = 1
            page_idx += 1

        return None

    def get_page_lines(self, page_idx: int) -> list | None:
        """Returns the lines of the given page.

        Args:
            page_idx (int): Index of the page

        Returns:
            list: Lines of the page
        """
        # Return the lines of the page
        try:
            return self.pages[page_idx].extract_text_lines()
        except IndexError:
            return None

    def _is_person(self, line: dict) -> bool:
        """Checks if the line contains a person speaking.

        Args:
            line (dict): Line dictionary

        Returns:
            bool: True if the line contains a person speaking, False otherwise
        """
        # Check if the font is the same as the person font and
        # the x0 is less than 40
        # This is the first character of the line,
        # so we can use it to check the font
        line_max_x0 = 40
        char: dict
        line_text_lower: str

        char = line["chars"][0]
        line_text_lower = line["text"].lower()

        char_size = int(round(float(char["size"])))
        person_font_size = int(self.font_dict.person_font_size)
        return bool(
            self.font_dict.person_font == char["fontname"]
            and line["x0"] < line_max_x0
            and char_size == person_font_size
            and line_text_lower not in self.person_exception_list
        )

    def _is_person_speech(self, line: dict) -> bool:
        """Checks if the line contains a person speaking.

        Args:
            line (dict): Line dictionary

        Returns:
            bool: True if the line contains a person speech, False otherwise
        """
        # This is the first character of the line,
        # so we can use it to check the font
        char: dict
        char = line["chars"][0]
        return (
            self.font_dict.speech_font == char["fontname"] and line["x0"] < 40
        )
        # and char["size"] == int(self.font_dict["speech_font_size"])

    def _is_title(self, line: dict) -> bool:
        """Checks if the potential title is a title.

        Args:
            line (dict): Line dictionary

        Returns:
            bool: True if the potential title is a title, False otherwise
        """
        # This is the first character of the line,
        # so we can use it to check the font
        char: dict
        char = line["chars"][0]

        return self.font_dict.title_font == char["fontname"] and line["x0"] < 40
        # and char["size"] == int(self.font_dict["speech_font_size"])

    # Deprecated
    def _has_title(self, person: str) -> bool:
        """Checks if the person has a title.

        Args:
            person (str): Name of the person

        Returns:
            bool: True if the person has a title, False otherwise
        """
        return person.lower() not in self.no_title_people

    def get_font_dict(self, font_group: None) -> None:
        """Get the font dictionary of the pdf.

        Rather than giving the font dictionary, the font group can be given and
        the font dictionary can be created
        TODO: Implement this function

        Args:
            font_group (str): Font group of the pdf (e.g. "2012_1"
        """
        raise NotImplementedError

    def add_tags_to_people(self) -> None:
        """Add analyst and executive tags to the people.

        Get an example person from people but be careful it is a set
        """
        if self.call_participants_page_idx is None:
            self.find_call_participants_page_idx()

        lines = self.get_page_lines(self.call_participants_page_idx)
        people_list = list(self.people)

        for person in people_list:
            self.find_person_tag_title_from_call_participants_page(
                lines=lines, person=person
            )

    def get_pdf_qna_page_number_old(self) -> int | None:
        """Get the QnA page number from the pdf."""
        qna_page_number = None
        if self.year in list(range(2012, 2019)):
            if self.font_group == 1:
                try:
                    qna_page_number = int(self.get_page_lines(0)[3]["text"][-1])
                except ValueError as _:
                    logging.exception("Error while extracting QnA page number.")
            elif self.font_group == 2:
                try:
                    qna_page_number = int(
                        self.get_page_lines(1)[4]["text"].split(".")[-1]
                    )
                except ValueError as _:
                    logging.exception("Error while extracting QnA page number.")
        elif self.year in list(range(2019, 2024)):
            try:
                qna_page_number = int(
                    self.get_page_lines(1)[4]["text"].split(".")[-1]
                )
            except ValueError as _:
                logging.exception("Error while extracting QnA page number.")

        return qna_page_number

    def get_pdf_qna_page_number(self) -> int | None:
        """Get the QnA page number from the pdf."""
        qna_page_number = None
        # Iterate over the pages and find if the lines
        # 1 contains text "Question and Answer"
        for i in range(1, self.num_pages):
            page = self.pages[i]
            lines: list = page.extract_text_lines()
            first_line_text: str = lines[1]["text"]
            if "question and answer" in first_line_text.lower():
                qna_page_number = i
                break
        return qna_page_number

    @staticmethod
    def split_pdf_files(pdf_path: Path, output_dir: Path) -> None:
        """Splits a unified PDF file into separate PDF files, each containing data for a different company.

        This method takes a single, unified PDF file that contains data for multiple companies and splits it
        into individual PDF files. Each new PDF file corresponds to a different company's data as determined
        by the structure of the original PDF. The method saves these split PDF files to a specified output directory.

        The method identifies the start and end pages for each company's data based on the page numbers and
        text content extracted from each page. It then writes these pages to separate PDF files named after
        the company names (or other distinguishing text).

        Args:
            pdf_path (Path): The path to the unified PDF file that needs to be split.
            output_dir (Path): The directory where the split PDF files will be saved. Each file will be named
                            based on the company's name or other identifying text extracted from the PDF content.

        Workflow:
            1. Open the PDF file using pdfplumber and extract the pages.
            2. Initialize an empty list to store data for each company's PDF (company_data).
            3. Start from the last page and iterate backwards to identify company-specific sections:
            a. Extract text lines from each page and look for page numbers near the end of the text.
            b. If a valid page number is found and it's not "1", store the page index and company identifier text.
            4. Continue until all sections are identified or the start of the PDF is reached.
            5. Use the PyPDF2 library to create new PDF files for each company:
            a. For each identified section, determine the start and end pages.
            b. Create a new PDF writer and add the relevant pages.
            c. Save the new PDF file in the specified output directory.

        Notes:
            - This function assumes that the last few lines of each page contain the page number.
            - The method employs a reverse iteration starting from the last page of the PDF to determine
            the boundaries of each company's data section. This approach is necessary because
            the format of the last page often varies, making it challenging to consistently identify or extract page numbers.
            By starting from the end and working backwards, the method can reliably locate the first page of each company's section.
            This process continues iteratively until the start of the PDF is reached,
            ensuring that all company-specific sections are accurately identified and separated.
            - It uses `tqdm` to display a progress bar for the file splitting process.

        Raises:
            FileNotFoundError: If the specified PDF file or output directory does not exist.
            ValueError: If the PDF content cannot be parsed or if the page numbering format is unexpected.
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
