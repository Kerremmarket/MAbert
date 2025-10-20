"""Data structures for the PDF Utterance, FontDict, and Person objects."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PDFUtterance:
    """PDFUtterance object to represent an utterance in the PDF."""

    speaker: str
    title: str
    speech: str
    speaker_id: int


@dataclass
class FontDict:
    """Font types and sizes for the PDF."""

    speech_font: str
    person_font: str
    title_font: str
    person_font_size: int
    speech_font_size: int
    title_font_size: int


@dataclass
class Person:
    """Person object to represent a person in the PDF."""

    name: str
    title: str
    title_from_call_participants: str = None
    # TODO: Maybe create another object for this
    # Person's string top and x coordinates in the Call Participants page
    call_participant_page_top_coord: float = 0
    call_participant_page_x_coord: float = 0
    call_participant_page_string_wo_space: str = ""

    # Additional attribute indicating if the person is an executive or an analyst
    is_executive: bool = False
    is_analyst: bool = False
    is_attendee: bool = False
    def __eq__(self, other: object) -> bool:
        """Check if two Person objects are equal based on the name."""
        if isinstance(other, Person):
            return self.name == other.name

        msg = "Cannot compare Person object with non-Person object."
        raise NotImplementedError(
            msg
        )

    def __hash__(self) -> int:
        """Hash the Person object based on the name."""
        return hash(self.name)
