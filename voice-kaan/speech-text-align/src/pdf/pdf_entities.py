"""Classes for the PDF analysis."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PDFUtterance:
    """Object of one utterance of a person in the PDF."""
    speaker: str
    title: str
    speech: str
    speaker_id: int


@dataclass
class FontDict:
    """Font dictionary of the PDF."""
    speech_font: str
    person_font: str
    title_font: str
    person_font_size: int
    speech_font_size: int
    title_font_size: int


@dataclass
class Person:
    """Person object."""
    name: str
    title: str = ""

    # TODO: Maybe create another object for this
    # Person's string top and x coordinates in the Call Participants page
    call_participant_page_top_coord: float = 0
    call_participant_page_x_coord: float = 0
    call_participant_page_string_wo_space: str = ""

    # Additional attribute indicating
    # if the person is an executive or an analyst
    is_executive: bool = False
    is_analyst: bool = False

    def __eq__(self, other: object) -> bool:
        """Check if two Person objects are equal."""
        if isinstance(other, Person):
            return self.name == other.name

        msg = "Cannot compare Person object with non-Person object."
        raise NotImplementedError(
            msg
        )

    def __hash__(self) -> int:
        """Return the hash of the Person object."""
        return hash(self.name)
