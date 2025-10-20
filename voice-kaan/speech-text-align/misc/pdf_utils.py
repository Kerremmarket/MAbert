"""
Utility functions for pdf files. 
Author: Kaan Kale, 2023
Email: hkaankale1@gmail.com
"""

# General imports
import os
from tqdm import tqdm

# PDF related imports
import pdfplumber
from pypdf import PdfReader, PdfWriter

import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm")

class PDFExtractor:
    """
    PDFExtractor class to extract the entire transcript from the pdf file.
    Several methods are implemented to extract the person speaking and the sentences of the speech.
    To use the class, the font dictionary should be provided.
    # TODO: Other details can be given in a config file for robustness, such as the lines to ignore, etc.
    """

    def __init__(self, pdf_path, font_dict=None, font_group=None):
        self.pdf_path = pdf_path
        self.pdf = pdfplumber.open(pdf_path)
        self.pages = self.pdf.pages
        self.num_pages = len(self.pages)

        # TODO: Add the exception list to the class
        self.person_exception_list = ["presentation", "question and answer"]
        self.person_speech_ignore_list = ["[Operator Instructions]"]
        self.no_title_list = ["operator", "unknown attendee", "unknown executive"]
        assert font_dict is not None, "Font dictionary should be provided!"
        self.font_dict = font_dict

        # Ignore last -n lines of the page
        self.lines_to_ignore = -2
        
    def get_sentence_tokenized_transcript(self, start_from=0, finish_at=None):
        """Extracts the transcript from the pdf file and returns a DataFrame with the sentences tokenized using spaCy

        Args:
            start_from (int, optional): The page to start from. Defaults to 0.
            finish_at (_type_, optional): The page to finish at. Defaults to None.

        Returns:
            pd.DataFrame: DataFrame with the sentences tokenized using spaCy
        """
        transcript = self.extract_transcript(start_from=start_from, finish_at=finish_at)
        
        # Create the dataframe from transcript dict
        df = pd.DataFrame.from_dict(transcript, orient="index")
        df["sentences"] = df["sentences"].apply(lambda x: " ".join(x))

        # Tokenize sentences using spaCy
        def tokenize_sentences(text):
            doc = nlp(text)
            return [sent.text for sent in doc.sents]

        # Apply spaCy tokenizer to the 'Speech' column and explode the DataFrame
        df_expanded = df.assign(sentences=df['sentences'].apply(tokenize_sentences)).explode('sentences')
        # Reset index for a cleaner result
        df_expanded.reset_index(drop=True, inplace=True)
        return df_expanded
        
    def extract_transcript(
        self,
        start_from=0,
        finish_at=None,
        num_sentences=1,
    ):
        """Extracts the transcript from the pdf file.

        Args:
            start_from (int, optional): The page to start from. Defaults to 0.
            finish_at (int, optional): The page to finish at. Defaults to None.
            num_sentences (int, optional): (Not implemented) Number of sentences to extract for each speech. Defaults to 1.

        Returns:
            dict: Dictionary where each key is the id of the speech and the value is a dictionary with the person, title and sentences of the speech
        """

        # Initialize the transcript dictionary
        transcript = {}
        # Initialize the id
        id = 0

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
            else:
                page_idx, line_idx, person = person_output

                # Extract page lines
                page_lines = self.get_page_lines(page_idx)

                if line_idx + 4 == len(page_lines):
                    potential_title_line = page_lines[line_idx + 1]
                    if self._is_title(potential_title_line):
                        title = potential_title_line["text"]
                        # 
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
                        line_idx += 1
                        page_idx += 1
                else:
                    potential_title_line = page_lines[line_idx + 1]
                    if self._is_title(potential_title_line):
                        title = potential_title_line["text"]
                        line_idx += 2
                    else:
                        title = "Unknown"
                        line_idx += 1
                    
                # # Check if the person is in the no_title_list
                # if not self._has_title(person):
                #     title = person
                #     line_idx += 1

                #     # Check if we are at the end of the page,
                #     # if so, increment the page index and set the line index to 1
                #     if line_idx + 2 == len(page_lines):
                #         page_idx += 1
                #         # Check why?
                #         line_idx = 1

                # # If the person has a title but title in the next page
                # elif line_idx + 3 == len(page_lines):
                #     page_idx += 1
                #     title = self.get_page_lines(page_idx)[1]["text"]

                #     # Check why?
                #     line_idx = 2

                # # TODO: BE sure about this
                # elif line_idx + 4 >= len(page_lines):
                #     title = page_lines[line_idx + 1]["text"]
                #     # title = self.get_page_lines(page_idx)[1][
                #     #     "text"
                #     # ]  # TODO: Shouldn't it be [-1]?
                #     page_idx += 1
                #     line_idx = 1

                # # If neither of the above, get the title from below line
                # else:
                #     title = page_lines[line_idx + 1]["text"]
                #     line_idx += 2

                # Extract the sentences of the speech
                person_speech = self.get_person_speech(
                    page_idx, line_idx, finish_at=finish_at
                )

                # Check if the person_speech is None
                if person_speech is None:
                    return transcript
                else:
                    sentences, page_idx, line_idx = person_speech

                # Add the person, title and sentences to the transcript dictionary
                transcript[id] = {
                    "person": person,
                    "title": title,
                    "sentences": sentences,
                }

                # Increment the id
                id += 1

        return transcript

    def find_person(self, page_idx, line_idx):
        """Starts parsing the pdf from the given page and line index and finds the person speaking by looking for bold text
        When it finds a person, it returns the name of the person and the page and line index of the line and terminates the search

        Args:
            pdf (pdfplumber.pdf.PDF): Pdf object from pdfplumber
            page_idx (int): Index of the page to start from
            line_idx (int): Index of the line to start from
            exception_list (list, optional): Persons that will not be considered. Defaults to ["presentation", "question and answer"].

        Returns:
            page_idx, line_idx, person (int, int, str): Page and line index of the person speaking and the name of the person
        """

        # Search for a person till the end of the document
        while True:
            if page_idx >= self.num_pages:
                return None

            lines = self.get_page_lines(page_idx)

            # Loop through the lines
            for idx, line in enumerate(lines[line_idx:], line_idx):
                # If the line is the first line of the page, continue TODO: Be sure about this
                if idx == 0:
                    continue

                # TODO: Make this robust

                # Check if the font is the same as the person font and the x0 is less than 40
                if self._is_person(line):
                    # Get the person
                    person = line["text"]

                    # Check if the found item is in the exception list
                    if person.lower() in self.person_exception_list:
                        pass
                    else:
                        # Return the page and line index and the person
                        return (page_idx, idx, person)

            line_idx = 0
            page_idx += 1

    def get_person_speech(
        self,
        page_idx,
        line_idx,
        **kwargs,
    ):
        """Starts parsing the pdf from the given page and line index and extracts the sentences of a speech
        It then returns the sentences and the page and line index of the last sentence

        Args:
            page_idx (int): Index of the page to start from
            line_idx (int): Index of the line to start from

        Returns:
            sentences, page_idx, line_idx (list, int, int): Extracted sentences of the speech, page and line index of the last sentence
        """
        sentences = []

        finish_at = kwargs.get("finish_at", None)

        while True:
            # TODO: This part may be fixed and optimized

            # Check if finish_at is not None
            if finish_at is not None:
                # If page_idx has arrived to finish_at page, and the sentences are empty, return None
                if page_idx >= finish_at and sentences == []:
                    return None

                # If the page is finished but the sentences are not return the sentences, page and line index
                elif page_idx >= finish_at and sentences != []:
                    return sentences, page_idx, line_idx

            # Extract the text lines
            lines = self.get_page_lines(page_idx)

            # Loop through the lines till the end of the page, if the speech has finished, return the sentences, page and line index
            for idx, line in enumerate(
                lines[line_idx : self.lines_to_ignore], line_idx
            ):  # TODO: Are we sure about lines_to_ignore?
                if self._is_person_speech(line):
                    # Get the sentence
                    sentence = line["text"]

                    # Check if the sentence contains the text_delete_list and delete it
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

    def get_page_lines(self, page_idx):
        """Returns the lines of the given page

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

    def _is_person(self, line):
        """Checks if the line contains a person speaking

        Args:
            line (dict): Line dictionary

        Returns:
            bool: True if the line contains a person speaking, False otherwise
        """
        # Check if the font is the same as the person font and the x0 is less than 40
        # This is the first character of the line, so we can use it to check the font
        char = line["chars"][0]
        if (
            (self.font_dict["person_font"] == char["fontname"])
            and line["x0"] < 40
            and char["size"] == self.font_dict["person_font_size"]
        ):
            return True
        return False

    def _is_person_speech(self, line):
        """Checks if the line contains a person speaking

        Args:
            line (dict): Line dictionary

        Returns:
            bool: True if the line contains a person speech, False otherwise
        """
        # This is the first character of the line, so we can use it to check the font
        char = line["chars"][0]
        if (
            self.font_dict["speech_font"] == char["fontname"]
            and line["x0"] < 40
            # and char["size"] == int(self.font_dict["speech_font_size"])
        ):
            return True

        return False

    def _is_title(self, line):
        """Checks if the potential title is a title

        Args:
            potential_title (str): Potential title

        Returns:
            bool: True if the potential title is a title, False otherwise
        """
        # This is the first character of the line, so we can use it to check the font
        char = line["chars"][0]
        if (
            self.font_dict["title_font"] == char["fontname"]
            and line["x0"] < 40
            # and char["size"] == int(self.font_dict["speech_font_size"])
        ):
            return True
        return False
    
    # Deprecated
    def _has_title(self, person):
        """Checks if the person has a title

        Args:
            person (str): Name of the person

        Returns:
            bool: True if the person has a title, False otherwise
        """
        if person.lower() in self.no_title_list:
            return False
        return True

    def get_font_dict(self, font_group):
        """Rather than giving the font dictionary, the font group can be given and the font dictionary can be created
        TODO: Implement this function

        Args:
            font_group (str): Font group of the pdf (e.g. "2012_1"
        """
        pass


# Important
def split_pdf_files(pdf_path, output_dir):
    """Splits the unified pdf file into separate pdf files, each containing a different company's data

    Args:
        pdf_path (str): Path to the pdf file
        output_dir (str): Path to the directory to save the splitted pdf files
    """
    #
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages
        len_pages = len(pages)
        #
        company_data = []
        idx = len_pages - 1
        while True:
            page = pages[idx]
            lines = page.extract_text_lines()
            for j in range(3, 0, -1):
                possible_page_number = lines[-j]["text"].split()[-1].strip()
                if possible_page_number.isdigit():
                    page_number = possible_page_number
            #
            if page_number == "1":
                pass
            else:
                company_data.append({"idx": idx, "text": lines[0]["text"]})
            idx -= int(page_number)
            #
            if idx == -1:
                break
    #
    print("Saving PDF!")
    for i, data in enumerate(tqdm(company_data)):
        text_data = data["text"]
        text_data = text_data.replace("/", "-")
        output_filename = os.path.join(output_dir, f"{text_data}.pdf")
        # Determine the start index
        if i == len(company_data) - 1:
            start = 0
        else:
            start = company_data[i + 1]["idx"] + 1
        end = data["idx"]
        # Save the pdf
        pdf_reader = PdfReader(pdf_path)
        pdf_writer = PdfWriter()  # we want to reset this when starting a new pdf
        for idx in range(start, end + 1):
            pdf_writer.add_page(pdf_reader.pages[idx])
        with open(output_filename, "wb") as out:
            pdf_writer.write(out)



########################################################################################
# Functions
def find_person(
    pdf,
    page_idx,
    line_idx,
    exception_list=["presentation", "question and answer"],
):
    """Starts parsing the pdf from the given page and line index and finds the person speaking by looking for bold text
    When it finds a person, it returns the name of the person and the page and line index of the line and terminates the search

    Args:
        pdf (pdfplumber.pdf.PDF): Pdf object from pdfplumber
        page_idx (int): Index of the page to start from
        line_idx (int): Index of the line to start from
        exception_list (list, optional): Persons that will not be considered. Defaults to ["presentation", "question and answer"].

    Returns:
        page_idx, line_idx, person (int, int, str): Page and line index of the person speaking and the name of the person
    """

    # Search for a person till the end of the document
    while True:
        # If the document is finished, return None
        if page_idx >= len(pdf.pages):
            return None

        page = pdf.pages[page_idx]
        lines = page.extract_text_lines()

        # Loop through the lines
        for idx, line in enumerate(lines[line_idx:], line_idx):
            # Make this robust
            if (
                "boldmt" in line["chars"][0]["fontname"].lower()
                or "Verdana-Bold" in line["chars"][0]["fontname"]
            ) and line["x0"] < 40:
                person = line["text"]
                if person.lower() in exception_list:
                    pass
                else:
                    return (page_idx, idx, person)

        line_idx = 0
        page_idx += 1


def extract_sentences(
    pdf,
    page_idx,
    line_idx,
    # num_sentences=1,
    text_delete_list=["[Operator Instructions]"],
    **kwargs,
):
    """Starts parsing the pdf from the given page and line index and extracts the sentences of a speech
    It then returns the sentences and the page and line index of the last sentence

    Args:
        pdf (pdfplumber.pdf.PDF): Pdf object from pdfplumber
        page_idx (int): Index of the page to start from
        line_idx (int): Index of the line to start from
        text_delete_list (list, optional): Phrases to delete from sentences. Defaults to ["presentation", "question and answer"].

    Returns:
        sentences, page_idx, line_idx (list, int, int): Extracted sentences of the speech, page and line index of the last sentence
    """
    sentences = []
    continue_search = True

    finish_at = kwargs.get("finish_at", None)

    while continue_search:
        # TODO: This part may be fixed and optimized

        # Check if finish_at is not None
        if finish_at is not None:
            # If page_idx has arrived to finish_at page, and the sentences are empty, return None
            if page_idx >= finish_at and sentences == []:
                return None

            # If the page is finished but the sentences are not return the sentences, page and line index
            elif page_idx >= finish_at and sentences != []:
                return sentences, page_idx, line_idx

        # Get the page
        page = pdf.pages[page_idx]

        # Extract the text lines
        lines = page.extract_text_lines()

        # Loop through the lines till the end of the page, if the speech has finished, return the sentences, page and line index
        for idx, line in enumerate(lines[line_idx:-2], line_idx):
            if (
                (
                    "arialunicodems" in line["chars"][0]["fontname"].lower()
                    or "Verdana" in line["chars"][0]["fontname"]
                )
                and "bold" not in line["chars"][0]["fontname"].lower()
                and line["x0"] < 40
            ):
                # Get the sentence
                sentence = line["text"]

                # Check if the sentence contains the text_delete_list and delete it
                for phrase in text_delete_list:
                    if phrase in sentence:
                        sentence = sentence.replace(phrase, "")

                # Add the sentence to the list
                sentences.append(sentence)

            else:
                line_idx = idx
                continue_search = False
                return sentences, page_idx, idx

        line_idx = 1
        page_idx += 1

    return None


def identify_person_speeches(
    pdf_path,
    start_from=0,
    num_sentences=1,
    exception_list=["presentation", "question and answer"],
    no_title_list=["operator", "unknown attendee"],
    text_delete_list=["[Operator Instructions]"],
):
    """
    Identify the person speaking in the  call

    Parameters:
        pdf_path (str): path to the pdf file
        start_from (int): page number to start from
        exception_list (list): list of persons or words to ignore
    Returns:
        data_dict (dict): dictionary with the page number, line number and text
    """

    idx = 0
    with pdfplumber.open(pdf_path) as pdf:
        data_dict = {}

        for i in range(start_from, len(pdf.pages)):  # len(pdf.pages)+1):
            # Get the text of the whole page
            page = pdf.pages[i]

            # Extract the text lines
            lines = page.extract_text_lines()

            # Loop through the lines
            for j, line in enumerate(lines):
                # Check if the line is bold
                if "boldmt" in line["chars"][0]["fontname"].lower() and j + 2 < len(
                    lines
                ):
                    # Check if the line contains the expection words like "presentation"
                    if line["text"].lower() in exception_list:
                        pass

                    # Add the line to the dictionary with the page number, line number and text
                    else:
                        # TODO: Optimize this part
                        # Get the person, title and sentences
                        person = line["text"]

                        if person.lower() in no_title_list:
                            j = j - 1

                        title = lines[j + 1]["text"]
                        # Check if the title is in the same page or the next page
                        if j + 3 == len(lines):
                            lines = pdf.pages[i + 1].extract_text_lines()
                            title = lines[1]["text"]
                            sentence = lines[2]["text"]

                        # Check if the sentences are in the same page or the next page
                        elif j + 4 >= len(lines):
                            lines = pdf.pages[i + 1].extract_text_lines()
                            sentence = lines[1]["text"]

                        else:
                            sentence = lines[j + 2]["text"]

                        # TODO:
                        # Maybe add this in a different function
                        # Check if the sentence contains the text_delete_list and delete it
                        for phrase in text_delete_list:
                            if phrase in sentence:
                                sentence = sentence.replace(phrase, "")

                        # Add the data to the dictionary
                        data_dict[idx] = {
                            "page": i,
                            "line": j,
                            "person": person,
                            "title": title,
                            "sentence": sentence,
                        }
                        idx += 1

    return data_dict


def find_bold(pdf_path, from_page=1, to_page=None):
    """#TODO Check this function and fix it if necessary and add docstring accordingly
    Args:
        pdf_path (_type_): _description_
        from_page (int, optional): _description_. Defaults to 1.
        to_page (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    # TODO Add to_page if necessary

    bold_words = []
    with pdfplumber.open(pdf_path) as pdf:
        for i in range(from_page - 1, len(pdf.pages) + 1):
            try:
                text = pdf.pages[i]
                word = ""
                for element in text.objects["char"]:
                    if "boldmt" in element["fontname"].lower():
                        word += element["text"]
                    else:
                        if word != "":
                            bold_words.append(word)
                        word = ""

            except IndexError:
                print("")
                break

    return bold_words
