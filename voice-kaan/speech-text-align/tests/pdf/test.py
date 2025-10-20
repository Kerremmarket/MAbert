import insert_path  # noqa: F401
from src.utils.pdf import PDFExtractor
from font_dicts import font_dict_2012_2

def main():
    pdf_path = "/Users/kaankale/Desktop/Projects/speech-text-align/data/sampledata/AGILENT TECHNOLOGIES, INC. FQ1 2012 EARNINGS CALL FEB 15, 2012.pdf"
    pdf_extractor = PDFExtractor(font_dict=font_dict_2012_2, pdf_path=pdf_path)
    pdf_extractor._extract_transcript(start_from=3)
    df = pdf_extractor.get_sentence_tokenized_transcript()
    df.to_csv("trial.csv", index=False)


if __name__ == "__main__":
    main()
