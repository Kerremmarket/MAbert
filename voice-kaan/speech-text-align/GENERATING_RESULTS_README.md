# How to Generate the Final Aligned CSV

This guide explains how to use this repository to align an audio file (e.g., an earnings call recording) with its corresponding PDF transcript. The final output is a single CSV file containing the aligned text, timestamps, speaker information, and detailed audio features.

## Prerequisites

1.  **Python Environment**: It is highly recommended to use Conda to install the dependencies.
    ```bash
    # Create and activate a new conda environment
    conda create --name speech-align --file requirements.txt
    conda activate speech-align
    ```

2.  **Input Files**: You will need two files to start:
    *   Your audio file (e.g., `my_call.mp3`)
    *   Your PDF transcript (e.g., `my_transcript.pdf`)

## Step-by-Step Guide

The process involves three main steps: transcribing the audio, extracting the PDF text, and finally, running the main alignment script.

### Step 1: Create Whisper JSON from Audio

First, we need to run the audio file through Whisper to get a machine-generated transcript with initial timestamps.

1.  **Place Your Audio File**:
    Create a directory for your audio file that includes the year. The `transcribe.py` script expects this structure. For example, for a file from 2023:
    `data/recordings_v2/2023/my_call.mp3`

2.  **Run the Transcription Script**:
    Execute `transcribe.py`, pointing it to the correct year.

    ```bash
    python transcribe.py --year 2023
    ```
    *This may take a while depending on the length of your audio and the hardware you are using (GPU is recommended).*

3.  **Check the Output**:
    A new JSON file will be created in `data/whisper_transcripts_v2/2023/my_call.json`. This file contains the text and word-level timestamps from Whisper.

### Step 2: Create PDF JSON from PDF Transcript

Next, we need to extract the structured text from the PDF transcript.

1.  **Modify `extract_pdf.py`**:
    Open the `extract_pdf.py` script and change the `pdf_path` variable to point to your PDF file.

    ```python
    # In extract_pdf.py
    def main() -> None:
        """Main script."""
        # --- CHANGE THIS LINE ---
        pdf_path = Path("data/my_pdfs/2023/1/my_transcript.pdf")
        # ----------------------

        group_info = get_pdf_group_info(pdf_path)
        # ... rest of the script
    ```

2.  **Place Your PDF File**:
    The script determines the `year` and `font_group` from the PDF's file path. You must create a directory structure that matches what you set in the script. The `font_group` is usually `1` or `2`; you may need to experiment to see which works best for your PDF's formatting.

    For the example path in step 1, you would place your file here:
    `data/my_pdfs/2023/1/my_transcript.pdf`

3.  **Run the Extraction Script**:
    ```bash
    python extract_pdf.py
    ```

4.  **Check the Output**:
    A new JSON file will be created in the same directory: `data/my_pdfs/2023/1/my_transcript.json`.

### Step 3: Generate the Final Aligned CSV

Now that we have the two required JSON files and the original audio, we can run the main alignment script.

1.  **Organize Your Files**:
    The `main.py` script expects all input files to be in a single directory under `data/example_data/`.

    *   Create a directory for your run, named after the year: `data/example_data/2023/`
    *   Copy the three necessary files into this new directory:
        1.  The original audio file: `my_call.mp3`
        2.  The Whisper JSON from Step 1: `my_call.json` -> **Rename it to include "Audio Transcript"**: `my_call_Audio Transcript.json`
        3.  The PDF JSON from Step 2: `my_transcript.json`

    Your final directory should look like this:
    ```
    data/
    └── example_data/
        └── 2023/
            ├── my_call.mp3
            ├── my_call_Audio Transcript.json  <-- Renamed Whisper output
            └── my_transcript.json             <-- PDF output
    ```

2.  **Run the Main Alignment Script**:
    ```bash
    python main.py
    ```

3.  **Get the Final Result**:
    The script will process the files and generate the final, detailed CSV file in the `data/example_data/` directory, named `result.csv`. This file contains the aligned sentences, speaker information, timestamps, and a rich set of audio features for each segment.
