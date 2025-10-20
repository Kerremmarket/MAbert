#!/bin/bash

# Activate your Python environment if needed
# source /path/to/your/venv/bin/activate

# Run the first script on GPU 0
CUDA_VISIBLE_DEVICES=0 python transcribe_whisperx_original.py &

# Run the second script on GPU 1
CUDA_VISIBLE_DEVICES=1 python transcribe_whisperx_original.py &

# Wait for both scripts to finish
wait

echo "Both transcription processes have completed."