#!/bin/bash

# Set the CUDA_VISIBLE_DEVICES environment variable
export CUDA_VISIBLE_DEVICES=1

# Path to your Python script
python_script_path="transcribe.py"

# Define the arguments
device="cuda"
batch_size=8
compute_type="float32"
data_dir_path="./data"
year="2014"

# Run the Python script with the arguments
python "$python_script_path" \
  --device "$device" \
  --batch_size "$batch_size" \
  --compute_type "$compute_type" \
  --data_dir_path "$data_dir_path" \
  --year "$year"