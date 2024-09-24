import os
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Set up device and model parameters
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
model_id = "openai/whisper-large-v3"

# Load model and processor
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
)
model.to(device)

processor = AutoProcessor.from_pretrained(model_id)

# Create ASR pipeline
pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    max_new_tokens=128,
    chunk_length_s=30,
    batch_size=16,
    return_timestamps=True,
    torch_dtype=torch_dtype,
    device=device,
)

# Get list of MP3 files in the directory
mp3_files = []
directory = "audio"

for root, dirs, files in os.walk(directory):
    for file in files:
        if file.lower().endswith('.mp3'):
            file_path = os.path.join(root, file)
            mp3_files.append(file_path)

# Process each MP3 file
for mp3 in mp3_files:
    result = pipe(mp3)
    print(result)
    filename = os.path.splitext(mp3)[0] + ".txt"
    result_string = ""

    for result_line in result["chunks"]:
        if result_line["timestamp"][0] is not None and result_line["timestamp"][1] is not None:
            timestamp_a_hours = int(result_line["timestamp"][0] / 3600)
            timestamp_a_minutes = int((result_line["timestamp"][0] % 3600) / 60)
            timestamp_a_seconds = int(result_line["timestamp"][0] % 60)
            timestamp_a_minutes_prefix = "" if timestamp_a_minutes > 9 else "0"
            timestamp_a_seconds_prefix = "" if timestamp_a_seconds > 9 else "0"

            timestamp_b_hours = int(result_line["timestamp"][1] / 3600)
            timestamp_b_minutes = int((result_line["timestamp"][1] % 3600) / 60)
            timestamp_b_seconds = int(result_line["timestamp"][1] % 60)
            timestamp_b_minutes_prefix = "" if timestamp_b_minutes > 9 else "0"
            timestamp_b_seconds_prefix = "" if timestamp_b_seconds > 9 else "0"

            result_string += f"{timestamp_a_hours}:{timestamp_a_minutes_prefix}{timestamp_a_minutes}:{timestamp_a_seconds_prefix}{timestamp_a_seconds} - {timestamp_b_hours}:{timestamp_b_minutes_prefix}{timestamp_b_minutes}:{timestamp_b_seconds_prefix}{timestamp_b_seconds} : {result_line['text']}\n"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(result_string)
