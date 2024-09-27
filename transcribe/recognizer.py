from datetime import datetime

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import time


def log_with_timestamp(label):
    current_time = time.time()
    current_datetime = datetime.fromtimestamp(current_time)
    formatted_time = current_datetime.strftime("%H:%M:%S")
    with_timestamp = "[" + formatted_time + "] " + label
    print(with_timestamp)


def create_pipeline():
    # Set up device and model parameters
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "openai/whisper-large-v3"

    log_with_timestamp(f"AutoModelForSpeechSeq2Seq.from_pretrained BEGIN")
    # Load model and processor
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)
    log_with_timestamp(f"AutoModelForSpeechSeq2Seq.from_pretrained END")

    log_with_timestamp(f"AutoProcessor.from_pretrained BEGIN")
    processor = AutoProcessor.from_pretrained(model_id)
    log_with_timestamp(f"AutoProcessor.from_pretrained END")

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

    return pipe
