import os
import tempfile
import pytest

from tests.path_helpers import path_from_here
from tests.recognition_helpers import load_sample_recognition_result
from transcribe.txt_writer import write_to_file
import glob


def clean_up_previously_generated_files(temp_dir):
    existing_files = glob.glob(os.path.join(temp_dir, "headhunters-small-*.txt"))
    for file in existing_files:
        os.remove(file)


def load_lines_from_generated_txt(file_path):
    temp_file = open(file_path, "r")
    lines = temp_file.readlines()
    temp_file.close()

    return lines


def test_write_and_delete_temp_file():
    temp_dir = path_from_here("generated")
    clean_up_previously_generated_files(temp_dir)

    data = load_sample_recognition_result("samples/openai_whisper-large-v3/headhunters-1min.json")

    _, temp_path = tempfile.mkstemp(dir=temp_dir, prefix="headhunters-small-", suffix=".txt")
    write_to_file(data, temp_path)

    lines = load_lines_from_generated_txt(temp_path)
    first_line = lines[0]
    assert first_line == "0:00:00 - 0:00:03 :  TitleMatchNetwork.com\n"
    last_line = lines[-1]
    assert last_line == "0:01:07 - 0:01:13 :  Telling my brother. Hey, I'm gonna be a wrestler. Holy shit. Let's be a wrestler together. Let's be tag team matter of fact\n"
