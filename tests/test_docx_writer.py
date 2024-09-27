import os
import tempfile
import pytest
from docx import Document

from tests.path_helpers import path_from_here
from tests.recognition_helpers import load_sample_recognition_result
from transcribe.docx_writer import write_to_file
import glob


def clean_up_previously_generated_files(temp_dir):
    existing_files = glob.glob(os.path.join(temp_dir, "headhunters-small-*.docx"))
    for file in existing_files:
        os.remove(file)



def test_write_docx():
    temp_dir = path_from_here("generated")
    clean_up_previously_generated_files(temp_dir)

    result = load_sample_recognition_result("samples/openai_whisper-large-v3/headhunters-2min.json")
    _, temp_path = tempfile.mkstemp(dir=temp_dir, prefix="headhunters-small-", suffix=".docx")
    write_to_file(result, temp_path)
    
    doc = Document(temp_path)
    question_bold = False
    for paragraph, chunk in zip(doc.paragraphs, result["chunks"]):
        assert chunk["text"] in paragraph.text

        if "?" in chunk["text"]:
            if any(run.bold for run in paragraph.runs):
                question_bold = True

    assert question_bold, "No paragraphs with questions are highlighted with bold"
