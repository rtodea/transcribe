from operator import truediv

from transcribe.timestamps import add_timestamp
from docx import Document
import re


def write_line(recognition_chunk):
    return add_timestamp(recognition_chunk)


def write_to_file(result, filename):
    doc = Document()
    for result_line in result["chunks"]:
        result_string = write_line(result_line)
        # add bold in sub sentence
        # if "?" in result_string:
        #     paragraph = doc.add_paragraph()
        #     sentences = re.split(r'(?<!\w\.\w.)(?!\.\w)([.?!])', result_string)
        #     full_sentences = ["".join(x) for x in zip(sentences[::2], sentences[1::2])]
        #     for sentence in full_sentences:
        #         if "?" in sentence:
        #             run = paragraph.add_run(sentence)
        #             run.bold = True
        #         else:
        #             paragraph.add_run(sentence)
        # else:
        #     doc.add_paragraph(result_string)

        # Entire paragraph
        if "?" in result_string:
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(result_string)
            run.bold = True
        else:
            doc.add_paragraph(result_string)
    doc.save(filename)
