import json

from tests.path_helpers import path_from_here


def load_sample_recognition_result(file_path):
    sample_file_path = path_from_here(file_path)
    sample_file = open(sample_file_path, 'r')
    data = json.load(sample_file)
    sample_file.close()

    return data
