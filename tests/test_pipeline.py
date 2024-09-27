from tests.path_helpers import path_from_here
from transcribe.recognizer import create_pipeline, log_with_timestamp
import json

def test_pipeline():
    file_path = path_from_here("samples/audio/headhunters-15sec.mp3")
    pipe = create_pipeline()
    results = pipe(file_path)
    with open(path_from_here("samples/openai_whisper-large-v3/headhunters-15sec.json"), "r") as json_file:
        results_snapshot = json.dumps(json.load(json_file))
        results_actual = json.dumps(results)
        assert results_snapshot == results_actual
