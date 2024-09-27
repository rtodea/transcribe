import pytest

from transcribe.timestamps import add_timestamp


def test_add_timestamp_happy_path():
    result_line = {
        "timestamp": [3661, 7325],  # 1h 1m 1s -> 2h 2m 5s
        "text": "Example text"
    }
    expected = "1:01:01 - 2:02:05 : Example text"
    assert add_timestamp(result_line) == expected

def test_add_timestamp_missing_timestamp_key():
    result_line = {"text": "Example text"}
    assert add_timestamp(result_line) == ""