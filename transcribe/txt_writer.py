from transcribe.timestamps import add_timestamp


def write_line(recognition_chunk):
    return add_timestamp(recognition_chunk)

def write_to_file(result, filename):
    with open(filename, "a", encoding="utf-8") as f:
        for result_line in result["chunks"]:
            result_string = write_line(result_line)
            f.write(result_string + "\n")
