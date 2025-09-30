import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

from transcribe.recognizer import create_pipeline, log_with_timestamp
import transcribe.txt_writer as txt_writer
#import transcribe.docx_writer as docx_writer
import argparse


DEFAULT_AUDIO_FOLDER = "audio"


def parse_args():
    parser = argparse.ArgumentParser(description="Process MP3 files in the given directory.")
    parser.add_argument('--audio-directory', '-ad', type=str,
                        help='Path to the directory containing audio files',
                        default=DEFAULT_AUDIO_FOLDER)
    return parser.parse_args()


def find_mp3_files(directory):
    mp3_files = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.mp3'):
                file_path = os.path.join(root, file)
                mp3_files.append(file_path)

    return mp3_files


def main():
    args = parse_args()
    directory = args.audio_directory
    pipe = create_pipeline()

    mp3_files = find_mp3_files(directory)
    log_with_timestamp(f"Processing {len(mp3_files)} MP3 file(s)")
    for mp3 in mp3_files:
        log_with_timestamp(f"Processing {mp3} BEGIN")
        result = pipe(mp3)
        log_with_timestamp(f"Processing {mp3} END")

        txt_filename = os.path.splitext(mp3)[0] + ".txt"
        txt_writer.write_to_file(result, txt_filename)
 #       docx_filename = os.path.splitext(mp3)[0] + ".docx"
 #       docx_writer.write_to_file(result, docx_filename)


if __name__ == "__main__":
    main()
