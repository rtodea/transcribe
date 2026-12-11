"""Transcribe with WhisperX: faster-whisper large-v3, word alignment, pyannote diarization.

Usage (from the project folder, in Git Bash):

    HF_HOME=.hf-home HF_TOKEN=hf_... .venv-whisperx/Scripts/python.exe whisperx_main.py audio/x.mp3 \
        [--speakers 2] [--out out.txt]

Without HF_TOKEN (or $HF_HOME/token) the script skips the diarization and writes the aligned transcript only.
The output uses the format of main.py, with the speaker in brackets:

    0:00:00 - 0:00:05 :  [SPEAKER_00] Earlier this year, like around the time Praveen left.

A new line starts at every change of speaker, so a line never holds two voices.
"""

import argparse
import gc
import json
import os
import re
import time
from datetime import timedelta

import torch
import whisperx


def hms(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


LINE = re.compile(r"(\d+:\d\d:\d\d) - (\d+:\d\d:\d\d) :  ?(.*)")


def secs(hms_text: str) -> int:
    h, m, s = (int(x) for x in hms_text.split(":"))
    return h * 3600 + m * 60 + s


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def lines_by_speaker(segments):
    """Split the aligned segments into runs of words with one speaker each."""
    runs = []
    for seg in segments:
        words = [w for w in seg.get("words", []) if "start" in w]
        if not words:  # a segment with no aligned word, e.g. a number only
            runs.append([seg.get("speaker", "?"), seg["start"], seg["end"], seg["text"].strip()])
            continue
        for w in words:
            spk = w.get("speaker", seg.get("speaker", "?"))
            if runs and runs[-1][0] == spk and w["start"] - runs[-1][2] < 2.0:
                runs[-1][2] = w["end"]
                runs[-1][3] += " " + w["word"]
            else:
                runs.append([spk, w["start"], w["end"], w["word"]])
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--speakers", type=int, default=None, help="exact number of speakers, if known")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--asr-device", default=None,
                    help="cuda or cpu (faster-whisper has no Apple GPU support). Default: cuda if present")
    ap.add_argument("--compute-type", default=None,
                    help="float16 on cuda, int8 on cpu by default")
    ap.add_argument("--diar-device", default=None,
                    help="cuda, mps or cpu for alignment and diarization. Default: cuda, else mps, else cpu")
    ap.add_argument("--transcript", default=None,
                    help="label the lines of an existing transcript in the house format "
                         "(H:MM:SS - H:MM:SS :  text) instead of transcribing. One label per line")
    ap.add_argument("--aligned-json", default=None,
                    help="reuse the aligned result of an earlier run and skip the transcription")
    args = ap.parse_args()

    has_cuda = torch.cuda.is_available()
    has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    asr_device = args.asr_device or ("cuda" if has_cuda else "cpu")
    compute_type = args.compute_type or ("float16" if asr_device == "cuda" else "int8")
    device = args.diar_device or ("cuda" if has_cuda else "mps" if has_mps else "cpu")
    out = args.out or os.path.splitext(args.audio)[0] + "-whisperx.txt"
    token = os.environ.get("HF_TOKEN")
    token_file = os.path.join(os.environ.get("HF_HOME", ".hf-home"), "token")
    if not token and os.path.exists(token_file):
        with open(token_file, encoding="utf-8-sig") as f:
            token = f.read().strip()
    t0 = time.time()

    audio = whisperx.load_audio(args.audio)
    log(f"audio {len(audio) / 16000 / 60:.1f} min; asr {args.model} on {asr_device}/{compute_type}, "
        f"align+diarize on {device}")

    cache = os.path.splitext(out)[0] + ".aligned.json"
    if args.transcript:
        segs = []
        for raw in open(args.transcript, encoding="utf-8"):
            m = LINE.match(raw.rstrip("\n"))
            if m:
                segs.append({"start": secs(m[1]), "end": max(secs(m[2]), secs(m[1]) + 1), "text": m[3]})
        result = {"segments": segs}
        log(f"read {len(segs)} lines of {args.transcript}; no transcription")
    elif args.aligned_json:
        with open(args.aligned_json, encoding="utf-8") as f:
            result = json.load(f)
        log(f"loaded {args.aligned_json}")
    else:
        model = whisperx.load_model(args.model, asr_device, compute_type=compute_type)
        log("model loaded")
        result = model.transcribe(audio, batch_size=args.batch_size)
        language = result["language"]
        free(model)
        log(f"transcribed, language={language}, {len(result['segments'])} segments")

        align_model, meta = whisperx.load_align_model(language_code=language, device=device)
        result = whisperx.align(result["segments"], align_model, meta, audio, device,
                                return_char_alignments=False)
        free(align_model)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump({"segments": result["segments"]}, f)
        log(f"aligned, saved {cache}")

    if token:
        from whisperx.diarize import DiarizationPipeline

        diarizer = DiarizationPipeline(token=token, device=torch.device(device))
        kw = {"min_speakers": args.speakers, "max_speakers": args.speakers} if args.speakers else {}
        turns = diarizer(audio, **kw)
        result = whisperx.assign_word_speakers(turns, result)
        log(f"diarized, speakers: {sorted(turns['speaker'].unique())}")
    else:
        log("HF_TOKEN not set: diarization skipped")

    with open(out, "w", encoding="utf-8") as f:
        for spk, start, end, text in lines_by_speaker(result["segments"]):
            label = f"[{spk}] " if token else ""
            f.write(f"{hms(start)} - {hms(end)} :  {label}{text.strip()}\n")
    log(f"wrote {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
