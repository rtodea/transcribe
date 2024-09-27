# Transcriber

Transcribing `MP3` files into `TXT`.

## Installation

Follow instructions from [current-setup](./docs/current-setup/index.md).

## Running

> Optional
>
> Use `.env.template` to create `.env` to preload another folder for `HF_HOME`

```bash
python main.py
```

It will consume whatever you have in your `audio` folder.

If you want a different folder:

```bash
python main.py --audio-directory audio
```

## `ffmpeg` command to shorten an MP3 file

```bash
ffmpeg -i '.\tmp\Headhunters full shoot_1.mp3' -acodec copy -t 120 tmp\headhunter.mp3
```