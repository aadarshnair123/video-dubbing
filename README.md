# Automated Video Dubbing (any language → English)

`dub.py` takes a YouTube URL, downloads the video and makes a new copy of it dubbed into English. The video stream is copied as-is, and each English line starts at the same moment the original speaker said it.

## Setup

```bash
# 1. ffmpeg must be on PATH
#    Windows: winget install ffmpeg   |   macOS: brew install ffmpeg   |   Ubuntu: sudo apt install ffmpeg
# 2. Python 3.10+
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install demucs                                    # optional, for --keep-background
```

## Run

```bash
python dub.py "https://www.youtube.com/watch?v=XXXX"
python dub.py "URL" --keep-background                 # keep the original music under the dub
python dub.py "URL" --source-lang hi --voice en-IN-PrabhatNeural
python dub.py                                         # prompts for the URL
```

Output goes into `output/`:
- `<title>_dubbed_en.mp4`: the dubbed video
- `<title>_en.srt`: English subtitles (comes free from the transcript)
- `<title>_report.json`: processing time, time spent in each stage, timing stats

If a run is interrupted, run the same command again. Each stage saves its results in `.work/<video-id>/`, so the run picks up where it stopped.

## Architecture

```
YouTube URL
   │  yt-dlp
   ▼
source.mp4 ──ffmpeg──► speech_16k.wav
   │                        │ faster-whisper, task="translate"
   │                        ▼
   │                  timestamped English segments
   │                        │ group fragments → sentence-sized lines
   │                        │ pitch analysis → choose male/female voice
   │                        ▼
   │                  edge-tts (4 requests in parallel) → one clip per line
   │                        │ atempo fit to time slot, placed at original timestamp
   │                        ▼
   │                     dub.wav  (+ demucs no_vocals.wav if --keep-background)
   │                        │
   └────── ffmpeg  -c:v copy  (video not re-encoded) ──► dubbed_en.mp4
```

## Key decisions

| Decision | Why |
|---|---|
| **faster-whisper** instead of openai-whisper | It's the same Whisper model, but runs about 4× faster and uses less memory. That matters for the 2-hour video. |
| **`task="translate"`** | Transcription and translation happen in one pass, and the timestamps stay attached to the English text. |
| **`large-v2` by default** | For the translate task, large-v2 gives more reliable English output than large-v3. |
| **VAD filter + `condition_on_previous_text=False`** | Whisper tends to invent text during music and silence, and gets stuck repeating itself on long audio. These two settings stop both. |
| **Merge fragments into whole sentences** | Whisper often splits one sentence across several segments. Speaking each fragment separately sounds choppy and the intonation is wrong. Merged sentences sound like natural speech. |
| **edge-tts with Andrew/Ava neural voices** | Free, natural-sounding voices. Requests run in parallel with retries, so a 2-hour video doesn't take hours of TTS. |
| **Pick the voice from pitch** | The script measures the speaker's median pitch (librosa pYIN). Above about 185 Hz it uses a female voice, otherwise a male one, so the dub roughly matches the original speaker. |
| **Timing fit** | A line may use the pause after it, up to the start of the next line. If it's still too long, it's sped up (at most 1.45×, beyond which speech sounds unnatural). If it's much shorter than the original, it's slowed down slightly (at most 0.9×). `atempo` changes speed without changing pitch. |
| **Drift instead of overlap** | A line that still doesn't fit pushes the next line back a little rather than talking over it. The next natural pause absorbs the delay. The report lists how often this happened. |
| **Dub track written straight to disk, in order** | Memory use stays flat whatever the video length. Nothing holds 2 hours of audio in RAM. |
| **`-c:v copy`** | The video is never re-encoded, so quality is identical and muxing takes seconds. |
| **Optional Demucs background** | Strips the original voice but keeps the music and ambience, so the dub keeps the "same energy". |

## Results

| Video | Language | Length | Processing time (Colab T4 GPU) |
|---|---|---|---|
| [Raj Shamani podcast clip](https://youtu.be/v2Qp6NuXy4k) | Hindi | 28m 07s | 8m 57s |
| [Lord Ram's Earth - Real History Of India](https://youtu.be/LWCQ927gwas) | Hindi | 2h 30m 17s | about 1h 30m (TTS step slowed by the free service's rate limit; resumed from cache) |

## Processing time

Whisper is the slow step. A GPU makes a huge difference:
- **GPU (e.g. a free Google Colab T4)**: roughly 0.1–0.2× real time for large-v2
- **CPU only**: use `--model medium` or `small`, otherwise a 2-hour video can take many hours

## Limitations / next steps
- One English voice for the whole video. The stretch goal would add speaker diarization (pyannote.audio) and a distinct or cloned voice per speaker (Coqui XTTS).
- For Indian languages, translating with IndicTrans2 instead of Whisper's built-in translation would likely give better English.
