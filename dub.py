#!/usr/bin/env python3
"""
dub.py - Automated video dubbing: any-language YouTube video -> English dub.

Pipeline
--------
  1. Fetch        yt-dlp                     -> source.<ext>
  2. Extract      ffmpeg                     -> speech_16k.wav (mono, for ASR)
  3. Transcribe   faster-whisper             -> transcript.json (English, timestamped)
     + translate  (task="translate")
  4. Group        merge Whisper fragments into sentence-sized dub lines
  5. Voice        estimate speaker pitch     -> pick a male / female English voice
  6. Synthesize   edge-tts (parallel)        -> tts/00000.mp3 ...
  7. Fit & place  ffmpeg atempo + numpy      -> dub.wav (each line at its original timestamp)
  8. Background   demucs (optional)          -> no_vocals.wav (music / ambience kept)
  9. Mux          ffmpeg, video stream COPIED (no re-encode) -> <title>_dubbed_en.mp4

Every stage caches its output in a per-video work folder, so an interrupted
2-hour run resumes where it stopped instead of starting over.

Usage
-----
  python dub.py "https://www.youtube.com/watch?v=XXXX"
  python dub.py URL --keep-background          # keep the original music/ambience
  python dub.py URL --source-lang hi --voice en-IN-PrabhatNeural
  python dub.py /path/to/video.mp4             # already-downloaded video
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
TTS_SAMPLE_RATE = 24_000          # edge-tts native rate; the dub track is built at this rate
ASR_SAMPLE_RATE = 16_000          # what Whisper expects
TTS_RETRIES = 8                   # edge-tts retries per line (exponential backoff, max 2 min wait)
MAX_SPEEDUP = 1.45                # beyond this, sped-up speech starts sounding unnatural
MAX_SLOWDOWN = 0.90               # only slow lines down "slightly"
MALE_VOICE = "en-US-AndrewNeural"
FEMALE_VOICE = "en-US-AvaNeural"
FEMALE_PITCH_HZ = 185.0           # median F0 above this -> female voice (expressive male speech can reach ~175 Hz)

# Line grouping: Whisper emits short fragments; TTS sounds far more natural on whole sentences.
GROUP_MAX_GAP = 0.6               # seconds of silence allowed inside one line
GROUP_MAX_DURATION = 12.0         # seconds
GROUP_MAX_CHARS = 220


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list) -> bytes:
    """Run a subprocess, return stdout, raise with the tail of stderr on failure."""
    result = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        err = result.stderr.decode(errors="ignore")[-1500:]
        raise RuntimeError(f"Command failed: {' '.join(map(str, cmd[:6]))} ...\n{err}")
    return result.stdout


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def safe_filename(name: str) -> str:
    name = re.sub(r"[^\w\s.-]", "", name, flags=re.UNICODE).strip()
    return re.sub(r"\s+", "_", name)[:80] or "video"


def media_duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path])
    return float(out.decode().strip())


class StageTimer:
    """Records how long each pipeline stage takes (the submission asks for processing time)."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self.started = time.time()

    @contextmanager
    def stage(self, number: int, total: int, name: str):
        log(f"=== Step {number}/{total}: {name} ===")
        t0 = time.time()
        yield
        self.timings[name] = round(time.time() - t0, 1)
        log(f"    done in {fmt_duration(self.timings[name])}")

    @property
    def total(self) -> float:
        return time.time() - self.started


@dataclass
class Line:
    """One dubbed line: English text plus the time window it occupies in the original."""
    start: float
    end: float
    text: str


# --------------------------------------------------------------------------- #
# 1. Fetch
# --------------------------------------------------------------------------- #
COOKIES: str | None = None       # set from --cookies; helps when YouTube asks to "confirm you're not a bot"


def ydl_base_opts() -> dict:
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True}
    if COOKIES:
        opts["cookiefile"] = COOKIES
    return opts


def probe_video(url: str) -> dict:
    import yt_dlp
    with yt_dlp.YoutubeDL(ydl_base_opts()) as ydl:
        return ydl.extract_info(url, download=False)


def download_video(url: str, workdir: Path) -> Path:
    existing = [p for p in workdir.glob("source.*") if p.suffix in (".mp4", ".mkv", ".webm")]
    if existing:
        log(f"    cached: {existing[0].name}")
        return existing[0]

    import yt_dlp

    def hook(d: dict) -> None:
        if d["status"] == "downloading":
            pct = d.get("_percent_str", "").strip()
            speed = d.get("_speed_str", "").strip()
            print(f"\r    downloading {pct} at {speed}      ", end="", flush=True)
        elif d["status"] == "finished":
            print()

    opts = {
        **ydl_base_opts(),
        # Prefer H.264 + AAC in MP4 so the video stream can be copied straight into the output.
        "format": "bv*[ext=mp4]+ba[ext=m4a]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    files = [p for p in workdir.glob("source.*") if p.suffix in (".mp4", ".mkv", ".webm")]
    if not files:
        raise RuntimeError("Download finished but no video file was found.")
    return files[0]


# --------------------------------------------------------------------------- #
# 2. Extract audio
# --------------------------------------------------------------------------- #
def extract_audio(video: Path, out: Path, sample_rate: int, channels: int) -> Path:
    if not out.exists():
        tmp = out.with_suffix(".tmp.wav")
        run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vn",
             "-ac", channels, "-ar", sample_rate, tmp])
        tmp.rename(out)
    return out


# --------------------------------------------------------------------------- #
# 3. Transcribe + translate
# --------------------------------------------------------------------------- #
def pick_device(requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, ("float16" if requested == "cuda" else "int8")
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe_translate(audio: Path, workdir: Path, model_size: str, device: str,
                         source_lang: str | None) -> tuple[list[Line], str]:
    cache = workdir / "transcript.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        log(f"    cached transcript: {len(data['segments'])} segments")
        return [Line(**s) for s in data["segments"]], data["language"]

    from faster_whisper import WhisperModel

    device, compute_type = pick_device(device)
    log(f"    loading Whisper '{model_size}' on {device} ({compute_type})")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    # Pass the samples directly (already 16 kHz mono) instead of a path, so faster-whisper
    # doesn't need to decode with PyAV - avoids PyAV version incompatibilities.
    samples, _ = sf.read(audio, dtype="float32")
    segments_iter, info = model.transcribe(
        samples,
        task="translate",                    # speech in any language -> English text
        language=source_lang,                # None = auto-detect
        beam_size=5,
        vad_filter=True,                     # skip music/silence; fewer hallucinations
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,    # stops repetition loops on long videos
    )
    log(f"    detected language: {info.language} (p={info.language_probability:.2f}), "
        f"audio length {fmt_duration(info.duration)}")

    segments: list[Line] = []
    bar = tqdm(total=round(info.duration), unit="s", desc="    transcribing", leave=False)
    for seg in segments_iter:
        text = seg.text.strip()
        if text:
            segments.append(Line(round(seg.start, 3), round(seg.end, 3), text))
        bar.update(max(0, round(seg.end) - bar.n))
    bar.close()

    cache.write_text(json.dumps({"language": info.language,
                                 "segments": [asdict(s) for s in segments]},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"    {len(segments)} segments transcribed")
    return segments, info.language


# --------------------------------------------------------------------------- #
# 4. Group fragments into natural lines
# --------------------------------------------------------------------------- #
def group_lines(segments: list[Line]) -> list[Line]:
    """Merge adjacent fragments that belong to the same sentence.

    Whisper often splits one sentence across several segments. Synthesizing each
    fragment separately gives choppy, oddly-intonated speech, so fragments are
    joined while the gap is short, the sentence hasn't ended, and the line stays
    a reasonable length.
    """
    lines: list[Line] = []
    for seg in segments:
        text = seg.text.strip()
        if not re.search(r"\w", text):        # pure punctuation / noise
            continue
        if lines:
            prev = lines[-1]
            if (seg.start - prev.end <= GROUP_MAX_GAP
                    and not prev.text.rstrip().endswith((".", "?", "!"))
                    and seg.end - prev.start <= GROUP_MAX_DURATION
                    and len(prev.text) + len(text) <= GROUP_MAX_CHARS):
                prev.end = seg.end
                prev.text = f"{prev.text} {text}"
                continue
        lines.append(Line(seg.start, seg.end, text))
    return lines


# --------------------------------------------------------------------------- #
# 5. Voice selection
# --------------------------------------------------------------------------- #
def pick_voice(audio16k: Path, lines: list[Line]) -> str:
    """Pick a male or female English voice from the speaker's median pitch."""
    try:
        import librosa
    except ImportError:
        log("    librosa not installed - using default male voice (pass --voice to choose)")
        return MALE_VOICE

    # Sample up to ~60 s of speech spread across the whole video.
    step = max(1, len(lines) // 20)
    pitches = []
    for line in lines[::step][:20]:
        start = int(line.start * ASR_SAMPLE_RATE)
        stop = int(min(line.end, line.start + 3.0) * ASR_SAMPLE_RATE)
        chunk, _ = sf.read(audio16k, start=start, stop=stop, dtype="float32")
        if len(chunk) < ASR_SAMPLE_RATE // 2:
            continue
        f0, voiced, _ = librosa.pyin(chunk, fmin=60, fmax=400, sr=ASR_SAMPLE_RATE)
        pitches.extend(f0[voiced & ~np.isnan(f0)])

    if not pitches:
        return MALE_VOICE
    median = float(np.median(pitches))
    voice = FEMALE_VOICE if median >= FEMALE_PITCH_HZ else MALE_VOICE
    log(f"    speaker median pitch {median:.0f} Hz -> {voice}")
    return voice


# --------------------------------------------------------------------------- #
# 6. Synthesize
# --------------------------------------------------------------------------- #
async def _synthesize_all(lines: list[Line], voice: str, outdir: Path, concurrency: int) -> None:
    import edge_tts

    semaphore = asyncio.Semaphore(concurrency)
    failed: list[int] = []
    bar = tqdm(total=len(lines), unit="line", desc="    synthesizing", leave=False)

    async def synth(index: int, line: Line) -> None:
        path = outdir / f"{index:05d}.mp3"
        if path.exists() and path.stat().st_size > 0:
            bar.update(1)
            return
        tmp = path.with_suffix(".part")
        async with semaphore:
            # The free service drops connections and rate-limits long jobs, so back off
            # patiently (up to ~10 min per line) instead of failing the whole run.
            for attempt in range(TTS_RETRIES):
                try:
                    await edge_tts.Communicate(line.text, voice).save(str(tmp))
                    tmp.rename(path)
                    break
                except Exception as exc:
                    if attempt == TTS_RETRIES - 1:
                        failed.append(index)
                        tqdm.write(f"    line {index} failed after {TTS_RETRIES} tries: {exc.__class__.__name__}")
                        break
                    await asyncio.sleep(min(5 * 2 ** attempt, 120))
        bar.update(1)

    await asyncio.gather(*(synth(i, line) for i, line in enumerate(lines)))
    bar.close()
    if failed:
        raise RuntimeError(f"{len(failed)} lines could not be synthesized (service rate limit). "
                           "Wait a few minutes and rerun the same command - finished lines are kept.")


def synthesize(lines: list[Line], voice: str, outdir: Path, concurrency: int) -> None:
    outdir.mkdir(exist_ok=True)
    asyncio.run(_synthesize_all(lines, voice, outdir, concurrency))


# --------------------------------------------------------------------------- #
# 7. Fit each line to its slot and assemble the dub track
# --------------------------------------------------------------------------- #
def decode_clip(path: Path, tempo: float = 1.0) -> np.ndarray:
    """Decode a TTS clip to mono int16 at TTS_SAMPLE_RATE, optionally time-stretched."""
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if abs(tempo - 1.0) > 0.01:
        cmd += ["-filter:a", f"atempo={tempo:.3f}"]   # changes speed without changing pitch
    cmd += ["-f", "s16le", "-ac", "1", "-ar", TTS_SAMPLE_RATE, "-"]
    return trim_silence(np.frombuffer(run(cmd), dtype=np.int16))


def trim_silence(audio: np.ndarray, threshold: int = 300) -> np.ndarray:
    """Strip the leading/trailing silence edge-tts adds, so lines start on cue."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    pad = int(0.03 * TTS_SAMPLE_RATE)
    return audio[max(0, loud[0] - pad): loud[-1] + pad]


def choose_tempo(natural: float, spoken: float, available: float) -> float:
    """Decide how much to speed up / slow down one line.

    natural   - length of the English TTS clip at normal speed
    spoken    - how long the original speaker talked for this line
    available - time until the next line starts (the line may use the pause after it)
    """
    if natural > available:                          # too long: speed up to fit
        return min(natural / available, MAX_SPEEDUP)
    if natural < spoken * 0.8:                       # much shorter: slow down slightly
        return max(natural / spoken, MAX_SLOWDOWN)
    return 1.0


def fit_line(args: tuple[int, Line, float, Path]) -> tuple[np.ndarray, float]:
    index, line, available, tts_dir = args
    path = tts_dir / f"{index:05d}.mp3"
    clip = decode_clip(path)
    natural = len(clip) / TTS_SAMPLE_RATE
    tempo = choose_tempo(natural, max(line.end - line.start, 0.3), max(available, 0.3))
    if tempo != 1.0:
        clip = decode_clip(path, tempo)
    return clip, tempo


def assemble_dub(lines: list[Line], tts_dir: Path, total_duration: float, out: Path) -> dict:
    """Place every fitted line at its original timestamp in one continuous WAV.

    Written sequentially to disk, so memory stays flat even for a 2-hour video.
    If a line is still too long after the max speed-up, it pushes the next line
    back slightly; the drift is absorbed by the next natural pause.
    """
    jobs = []
    for i, line in enumerate(lines):
        next_start = lines[i + 1].start if i + 1 < len(lines) else total_duration
        jobs.append((i, line, next_start - line.start, tts_dir))

    stats = {"sped_up": 0, "slowed_down": 0, "overran": 0, "max_drift_s": 0.0}
    cursor = 0                                        # samples written so far
    with sf.SoundFile(out, "w", samplerate=TTS_SAMPLE_RATE, channels=1, subtype="PCM_16") as f, \
            ThreadPoolExecutor(max_workers=8) as pool:
        for (i, line, _, _), (clip, tempo) in tqdm(zip(jobs, pool.map(fit_line, jobs)),
                                                   total=len(jobs), unit="line",
                                                   desc="    placing", leave=False):
            target = int(line.start * TTS_SAMPLE_RATE)
            start = max(target, cursor)
            if start > target:
                stats["overran"] += 1
                stats["max_drift_s"] = max(stats["max_drift_s"], (start - target) / TTS_SAMPLE_RATE)
            stats["sped_up"] += tempo > 1.0
            stats["slowed_down"] += tempo < 1.0
            if start > cursor:
                f.write(np.zeros(start - cursor, dtype=np.int16))
            f.write(clip)
            cursor = start + len(clip)

        end = int(total_duration * TTS_SAMPLE_RATE)
        if end > cursor:
            f.write(np.zeros(end - cursor, dtype=np.int16))

    stats["max_drift_s"] = round(stats["max_drift_s"], 2)
    return stats


# --------------------------------------------------------------------------- #
# 8. Background separation (optional)
# --------------------------------------------------------------------------- #
def separate_background(video: Path, workdir: Path, chunk_seconds: int = 600) -> Path:
    """Use Demucs to strip the original voice but keep music and ambience.

    Long audio is split into 10-minute chunks first: Demucs holds the whole input
    in memory, so a 2-hour file would exhaust Colab's RAM.
    """
    result = workdir / "background_no_vocals.wav"
    if result.exists():
        log("    cached background track")
        return result
    if subprocess.run([sys.executable, "-c", "import demucs"], capture_output=True).returncode != 0:
        raise RuntimeError("--keep-background needs demucs:  pip install demucs")

    audio = extract_audio(video, workdir / "audio_44k.wav", 44_100, 2)
    chunk_dir = workdir / "bg_chunks"
    shutil.rmtree(chunk_dir, ignore_errors=True)
    chunk_dir.mkdir()
    run(["ffmpeg", "-y", "-v", "error", "-i", audio, "-f", "segment",
         "-segment_time", chunk_seconds, "-c", "copy", chunk_dir / "chunk_%04d.wav"])
    chunks = sorted(chunk_dir.glob("chunk_*.wav"))
    log(f"    separating vocals from background in {len(chunks)} chunk(s)")

    out_dir = workdir / "demucs"
    stems = []
    for chunk in tqdm(chunks, unit="chunk", desc="    demucs", leave=False):
        stem = out_dir / "htdemucs" / chunk.stem / "no_vocals.wav"
        if not stem.exists():
            run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
                 "-o", out_dir, chunk])
        stems.append(stem)

    concat_list = chunk_dir / "list.txt"
    concat_list.write_text("".join(f"file '{p.resolve()}'\n" for p in stems))
    tmp = result.with_suffix(".tmp.wav")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_list,
         "-c", "copy", tmp])
    tmp.rename(result)
    return result


# --------------------------------------------------------------------------- #
# 9. Mux + subtitles
# --------------------------------------------------------------------------- #
def mux(video: Path, dub: Path, background: Path | None, bg_volume: float, out: Path) -> None:
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", video, "-i", dub]
    if background:
        cmd += ["-i", background, "-filter_complex",
                f"[2:a]volume={bg_volume}[bg];[1:a][bg]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "0:v:0", "-map", "[a]"]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    cmd += ["-c:v", "copy",                           # video is NOT re-encoded
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
    run(cmd)


def write_srt(lines: list[Line], out: Path) -> None:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = [f"{i}\n{ts(l.start)} --> {ts(l.end)}\n{l.text}\n" for i, l in enumerate(lines, 1)]
    out.write_text("\n".join(blocks), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dub a YouTube video into English.")
    p.add_argument("url", nargs="?", help="YouTube URL, or path to a downloaded video file (prompted if omitted)")
    p.add_argument("--out-dir", default="output", help="where the dubbed video is saved")
    p.add_argument("--work-dir", default=".work", help="cache folder for intermediate files")
    p.add_argument("--model", default="large-v2",
                   help="Whisper model: tiny/base/small/medium/large-v2/large-v3 (default large-v2)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--source-lang", default=None, help="source language code, e.g. de, fr, hi (default: auto)")
    p.add_argument("--voice", default=None, help="edge-tts voice; default picks male/female automatically")
    p.add_argument("--keep-background", action="store_true",
                   help="keep original music/ambience under the dub (needs demucs)")
    p.add_argument("--bg-volume", type=float, default=0.9, help="background level with --keep-background")
    p.add_argument("--cookies", default=None,
                   help="cookies.txt exported from your browser, if YouTube blocks the download")
    p.add_argument("--concurrency", type=int, default=4, help="parallel TTS requests")
    return p.parse_args()


def main() -> None:
    global COOKIES
    args = parse_args()
    COOKIES = args.cookies
    url = args.url or input("YouTube URL: ").strip()
    if not url:
        sys.exit("No URL given.")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"'{tool}' not found on PATH - install ffmpeg first.")

    total_steps = 9 if args.keep_background else 8
    timer = StageTimer()

    local_file = Path(url).expanduser()
    if local_file.is_file():
        # A video file that was already downloaded (e.g. when YouTube blocks the server's IP).
        title = local_file.stem
        video_id = safe_filename(local_file.stem)
        log(f"Using local file {local_file}")
    else:
        log(f"Looking up {url}")
        info = probe_video(url)
        title = info.get("title") or info.get("id", "video")
        video_id = info["id"]
        log(f"    '{title}' ({fmt_duration(info.get('duration') or 0)})")
        local_file = None

    workdir = Path(args.work_dir) / video_id
    workdir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with timer.stage(1, total_steps, "Download video"):
        video = local_file if local_file else download_video(url, workdir)
        duration = media_duration(video)

    with timer.stage(2, total_steps, "Extract audio"):
        speech = extract_audio(video, workdir / "speech_16k.wav", ASR_SAMPLE_RATE, 1)

    with timer.stage(3, total_steps, "Transcribe + translate to English"):
        segments, language = transcribe_translate(speech, workdir, args.model,
                                                  args.device, args.source_lang)
        if not segments:
            sys.exit("No speech detected in this video.")

    with timer.stage(4, total_steps, "Group into dub lines"):
        lines = group_lines(segments)
        log(f"    {len(segments)} segments -> {len(lines)} lines")

    with timer.stage(5, total_steps, "Choose English voice"):
        voice = args.voice or pick_voice(speech, lines)
        log(f"    voice: {voice}")

    with timer.stage(6, total_steps, "Synthesize English speech"):
        tts_dir = workdir / f"tts_{voice}"          # per-voice cache, so changing --voice re-synthesizes
        synthesize(lines, voice, tts_dir, args.concurrency)

    with timer.stage(7, total_steps, "Time-fit and assemble dub track"):
        dub_wav = workdir / f"dub_{voice}.wav"
        stats_file = dub_wav.with_suffix(".json")
        if dub_wav.exists() and stats_file.exists():
            log("    cached dub track")
            stats = json.loads(stats_file.read_text())
        else:
            stats = assemble_dub(lines, tts_dir, duration, dub_wav)
            stats_file.write_text(json.dumps(stats))
        log(f"    sped up {stats['sped_up']}, slowed {stats['slowed_down']}, "
            f"overran {stats['overran']} (max drift {stats['max_drift_s']}s) of {len(lines)} lines")

    background = None
    step = 8
    if args.keep_background:
        with timer.stage(step, total_steps, "Separate background audio"):
            background = separate_background(video, workdir)
        step += 1

    stem = safe_filename(title)
    final = out_dir / f"{stem}_dubbed_en.mp4"
    with timer.stage(step, total_steps, "Mux final video"):
        mux(video, dub_wav, background, args.bg_volume, final)
        write_srt(lines, out_dir / f"{stem}_en.srt")

    report = {
        "url": url, "title": title, "source_language": language,
        "video_duration": fmt_duration(duration), "processing_time": fmt_duration(timer.total),
        "processing_seconds": round(timer.total, 1), "voice": voice,
        "lines": len(lines), "timing_stats": stats, "stage_seconds": timer.timings,
        "output": str(final),
    }
    (out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    log("=" * 60)
    log(f"Done: {final}")
    log(f"Video length {fmt_duration(duration)} | processing time {fmt_duration(timer.total)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted - rerun the same command to resume from the cache.")
        sys.exit(130)
