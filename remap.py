"""ReDub fixed-time dialogue replacement. CLI: remap.py VIDEO PLAN VOICE_DIR OUTPUT."""
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 44100  # analyse.py decodes mono at this rate before TIGER.
FRAME = 441
QUIET_RMS = 0.001  # -60 dBFS, intentionally conservative for unlabelled voices
GUARD = round(0.030 * RATE)


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)
    ]))


def decode(path):
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
        "-ar", str(RATE), "-f", "f32le", "pipe:1"
    ])
    samples = np.frombuffer(data, dtype="<f4")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"Empty or invalid waveform: {path}")
    return samples


@dataclass
class Line:
    number: int
    start: int
    end: int
    clip: np.ndarray
    left: int = 0
    right: int = 0
    length: int = 0
    position: int = 0


def read_lines(plan, voice_dir, limit):
    rows = json.loads(Path(plan).read_text(encoding="utf-8"))
    lines = []
    used = set()
    for row in sorted(rows, key=lambda row: float(row["start"])):
        number = row["line_id"]
        start, end = (round(float(row[k]) * RATE / 1000) for k in ("start", "end"))
        if (type(number) is not int or number < 0 or number in used
                or row["match_status"] != "matched" or not 0 <= start < end <= limit
                or (lines and start < lines[-1].end)):
            raise ValueError(f"Invalid, overlapping or unmatched plan row: {number}")
        used.add(number)
        clip = decode(Path(voice_dir) / f"{number+1:03d}.wav")
        lines.append(Line(number, start, end, clip, start, end))
    if not lines:
        raise ValueError("Empty dub plan")
    return lines


def quiet_edges(gap):
    """Samples accessible from each end, stopping at the first occupied block."""
    if not len(gap):
        return 0, 0
    offsets = np.arange(0, len(gap), FRAME)
    sizes = np.minimum(FRAME, len(gap) - offsets)
    powers = np.add.reduceat(np.square(gap, dtype=np.float64), offsets) / sizes
    active = np.flatnonzero(powers >= QUIET_RMS ** 2)
    if not len(active):
        return len(gap), len(gap)
    prefix = int(offsets[active[0]]) - GUARD
    suffix = len(gap) - int(offsets[active[-1]] + sizes[active[-1]]) - GUARD
    return max(0, prefix), max(0, suffix)


def allocate(lines, stem):
    for i in range(len(lines) + 1):
        a = lines[i-1].end if i else 0
        b = lines[i].start if i < len(lines) else len(stem)
        prefix, suffix = quiet_edges(stem[a:b])
        if i:
            lines[i-1].right = a + prefix
        if i < len(lines):
            lines[i].left = b - suffix

    # Process shared gaps from left to right. Use expiring left space first,
    # leaving the largest possible right remainder available to the next line.
    cursor = 0
    for line in lines:
        width = line.end - line.start
        if len(line.clip) <= width:
            line.position = (line.start + line.end - len(line.clip)) // 2
            line.left = line.position
            line.right = line.position + len(line.clip)
            line.length = len(line.clip)
        else:
            earliest = max(cursor, line.left, line.end - len(line.clip))
            line.length = min(len(line.clip), line.right - earliest)
            line.position = earliest
        cursor = line.position + line.length

    # Recenter without changing allocated lengths or stealing reserved space.
    boundary = len(stem)
    for line in reversed(lines):
        preferred = (line.start + line.end - line.length) // 2
        latest = min(line.right, boundary) - line.length
        line.position = min(latest, max(line.position, preferred))
        boundary = line.position


def fit_clip(clip, length):
    """WSOLA on the replacement only; include trailing context for FFmpeg flush."""
    if len(clip) == length:
        return clip
    speed = len(clip) / length
    for _ in range(8):
        factor = speed
        stages = []
        while factor > 2:
            stages.append("atempo=2")
            factor /= 2
        stages.append(f"atempo={factor:.12g}")
        # WSOLA's output size is signal-dependent. Check for an active tail
        # rather than truncating speech to hit the allocated sample count.
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
            "-i", "pipe:0", "-af", ",".join(stages), "-f", "f32le", "pipe:1"
        ], input=np.pad(clip, (0, round(RATE * .12))).astype("<f4").tobytes())
        out = np.frombuffer(raw, dtype="<f4")
        active = np.flatnonzero(np.abs(out) > 1e-5)
        if not len(active):
            raise ValueError("Tempo processing produced silent audio")
        if active[-1] < length:
            print(f"[Tempo] applied={speed:.6f}x")
            return np.pad(out[:length], (0, max(0, length-len(out))))
        speed *= (active[-1] + 1) / length + 0.0005
    raise ValueError("Cannot fit replacement without cutting active speech")


def render_dialogue(stem, lines):
    result = stem.copy()
    for line in lines:
        result[line.start:line.end] = 0
    for line in lines:
        begin = line.position
        end = begin + line.length
        ratio = len(line.clip) / line.length
        print(f"[Place] {line.number+1:03d} original={line.start/RATE:.3f}-"
              f"{line.end/RATE:.3f}s new={begin/RATE:.3f}-{end/RATE:.3f}s "
              f"natural={len(line.clip)/RATE:.3f}s")
        if ratio > 1:
            print(f"[Fallback] {line.number+1:03d} adjacent silence exhausted; "
                  f"required tempo={ratio:.6f}x")
        result[begin:end] = fit_clip(line.clip, line.length)
    return result


def remap(video, plan, voice_dir, output):
    info = probe(video)
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if len(audio_streams) != 1:
        raise ValueError("Expected one source audio stream for unambiguous TIGER alignment")
    audio_start = float(audio_streams[0].get("start_time", 0))
    asr = Path(plan).parent.parent / "asr"
    background = asr / "background.wav"
    bg = sf.info(background)
    vocal = asr / "dialogue.wav"
    if not vocal.is_file():
        raise FileNotFoundError(f"Missing TIGER stem: {vocal}. Save the dialogue tensor "
                                "in analyse.py before the 16 kHz ASR resample.")
    stem = decode(vocal)
    if not np.isfinite(stem).all() or abs(len(stem)/RATE - bg.duration) > .05:
        raise ValueError("Invalid TIGER stem or mismatched background duration")
    video_start = float(video_stream.get("start_time", 0))
    limit = len(stem)
    if "duration_ts" in video_stream:
        duration = int(video_stream["duration_ts"]) * Fraction(video_stream["time_base"])
        limit = min(limit, round((video_start - audio_start + float(duration)) * RATE))
    lines = read_lines(plan, voice_dir, limit)
    allocate(lines, stem[:limit])
    dialogue = render_dialogue(stem, lines)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        track = Path(tmp) / "dialogue.wav"
        sf.write(track, dialogue, RATE, subtype="FLOAT")
        final = Path(tmp) / output.name
        # Offset the finished mix once to match the first original audio sample.
        # No -shortest or output duration limit: all video packets must survive.
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-copyts", "-i", str(video),
            "-i", str(background), "-i", str(track),
            "-filter_complex",
            f"[1:a][2:a]amix=inputs=2:duration=longest:normalize=0,"
            f"alimiter=limit=0.95:level=0:latency=1,asetpts=PTS+({audio_start})/TB[a]",
            "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-copytb", "1",
            "-avoid_negative_ts", "disabled", "-c:a", "aac", "-b:a", "192k",
            str(final)
        ], check=True)
        final.replace(output)
    print("Completed:", output)


if __name__ == "__main__":
    remap(*sys.argv[1:])
