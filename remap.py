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
MIN_STRETCH_TEMPO = 0.6  # maximum slowdown: 1 / 0.6 times natural duration
FADE_MS = 10
TEMPO_TOLERANCE_MS = 30
LARGE_ERROR = round(0.4 * RATE)
MIN_SPEED, MAX_SPEED = 0.9, 1.1
VIDEO_RAMP = 0.20  # seconds; ramps stay inside the dialogue window
ATEMPO_SEGMENT = 0.10  # seconds; local tempo approximation step
ATEMPO_CROSSFADE_MS = 2  # soften joins between adjacent tempo segments
ATEMPO_PADDING_MS = 120  # FFmpeg filter flush context
FADE = round(RATE * FADE_MS / 1000)
TEMPO_TOLERANCE = round(RATE * TEMPO_TOLERANCE_MS / 1000)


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
    large_error: bool = False


def read_lines(plan, voice_dir, limit):
    rows = json.loads(Path(plan).read_text(encoding="utf-8"))
    lines = []
    used = set()
    for row in sorted(rows, key=lambda row: float(row["start"])):
        number = row["line_id"]
        start, end = (round(float(row[k]) * RATE / 1000) for k in ("start", "end"))
        if limit < end <= limit + round(0.02 * RATE):
            end = limit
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


def allocate(lines, limit):
    """Use only the mapped Agent dialogue windows as occupied intervals."""
    for i, line in enumerate(lines):
        line.left = lines[i-1].end if i else 0
        line.right = lines[i+1].start if i+1 < len(lines) else limit

    # Process shared gaps from left to right. Use expiring left space first,
    # leaving the largest possible right remainder available to the next line.
    cursor = 0
    for line in lines:
        width = line.end - line.start
        if line.large_error:
            # Never apply the old unbounded stretch/compression a second time.
            line.length = len(line.clip)
            if line.length <= width:
                line.position = (line.start + line.end - line.length) // 2
                line.left = line.position
                line.right = line.position + line.length
            else:
                earliest = max(cursor, line.left, line.end - line.length)
                if earliest + line.length > line.right:
                    raise ValueError(f"Line {line.number+1:03d}: Agent window space insufficient; "
                                     f"need={line.length/RATE:.3f}s available={(line.right-earliest)/RATE:.3f}s; regenerate TTS")
                line.position = earliest
        elif len(line.clip) <= width:
            # Stretch within the original window, never below MIN_STRETCH_TEMPO.
            # Any remaining space stays silent after the whole window is cleared.
            line.length = (len(line.clip) if width - len(line.clip) <= TEMPO_TOLERANCE
                           else min(width, int(len(line.clip) / MIN_STRETCH_TEMPO)))
            line.position = (line.start + line.end - line.length) // 2
            line.left = line.position
            line.right = line.position + line.length
        else:
            earliest = max(cursor, line.left, line.end - len(line.clip))
            line.length = min(len(line.clip), line.right - earliest)
            line.position = earliest
        cursor = line.position + line.length

    # Recenter without changing allocated lengths or stealing reserved space.
    boundary = limit
    for line in reversed(lines):
        preferred = (line.start + line.end - line.length) // 2
        latest = min(line.right, boundary) - line.length
        line.position = min(latest, max(line.position, preferred))
        boundary = line.position


def fit_clip(clip, length):
    """WSOLA on the replacement only; include trailing context for FFmpeg flush."""
    if len(clip) == length:
        return clip
    # For a small overflow, prefer removing only near-zero edge samples.
    # Never crop active speech just to avoid tempo processing.
    excess = len(clip) - length
    if 0 < excess <= TEMPO_TOLERANCE:
        active = np.flatnonzero(np.abs(clip) > 1e-5)
        if len(active):
            earliest = max(0, int(active[-1]) + 1 - length)
            latest = min(excess, int(active[0]))
            if earliest <= latest:
                start = min(latest, max(earliest, excess // 2))
                print(f"[Fit] removed {excess/RATE:.3f}s edge silence; no tempo")
                return clip[start:start + length]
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


def bounded_tempo(clip, speed):
    """One pitch-preserving tempo pass; retain any active tail, never hard-cut it."""
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise ValueError("Tempo outside allowed range")
    if abs(speed - 1) < 1e-9:
        return clip
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
        "-i", "pipe:0", "-af", f"atempo={speed:.12g}", "-f", "f32le", "pipe:1"
    ], input=np.pad(clip, (0, round(.12 * RATE))).astype("<f4").tobytes())
    out = np.frombuffer(raw, dtype="<f4")
    active = np.flatnonzero(np.abs(out) > 1e-5)
    if not len(active):
        raise ValueError("Tempo processing produced silent audio")
    length = max(round(len(clip) / speed), int(active[-1]) + 1)
    return np.pad(out[:length], (0, max(0, length-len(out))))


@dataclass(frozen=True)
class Warp:
    start: float
    end: float
    ramp: float
    delta: float  # peak dt_new/dt_old minus 1

    def area(self, t):
        """Integral of a smoothstep rise, flat plateau, smoothstep fall."""
        x = np.clip(np.asarray(t) - self.start, 0, self.end - self.start)
        r = self.ramp
        d = self.end - self.start
        u = np.clip(x/r, 0, 1)
        z = np.clip((d-x)/r, 0, 1)
        integral = r*(u**3 - .5*u**4)
        integral += np.clip(x-r, 0, d-2*r)
        integral += np.where(x > d-r, r*(.5-z**3+.5*z**4), 0)
        return integral

    def ffexpr(self, t):
        d, r = self.end-self.start, self.ramp
        x = f"clip(({t})-({self.start:.12g}),0,{d:.12g})"
        u = f"clip(({x})/{r:.12g},0,1)"
        z = f"clip(({d:.12g}-({x}))/{r:.12g},0,1)"
        # FFmpeg expression matches area() exactly; no discontinuous speed jumps.
        return (f"({self.delta:.12g})*({r:.12g}*(pow({u},3)-0.5*pow({u},4))"
                f"+clip(({x})-{r:.12g},0,{d-2*r:.12g})"
                f"+if(gt({x},{d-r:.12g}),{r:.12g}*(0.5-pow({z},3)+0.5*pow({z},4)),0))")


def mapped_time(t, warps):
    result = np.asarray(t, dtype=np.float64).copy()
    for w in warps:
        result += w.delta * w.area(t)
    return result


def prepare_warps(lines):
    """Large errors only: audio first, then bounded smooth video warp."""
    warps = []
    for line in lines:
        width = line.end-line.start
        natural = len(line.clip)
        if abs(natural-width) <= LARGE_ERROR:
            continue
        line.large_error = True
        speed = float(np.clip(natural/width, MIN_SPEED, MAX_SPEED))
        line.clip = bounded_tempo(line.clip, speed)
        duration = width/RATE
        desired = len(line.clip)/RATE
        print(f"[Large] {line.number+1:03d} audio={speed:.6f}x "
              f"original={duration:.3f}s post_audio={desired:.3f}s")
        if abs(desired-duration) <= TEMPO_TOLERANCE/RATE:
            continue
        ramp = min(VIDEO_RAMP, duration/4)
        # Integral of the unit envelope is duration-ramp. Solve for peak stretch.
        delta = float(np.clip((desired-duration)/(duration-ramp),
                              1/MAX_SPEED-1, 1/MIN_SPEED-1))
        if abs(delta) < 1e-9:
            continue
        w = Warp(line.start/RATE, line.end/RATE, ramp, delta)
        warps.append(w)
        new_duration = duration + delta*(duration-ramp)
        print(f"[Warp] {line.number+1:03d} peak_video_speed={1/(1+delta):.6f}x "
              f"ramp={ramp:.3f}s video={duration:.3f}->{new_duration:.3f}s "
              f"residual={desired-new_duration:+.3f}s")
    return warps


def atempo_warp_samples(samples, sr, warps):
    """Follow the video clock with pitch-preserving, piecewise FFmpeg atempo."""
    if not warps:
        return samples.astype(np.float32, copy=True)

    duration = len(samples) / sr
    boundaries = {0.0, duration}
    for warp in warps:
        start, end = max(0.0, warp.start), min(duration, warp.end)
        if start >= end:
            continue
        boundaries.update((start, end))
        t = start + ATEMPO_SEGMENT
        while t < end:
            boundaries.add(t)
            t += ATEMPO_SEGMENT

    points = sorted(boundaries)
    chunks = []
    for a, b in zip(points, points[1:]):
        i0, i1 = round(a * sr), round(b * sr)
        if i1 <= i0:
            continue
        out0 = round(float(mapped_time(a, warps)) * sr)
        out1 = round(float(mapped_time(b, warps)) * sr)
        target = max(1, out1 - out0)
        warped = abs(target - (i1 - i0)) > 1
        chunks.append({
            "audio": samples[i0:i1],
            "input_length": i1 - i0,
            "target_length": target,
            "warped": warped,
            "extra": 0,
        })

    if not chunks:
        return samples.astype(np.float32, copy=True)

    # Crossfade only where at least one side is tempo-processed. Give the
    # overlap duration to a warped chunk so the final mapped duration is exact.
    joins = []
    max_fade = round(sr * ATEMPO_CROSSFADE_MS / 1000)
    for i in range(len(chunks) - 1):
        left, right = chunks[i], chunks[i + 1]
        if not (left["warped"] or right["warped"]):
            joins.append(0)
            continue
        fade = min(max_fade, left["target_length"] // 4,
                   right["target_length"] // 4)
        joins.append(fade)
        if fade:
            owner = left if left["warped"] else right
            owner["extra"] += fade

    rendered = []
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pad = round(sr * ATEMPO_PADDING_MS / 1000)
    for chunk in chunks:
        audio = chunk["audio"].astype(np.float32, copy=False)
        target = chunk["target_length"] + chunk["extra"]
        tempo = chunk["input_length"] / target
        if abs(tempo - 1.0) < 1e-6:
            result = audio.copy()
        else:
            # atempo preserves pitch; chain stages only if a factor exceeds
            # FFmpeg's single-filter range.
            factor = tempo
            filters = []
            while factor > 2.0:
                filters.append("atempo=2")
                factor /= 2.0
            while factor < 0.5:
                filters.append("atempo=0.5")
                factor /= 0.5
            filters.append(f"atempo={factor:.12g}")
            if audio.ndim == 1:
                padded = np.pad(audio, (0, pad))
            else:
                padded = np.pad(audio, ((0, pad), (0, 0)))
            raw = subprocess.check_output([
                "ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr),
                "-ac", str(channels), "-i", "pipe:0", "-af", ",".join(filters),
                "-f", "f32le", "pipe:1"
            ], input=padded.astype("<f4", copy=False).tobytes())
            result = np.frombuffer(raw, dtype="<f4")
            if samples.ndim == 2:
                result = result.reshape(-1, channels)

        # atempo output length can differ by a few samples; align each segment
        # to its mapped interval (plus any overlap reserved for crossfading).
        if len(result) < target:
            if result.ndim == 1:
                result = np.pad(result, (0, target - len(result)))
            else:
                result = np.pad(result, ((0, target - len(result)), (0, 0)))
        else:
            result = result[:target]
        rendered.append(result.astype(np.float32, copy=False))

    output = rendered[0]
    for i, part in enumerate(rendered[1:]):
        fade = joins[i]
        if fade:
            n = min(fade, len(output), len(part))
            ramp = fade_in(n)
            shape = (n,) + (1,) * (output.ndim - 1)
            incoming = ramp.reshape(shape)
            outgoing = (1.0 - ramp).reshape(shape)
            blend = output[-n:] * outgoing + part[:n] * incoming
            output = np.concatenate((output[:-n], blend, part[n:]), axis=0)
        else:
            output = np.concatenate((output, part), axis=0)

    # Segment boundaries use cumulative mapped timestamps, so this should
    # already match exactly; retain a final guard against rounding drift.
    expected = round(float(mapped_time(duration, warps)) * sr)
    if len(output) < expected:
        if output.ndim == 1:
            output = np.pad(output, (0, expected - len(output)))
        else:
            output = np.pad(output, ((0, expected - len(output)), (0, 0)))
    return output[:expected].astype(np.float32, copy=False)


def map_lines(lines, warps):
    for line in lines:
        line.start, line.end = (round(float(mapped_time(x/RATE, warps))*RATE)
                                for x in (line.start,line.end))
        line.left, line.right = line.start, line.end


def merge_intervals(intervals):
    """Union overlapping or touching cleanup regions before applying fades."""
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def fade_in(n):
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(np.float32)


def smooth_clip(clip):
    """Fade only the clip edges; never mix the deleted original speech back in."""
    clip = clip.copy()
    n = min(FADE, len(clip)//2)
    if n:
        ramp = fade_in(n)
        clip[:n] *= ramp
        clip[-n:] *= ramp[::-1]
    elif len(clip):
        clip[0] = 0
    return clip


def render_dialogue(stem, lines):
    result = stem.copy()
    regions = merge_intervals([(line.start, line.end) for line in lines])
    # Fade retained audio outside the union, with no fade crossing a cleared core.
    for i, (a, b) in enumerate(regions):
        left = regions[i-1][1] if i else 0
        right = regions[i+1][0] if i+1 < len(regions) else len(stem)
        n = min(FADE, a-left)
        if n:
            result[a-n:a] *= fade_in(n)[::-1]
        n = min(FADE, right-b)
        if n:
            result[b:b+n] *= fade_in(n)
        result[a:b] = 0
    for line in lines:
        begin = line.position
        end = begin + line.length
        ratio = len(line.clip) / line.length
        print(f"[Place] {line.number+1:03d} original={line.start/RATE:.3f}-"
              f"{line.end/RATE:.3f}s new={begin/RATE:.3f}-{end/RATE:.3f}s "
              f"natural={len(line.clip)/RATE:.3f}s")
        if ratio < 1:
            print(f"[Stretch] {line.number+1:03d} requested tempo={ratio:.6f}x; "
                  f"window padding={(begin-line.start)/RATE:.3f}s + "
                  f"{(line.end-end)/RATE:.3f}s")
        elif ratio > 1:
            print(f"[Fallback] {line.number+1:03d} adjacent silence exhausted; "
                  f"required tempo={ratio:.6f}x (unless safe edge trim suffices)")
        result[begin:end] += smooth_clip(fit_clip(line.clip, line.length))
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
    warps = prepare_warps(lines)
    if warps:
        stem = atempo_warp_samples(stem, RATE, warps)
        limit = min(len(stem), round(float(mapped_time(limit/RATE, warps))*RATE))
        map_lines(lines, warps)
    allocate(lines, limit)
    dialogue = render_dialogue(stem, lines)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        track = Path(tmp) / "dialogue.wav"
        sf.write(track, dialogue, RATE, subtype="FLOAT")
        final = Path(tmp) / output.name
        if warps:
            music, music_rate = sf.read(background, dtype="float32", always_2d=True)
            music = atempo_warp_samples(music, music_rate, warps)
            background = Path(tmp) / "background_warped.wav"
            sf.write(background, music, music_rate, subtype="FLOAT")
            # PTS is in absolute source time; the warp is relative to the audio start.
            relative = f"(PTS*TB-({audio_start:.12g}))"
            expr = "PTS*TB+" + "+".join(w.ffexpr(relative) for w in warps)
            video_filter = f"[0:v]settb=1/1000000,setpts='({expr})/TB'[v];"
            video_args = ["-map", "[v]", "-c:v", "libx264", "-preset", "medium",
                          "-crf", "18", "-fps_mode", "vfr", "-enc_time_base", "1:1000000"]
        else:
            video_filter = ""
            video_args = ["-map", "0:v:0", "-c:v", "copy", "-copytb", "1"]
        # Offset the finished mix once to match the first original audio sample.
        # No -shortest or output duration limit: all video packets must survive.
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-copyts", "-i", str(video),
            "-i", str(background), "-i", str(track),
            "-filter_complex",
            video_filter + f"[1:a][2:a]amix=inputs=2:duration=longest:normalize=0,"
            f"alimiter=limit=0.95:level=0:latency=1,asetpts=PTS+({audio_start})/TB[a]",
            *video_args, "-map", "[a]",
            "-avoid_negative_ts", "disabled", "-c:a", "aac", "-b:a", "192k",
            str(final)
        ], check=True)
        final.replace(output)
    print("Completed:", output)


if __name__ == "__main__":
    remap(*sys.argv[1:])
