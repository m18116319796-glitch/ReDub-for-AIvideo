import sys
import json
import subprocess
import tempfile
from pathlib import Path

def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json", str(path)
    ]))


def remap(video, alignment, voice_dir, output):
    lines = json.loads(Path(alignment).read_text())
    lines.sort(key=lambda x: x["start"])

    info = probe(video)
    stream = next(s for s in info["streams"]
                  if s["codec_type"] == "video")

    duration = float(stream.get("duration")
                     or info["format"]["duration"])
    fps = stream["avg_frame_rate"]

    pieces = []
    filters = []
    audio_labels = []
    background = Path(alignment).parent.parent / "asr/background.wav"
    inputs = ["-i", str(video), "-i", str(background)]

    shift = 0.0
    cursor = 0.0

    # 构造音频片段
    def audio_part(index, start, length):
        label = f"a{len(audio_labels)}"

        filters.append(
            f"[{index}:a]"
            f"atrim=start={start}:end={start+length},"
            "asetpts=PTS-STARTPTS,"
            "aresample=48000,"
            "aformat=channel_layouts=stereo,"
            f"apad,atrim=duration={length},"
            f"asetpts=N/SR/TB[{label}]"
        )

        audio_labels.append(f"[{label}]")

    # 1. 计算所有时间映射
    for line in lines:

        if line["status"] != "matched":
            raise ValueError(f"Unmatched line: {line['line_id']}")

        start = line["start"]
        end = line["end"]

        if not cursor <= start < end <= duration:
            raise ValueError("Invalid or overlapping intervals")

        wav = Path(voice_dir) / f"{line['line_id']+1:03d}.wav"
        T = float(probe(wav)["format"]["duration"])

        # 非对白区间保持原速
        if start > cursor:
            pieces.append((start, f"T+({shift})"))
            audio_part(0, cursor, start-cursor)

        # 每个对白子句独立线性映射，忽略内部逐字锚点
        if T <= 0:
            raise ValueError(f"Invalid audio duration: {wav}")

        scale = T / (end - start)
        expr = f"(T-({start}))*({scale})+({start+shift})"
        pieces.append((end, expr))

        # 加入新配音，不对新配音变速
        inputs.extend(["-i", str(wav)])
        audio_part(len(inputs)//2-1, 0, T)
                # 背景音轨采用与视频相同的变速倍率
        speed = (end - start) / T
        rate = speed
        tempo = []

        while rate < 0.5:
            tempo.append("atempo=0.5")
            rate /= 0.5

        while rate > 2:
            tempo.append("atempo=2")
            rate /= 2

        tempo.append(f"atempo={rate}")

        bg = f"bg{line['line_id']}"
        mix = f"mix{line['line_id']}"

        filters.append(
            f"[1:a]atrim=start={start}:end={end},"
            "asetpts=PTS-STARTPTS,"
            "aresample=48000,aformat=channel_layouts=stereo,"
            + ",".join(tempo) +
            f",volume=1.0,apad,atrim=duration={T},"
            f"asetpts=N/SR/TB[{bg}]"
        )

        voice_label = audio_labels.pop()

        filters.append(
            f"{voice_label}[{bg}]"
            "amix=inputs=2:duration=first:normalize=0,"
            f"alimiter=limit=0.95:latency=1[{mix}]"
        )

        audio_labels.append(f"[{mix}]")
        shift += T - (end-start)
        cursor = end

        print(f"[Mapping] {start:.2f}-{end:.2f}s"
              f" -> {T:.2f}s | speed={(end-start)/T:.3f}x")

    # 保留最后一段非对白内容
    if cursor < duration:
        pieces.append((duration, f"T+({shift})"))
        audio_part(0, cursor, duration-cursor)

    if not pieces:
        raise ValueError("Empty timeline")

    # 构造分段时间映射表达式
    def expression(items):
        if len(items) == 1:
            return items[0][1]

        k = len(items)//2
        return (
            f"if(lt(T,{items[k-1][0]}),"
            f"{expression(items[:k])},"
            f"{expression(items[k:])})"
        )

    mapping = expression(pieces)
    total = duration + shift

    # 2. FFmpeg 视频时间重映射
    filters.append(
        "[0:v]settb=AVTB,setpts=PTS-STARTPTS,"
        f"setpts='({mapping})/TB',"
        f"fps={fps}:start_time=0,"
        "tpad=stop=-1:stop_mode=clone,"
        f"trim=duration={total}[v]"
    )

    # 3. 拼接原始非对白音频与新配音
    filters.append(
        "".join(audio_labels) +
        f"concat=n={len(audio_labels)}:v=0:a=1[a]"
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 4. 渲染完整视频
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt"
    ) as f:
        f.write(";\n".join(filters))
        f.flush()

        subprocess.run([
            "ffmpeg", "-y", *inputs,
            "-filter_complex_script", f.name,
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264",
            "-preset", "fast", "-crf", "18",
            "-c:a", "aac",
            str(output)
        ], check=True)

    print("Completed:", output)


if __name__ == "__main__":
    remap(*sys.argv[1:])
