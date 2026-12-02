
import sys
import json
import shutil
import tempfile
import numpy as np
import soundfile as sf
from pathlib import Path
from funasr import AutoModel

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / (
    "FunASR/weights/iic/"
    "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
)


def trim_silence(wav):
    """Trim leading/trailing silence only; keep internal pauses and 30 ms margins."""
    wav = Path(wav)
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError(f"Empty audio: {wav}")

    frame = max(1, round(sr * 0.01))
    power = np.mean(audio.astype(np.float64)**2, axis=1)
    offsets = np.arange(0, len(audio), frame)
    lengths = np.minimum(frame, len(audio) - offsets)
    rms = np.sqrt(np.add.reduceat(power, offsets) / lengths)
    threshold = max(1e-4, float(rms.max()) * 0.05)
    active = rms >= threshold

    # Require two adjacent active windows to reject isolated clicks.
    pairs = np.flatnonzero(active[:-1] & active[1:])
    if not len(pairs):
        raise ValueError(f"No reliable speech energy: {wav}")

    pad = round(sr * 0.03)
    start = max(0, int(offsets[pairs[0]]) - pad)
    end = min(len(audio), int(offsets[pairs[-1]+1] + frame) + pad)

    if start == 0 and end == len(audio):
        return

    # Preserve the original in a subdirectory excluded from the WAV glob.
    backup = wav.parent / "raw" / wav.name
    backup.parent.mkdir(exist_ok=True)
    if not backup.exists():
        shutil.copy2(wav, backup)

    # Preserve the original sample rate, channel count and PCM subtype.
    subtype = sf.info(wav).subtype
    with tempfile.NamedTemporaryFile(dir=wav.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        sf.write(temp, audio[start:end], sr, format="WAV", subtype=subtype)
        temp.replace(wav)
    finally:
        temp.unlink(missing_ok=True)

    print(f"[Trim] {wav.name}: {len(audio)/sr:.3f}s -> {(end-start)/sr:.3f}s "
          f"(head={start/sr:.3f}s, tail={(len(audio)-end)/sr:.3f}s)")


def analyse_voice(voice_dir, output_dir):
    files = sorted(Path(voice_dir).glob("*.wav"))

    if not files:
        raise ValueError("No WAV files found")

    model = AutoModel(
        model=str(MODEL),
        device="cuda:0",
        disable_update=True
    )

    results = []

    for wav in files:
        trim_silence(wav)

        result = model.generate(
            input=str(wav),
            pred_timestamp=True
        )[0]

        print(result)
        if not result.get("timestamp"):
            raise ValueError(f"No timestamps: {wav}")

        results.append({
            "line_id": int(wav.stem) - 1,
            "file": wav.name,
            "text": result["text"],
            "timestamp": result["timestamp"],
            "duration_ms": round(sf.info(wav).duration * 1000)
        })

        print(f"[ASR] {wav.name}: {result['text']}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output = output_dir / "dialogue.json"
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Completed:", output)
    return results


if __name__ == "__main__":
    analyse_voice(*sys.argv[1:])
