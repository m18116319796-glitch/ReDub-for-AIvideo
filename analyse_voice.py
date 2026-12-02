
import sys
import json
import soundfile as sf
from pathlib import Path
from funasr import AutoModel

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / (
    "FunASR/weights/iic/"
    "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
)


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
