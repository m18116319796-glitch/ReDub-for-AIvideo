import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torchaudio
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "TIGER"))

from look2hear.models import TIGERDNR
from funasr import AutoModel

DEVICE = "cuda:0"
WEIGHTS = ROOT / "FunASR/weights/iic"


def refine_timestamps(result, dialogue, sr=16000, gap_ms=300,
                      relative_threshold=0.02, margin_ms=30):
    """Use speech energy to refine ASR subclause edges (milliseconds).

    Keep original sentences, text and speaker IDs. Only timestamps change.
    Interior token times are approximate; never use them as phonetic truth.
    """
    waveform = np.asarray(dialogue, dtype=np.float32).reshape(-1)
    audio_ms = len(waveform) * 1000 // sr
    frame = max(1, sr // 100)
    n = len(waveform) // frame
    if n < 2:
        return result
    rms = np.sqrt(np.mean(waveform[:n * frame].reshape(n, frame)
                          .astype(np.float64) ** 2, axis=1))
    if not np.all(np.isfinite(rms)) or rms.max() < 1e-4:
        print("[RMS] No reliable speech energy; retaining ASR timestamps")
        return result
    threshold = max(1e-4, relative_threshold * float(rms.max()))
    active = rms >= threshold
    # Reject isolated 10 ms spikes, retain activity lasting at least 20 ms.
    active &= np.r_[False, active[:-1]] | np.r_[active[1:], False]
    ids = np.flatnonzero(active)
    if not len(ids):
        print("[RMS] No reliable speech regions; retaining ASR timestamps")
        return result

    # Build true speech regions, bridging short intra-clause silences.
    regions = []
    for run in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1):
        a, b = int(run[0]) * 10, (int(run[-1]) + 1) * 10
        if regions and a - regions[-1][1] <= gap_ms:
            regions[-1][1] = b
        else:
            regions.append([a, b])
    print(f"[RMS] threshold={threshold:.5f}; speech regions={len(regions)}")

    def activity_count(a, b):
        a, b = max(0, a // 10), min(n, (b + 9) // 10)
        return int(active[a:b].sum()) if b > a else 0

    def correct_sentence(raw, lower, upper):
        # Provisional split using the existing agent's >300 ms rule.
        cuts = [0] + [i for i in range(1, len(raw))
                      if raw[i][0] - raw[i-1][1] > gap_ms] + [len(raw)]
        groups = []
        for i, j in zip(cuts[:-1], cuts[1:]):
            a, b = raw[i][0], raw[j-1][1]
            # Require actual active frames, not merely overlap with a region's hull.
            hits = [k for k, (l, r) in enumerate(regions)
                    if max(a, l, lower) < min(b, r, upper)
                    and activity_count(max(a, l, lower), min(b, r, upper)) >= 2]
            groups.append({'i': i, 'j': j, 'hits': hits, 'merged': False})

        good = [k for k, g in enumerate(groups) if g['hits']]
        if not good:
            # A whole sentence with no reliable overlap is ambiguous.
            print(f"[RMS] REVIEW: no speech overlap at {raw[0][0]}-"
                  f"{raw[-1][1]} ms; retaining ASR timestamps")
            return [list(t) for t in raw]

        # Empty provisional subclauses attach to the nearest supported
        # neighbor in the SAME original sentence, never across sentences.
        for k, g in enumerate(groups):
            if g['hits']:
                continue
            a, b = raw[g['i']][0], raw[g['j']-1][1]
            def distance(h):
                hgroup = groups[h]
                l, r = raw[hgroup['i']][0], raw[hgroup['j']-1][1]
                return max(l - b, a - r, 0)
            h = min(good, key=lambda h: (distance(h), h < k))
            g['hits'] = list(groups[h]['hits'])
            g['merged'] = True
            print(f"[RMS] Empty subclause {a}-{b} ms -> merge with "
                  f"{raw[groups[h]['i']][0]}-{raw[groups[h]['j']-1][1]} ms")

        # Adjacent groups pointing at the same speech region are one clause.
        combined = []
        for g in groups:
            if combined and min(g['hits']) <= max(combined[-1]['hits']):
                prev = combined[-1]
                prev['j'] = g['j']
                prev['hits'] = sorted(set(prev['hits'] + g['hits']))
                prev['merged'] = True
            else:
                combined.append(g.copy())

        bounds = []
        for g in combined:
            a, b = regions[min(g['hits'])][0], regions[max(g['hits'])][1]
            bounds.append([max(lower, a), min(upper, b)])

        # Add a small safety margin without erasing a >300 ms split.
        corrected = []
        for k, (g, (a, b)) in enumerate(zip(combined, bounds)):
            left_pad = margin_ms
            right_pad = margin_ms
            if k:
                left_pad = min(left_pad, max(0, (a-bounds[k-1][1]-gap_ms-1)//2))
            if k+1 < len(bounds):
                right_pad = min(right_pad, max(0, (bounds[k+1][0]-b-gap_ms-1)//2))
            a, b = max(lower, a-left_pad), min(upper, b+right_pad)
            i, j = g['i'], g['j']
            count = j-i
            if b-a < count:
                print(f"[RMS] REVIEW: interval too short for {count} tokens; retaining sentence")
                return [list(t) for t in raw]
            # Retain internal ASR boundaries if they remain usable; otherwise
            # distribute the tokens monotonically over the actual speech region.
            edges = [a] + [(raw[p-1][1]+raw[p][0])//2
                           for p in range(i+1, j)] + [b]
            if g['merged'] or any(y-x < 10 for x, y in zip(edges, edges[1:])):
                edges = [a + (b-a)*p//count for p in range(count+1)]
            corrected.extend([[x, y] for x, y in zip(edges, edges[1:])])
            print(f"[RMS] Clause {raw[i][0]}-{raw[j-1][1]} ms -> "
                  f"{a}-{b} ms ({count} tokens)")
        if len(corrected) != len(raw) or any(
            a >= b or (k and a < corrected[k-1][1])
            for k, (a, b) in enumerate(corrected)
        ):
            print("[RMS] REVIEW: invalid corrected timestamps; retaining sentence")
            return [list(t) for t in raw]
        return corrected

    for item in result:
        sentences = [
            s for s in item.get("sentence_info", [])
            if s.get("timestamp") and s.get("text", "").strip()
        ]

        original = [
            [list(map(int, t)) for t in s["timestamp"]]
            for s in sentences
        ]

        kept = []
        all_new = []

        for k, (sentence, raw) in enumerate(zip(sentences, original)):
            lower = max(0, (original[k-1][-1][1]+raw[0][0])//2) if k else 0
            upper = min(audio_ms, (raw[-1][1]+original[k+1][0][0])//2) if k+1 < len(original) else audio_ms

            # 检查整个句子是否存在有效人声
            a = max(lower, min(sentence["start"], raw[0][0]))
            b = min(upper, max(sentence["end"], raw[-1][1]))

            if activity_count(a, b) < 2:
                print(f"[RMS] Deleted silent sentence: {sentence['text']}")
                continue

            stamps = correct_sentence(raw, lower, upper)

            # 消除负时间戳
            stamps = [
                [max(0, a), min(audio_ms, b)]
                for a, b in stamps
            ]

            if any(a >= b for a, b in stamps):
                raise ValueError("Invalid corrected timestamps")

            sentence["raw_start"] = sentence["start"]
            sentence["raw_end"] = sentence["end"]
            sentence["raw_timestamp"] = raw
            sentence["timestamp"] = stamps
            sentence["start"] = stamps[0][0]
            sentence["end"] = stamps[-1][1]

            kept.append(sentence)
            all_new.extend(stamps)

        # 同步重构全局 JSON
        item["raw_timestamp"] = item.get("timestamp", [])
        item["raw_text"] = item.get("text", "")
        item["sentence_info"] = kept
        item["timestamp"] = all_new
        item["text"] = " ".join(s["text"] for s in kept)
    return result


def analyse(video, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. FFmpeg：提取音频至内存
    print("[1/3] FFmpeg")

    raw = subprocess.check_output([
        "ffmpeg", "-v", "error",
        "-i", str(video), "-vn",
        "-ac", "1", "-ar", "44100",
        "-f", "f32le", "pipe:1"
    ])

    audio = torch.from_numpy(
        np.frombuffer(raw, dtype=np.float32).copy()
    ).reshape(1, 1, -1)

    # 2. TIGER：分离对白、环境音效和背景音乐
    print("[2/3] TIGER")

    tiger = TIGERDNR.from_pretrained(
        "JusperLee/TIGER-DnR",
        cache_dir=str(ROOT / "TIGER/cache"),
        local_files_only=True
    ).to(DEVICE).eval()

    with torch.no_grad():
        dialogue = tiger.wav_chunk_inference(
            tiger.dialog, audio.to(DEVICE)
        )[2].cpu()

        background = tiger.wav_chunk_inference(
            tiger.music, audio.to(DEVICE)
        )[0].cpu()

    del tiger
    torch.cuda.empty_cache()

    # 直接使用 TIGER 的音效与音乐，避免原音频减法残留。
    # 浮点 WAV 避免两轨叠加时在保存阶段削波。
    sf.write(
        str(output_dir / "background.wav"),
        background.flatten().numpy(),
        44100,
        subtype="FLOAT"
    )
    sf.write(str(output_dir / "dialogue.wav"), dialogue.flatten().numpy(), 44100, subtype="FLOAT")
    # 重采样至 FunASR 所需的 16 kHz
    dialogue = torchaudio.functional.resample(
        dialogue, 44100, 16000
    ).flatten().numpy()

    # 3. FunASR：识别、声纹区分、时间戳
    print("[3/3] FunASR")

    asr = AutoModel(
        model=str(WEIGHTS /
            "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
        vad_model=str(WEIGHTS /
            "speech_fsmn_vad_zh-cn-16k-common-pytorch"),
        spk_model=str(WEIGHTS /
            "speech_campplus_sv_zh-cn_16k-common"),
        spk_mode="vad_segment",
        device=DEVICE,
        disable_update=True
    )

    result = asr.generate(
        input=dialogue,
        batch_size_s=30
    )

    result = refine_timestamps(result, dialogue)

    output = output_dir / "dialogue.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Completed:", output)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: analyse.py VIDEO OUTPUT_DIR")

    analyse(sys.argv[1], sys.argv[2])
