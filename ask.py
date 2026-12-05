"""ReDub：调用 Qwen Audio 3.1 TTS Plus 生成配音，并进行声学验收与安全裁切。"""
import sys
import os
import json
import base64
import shutil
import tempfile
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import requests

ROOT = Path(__file__).resolve().parent
VOICES = ROOT / "voices"
# 可通过 DASHSCOPE_API_BASE_URL 指定工作空间专属域名；默认使用北京地域试用域名。
API_BASE_URL = os.getenv(
    "DASHSCOPE_API_BASE_URL", "https://trial.cn-beijing.maas.aliyuncs.com/api/v1"
).rstrip("/")
API_URL = f"{API_BASE_URL}/services/audio/tts/SpeechSynthesizer"
VOICE_API_URL = f"{API_BASE_URL}/services/audio/tts/customization"
MODEL = "qwen-audio-3.1-tts-plus"
VOICE_CACHE = VOICES / ".qwen_audio_3_1_tts_plus_voice_ids.json"

LANGUAGES = {
    "ZH": ("中文", "zh"),
    "EN": ("英语", "en"),
    "JA": ("日语", "ja"),
    "KO": ("韩语", "ko"),
    "FR": ("法语", "fr"),
    "DE": ("德语", "de"),
    "ES": ("西班牙语", "es"),
    "RU": ("俄语", "ru"),
    "PT": ("葡萄牙语", "pt"),
    "IT": ("意大利语", "it"),
    "TH": ("泰语", "th"),
    "ID": ("印尼语", "id"),
    "VI": ("越南语", "vi"),
    "MS": ("马来语", "ms"),
    "FIL": ("菲律宾语", "fil"),
    "AR": ("阿拉伯语", "ar"),
}

# API 曾出现 429，正式批处理保持串行。
MAX_WORKERS = 1

# 声学分析参数：与 Analyse 的 10ms RMS、0.02 相对阈值及稳定核心判据保持一致。
FRAME_MS = 10
RELATIVE_THRESHOLD = 0.02
TRIM_RELATIVE_THRESHOLD = 0.005
PACKET_GAP_MS = 100
OPENING_LIMIT_SECONDS = 0.4
OPENING_SHORT_SECONDS = 0.5
OPENING_WEAK_RATIO = 0.2
TAIL_WINDOW_MS = 30
TAIL_FAILURE_RATIO = 0.15
EDGE_GUARD_MS = 60
MAX_ATTEMPTS = 3


def encode_reference(name):
    """读取并编码本地参考音色，检查 Plus 音色复刻的文件限制。"""
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".wav"):
        raise ValueError(f"Invalid reference filename: {name}")
    path = VOICES / name
    if not path.is_file():
        raise FileNotFoundError(path)

    info = sf.info(path)
    if path.stat().st_size > 10_000_000 or info.duration > 60:
        raise ValueError(f"Reference exceeds Plus cloning limits (60s / 10MB): {path}")
    if info.duration < 5 or info.samplerate < 16000:
        raise ValueError(
            f"Plus voice cloning requires at least 5s audio at >=16kHz: {path}"
        )
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _save_voice_cache(cache):
    """原子写入 Plus 复刻音色缓存，避免每次运行重复创建音色。"""
    VOICES.mkdir(parents=True, exist_ok=True)
    temp_path = VOICE_CACHE.with_suffix(".tmp")
    temp_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(VOICE_CACHE)


def _query_plus_voice(voice_id, headers):
    """查询 Plus 复刻音色状态。"""
    response = requests.post(
        VOICE_API_URL,
        headers=headers,
        json={
            "model": "voice-enrollment",
            "input": {"action": "query_voice", "voice_id": voice_id},
        },
        timeout=60,
    )
    response.raise_for_status()
    return (response.json().get("output") or {}).get("status")


def get_plus_voice_id(name, api_key, cache):
    """为本地参考 WAV 创建/复用绑定到 TTS Plus 的 voice_id。"""
    path = VOICES / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cached = cache.get(name)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # 同一参考文件已有有效 Plus voice_id 时直接复用。
    if (cached and cached.get("sha256") == digest
            and cached.get("model") == MODEL and cached.get("voice_id")):
        voice_id = cached["voice_id"]
        for _ in range(30):
            status = _query_plus_voice(voice_id, headers)
            if status == "OK":
                print(f"[Voice] Reuse Plus voice: {name} -> {voice_id}", flush=True)
                return voice_id
            if status != "DEPLOYING":
                break
            time.sleep(1)

    # Plus 使用独立的音色复刻流程；创建后必须等待状态变为 OK。
    reference = encode_reference(name)
    prefix = "rd" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    response = requests.post(
        VOICE_API_URL,
        headers=headers,
        json={
            "model": "voice-enrollment",
            "input": {
                "action": "create_voice",
                "target_model": MODEL,
                "prefix": prefix,
                "audio": reference,
            },
        },
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    output = result.get("output") or {}
    voice_id = output.get("voice_id")
    if not voice_id:
        raise RuntimeError(f"Plus voice cloning returned no voice_id: {result}")

    print(f"[Voice] Created Plus voice for {name}: {voice_id}", flush=True)
    for _ in range(30):
        status = _query_plus_voice(voice_id, headers)
        if status == "OK":
            cache[name] = {
                "sha256": digest,
                "model": MODEL,
                "voice_id": voice_id,
            }
            _save_voice_cache(cache)
            print(f"[Voice] Ready: {name} -> {voice_id}", flush=True)
            return voice_id
        if status != "DEPLOYING":
            raise RuntimeError(f"Plus voice cloning failed for {name}: status={status}")
        time.sleep(1)

    raise TimeoutError(f"Plus voice is not ready after 30 seconds: {name}")


def build_prompt(line, tail_padding=0.4):
    """构造 Plus 自然语言指令；语速单独通过 API rate 参数传入，不传目标秒数。"""
    target = line["target_text"]
    emotion = line["emotion"]
    speed = line.get("speed")
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Empty dialogue: line {line['line_id']}")
    if not isinstance(emotion, str) or not emotion.strip():
        raise ValueError(f"Empty performance instruction: line {line['line_id']}")
    if (isinstance(speed, bool) or not isinstance(speed, (int, float))
            or not np.isfinite(float(speed)) or not 0.8 <= float(speed) <= 1.2):
        raise ValueError(f"Invalid speed (expected 0.8-1.2): line {line['line_id']}")

    lang = str(line.get("lang", "ZH")).strip().upper()
    if lang not in LANGUAGES:
        raise ValueError(
            f"Unsupported language '{lang}' in line {line['line_id']}; "
            f"supported: {', '.join(LANGUAGES)}"
        )
    language = LANGUAGES[lang][0]

    # 保留原有两侧留白指令；不再向 TTS 传入根据视频时间窗计算的目标人声秒数。
    instruction = (
        f"请用{language}演绎。表演要求：{emotion}。"
        "自然、完整、富有表现力的单人对白。"
    )
    if len(instruction) > 3000:
        raise ValueError(f"TTS Plus instruction exceeds 3000 characters: line {line['line_id']}")
    return instruction


def waveform_frames(audio, sr, relative_threshold=RELATIVE_THRESHOLD):
    """按 Analyse 的方式计算 10ms RMS 帧、相对阈值和连续活动掩码。"""
    if sr <= 0 or audio.ndim != 2 or not len(audio):
        raise ValueError("空白或非法音频")
    if not np.isfinite(audio).all():
        raise ValueError("音频包含非有限采样值")

    frame = max(1, round(sr * FRAME_MS / 1000))
    offsets = np.arange(0, len(audio), frame)
    sizes = np.minimum(frame, len(audio) - offsets)
    # 多声道先对声道功率求平均，再计算 RMS。
    power = np.mean(audio.astype(np.float64) ** 2, axis=1)
    rms = np.sqrt(np.add.reduceat(power, offsets) / sizes)
    edges = np.r_[offsets, len(audio)]
    threshold = max(1e-4, relative_threshold * float(rms.max()))
    active = rms >= threshold

    # 与 Analyse 一致：孤立的单帧瞬态不作为有效波包边界。
    active &= np.r_[False, active[:-1]] | np.r_[active[1:], False]
    return edges, active, rms, threshold


def detect_packets(audio, sr):
    """复刻 Analyse 的稳定核心波包检测，使用 100ms 间隔区分独立波包。"""
    edges, active, rms, threshold = waveform_frames(audio, sr)
    changes = np.flatnonzero(np.diff(np.r_[False, active, False]))
    frame = max(1, round(sr * FRAME_MS / 1000))
    gap_limit = round(sr * PACKET_GAP_MS / 1000)
    candidates = []

    # 先按活动帧连续区间扫描，再合并间隔不足 100ms 的相邻区间。
    for i, j in changes.reshape(-1, 2):
        start, end = int(edges[i]), int(edges[j])
        if start >= end:
            continue
        if not candidates or start - candidates[-1]["end"] >= gap_limit:
            candidates.append({"start": start, "end": end, "_i": int(i), "_j": int(j)})
        else:
            candidates[-1]["end"] = end
            candidates[-1]["_j"] = int(j)

    # 采用 Analyse 的 30ms 中值包络及 70ms 稳定核心检查，过滤孤立瞬态。
    smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(rms, (1, 1), mode="edge"), 3
        ),
        axis=1,
    )
    packets = []
    for candidate in candidates:
        i, j = candidate["_i"], candidate["_j"]

        # 取候选区间两侧各 1s 的低能量背景，估计局部核心阈值。
        flank = np.r_[rms[max(0, i - 100):i], rms[j:j + 100]]
        quiet = flank[flank < threshold]
        if quiet.size:
            baseline = float(np.quantile(quiet, 0.25))
            mad = float(np.median(np.abs(quiet - np.median(quiet))))
            core_floor = max(threshold, baseline + max(3.0 * mad, 0.5 * baseline))
        else:
            core_floor = threshold

        core = active[i:j] & (smooth[i:j] >= core_floor)
        counts = np.convolve(
            np.pad(core.astype(int), (3, 3)),
            np.ones(7, dtype=int),
            mode="valid",
        )
        if not (counts >= 2).any():
            continue

        packets.append({
            "start": candidate["start"],
            "end": candidate["end"],
            "duration": (candidate["end"] - candidate["start"]) / sr,
            "peak_rms": float(rms[i:j].max()),
        })

    if not packets:
        raise ValueError("未检测到稳定的人声波包")
    return packets, rms


def tail_is_clipped(audio, sr, global_peak_rms):
    """检查最后 30ms RMS；尾部能量过高时拒绝本次生成并重试。"""
    tail_samples = min(len(audio), max(1, round(sr * TAIL_WINDOW_MS / 1000)))
    tail = audio[-tail_samples:].astype(np.float64)
    tail_rms = float(np.sqrt(np.mean(tail ** 2)))
    ratio = tail_rms / max(global_peak_rms, 1e-12)
    return ratio > TAIL_FAILURE_RATIO, tail_rms, ratio


def remove_opening_artifact(audio, sr, packets, global_peak_rms):
    """删除 0.4s 内、与主体独立且满足异常特征之一的首个小波包。"""
    if len(packets) < 2:
        return audio

    first, second = packets[0], packets[1]
    gap = second["start"] - first["end"]

    # 只处理真正位于开头的独立波包，避免误删正常语句中的短词。
    independent = gap >= round(0.1 * sr)
    at_opening = first["start"] < round(OPENING_LIMIT_SECONDS * sr)
    short = first["duration"] < OPENING_SHORT_SECONDS
    weak = first["peak_rms"] < OPENING_WEAK_RATIO * global_peak_rms

    if at_opening and independent and (short or weak):
        print(
            f"[Packet] 删除异常开头波包：{first['start']/sr:.3f}-"
            f"{first['end']/sr:.3f}s，时长={first['duration']:.3f}s，"
            f"峰值RMS比={first['peak_rms']/max(global_peak_rms, 1e-12):.3f}",
            flush=True,
        )
        # 删除整个异常波包并拼接两侧；后续留白裁切会清理残留静音。
        return np.concatenate((audio[:first["start"]], audio[first["end"]:]), axis=0)

    print("[Packet] 开头未发现符合删除条件的独立异常波包", flush=True)
    return audio


def trim_edges_to_duration(audio, sr, target_duration):
    """只裁切两侧可确认的静音，尽量达到目标时长，绝不切入有效人声。"""
    if target_duration <= 0:
        raise ValueError("目标时长必须大于零")

    edges, active, rms, threshold = waveform_frames(audio, sr, TRIM_RELATIVE_THRESHOLD)
    active_ids = np.flatnonzero(active)
    if not len(active_ids):
        raise ValueError("裁切前未检测到有效人声")

    frame = max(1, round(sr * FRAME_MS / 1000))
    guard = round(sr * EDGE_GUARD_MS / 1000)

    # 在首尾有效帧外保留 60ms 保护带，保护轻微起音和自然收尾。
    first_active = int(edges[active_ids[0]])
    last_active_end = int(edges[active_ids[-1] + 1])
    speech_duration = (last_active_end - first_active) / sr
    print(f"[Speech] 有效人声时长={speech_duration:.3f}s")
    safe_start = max(0, first_active - guard)
    safe_end = min(len(audio), last_active_end + guard)

    left_available = safe_start
    right_available = len(audio) - safe_end
    need = max(0, len(audio) - round(target_duration * sr))

    # 有效人声与原片时长相差超过0.4s时，裁尽安全静音，交由Remap适配。
    if abs((last_active_end - first_active) - target_duration * sr) > 0.4 * sr + 1e-8:
        result = audio[safe_start:safe_end]
        print(f"[Trim] 人声时长误差超过0.4s，已裁尽安全静音；"
              f"目标={target_duration:.3f}s，实际={len(result)/sr:.3f}s，交由 Remap 处理",
              flush=True)
        return result

    # 先尽量均分裁切量；一侧静音不足时，再使用另一侧剩余静音。
    left_cut = min(left_available, need // 2)
    right_cut = min(right_available, need - left_cut)
    remaining = need - left_cut - right_cut

    extra_left = min(left_available - left_cut, remaining)
    left_cut += extra_left
    remaining -= extra_left

    extra_right = min(right_available - right_cut, remaining)
    right_cut += extra_right
    remaining -= extra_right

    result = audio[left_cut:len(audio) - right_cut if right_cut else len(audio)]
    actual = len(result) / sr
    if remaining:
        print(
            f"[Trim] 可用留白不足，已裁尽安全静音；目标={target_duration:.3f}s，"
            f"实际={actual:.3f}s，剩余差值={remaining/sr:.3f}s，交由 Remap 处理",
            flush=True,
        )
    else:
        print(
            f"[Trim] {len(audio)/sr:.3f}s -> {actual:.3f}s "
            f"(head={left_cut/sr:.3f}s, tail={right_cut/sr:.3f}s)",
            flush=True,
        )
    return result


def request_audio(line, voice_id, instruction, api_key, name, attempt):
    """调用 Qwen Audio 3.1 TTS Plus，下载完整 WAV，不在此处修改波形。"""
    speed = float(line["speed"])
    print(
        f"[TTS Plus] {name} attempt={attempt}/{MAX_ATTEMPTS} "
        f"speed={speed:.2f} instruction={instruction}",
        flush=True,
    )
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "input": {
                "text": line["target_text"],
                "voice": voice_id,
                "format": "wav",
                "sample_rate": 44100,
                "rate": speed,
                "language_hints": [LANGUAGES[str(line.get("lang", "ZH")).strip().upper()][1]],
                "instruction": instruction,
            },
        },
        timeout=300,
    )
    if not response.ok:
        raise RuntimeError(
            f"TTS Plus {name}: HTTP {response.status_code}: {response.text[:1000]}"
        )

    result = response.json()
    output = result.get("output") or {}
    if output.get("finish_reason") not in (None, "stop"):
        raise RuntimeError(
            f"TTS Plus incomplete output: {name}, request_id={result.get('request_id')}"
        )
    audio_url = (output.get("audio") or {}).get("url")
    if not audio_url:
        raise RuntimeError(
            f"TTS Plus missing audio URL: {name}, request_id={result.get('request_id')}"
        )

    audio_response = requests.get(audio_url, timeout=60)
    audio_response.raise_for_status()
    return audio_response.content


def synthesize(name, line, voice_id, api_key, staged, attempts_dir):
    """单句生成：保存每次原始结果，尾部验收失败则最多重试三次。"""
    duration = (float(line["end"]) - float(line["start"])) / 1000
    attempts_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        # 每次失败后只增加尾部留白，首部留白保持 0.4s。
        tail_padding = 0.4 + 0.2 * (attempt - 1)
        instruction = build_prompt(line, tail_padding=tail_padding)
        audio_bytes = request_audio(line, voice_id, instruction, api_key, name, attempt)

        # 失败样本也永久保留，便于检查随机生成问题。
        attempt_path = attempts_dir / f"{Path(name).stem}.attempt{attempt}.wav"
        attempt_path.write_bytes(audio_bytes)

        try:
            audio, sr = sf.read(attempt_path, dtype="float32", always_2d=True)
            packets, rms = detect_packets(audio, sr)
        except Exception as exc:
            print(f"[TTS] {name} 波形检查失败：{exc}", flush=True)
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{name} 连续 {MAX_ATTEMPTS} 次未生成有效波形") from exc
            continue

        global_peak_rms = float(rms.max())
        clipped, tail_rms, tail_ratio = tail_is_clipped(audio, sr, global_peak_rms)
        print(
            f"[Tail] {name} tail30ms_RMS={tail_rms:.5g}, "
            f"global_RMS={global_peak_rms:.5g}, ratio={tail_ratio:.3f}",
            flush=True,
        )
        if clipped:
            print(f"[TTS] {name} 尾部疑似截断，丢弃并重试", flush=True)
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"{name} 连续 {MAX_ATTEMPTS} 次尾部截断，终止本次生成"
                )
            continue

        # 尾部验收通过后，检查并删除开头异常小波包。
        audio = remove_opening_artifact(audio, sr, packets, global_peak_rms)

        # 最后只裁切两侧安全静音，不对有效人声做硬裁切。
        audio = trim_edges_to_duration(audio, sr, duration)

        # 保存未处理的合格原始 WAV，正式输出另存为裁切后的版本。
        raw = staged / "raw" / name
        raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(attempt_path, raw)

        output_path = staged / name
        subtype = sf.info(attempt_path).subtype
        sf.write(output_path, audio, sr, format="WAV", subtype=subtype)
        print(
            f"[TTS] {name} accepted: target={duration:.3f}s "
            f"output={len(audio)/sr:.3f}s",
            flush=True,
        )
        return

    raise RuntimeError(f"{name} TTS generation failed")


def ask(json_path, output_dir=ROOT / "voice"):
    """读取配音计划，串行生成、验收全部句子，再统一发布正式 WAV。"""
    plan = json.loads(Path(json_path).read_text(encoding="utf-8"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set")
    if not isinstance(plan, list) or not plan:
        raise ValueError("Empty or invalid dub plan")

    # 预先验证全部任务，并且每种参考音色只创建/复用一个 Plus voice_id。
    voice_cache = {}
    if VOICE_CACHE.exists():
        try:
            voice_cache = json.loads(VOICE_CACHE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            raise RuntimeError(f"Invalid Plus voice cache: {VOICE_CACHE}")

    references = {}
    tasks = {}
    for line in plan:
        number = line["line_id"]
        if type(number) is not int or number < 0:
            raise ValueError(f"Invalid line_id: {number}")
        name = f"{number+1:03d}.wav"
        if name in tasks:
            raise ValueError(f"Duplicate line_id: {number}")
        build_prompt(line)  # 在请求前检查台词、表演指令和 Agent 语速。
        ref = line["ref_audio"]
        if ref not in references:
            references[ref] = get_plus_voice_id(ref, api_key, voice_cache)
        tasks[name] = (line, references[ref])

    workers = min(MAX_WORKERS, len(tasks))
    print(f"[TTS] Sending {len(tasks)} requests (parallel={workers})...", flush=True)

    # 正式文件先写入临时目录；任一句失败都不会发布不完整批次。
    attempts_dir = output_dir / "raw" / "attempts"
    with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
        staged = Path(temp_dir)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    synthesize, name, line, reference, api_key, staged, attempts_dir
                ): name
                for name, (line, reference) in tasks.items()
            }
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    for other in futures:
                        other.cancel()
                    raise RuntimeError(f"TTS failed: {futures[future]}: {exc}") from exc

        # 全部句子通过后，才将正式音频及其合格原始版本发布到输出目录。
        for name in sorted(tasks):
            raw = staged / "raw" / name
            backup = output_dir / "raw" / name
            if raw.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                raw.replace(backup)
            (staged / name).replace(output_dir / name)
            print("[Saved]", output_dir / name)

    print("[TTS] Completed")
    return output_dir


if __name__ == "__main__":
    ask(*sys.argv[1:])
