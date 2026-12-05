
import os
import sys
import json
import re
import time
import requests
from pathlib import Path

API_KEY = os.getenv("DEEPSEEK_API_KEY")
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-v4-pro"
ROOT = Path(__file__).resolve().parent
VOICES = ROOT / "voices"

LANGUAGES = {
    "ZH": "中文",
    "EN": "英语",
    "JA": "日语",
    "KO": "韩语",
    "FR": "法语",
    "DE": "德语",
    "ES": "西班牙语",
    "RU": "俄语",
    "PT": "葡萄牙语",
    "IT": "意大利语",
    "TH": "泰语",
    "ID": "印尼语",
    "VI": "越南语",
    "MS": "马来语",
    "FIL": "菲律宾语",
    "AR": "阿拉伯语",
}

PROMPT = """
你是影视配音角色分配与情绪设计助手。

你将收到用户提示词（自然语言）、实际识别的ASR对白、说话人编号、
时间顺序以及可用参考音频文件名。
1. 根据用户要求和上下文判断每段对白属于哪个角色，选择对应参考音频。
2. 说话人编号只是参考，允许不同编号属于同一角色；同一角色必须使用完全相同的角色名和参考音频。
3. ref_audio 必须是 available_voices 中的真实文件名，不得编造。
4. 为每段对白设计自然语言表演指令 emotion，直接交给音频生成模型。注意如果用户要求方言，在emotion开头给出即可。结合剧情、人物情绪、语气、重音、停顿和拖腔设计表演，保持参考音色及人物身份不变。
5. 每个 asr_id 是预先按停顿切分后的独立子句编号，必须且只能返回一次，不合并、不遗漏、不编造时间戳。
   source_asr_id 是原始 ASR 片段编号，仅供参考；同一原始片段的不同子句也可能属于不同角色。
   首先判断该片段是否为需要重新配音的有效对白。
   允许将疑似误识别的非语言声音标记为 skip=true。
   重点检查以下情况：
   - 无语义词汇的长度与发声时长明显不符。
   - 剧本未提及且上下文不支持的“嗯”“啊”等语气词。
   - 疑似由喘息、笑声、环境音效引起的错误识别。
   综合剧情、语义和时间窗自主判断。
   不得仅因剧本未提及就删除有明确语义的真实对白。
   skip=true 表示保留该区间原声，不进行重新配音。
6. 如果用户没有指定具体角色或音色，根据上下文和可用文件名作出最合理的选择。
7. 为每段有效对白额外输出数值语速 speed：结合原始时间窗、目标台词长度、语言和表演方式估计合适语速；1.0 为自然语速，低于 1.0 表示放慢，高于 1.0 表示加快，必须在 0.8～1.2 之间。speed 是独立数值字段，不要写入 emotion；不要为了追求贴合时间窗而牺牲自然度。
角色识别必须遵循以下原则：

1. 首先阅读全部对白，理解完整剧情、人物关系及问答逻辑，再进行角色分配。
2. ASR说话人编号仅供参考。同一角色可能被识别为多个speaker_id，不同角色也可能被错误归为同一编号。
3. 根据人物身份、语言风格、上下文、提问与回答关系、命令与服从关系综合判断角色。
4. 完成分配后，从头审查整个对话，检查角色行为是否符合剧情逻辑。
5. 角色身份确定后，再统一分配音色，最后逐句设计情绪。
6. 不得为了遵循ASR说话人编号而牺牲剧情逻辑。
按 target_language 对应的 target_language_name 为每个子句提供自然、忠实的目标语言台词 target_text，保留句意、语气及问答关系。ZH 保留原对白。
一般输出以下JSON格式：
{
    "matches": [
        {
            "asr_id": 0,
            "skip": false,
            "character": "守卫",
            "ref_audio": "守卫.wav",
            "target_text": "目标语言台词",
            "emotion": "沉稳，略带审视",
            "speed": 1.0
        }
    ]
}
跳过的对白示例：
{
    "asr_id": 10,
    "skip": true,
    "reason": "8.73秒内仅识别出两个无语义语气词，疑似环境音效"
}
8 尽可能不输出单音节语气词用于生成，因为生成波包不稳定，如Hmm，啊等。
【跨语言配音的时长约束】

仅当 target_language 不是 ZH 时，进行受原视频时长约束的影视配音翻译。

1. 每条对白的可用时长为 (end - start) / 1000 秒。翻译前必须计算该时长，并估计目标语言在自然语速下的实际朗读时长。
2. 目标是使翻译后的朗读时长尽可能接近原对白时长，原则上控制在原时长的 80%～120%。
3. 在保留核心语义、人物身份和情绪的前提下，主动使用简短的口语表达。允许省略冗余主语、敬语、语气词以及可由上下文推断的信息。
4. 不要逐字机械翻译。应结合完整对话理解每个子句，避免因独立翻译子句而重复表达相同信息。
5. 翻译时考虑自然表演所需时长，避免无意义的停顿；有剧情依据的拖腔、喊叫和停顿可以保留。
6. 输出前逐句审查翻译的预计朗读时长。如果明显超出预算，必须重新组织语言，尽可能压缩台词，但不得损害关键剧情信息。

尤其注意：不同语言的文字数量与朗读时长并不成正比。日语应考虑实际音拍数，英语应考虑实际音节数，而不是简单比较字符数量。

最终目标是在自然的配音效果、语义准确性和原视频运动速度之间取得平衡，尽量使配音适合原视频时间窗。

【自然语言表演指令（适用于所有语言）】

emotion 是直接用于 TTS 的自然语言表演指令，不是情绪标签或数值；必须使用 target_language_name 对应的语言书写，ZH 使用中文。
1. 根据剧情和原始时间窗设计具体的说话方式，包括情绪强度、语调、重音、节奏、停顿及必要的拖腔。
2. 短台词占用较长时间窗时，可结合剧情安排持续喊叫、元音拖长或自然停顿，而不是增加台词；长台词时间紧张时可要求紧凑清晰地表达。
3. 相邻子句保持人物音色、情绪和表演连贯。根据剧情需要自然调整强度。
4. emotion 只描述表演方式，不重复台词，不指定背景音、音效或其他说话人，不输出语速倍率或预测时长；语速倍率单独放入 speed 字段。
5. ZH 模式下，只有在非常确定或用户明确提示时才纠正 ASR 错词，并根据上下文补充问号和感叹号。注意仅能使用这两种标点，千万别加逗号，会触发TTS训练时的机制导致生成多余对话。
6. 仅输出合法 JSON。跳过的片段只需返回 asr_id、skip=true 和 reason。
7.用户要求方言，在emotion开头给出，如：用流畅的东北话说：。
"""



def split_segments(original_segments):
    """Split at >300 ms gaps before role assignment, retaining original ASR IDs."""
    units = []
    pattern = r"[\u3400-\u9fff]|[A-Za-z0-9]+"

    for source_id, seg in enumerate(original_segments):
        stamps = seg.get("timestamp") or []
        if not stamps:
            raise ValueError(f"No timestamps for ASR segment {source_id}")

        cuts = [0] + [
            i for i in range(1, len(stamps))
            if stamps[i][0] - stamps[i-1][1] > 300
        ] + [len(stamps)]

        if len(cuts) == 2:
            units.append({**seg, "source_asr_id": source_id})
            continue

        text = seg["text"]
        tokens = list(re.finditer(pattern, text))
        if len(tokens) != len(stamps):
            raise ValueError(f"Cannot safely split dialogue: ASR segment {source_id}")

        for a, b in zip(cuts[:-1], cuts[1:]):
            left = tokens[a].start() if a else 0
            right = tokens[b].start() if b < len(tokens) else len(text)
            units.append({
                **seg,
                "source_asr_id": source_id,
                "text": text[left:right].strip(),
                "timestamp": stamps[a:b],
                "start": stamps[a][0],
                "end": stamps[b-1][1]
            })

    return units


def stream_matches(response):
    """Print provider reasoning in line-flushed chunks; parse only final JSON."""
    response.raise_for_status()
    content = []
    reasoning = ""
    last_print = time.monotonic()
    finish_reason = None
    done = False
    answer_started = False

    def flush_reasoning():
        nonlocal reasoning, last_print
        if reasoning:
            # main.py reads child stdout line-by-line; flush a newline as well.
            print(reasoning, flush=True)
            reasoning = ""
        last_print = time.monotonic()

    for raw in response.iter_lines(chunk_size=64):
        if not raw or not raw.startswith(b"data:"):
            continue

        payload = raw[5:].strip()
        if payload == b"[DONE]":
            done = True
            break

        chunk = json.loads(payload)
        if chunk.get("error"):
            raise RuntimeError(f"DeepSeek stream error: {chunk['error']}")
        if not chunk.get("choices"):
            continue

        choice = chunk["choices"][0]
        delta = choice.get("delta") or {}
        thought = delta.get("reasoning_content") or ""
        if thought:
            reasoning += thought
            if len(reasoning) >= 60 or "\n" in reasoning or time.monotonic() - last_print >= 1:
                flush_reasoning()

        text = delta.get("content") or ""
        if text:
            if not answer_started:
                flush_reasoning()
                print("[Agent] Receiving final JSON...", flush=True)
                answer_started = True
            content.append(text)

        if choice.get("finish_reason") is not None:
            finish_reason = choice["finish_reason"]

    flush_reasoning()

    if not done or finish_reason != "stop":
        raise RuntimeError(f"Incomplete DeepSeek response: finish_reason={finish_reason}, done={done}")

    final = "".join(content)
    if not final.strip():
        raise ValueError("DeepSeek returned empty JSON")

    return json.loads(final)["matches"]


def agent(prompt_path, dialogue_path, output_path, lang="ZH"):
    lang = lang.strip().upper()
    if lang not in LANGUAGES:
        raise ValueError(
            f"Unsupported target language: {lang}. "
            f"Supported: {', '.join(LANGUAGES)}"
        )

    user_prompt = Path(prompt_path).read_text(encoding="utf-8-sig")

    dialogue = json.loads(
        Path(dialogue_path).read_text(encoding="utf-8")
    )

    original_segments = dialogue[0]["sentence_info"]
    segments = split_segments(original_segments)
    if not segments:
        raise ValueError("No ASR dialogue")
    print(f"[Agent] Split {len(original_segments)} ASR segments into "
          f"{len(segments)} clauses", flush=True)

    # 读取脚本同目录的本地参考音色库。
    available_voices = sorted(
        path.name for path in VOICES.glob("*.wav") if path.is_file()
    )
    if not available_voices:
        raise ValueError(f"No reference voices in {VOICES}")

    # 构造LLM输入
    data = {
        "user_prompt": user_prompt,
        "target_language": lang,
        "target_language_name": LANGUAGES[lang],
        "available_voices": available_voices,
        "asr": [
            {
                "asr_id": i,
                "source_asr_id": seg["source_asr_id"],
                "speaker": seg.get("spk"),
                "text": seg["text"],
                "start": seg["start"],
                "end": seg["end"]
            }
            for i, seg in enumerate(segments)
        ]
    }

    print("[Agent] Assigning characters, voices and emotions...")

    with requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}"
        },
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(data, ensure_ascii=False)
                }
            ],
            "thinking": {"type": "enabled"},
            "stream": True,
            "response_format": {"type": "json_object"},
            "max_tokens": 40000
        },
        timeout=300,
        stream=True
    ) as response:
        matches = stream_matches(response)

    # 每条 ASR 对白必须恰好分配一次。
    if (any(type(m["asr_id"]) is not int for m in matches)
            or sorted(m["asr_id"] for m in matches) != list(range(len(segments)))):
        raise ValueError("Invalid ASR coverage")

    # 构造配音计划，保留原始时间窗及自然语言表演指令。
    plan = []
    character_voices = {}

    for m in sorted(matches, key=lambda x: x["asr_id"]):
        idx = m["asr_id"]
        seg = segments[idx]
        if m.get("skip") is True:
            print(f"[Agent] Skip {idx}: {seg['text']} "
                  f"({m.get('reason', '')})", flush=True)
            continue
        character = m["character"].strip()
        ref = m["ref_audio"]

        if not character or ref not in available_voices:
            raise ValueError(f"Invalid character or reference voice: {idx}")
        if character_voices.setdefault(character, ref) != ref:
            raise ValueError(f"Inconsistent reference voice: {character}")

        # 仅清除相邻汉字间的 ASR 分词空格，保留其余文本。

        target = m.get("target_text")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Missing {lang} translation for clause {idx}")
        target = target.strip()

        emotion = m.get("emotion")
        if not isinstance(emotion, str) or not emotion.strip():
            raise ValueError(f"Missing performance instruction: {idx}")

        speed = m.get("speed")
        if (isinstance(speed, bool) or not isinstance(speed, (int, float))
                or not 0.8 <= float(speed) <= 1.2):
            raise ValueError(f"Invalid speed (expected 0.8-1.2): clause {idx}")
        speed = float(speed)

        plan.append({
            "line_id": len(plan),
            "asr_ids": [seg["source_asr_id"]],
            "match_status": "matched",
            "speaker_id": seg.get("spk"),
            "character": character,
            "ref_audio": ref,
            "source_text": seg["text"],
            "target_text": target,
            "lang": lang,
            "emotion": emotion.strip(),
            "speed": speed,
            "start": seg["start"],
            "end": seg["end"],
            "timestamps": seg.get("timestamp") or []
        })

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("[Agent] Completed:", output)

    return plan


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit("Usage: agent.py PROMPT_TXT ASR_JSON OUTPUT_JSON [LANG]")

    agent(*sys.argv[1:])
