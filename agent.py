
import os
import sys
import json
import requests
from pathlib import Path

API_KEY = os.getenv("DEEPSEEK_API_KEY")
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"

PROMPT = """
你是一个影视配音导演。

你将收到导演预设对白和ASR实际识别对白。
你的任务是：
1. 根据语义、人物、说话人编号和时间顺序匹配对白。
2. 容忍ASR错字、漏字以及不合理的语音分段。
3. 一句导演台词可以对应多个ASR片段。
4. 无法匹配时返回空的asr_ids，不得强行匹配。
5. 根据导演要求设计具体、自然的情绪表演描述。
6. 不修改台词，不编造时间戳，不添加新人物。

每条导演台词必须返回一条记录。
严格输出以下JSON格式：
{
    "matches": [
        {
            "line_id": 0,
            "asr_ids": [0, 1],
            "emotion": "压抑着愤怒，语气低沉而克制"
        }
    ]
}
"""


def agent(director_path, dialogue_path, output_path):

    director = json.loads(
        Path(director_path).read_text(encoding="utf-8")
    )

    dialogue = json.loads(
        Path(dialogue_path).read_text(encoding="utf-8")
    )

    segments = dialogue[0]["sentence_info"]

    # 构造LLM输入
    data = {
        "director": [
            {**line, "line_id": i}
            for i, line in enumerate(director)
        ],
        "asr": [
            {
                "asr_id": i,
                "speaker": seg.get("spk"),
                "text": seg["text"],
                "start": seg["start"],
                "end": seg["end"]
            }
            for i, seg in enumerate(segments)
        ]
    }

    print("[Agent] Matching dialogue...")

    response = requests.post(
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
            "thinking": {"type": "disabled"},
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "max_tokens": 4096
        },
        timeout=120
    )

    response.raise_for_status()

    matches = json.loads(
        response.json()["choices"][0]["message"]["content"]
    )["matches"]

    # 校验导演台词与匹配结果
    if sorted(m["line_id"] for m in matches) != list(range(len(director))):
        raise ValueError("Invalid line_id mapping")

    for m in matches:
        if any(not isinstance(i, int) or
               not 0 <= i < len(segments)
               for i in m["asr_ids"]):
            raise ValueError("Invalid asr_id")

    used_ids = [
        i for m in matches for i in m["asr_ids"]
    ]

    # Python构造最终配音计划
    plan = []

    for m in sorted(matches, key=lambda x: x["line_id"]):

        line = director[m["line_id"]]
        ids = sorted(set(m["asr_ids"]))
        source = [segments[i] for i in ids]

        speakers = list(dict.fromkeys(
            s.get("spk") for s in source
        ))

        status = "matched" if source else "unmatched"

        if len(speakers) > 1 or any(
            used_ids.count(i) > 1 for i in ids
        ):
            status = "needs_review"

        plan.append({
            "line_id": m["line_id"],
            "asr_ids": ids,
            "match_status": status,
            "speaker_id": speakers[0] if len(speakers) == 1 else None,
            "character": line["character"],
            "ref_audio": line.get(
                "ref_audio", line["character"] + ".wav"
            ),
            "source_text": " ".join(
                s["text"] for s in source
            ),
            "target_text": line["text"],
            "emotion": m["emotion"],
            "start": min(
                (s["start"] for s in source), default=None
            ),
            "end": max(
                (s["end"] for s in source), default=None
            ),
            "timestamps": [
                t for s in source
                for t in (s.get("timestamp") or [])
            ]
        })
            # 根据异常停顿切分配音任务
    import re

    split_plan = []

    for line in plan:
        stamps = line["timestamps"]
        cuts = [0]

        for i in range(1, len(stamps)):
            if stamps[i][0] - stamps[i-1][1] > 300:
                cuts.append(i)

        cuts.append(len(stamps))

        if len(cuts) == 2:
            split_plan.append(line)
            continue

        pattern = r"[\u3400-\u9fff]|[A-Za-z0-9]+"
        source = re.findall(pattern, line["source_text"])
        target = list(re.finditer(pattern, line["target_text"]))

        if len(source) != len(target) or len(source) != len(stamps):
            raise ValueError("Cannot safely split dialogue")

        for a, b in zip(cuts[:-1], cuts[1:]):
            left = target[a].start() if a else 0
            right = target[b].start() if b < len(target) else len(line["target_text"])

            split_plan.append({
                **line,
                "source_text": "".join(source[a:b]),
                "target_text": line["target_text"][left:right],
                "timestamps": stamps[a:b],
                "start": stamps[a][0],
                "end": stamps[b-1][1]
            })

    for i, line in enumerate(split_plan):
        line["line_id"] = i

    plan = split_plan
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("[Agent] Completed:", output)

    return plan


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("Usage: agent.py DIRECTOR_JSON ASR_JSON OUTPUT_JSON")

    agent(*sys.argv[1:])
