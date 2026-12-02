import sys
import re
import json
from pathlib import Path


def tokens(segment):
    chars = re.findall(
        r"[\u3400-\u9fff]|[A-Za-z0-9]+",
        segment["text"]
    )
    stamps = segment["timestamp"]

    if len(chars) != len(stamps):
        raise ValueError("Text and timestamp length mismatch")

    return chars, stamps


# 动态规划：允许替换、插入和删除
def match(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i-1][j-1] + (a[i-1] != b[j-1]),
                dp[i-1][j] + 1,
                dp[i][j-1] + 1
            )

    # 回溯最优匹配路径
    pairs = []
    i, j = n, m

    while i or j:
        if i and j and dp[i][j] == (
            dp[i-1][j-1] + (a[i-1] != b[j-1])
        ):
            pairs.append((i-1, j-1))
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i-1][j] + 1:
            i -= 1
        else:
            j -= 1

    score = 1 - dp[n][m] / max(n, m, 1)
    return pairs[::-1], score


def align_line(old, new, continuous=False):
    a, ta = tokens(old)
    b, tb = tokens(new)

    if not a or not b:
        raise ValueError("Empty dialogue")

    pairs, score = match(a, b)

    # 原视频中的绝对时间
    start = min(old.get("start", ta[0][0]), ta[0][0])
    end = max(old.get("end", ta[-1][1]), ta[-1][1])

    # 新配音中的局部时间
    offset = min(new.get("start", tb[0][0]),
                 tb[0][0]) if continuous else 0

    estimated = continuous or "duration_ms" not in new

    duration = (
        max(new.get("end", tb[-1][1]), tb[-1][1]) - offset
        if estimated else new["duration_ms"]
    )

    if duration <= 0 :
        raise ValueError("Invalid audio duration")
    tb = [
        [min(t, duration + offset) for t in pair]
        for pair in tb
    ]

    anchors = [[start / 1000, 0.0]]

    # 使用每个字的发音中心作为匹配节点
    for i, j in pairs:
        t = sum(ta[i]) / 2
        s = sum(tb[j]) / 2 - offset

        if (
            anchors[-1][0] < t / 1000 < end / 1000
            and anchors[-1][1] < s / 1000 < duration / 1000
        ):
            anchors.append([t / 1000, s / 1000])

    anchors.append([end / 1000, duration / 1000])

    valid = len(anchors) > 2 and (
    len(a) == len(b) or score >= 0.6
    )

    return {
        "source_text": "".join(a),
        "target_text": "".join(b),
        "score": round(score, 4),
        "status": "matched" if valid else "needs_review",
        "start": start / 1000,
        "end": end / 1000,
        "duration": duration / 1000,
        "duration_estimated": estimated,
        "anchors": anchors if valid else []
    }


def align(plan_path, new_path, output_path):
    plan = json.loads(Path(plan_path).read_text())
    new = json.loads(Path(new_path).read_text())

    plan_map = {line["line_id"]: line for line in plan}

    if sorted(plan_map) != sorted(
        line["line_id"] for line in new
    ):
        raise ValueError("Dialogue ID mismatch")

    result = []

    for b in sorted(new, key=lambda x: x["line_id"]):
        line_id = b["line_id"]
        line = plan_map[line_id]

        if line["match_status"] != "matched":
            raise ValueError(f"Unmatched line: {line_id}")

        a = {
            "text": line["source_text"],
            "timestamp": line["timestamps"],
            "start": line["start"],
            "end": line["end"]
        }

        item = align_line(a, b, continuous=False)
        item["line_id"] = line_id
        result.append(item)

        print(
            f"[{line_id}] "
            f"{item['source_text']} -> "
            f"{item['target_text']} | "
            f"score={item['score']} | {item['status']}"
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return result


if __name__ == "__main__":
    align(
        sys.argv[1],
        sys.argv[2],
        sys.argv[3] if len(sys.argv) > 3
        else "align/alignment.json"
    )
