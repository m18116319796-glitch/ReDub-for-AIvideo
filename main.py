
import sys
import json
import shutil
import subprocess
import uuid
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent


def main(video, prompt, lang="ZH"):

    video = Path(video).resolve()
    prompt = Path(prompt).resolve()

    # 创建独立任务目录
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]

    run = ROOT / "runs" / f"{video.stem}_{stamp}_{uid}"

    for name in [
        "input", "asr", "plan",
        "voice"
    ]:
        (run / name).mkdir(parents=True, exist_ok=True)

    print("[Task]", run)

    # 归档原始输入
    video = Path(shutil.copy2(video, run / "input" / video.name))
    prompt = Path(shutil.copy2(
        prompt, run / "input/prompt.txt"
    ))

    # 定义中间文件路径
    dialogue = run / "asr/dialogue.json"
    plan = run / "plan/dub_plan.json"
    voice = run / "voice"
    final = run / "final.mp4"

    # 统一执行子程序，同时记录日志
    def execute(script, *args):

        print(f"\n===== {script} =====", flush=True)

        cmd = [
            sys.executable, "-u", str(ROOT / script),
            *map(str, args)
        ]

        with open(run / "run.log", "a", encoding="utf-8") as log:

            log.write(f"\n===== {script} =====\n")

            with subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace"
            ) as process:

                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()

                if process.wait() != 0:
                    raise RuntimeError(f"{script} failed")

    # 1. 原视频对白解析
    execute("analyse.py", video, run / "asr")

    # 2. 配音 Agent
    execute("agent.py", prompt, dialogue, plan, lang)

    # 检查当前版本是否满足逐句对应条件
    jobs = json.loads(plan.read_text(encoding="utf-8"))
    source = json.loads(dialogue.read_text(encoding="utf-8"))
    segments = source[0]["sentence_info"]

    if not jobs:
        raise ValueError("Empty dub plan")

    used_ids = set()
    last_end = -1

    for i, job in enumerate(jobs):
        if (
            job["match_status"] != "matched"
            or job["line_id"] != i
            or not job["asr_ids"]
            or not job["timestamps"]
            or job["start"] >= job["end"]
            or job["start"] < last_end
            ):
            raise ValueError(
                f"Dialogue mapping requires review: {i}"
                )

        used_ids.update(job["asr_ids"])
        last_end = job["end"]

    if not used_ids.issubset(set(range(len(segments)))):
        raise ValueError("Incomplete ASR coverage")

    # 3. 请求远程配音
    execute("ask.py", plan, voice)

    # 4. 按配音计划中的原片时间窗合成
    execute("remap.py", video, plan, voice, final)

    print("\n===== ReDub Completed =====")
    print("Task directory:", run)
    print("Final video:", final)

    return final


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: main.py VIDEO PROMPT_TXT [LANG]")

    main(*sys.argv[1:])

