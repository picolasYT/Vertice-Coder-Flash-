"""Opt-in response distillation via an authorized OpenAI-compatible teacher."""
import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from vertice.data import read_jsonl, validate, key, SYSTEM

def completion(base_url, api_key, model, messages, tools=None, max_tokens=4096):
    payload = dict(model=model, messages=messages, temperature=0.3, max_tokens=max_tokens, stream=False)
    if tools:
        payload.update(tools=tools, tool_choice="auto")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = Request(base_url.rstrip("/")+"/chat/completions", json.dumps(payload).encode(), headers)
    for attempt in range(4):
        try:
            with urlopen(req, timeout=180) as r:
                result = json.load(r)
            choice = result["choices"][0]
            if choice["finish_reason"] not in {"stop", "tool_calls"}:
                raise ValueError("Teacher generated truncated or filtered response")
            message = choice["message"]
            answer = {"role": "assistant", "content": message.get("content") or ""}
            if message.get("tool_calls"):
                answer["tool_calls"] = message["tool_calls"]
            if not answer["content"].strip() and not answer.get("tool_calls"):
                raise ValueError("Empty teacher response")
            return answer
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise RuntimeError(f"Teacher HTTP {exc.code}") from None
        except URLError:
            if attempt == 3:
                raise RuntimeError("Teacher unavailable") from None
        time.sleep(2**attempt)
    raise RuntimeError("Teacher request failed")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="datasets/tasks.jsonl")
    p.add_argument("--out", default="data/teacher.jsonl")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--authorized", action="store_true", help="Confirm provider permits training on outputs")
    a = p.parse_args()
    if not a.authorized:
        p.error("Training on teacher responses requires provider permission (--authorized).")
    base = os.environ.get("TEACHER_BASE_URL")
    model = os.environ.get("TEACHER_MODEL")
    if not base or not model:
        p.error("Set TEACHER_BASE_URL (including /v1) and TEACHER_MODEL to your authorized teacher")
    if a.limit < 1:
        p.error("--limit must be positive")
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = {key(r) for r in read_jsonl(path)} if path.exists() else set()
    count = 0
    with path.open("a", encoding="utf-8") as out:
        for task in read_jsonl(a.tasks):
            messages = [{"role":"system","content":SYSTEM},{"role":"user","content":task["prompt"]}]
            row = {"source":"authorized_teacher","teacher":model,"category":task["category"],"messages":messages}
            if task.get("tools"):
                row["tools"] = task["tools"]
            if key(row) in seen:
                continue
            row["messages"].append(completion(base,os.environ.get("TEACHER_API_KEY"),model,messages,row.get("tools")))
            validate(row)
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
            out.flush()
            seen.add(key(row))
            count += 1
            print(f"Collected {count}: {task['category']}")
            if count >= a.limit:
                break

if __name__ == "__main__":
    main()
