"""Validate, deduplicate and split authorized chat training records."""
import argparse
import hashlib
import json
from pathlib import Path

SYSTEM = ("You are Vértice Coder. Deliver correct, accessible, modern and maintainable code. "
          "Inspect existing files before editing; run relevant tests, fix errors, and report verified results. "
          "Use tools only as needed; never invent a tool result or claim an unrun test passed.")

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def key(row):
    # Keep all variants of an initial task together.
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    return hashlib.sha256(" ".join(user.casefold().split()).encode()).hexdigest()

def validate(row):
    if row.get("source") not in {"original", "authorized_teacher"}:
        raise ValueError("Missing permitted provenance")
    if row["source"] == "authorized_teacher" and not row.get("teacher"):
        raise ValueError("Missing teacher identity")
    if row.get("category") not in {"web", "debug", "tools", "coding", "optimization"}:
        raise ValueError("Invalid category")
    messages = row["messages"]
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Conversation must end with assistant")
    if not any(m["role"] == "user" for m in messages):
        raise ValueError("No user task")
    pending = set()
    names = {t["function"]["name"] for t in row.get("tools", [])}
    for m in messages:
        role = m["role"]
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Invalid role")
        calls = m.get("tool_calls") or []
        if not isinstance(m.get("content"), str) and not (role == "assistant" and calls):
            raise ValueError("Missing message content")
        if pending and role != "tool":
            raise ValueError("Unresolved tool calls")
        if calls:
            if role != "assistant":
                raise ValueError("Only assistant can request tools")
            for call in calls:
                fn = call["function"]
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                if fn["name"] not in names or not isinstance(args, dict):
                    raise ValueError("Invalid tool call")
                if not call.get("id") or call["id"] in pending:
                    raise ValueError("Invalid call ID")
                pending.add(call["id"])
        if role == "tool":
            cid = m.get("tool_call_id")
            if cid not in pending:
                raise ValueError("Unexpected tool response")
            pending.remove(cid)
    # A final tool-request-only turn is legitimate as a training target.
    return row

def split(rows, fraction=0.15):
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    unique = {}
    for row in rows:
        validate(row)
        k = key(row)
        if k not in unique or row["source"] == "authorized_teacher":
            unique[k] = row
    ordered = sorted(unique.items())
    if len(ordered) < 2:
        raise ValueError("Need at least two unique tasks")
    n = min(len(ordered)-1, max(1, round(len(ordered)*fraction)))
    return [v for _,v in ordered[n:]], [v for _,v in ordered[:n]]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", default="data")
    args = p.parse_args()
    rows = [r for path in args.inputs for r in read_jsonl(path)]
    train, val = split(rows)
    write_jsonl(Path(args.out)/"train.jsonl", train)
    write_jsonl(Path(args.out)/"val.jsonl", val)
    print(f"train={len(train)} val={len(val)}")

if __name__ == "__main__":
    main()
