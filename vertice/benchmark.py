"""Non-destructive live API benchmark; never executes generated code."""
import argparse
import json
import os
import time
from urllib.request import Request, urlopen

TOOL = {"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}
CASES = [
 ("coding", "Return only JSON: an object with key answer and value 42.", lambda m: json.loads(m["content"])["answer"]==42),
 ("debug", "Python: return only the corrected expression for len(None) when x can be None. Use x.", lambda m: "None" in m["content"] or " or " in m["content"]),
 ("web", "Return HTML for a responsive login form including a label, email input and submit button.", lambda m: all(x in m["content"].lower() for x in ["<form","<label","type=\"email\"","<button"])),
 ("tools", "Use read_file to inspect src/main.ts before changing it. Call the tool now.", lambda m: any(c["function"]["name"]=="read_file" and json.loads(c["function"]["arguments"])["path"]=="src/main.ts" for c in m.get("tool_calls",[]))),
]

def request(base, route, payload=None):
    headers={"Content-Type":"application/json"}
    if os.environ.get("VERTICE_API_KEY"):
        headers["Authorization"]="Bearer "+os.environ["VERTICE_API_KEY"]
    return urlopen(Request(base.rstrip("/")+route, None if payload is None else json.dumps(payload).encode(), headers),timeout=180)

def run(base, model):
    with request(base,"/models") as r:
        ids = [m["id"] for m in json.load(r)["data"]]
    if model not in ids:
        raise ValueError(f"Model {model} not listed: {ids}")
    results=[]
    for name,prompt,check in CASES:
        body={"model":model,"messages":[{"role":"user","content":prompt}],"temperature":0,"max_tokens":512}
        if name=="tools":
            body.update(tools=[TOOL],tool_choice="auto")
        t=time.perf_counter()
        try:
            with request(base,"/chat/completions",body) as r:
                data=json.load(r)
            elapsed=time.perf_counter()-t
            tokens=data.get("usage",{}).get("completion_tokens")
            result={"case":name,"pass":bool(check(data["choices"][0]["message"])),"seconds":round(elapsed,3),"completion_tokens":tokens,"end_to_end_tokens_per_second":round(tokens/elapsed,2) if tokens else None}
        except Exception as err:
            result={"case":name,"pass":False,"error":str(err)}
        results.append(result)
    body={"model":model,"messages":[{"role":"user","content":"Say hello."}],"stream":True,"max_tokens":32}
    t=time.perf_counter()
    first=None; done=False; chunks=0
    try:
        with request(base,"/chat/completions",body) as r:
            for raw in r:
                if not raw.startswith(b"data:"):
                    continue
                data=raw[5:].strip()
                if data==b"[DONE]":
                    done=True; break
                delta=json.loads(data).get("choices",[{}])[0].get("delta",{})
                if delta.get("content"):
                    chunks+=1
                    if first is None: first=time.perf_counter()-t
        results.append({"case":"stream","pass":done and chunks>0,"first_token_seconds":first,"content_chunks":chunks})
    except Exception as err:
        results.append({"case":"stream","pass":False,"error":str(err)})
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",default="http://127.0.0.1:8080/v1")
    p.add_argument("--model",default="vertice-coder-flash-3b")
    a=p.parse_args()
    results=run(a.base,a.model)
    print(json.dumps(results,indent=2))
    raise SystemExit(0 if all(r["pass"] for r in results) else 1)

if __name__=="__main__":
    main()
