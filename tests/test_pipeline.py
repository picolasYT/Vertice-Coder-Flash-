import json
import tempfile
import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from vertice.data import read_jsonl, write_jsonl, split, validate, key
from vertice.distill import completion
from vertice.train import encode
from vertice.benchmark import run

class FakeTokenizer:
    def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False,**kwargs):
        text="".join(f"<{m['role']}>{m.get('content','')}</end>" for m in messages)
        if add_generation_prompt: text+="<assistant>"
        return list(text.encode())

class TestPipeline(unittest.TestCase):
    def test_seed(self):
        rows=read_jsonl("datasets/seed.jsonl")
        self.assertGreaterEqual(len(rows),16)
        for row in rows: validate(row)
        train,val=split(rows+rows)
        self.assertEqual(len(train)+len(val),len(rows))
        self.assertFalse({key(x) for x in train}&{key(x) for x in val})
        self.assertEqual((train,val),split(list(reversed(rows))))
    def test_invalid(self):
        row=read_jsonl("datasets/seed.jsonl")[0]
        row["source"]="unlicensed"
        with self.assertRaises(ValueError):validate(row)
    def test_mask(self):
        row=read_jsonl("datasets/seed.jsonl")[0]
        encoded=encode(row,FakeTokenizer(),10000)
        target=bytes(x for x in encoded["labels"] if x!=-100).decode()
        self.assertEqual(target,row["messages"][-1]["content"]+"</end>")
        self.assertIsNone(encode(row,FakeTokenizer(),10))
    def test_io(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x.jsonl"
            rows=[{"text":"Vértice"}]
            write_jsonl(p,rows)
            self.assertEqual(rows,read_jsonl(p))
    def test_tools_invalid(self):
        row=read_jsonl("datasets/seed.jsonl")[-1]
        next(m for m in row["messages"] if m.get("tool_calls"))["tool_calls"][0]["function"]["name"]="unknown"
        with self.assertRaises(ValueError):validate(row)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,data):
        self.send_response(200);self.send_header("Content-Type","application/json");self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.send({"data":[{"id":"vertice-coder-flash-3b"}]})
    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if data.get("stream"):
            self.send_response(200);self.send_header("Content-Type","text/event-stream");self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')
            return
        prompt=data["messages"][-1]["content"]
        if data.get("tools"):
            message={"role":"assistant","content":None,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":'{"path":"src/main.ts"}'}}]}
        elif "JSON" in prompt:message={"content":'{"answer":42}'}
        elif "len(None)" in prompt:message={"content":"len(x or [])"}
        elif "HTML" in prompt:message={"content":'<form><label>Email</label><input type="email"><button>Go</button></form>'}
        else:message={"content":"fixture answer"}
        self.send({"choices":[{"message":message,"finish_reason":"tool_calls" if data.get("tools") else "stop"}],"usage":{"completion_tokens":10}})

class TestHTTP(unittest.TestCase):
    def setUp(self):
        self.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.base=f"http://127.0.0.1:{self.server.server_port}/v1"
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
    def test_teacher_protocol(self):
        self.assertEqual(completion(self.base,"test","teacher",[{"role":"user","content":"test"}])["content"],"fixture answer")
    def test_live_client_protocol_fixture(self):
        rows=run(self.base,"vertice-coder-flash-3b")
        self.assertEqual(len(rows),5)
        self.assertTrue(all(x["pass"] for x in rows),rows)
    def test_missing_model(self):
        with self.assertRaises(ValueError):run(self.base,"not-a-model")
