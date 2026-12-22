"""Merge adapter into original weights on CPU, then convert and quantize."""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter",default="outputs/adapter")
    p.add_argument("--llama",default="llama.cpp")
    p.add_argument("--out",default="outputs/gguf")
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftConfig, PeftModel
    out = Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    llama = Path(a.llama).resolve()
    quantizer = llama/"build/bin/llama-quantize"
    if not quantizer.is_file():
        p.error("Build llama.cpp first (scripts/build_llama.sh)")
    base = PeftConfig.from_pretrained(a.adapter).base_model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.float16,low_cpu_mem_usage=True,device_map={"":"cpu"})
    merged = PeftModel.from_pretrained(model,a.adapter).merge_and_unload()
    merged.save_pretrained(out/"merged",safe_serialization=True,max_shard_size="2GB")
    AutoTokenizer.from_pretrained(a.adapter).save_pretrained(out/"merged")
    del merged, model
    subprocess.run([sys.executable,str(llama/"convert_hf_to_gguf.py"),str(out/"merged"),"--outfile",str(out/"f16.gguf"),"--outtype","f16"],check=True)
    subprocess.run([str(quantizer),str(out/"f16.gguf"),str(out/"vertice-coder-flash-Q4_K_M.gguf"),"Q4_K_M"],check=True)
if __name__ == "__main__":
    main()
