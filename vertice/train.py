"""QLoRA supervised response imitation, with assistant-only target tokens."""
import argparse
import json
from pathlib import Path
from vertice.data import read_jsonl, validate

BASE = "Qwen/Qwen2.5-Coder-3B-Instruct"

def encode(row, tokenizer, max_length):
    validate(row)
    messages = []
    for original in row["messages"]:
        m = dict(original)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function":{**c["function"],"arguments":json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                for c in m["tool_calls"]
            ]
        messages.append(m)
    kwargs = {"tools":row["tools"]} if row.get("tools") else {}
    def render(history, gen=False):
        return tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=gen, **kwargs)
    ids = render(messages)
    labels = [-100]*len(ids)
    for i,m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = render(messages[:i], True)
        upto = render(messages[:i+1])
        if ids[:len(prefix)] != prefix or ids[:len(upto)] != upto:
            raise ValueError("Chat template prefix mismatch; cannot safely mask")
        labels[len(prefix):len(upto)] = ids[len(prefix):len(upto)]
    # Drop rather than truncate complete code / tool JSON.
    if len(ids) > max_length or all(x == -100 for x in labels):
        return None
    return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":labels}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=BASE)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs/adapter")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--resume", default=None)
    a = p.parse_args()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer
    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires a CUDA GPU (Colab T4 recommended).")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(a.base)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    def load(name):
        rows = read_jsonl(Path(a.data)/name)
        records = [x for r in rows if (x:=encode(r,tokenizer,a.length)) is not None]
        print(f"{name}: {len(records)}/{len(rows)} complete examples")
        if not records:
            raise ValueError("No usable examples; increase --length or revise dataset")
        return Dataset.from_list(records)
    train, val = load("train.jsonl"), load("val.jsonl")
    model = AutoModelForCausalLM.from_pretrained(a.base, device_map={"":0}, torch_dtype=dtype,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model,LoraConfig(r=a.rank,lora_alpha=2*a.rank,lora_dropout=0.05,target_modules="all-linear",task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    def collate(batch):
        n = max(len(x["input_ids"]) for x in batch)
        return {k:torch.tensor([x[k]+[pad]*(n-len(x[k])) for x in batch]) for k,pad in [("input_ids",tokenizer.pad_token_id),("attention_mask",0),("labels",-100)]}
    args = TrainingArguments(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=1,
        per_device_eval_batch_size=1,gradient_accumulation_steps=8,learning_rate=1e-4,
        warmup_ratio=0.05,optim="paged_adamw_8bit",fp16=not bf16,bf16=bf16,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        eval_strategy="steps",eval_steps=25,save_steps=25,save_total_limit=2,
        logging_steps=5,report_to="none",seed=42)
    trainer = Trainer(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=collate)
    trainer.train(resume_from_checkpoint=a.resume)
    metrics = trainer.evaluate()
    trainer.save_model(a.out)
    tokenizer.save_pretrained(a.out)
    Path(a.out,"eval_metrics.json").write_text(json.dumps(metrics,indent=2))
    print(metrics)

if __name__ == "__main__":
    main()
