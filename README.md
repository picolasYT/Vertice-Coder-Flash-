# Vértice Coder Flash 3B

Experimental coding-model pipeline by **Picolas**. Goal: a compact student model specialized in modern frontend, debugging, optimization and agent tool calling. It is **not yet a trained model** and is not a compressed copy of DeepSeek's weights.

## Status

- Implemented: authorized OpenAI-compatible response collection, original seed chat dataset (18 records), 80 distinct teacher tasks, deterministic dedup/split, assistant-only supervised QLoRA, CPU merge / GGUF Q4_K_M recipe, llama.cpp API launch, OpenCode config, Colab notebook, CPU Codespaces and benchmark script.
- Locally validated: 8 CPU tests, data split (15/3), Python compilation and shell syntax. HTTP tests use a real local test server with **fixture responses**, not running model weights.
- Not completed: authorized DeepSeek V4.1 Flash response collection, GPU training, GGUF conversion, actual model API streaming/tool calling, speed/quality benchmarks, and Colab/Codespaces runtime verification. No weights are included. Do not advertise DeepSeek-level quality or measured throughput.
- Dataset is a small demonstration, not sufficient for high-quality training. Review teacher outputs, compile generated sites, run tests in isolated sandboxes, and expand to thousands of diverse verified examples before a full run.

## License and authorization

The student, [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct), uses the **Qwen Research license**. Review its exact terms before use or distribution of weights/adapters; commercial use may need separate permission. Repository source code is separate from model weights. Only use teacher responses from an account/provider that explicitly permits using those outputs for training. No bypass, scraping, borrowed tokens, private reasoning traces, or credentials in this repo. Teacher access may cost money; no requests are made by default. Model name and API endpoint are user-defined so the project's name never implies verified teacher identity.

## Fast start: Colab (GPU)

Open [notebooks/Train_Colab.ipynb](notebooks/Train_Colab.ipynb) using Colab's GitHub notebook picker. Select Runtime > Change runtime type > T4 GPU. Start with seed-only smoke training. The notebook will install the dependencies, split the dataset and run a short QLoRA experiment. A real CUDA run is necessary to verify versions and memory use.

On a GPU environment:

```bash
python -m pip install -r requirements.txt
python -m vertice.data datasets/seed.jsonl
python -m vertice.train --steps 10 --length 2048
```

Use the existing Colab CUDA PyTorch install; on a different platform install the correct CUDA PyTorch build first. Default rank 16, NF4 double quantization, batch 1 with gradient accumulation 8, gradient checkpointing, FP16 on T4 / BF16 when supported. If OOM, reduce --length to 1024 and --rank to 8; samples that exceed context are dropped rather than silently truncating code.

## Distill (optional, only authorized provider)

```bash
export TEACHER_BASE_URL="https://YOUR-AUTHORIZED-PROVIDER/v1"
export TEACHER_MODEL="EXACT-DEEPSEEK-V4.1-FLASH-ID"
read -rsp 'Teacher API key: ' TEACHER_API_KEY; export TEACHER_API_KEY; echo
python -m vertice.distill --authorized --limit 20
python -m vertice.data datasets/seed.jsonl data/teacher.jsonl
python -m vertice.train --steps 100 --length 2048
```

Collector resumes using task hashes and rejects empty/truncated responses. Inspect data/teacher.jsonl and remove wrong, duplicated, unsafe or poor-quality examples before training. Teacher output is response imitation (SFT), not logit/weight distillation. The input corpus is intentionally small and can be extended with original tasks sharing the same JSONL schema. Never train on held-out benchmark tasks. Keep local output private.

## Export GGUF

On Linux with sufficient CPU RAM/disk (prefer 16+ GiB RAM and 25+ GiB free disk), run:

```bash
bash scripts/build_llama.sh
python -m pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python -m vertice.export
```

On some llama.cpp versions the conversion requirements path may differ; use its documented requirements file. Set LLAMA_REF to a known commit to reproduce a build; the build prints the checked-out commit. Merge LoRA into the non-quantized base before converting to GGUF, then quantize Q4_K_M. Do not redistribute without permission. Expected weight size around 2 GB, **not measured**, excluding runtime memory, KV cache and OS overhead.

## Local inference, Codespaces & API

Open this repo in a GitHub Codespace, which runs the configuration in .devcontainer. CPU inference is supported; training needs CUDA GPU. Build llama.cpp with the script above. For a GPU build use CUDA=ON and set GPU_LAYERS=99 at inference. CPU starts with one slot, 4096 context, 4 threads, adjustable to your hardware. Keep forwarded ports private.

```bash
# Pass a legally obtained GGUF file; example assumes custom adapter was trained/exported.
bash scripts/serve.sh outputs/gguf/vertice-coder-flash-Q4_K_M.gguf
# In another terminal:
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"vertice-coder-flash-3b","messages":[{"role":"user","content":"Create an accessible React button"}],"stream":true}'
python -m vertice.benchmark
```

For baseline tests, pass a third-party licensed base GGUF and set MODEL_ID=qwen-baseline rather than claiming it's Vértice. Do not open the server publicly without authentication. Non-loopback binding requires VERTICE_API_KEY. The llama.cpp server exposes OpenAI-style model list, completion, SSE and tool support using the model template and --jinja. Actual generation and tool parsing depend on the checkpoint/template and require testing. No automatic execution of generated tools.

## OpenCode

Copy opencode.jsonc into your workspace (merge rather than overwrite existing config). It uses the current documented OpenAI-compatible provider format. Older releases may instead require provider/npm/options with @ai-sdk/openai-compatible. Select vertice/vertice-coder-flash-3b. If you configure authentication, set a matching credential in your client. See [OpenCode providers](https://opencode.ai/docs/providers).

In Codespaces run OpenCode in the same terminal/container; 127.0.0.1 will reference the local server. Colab inference normally runs inside its VM; do not assume localhost on a different computer points there.

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q vertice
bash -n scripts/build_llama.sh scripts/serve.sh
```

The live benchmark checks structured answer, debugging response, HTML requirements, tool selection/args, SSE [DONE], and time to first content. It does not execute generated code, and the checks are intentionally smoke-level, not meaningful quality scores. Run identical benchmarks against the unmodified base and trained student on the same host; compare compile/test success using a separate sandbox, held-out tasks, throughput and peak RSS. Keep real logs including hardware, model revision, dataset revision and context length.

## Structure

- vertice/data.py: validated dataset and split
- vertice/distill.py: explicit authorized teacher API collection
- vertice/train.py: assistant-only QLoRA training
- vertice/export.py: CPU merge and GGUF conversion
- vertice/benchmark.py: live API sanity benchmark
- datasets/: original training examples and teacher tasks
- scripts/: build and serve llama.cpp
- notebooks/: Colab workflow
- tests/: offline CPU tests

References: [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server), [PEFT](https://huggingface.co/docs/peft), [OpenCode providers](https://opencode.ai/docs/providers).
