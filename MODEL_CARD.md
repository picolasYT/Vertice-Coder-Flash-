# Model card: Vértice Coder Flash 3B (planned)

No trained checkpoint exists at this release. Base is Qwen/Qwen2.5-Coder-3B-Instruct (Qwen Research license).
Training planned: authorized response imitation of DeepSeek V4.1 Flash plus original examples, NF4 QLoRA and assistant-only supervised loss. The exact teacher model, provider authorization, and training provenance must be verified before a release. No teacher responses or weights are present.

Intended use: local software assistance and frontend development; human review is required. Tool output must be treated as untrusted and tools require client-side authorization and isolation. Not intended for unattended production security-critical changes.

Evaluation planned: held-out compilation, tests, tool schema correctness, recovery from tool errors, accessibility and frontend review, and same-hardware performance against base. The included fixture tests verify code contracts only. Report actual training hyperparameters, dataset counts, loss, quality, throughput and peak resources before versioning a checkpoint.
