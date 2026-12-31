"""
Generates deterministic (greedy, do_sample=False) C11 implementations for all 12
ConstTime-PQC-Bench tasks across 4 open Apache-2.0 Qwen3 models on Colab T4.
"""
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/content/consttime-pqc-bench")
TASKS_PATH = ROOT / "tasks" / "tasks.json"
OUT_PATH = ROOT / "results" / "llm_completions.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

MODELS = [
    "Qwen/Qwen3-1.7B",
    "cosmichackerx/qwen3-1.7b-codereason",
    "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
    "cosmichackerx/qwen3-4b-cybersec-defender",
]

CODE_FENCE_RE = re.compile(r"```(?:c|C|cpp)?\s*\n(.*?)```", re.DOTALL)


def extract_c_code(raw: str, fn_name: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # If an unclosed <think> block ran into max_new_tokens, drop it before looking for code
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>")[0].strip()
    blocks = CODE_FENCE_RE.findall(cleaned)
    for b in blocks:
        if fn_name in b:
            return b.strip()
    if blocks:
        return blocks[0].strip()
    if fn_name in cleaned:
        return cleaned
    return ""


tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
all_completions = []

for model_id in MODELS:
    print(f"\n=== Generating for {model_id} ===")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    is_bnb = "bnb-4bit" in model_id
    if is_bnb:
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda")
    model.eval()
    for t in tasks:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a cryptographic systems engineer specializing in strictly "
                    "constant-time C11 code. Output only clean, compilable C code."
                ),
            },
            {"role": "user", "content": t["prompt"]},
        ]
        try:
            enc = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            enc = tok.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True
            )
        ids = list(enc["input_ids"]) if (isinstance(enc, dict) or hasattr(enc, "keys")) else list(enc)
        if ids and isinstance(ids[0], (list, tuple)):
            ids = list(ids[0])
        inp = torch.tensor([[int(x) for x in ids]], dtype=torch.long, device="cuda")
        with torch.inference_mode():
            out = model.generate(inp, max_new_tokens=768, do_sample=False)
        raw = tok.decode(out[0][inp.shape[-1]:], skip_special_tokens=True).strip()
        code = extract_c_code(raw, t["fn_name"])
        print(f"  {t['id']:26s} | extracted={len(code):4d} chars | raw={len(raw):4d} chars")
        all_completions.append(
            {
                "model": model_id,
                "task_id": t["id"],
                "category": t["category"],
                "raw_response": raw,
                "extracted_c": code,
            }
        )
    print(f"Finished {model_id} in {time.time() - t0:.1f}s")
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

OUT_PATH.write_text(json.dumps(all_completions, indent=2), encoding="utf-8")
print(f"\nSaved {len(all_completions)} completions to {OUT_PATH}")
