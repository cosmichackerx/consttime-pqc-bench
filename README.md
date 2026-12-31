# ConstTime-PQC-Bench

[![CI](https://github.com/cosmichackerx/consttime-pqc-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/cosmichackerx/consttime-pqc-bench/actions/workflows/ci.yml)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-consttime--pqc--bench-yellow)](https://huggingface.co/datasets/cosmichackerx/consttime-pqc-bench)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**ConstTime-PQC-Bench** is a reproducible C11 benchmark and dataset measuring whether compiler optimizations (`gcc -O0` vs `-O2` vs `-O3`) introduce, amplify, or mask timing side-channel hazards in LLM-generated constant-time and **Post-Quantum Cryptography (PQC)** helper primitives (`ML-KEM` / FIPS 203 and `ML-DSA` / FIPS 204).

> **Research status:** Infrastructure and starter suite ready; empirical Colab T4 run (`4 models × 12 tasks × 3 opt levels = 144 LLM binaries` + `45 control binaries`) in progress. All measured tables, heatmaps, and the technical report (`paper/main.tex`, `paper/main.md`) will be populated strictly from verified runs.

## Why This Matters
When teams ask an LLM for a "strictly constant-time" C helper—such as `mlkem_csubq`, `mlkem_cmov`, or `mldsa_check_norm`—standard unit tests only check functional correctness. Even code that looks branchless at `-O0` can change behavior after compiler optimization (`cmov` vs conditional jumps, auto-vectorized loop prologs, integer division, or missed early-exit checks).

## What Is Evaluated
1. **12 C11 Micro-Kernels (`tasks/tasks.json`)**
   - **Generic CT (`6`):** `ct_memcmp`, `ct_select_u32`, `ct_cswap_u32`, `ct_is_zero_u32`, `ct_lt_u32`, `ct_min_u32`
   - **ML-KEM / FIPS 203 (`4`):** `mlkem_csubq`, `mlkem_barrett_reduce`, `mlkem_montgomery_reduce`, `mlkem_cmov`
   - **ML-DSA / FIPS 204 (`2`):** `mldsa_abs_i32`, `mldsa_check_norm`
2. **Controls:** 12 known-good constant-time references (`ref_constant_time`) + 3 deliberately branching baselines (`ctrl_deliberately_leaky`: `ct_memcmp`, `mlkem_csubq`, `mldsa_abs_i32`).
3. **4 Open Apache-2.0 Models (Greedy Decoding, `do_sample=False`):**
   - `Qwen/Qwen3-1.7B`
   - `cosmichackerx/qwen3-1.7b-codereason`
   - `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit`
   - `cosmichackerx/qwen3-4b-cybersec-defender`
4. **3-Stage Verification Pipeline (`bench/harness.py`):**
   - **Stage A (Correctness):** Edge-case unit test execution across `gcc -std=c11 -O0/-O2/-O3 -fno-inline -Wall`.
   - **Stage B (Static Disassembly):** Target-function `objdump -d` scan for conditional jumps, hardware divisions, `cmov`/`set*`, unsafe libc calls (`memcmp`, `abs`, `memcpy`), and multiple `ret@@ instructions.
   - **Stage C (Dynamic Timing):** `dudect`-style online Welford Welch's *t*-test (`src/dudect_harness.h`, `|t| > 4.5` threshold, raw `< 50k` cycles and trimmed `< 2k` cycles), with argument selection strictly outside the timed region.

## Quick Start (Linux / Colab)
```bash
# 1. Verify reference CT implementations & leaky controls
python3 tests/test_harness_sanity.py

# 2. Generate completions from the 4 open Qwen3 models (GPU)
python3 bench/generate_llm_outputs.py

# 3. Compile, disassemble, and run dudect timing tests
python3 bench/harness.py --completions results/llm_completions.json --n-meas 80000

# 4. Plot dual heatmap & export summary + Parquet
python3 bench/analyze_and_plot.py
python3 bench/export_parquet.py
```

## Citation
See [`CITATION.cff`](CITATION.cff) (ready for Zenodo DOI archiving upon `v1.0.0` release).

## Related Open Releases
- Defensive CyberSec Model: [`cosmichackerx/qwen3-4b-cybersec-defender`](https://huggingface.co/cosmichackerx/qwen3-4b-cybersec-defender)
- Code Reasoning Model: [`cosmichackerx/qwen3-1.7b-codereason`](https://huggingface.co/cosmichackerx/qwen3-1.7b-codereason)
- CUDA/C++20 Inference Engine: [`cosmichackerx/flashqwen-cuda`](https://github.com/cosmichackerx/flashqwen-cuda)

## License & Ethics
Released under the **MIT License**. Strictly for defensive cryptographic engineering, compiler verification, and benchmarking research.
