"""
Exports results/benchmark_results.json into a clean Hugging Face Parquet dataset
(results/consttime_pqc_bench.parquet) with no raw tokens or local paths.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "benchmark_results.json"
OUT_PARQUET = ROOT / "results" / "consttime_pqc_bench.parquet"


def main() -> None:
    rows = json.loads(RES_PATH.read_text(encoding="utf-8"))
    keep_cols = [
        "model",
        "task_id",
        "category",
        "opt",
        "compiled",
        "correct",
        "asm_insns",
        "asm_cond_branches",
        "asm_div_ops",
        "asm_cmov_ops",
        "asm_bad_calls",
        "asm_ret_count",
        "static_suspect",
        "t_stat",
        "abs_t",
        "t_stat_trimmed",
        "abs_t_trimmed",
        "mean_c0_cyc",
        "mean_c1_cyc",
        "timing_leaky",
        "timing_leaky_trimmed",
        "compiler_warnings",
        "error",
        "extracted_c",
        "raw_response",
        "asm_snippet",
    ]
    cleaned = []
    for r in rows:
        item = {c: r.get(c, "" if c in ("extracted_c", "raw_response", "asm_snippet", "error") else None) for c in keep_cols}
        item["error"] = "" if item["error"] is None else str(item["error"])
        cleaned.append(item)
    df = pd.DataFrame(cleaned)
    df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved {len(df)} rows x {len(df.columns)} cols to {OUT_PARQUET} ({OUT_PARQUET.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
