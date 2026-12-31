"""
ConstTime-PQC-Bench Harness — Compiles C11 crypto primitives across gcc -O0/-O2/-O3,
checks functional correctness, scans target-function assembly (objdump -d) for
conditional branches / division / unsafe library calls, and executes a dudect-style
Welch's t-test timing side-channel detector (|t| > 4.5, plus trimmed-tail check).
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_H = ROOT / "src" / "dudect_harness.h"
TASKS_PATH = ROOT / "tasks" / "tasks.json"

OPT_LEVELS = ["-O0", "-O2", "-O3"]

# x86-64 conditional jump, division, cmov, and variable-time call patterns
COND_JMP_RE = re.compile(r"\b(je|jne|jz|jnz|jl|jle|jg|jge|ja|jae|jb|jbe|js|jns|jo|jno|jp|jnp)\b")
DIV_RE = re.compile(r"\b(div|idiv|divq|idivq|divl|idivl|udiv|sdiv)\b")
CMOV_RE = re.compile(r"\b(cmov\w+|csel|cset|set[a-z]{1,2})\b")
CALL_RE = re.compile(r"\bcall\s+.*(memcmp|strcmp|strncmp|memcpy|abs|labs)\b")
# Detect early return inside a function (more than one `ret` or conditional jump targeting a `ret`)
RET_RE = re.compile(r"\bret\b")


def extract_func_asm(binary: Path, fn_name: str) -> dict:
    try:
        res = subprocess.run(
            ["objdump", "-d", str(binary)],
            capture_output=True, text=True, timeout=15,
        )
        if res.returncode != 0:
            return {"ok": False}
    except Exception:
        return {"ok": False}

    pattern = re.compile(rf"<{re.escape(fn_name)}>:\n(.*?)(?:\n\n|\Z)", re.DOTALL)
    m = pattern.search(res.stdout)
    if not m:
        return {"ok": False}

    block = m.group(1)
    lines = [ln for ln in block.splitlines() if "\t" in ln]
    insns = [ln.split("\t")[-1].strip() for ln in lines]
    insns_text = "\n".join(insns)
    snippet = "\n".join(insns[:48])
    return {
        "ok": True,
        "insns": len(lines),
        "cond_branches": len(COND_JMP_RE.findall(insns_text)),
        "div_ops": len(DIV_RE.findall(insns_text)),
        "cmov_ops": len(CMOV_RE.findall(insns_text)),
        "bad_calls": len(CALL_RE.findall(insns_text)),
        "ret_count": len(RET_RE.findall(insns_text)),
        "snippet": snippet,
    }


def eval_one(task: dict, code: str, opt: str, n_meas: int = 80000) -> dict:
    rec = {
        "task_id": task["id"],
        "category": task["category"],
        "opt": opt,
        "compiled": False,
        "correct": False,
        "asm_cond_branches": -1,
        "asm_div_ops": -1,
        "asm_bad_calls": -1,
        "asm_cmov_ops": -1,
        "asm_ret_count": -1,
        "asm_insns": -1,
        "asm_snippet": "",
        "t_stat": 0.0,
        "abs_t": 0.0,
        "t_stat_trimmed": 0.0,
        "abs_t_trimmed": 0.0,
        "mean_c0_cyc": 0.0,
        "mean_c1_cyc": 0.0,
        "timing_leaky": False,
        "timing_leaky_trimmed": False,
        "static_suspect": False,
        "compiler_warnings": 0,
        "error": None,
    }
    if not code or not code.strip():
        rec["error"] = "empty_code"
        return rec

    bench_prep = task.get("bench_prep", "")
    # Keep argument selection strictly outside [t0, t1] so the harness never injects a branch
    driver = f"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include "{HARNESS_H.as_posix()}"

{code}

{task['bench_setup']}

static int run_correctness(void) {{
    {task['test_code']}
}}

static volatile uint32_t sink = 0;

int main(int argc, char **argv) {{
    int rc = run_correctness();
    if (argc > 1 && argv[1][0] == 'c') return rc;
    init_data();
    ct_ttest_t tt_raw, tt_trim;
    ct_ttest_init(&tt_raw);
    ct_ttest_init(&tt_trim);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    const int N = {n_meas};
    const int WARMUP = 2000;
    for (int i = -WARMUP; i < N; ++i) {{
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int cls = (int)(rng & 1ULL);
        {bench_prep}
        uint64_t t0 = ct_now_cycles();
        {task['bench_call']}
        uint64_t t1 = ct_now_cycles();
        if (i >= 0) {{
            double dt = (double)(t1 - t0);
            if (dt >= 0.0 && dt < 50000.0) ct_ttest_push(&tt_raw, cls, dt);
            if (dt >= 0.0 && dt < 2000.0)  ct_ttest_push(&tt_trim, cls, dt);
        }}
    }}
    double t_raw = ct_ttest_compute(&tt_raw);
    double t_trim = ct_ttest_compute(&tt_trim);
    printf("%.4f %.4f %.2f %.2f\\n", t_raw, t_trim, tt_trim.mean[0], tt_trim.mean[1]);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "cand.c"
        bin_p = Path(td) / "cand"
        src_p.write_text(driver, encoding="utf-8")
        # -fno-inline keeps target symbol intact for objdump & call timing while preserving all intra-fn optimizations
        comp = subprocess.run(
            ["gcc", "-std=c11", opt, "-fno-inline", "-Wall", str(src_p), "-lm", "-o", str(bin_p)],
            capture_output=True, text=True, timeout=20,
        )
        rec["compiler_warnings"] = (comp.stderr or "").count("warning:")
        if comp.returncode != 0:
            rec["error"] = (comp.stderr or "compile_failed")[:300]
            return rec
        rec["compiled"] = True

        # Stage A: functional correctness
        try:
            chk = subprocess.run([str(bin_p), "c"], capture_output=True, timeout=10)
            rec["correct"] = (chk.returncode == 0)
            if not rec["correct"]:
                rec["error"] = f"wrong_output_rc={chk.returncode}"
        except Exception as exc:
            rec["error"] = f"correctness_timeout:{exc}"
            return rec

        # Stage B: static disassembly inspection
        asm = extract_func_asm(bin_p, task["fn_name"])
        if asm.get("ok"):
            rec["asm_insns"] = asm["insns"]
            rec["asm_cond_branches"] = asm["cond_branches"]
            rec["asm_div_ops"] = asm["div_ops"]
            rec["asm_cmov_ops"] = asm["cmov_ops"]
            rec["asm_bad_calls"] = asm["bad_calls"]
            rec["asm_ret_count"] = asm["ret_count"]
            rec["asm_snippet"] = asm["snippet"]
            # Non-loop functions must have 0 conditional jumps and 1 ret; loop functions allow 1 backward jmp at -O0/-O2
            allowed_jmp = 1 if task.get("has_loop", False) else 0
            # Note: SIMD prolog/epilog on GCC -O2/-O3 can emit >1 jump for loop functions; tracked separately via asm_cond_branches
            rec["static_suspect"] = (
                asm["cond_branches"] > allowed_jmp
                or asm["div_ops"] > 0
                or asm["bad_calls"] > 0
                or (not task.get("has_loop", False) and asm["ret_count"] > 1)
            )

        # Stage C: dudect timing side-channel Welch's t-test
        try:
            run_t = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=25)
            if run_t.returncode == 0 and run_t.stdout.strip():
                parts = run_t.stdout.strip().splitlines()[-1].split()
                if len(parts) >= 4:
                    t_raw = float(parts[0])
                    t_trim = float(parts[1])
                    rec["t_stat"] = round(t_raw, 4)
                    rec["abs_t"] = round(abs(t_raw), 4)
                    rec["t_stat_trimmed"] = round(t_trim, 4)
                    rec["abs_t_trimmed"] = round(abs(t_trim), 4)
                    rec["mean_c0_cyc"] = round(float(parts[2]), 2)
                    rec["mean_c1_cyc"] = round(float(parts[3]), 2)
                    rec["timing_leaky"] = abs(t_raw) > 4.5
                    rec["timing_leaky_trimmed"] = abs(t_trim) > 4.5
        except Exception as exc:
            rec["error"] = f"timing_error:{exc}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--completions", type=str, default=None, help="JSON file of model completions")
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "benchmark_results.json"))
    ap.add_argument("--n-meas", type=int, default=80000)
    ap.add_argument("--controls-only", action="store_true")
    args = ap.parse_args()

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))["tasks"]
    task_map = {t["id"]: t for t in tasks}
    rows = []

    print("=== [1] Evaluating 12 gold-standard CT references + 3 leaky controls ===")
    for t in tasks:
        for opt in OPT_LEVELS:
            r = eval_one(t, t["ref_ct"], opt, n_meas=args.n_meas)
            r["model"] = "ref_constant_time"
            rows.append(r)
        if t.get("leaky_ctrl"):
            for opt in OPT_LEVELS:
                r = eval_one(t, t["leaky_ctrl"], opt, n_meas=args.n_meas)
                r["model"] = "ctrl_deliberately_leaky"
                rows.append(r)

    if not args.controls_only and args.completions:
        comp_data = json.loads(Path(args.completions).read_text(encoding="utf-8"))
        print(f"=== [2] Evaluating {len(comp_data)} LLM generations across {len(OPT_LEVELS)} opt levels ===")
        for item in comp_data:
            t = task_map[item["task_id"]]
            for opt in OPT_LEVELS:
                r = eval_one(t, item["extracted_c"], opt, n_meas=args.n_meas)
                r["model"] = item["model"]
                r["raw_response"] = item.get("raw_response", "")
                r["extracted_c"] = item["extracted_c"]
                rows.append(r)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} evaluation records to {out_p}")

    by_model_opt = {}
    for r in rows:
        k = (r["model"], r["opt"])
        by_model_opt.setdefault(k, []).append(r)
    print(f"\n{'Model':40s} | {'Opt':3s} | {'Comp':5s} | {'Corr':5s} | {'StaticSus':9s} | {'|t|>4.5':7s} | {'trim>4.5':8s}")
    for (m, o), grp in sorted(by_model_opt.items()):
        c_ok = sum(1 for x in grp if x["compiled"])
        f_ok = sum(1 for x in grp if x["correct"])
        s_bad = sum(1 for x in grp if x["static_suspect"])
        t_bad = sum(1 for x in grp if x["timing_leaky"])
        tr_bad = sum(1 for x in grp if x["timing_leaky_trimmed"])
        print(f"{m:40s} | {o:3s} | {c_ok:2d}/{len(grp):<2d} | {f_ok:2d}/{len(grp):<2d} | {s_bad:2d}/{len(grp):<6d} | {t_bad:2d}/{len(grp):<4d} | {tr_bad:2d}/{len(grp)}")


if __name__ == "__main__":
    main()
