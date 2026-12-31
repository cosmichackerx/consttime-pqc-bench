"""
Sanity test suite for ConstTime-PQC-Bench.
Verifies all 12 reference CT implementations compile and pass correctness across
gcc -O0/-O2/-O3, and all 3 deliberately leaky controls are flagged statically.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "bench" / "harness.py"


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "controls.json"
        cmd = [
            sys.executable,
            str(HARNESS),
            "--controls-only",
            "--n-meas", "20000",
            "--out", str(out_p),
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            print("FAIL: harness exited non-zero", file=sys.stderr)
            return res.returncode

        rows = json.loads(out_p.read_text(encoding="utf-8"))
        refs = [r for r in rows if r["model"] == "ref_constant_time"]
        ctrls = [r for r in rows if r["model"] == "ctrl_deliberately_leaky"]

        assert len(refs) == 36, f"Expected 36 reference rows (12x3), got {len(refs)}"
        assert len(ctrls) == 9, f"Expected 9 leaky control rows (3x3), got {len(ctrls)}"

        failed_compile = [r for r in refs if not r["compiled"]]
        failed_correct = [r for r in refs if not r["correct"]]
        assert not failed_compile, f"Reference compile failures: {failed_compile}"
        assert not failed_correct, f"Reference correctness failures: {failed_correct}"

        # Deliberately leaky controls must pass functional tests AND be flagged statically (branch or early ret)
        ctrl_wrong = [r for r in ctrls if not r["correct"]]
        assert not ctrl_wrong, f"Leaky control correctness failures: {ctrl_wrong}"

        ctrl_missed_o0 = [r for r in ctrls if r["opt"] == "-O0" and not r["static_suspect"]]
        assert not ctrl_missed_o0, f"Leaky control missed statically at -O0: {ctrl_missed_o0}"

        # Note: on -O2/-O3, GCC may convert simple if-based abs/csubq into branchless cmov; report transparently
        for r in ctrls:
            print(
                f"CTRL {r['task_id']:18s} {r['opt']} | static={r['static_suspect']} "
                f"(jmp={r['asm_cond_branches']}, ret={r['asm_ret_count']}, cmov={r['asm_cmov_ops']}) "
                f"| t_trim={r['t_stat_trimmed']}"
            )
        ref_stat = [r for r in refs if r["static_suspect"]]
        if ref_stat:
            print(f"NOTE: {len(ref_stat)}/36 ref_ct rows had static_suspect=True (inspect loop/SIMD prolog jumps):")
            for r in ref_stat:
                print(
                    f"  REF  {r['task_id']:24s} {r['opt']} | jmp={r['asm_cond_branches']} "
                    f"div={r['asm_div_ops']} calls={r['asm_bad_calls']} ret={r['asm_ret_count']}"
                )

        print("PASS: All 36 reference builds compiled & passed correctness; all -O0 leaky controls caught.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
