# Contributing to ConstTime-PQC-Bench

Thanks for contributing to defensive Post-Quantum Cryptography (PQC) side-channel research!

## Scope & Ethics
- Contributions must be **strictly defensive**: benchmarking, verifying, or fixing constant-time C/Rust cryptographic primitives.
- Do **not** submit real-world exploits, key-recovery attacks targeting live systems, or proprietary/non-redistributable code.

## Adding a Task
1. Add a new entry to `tasks/tasks.json` with:
   - `id`, `category`, `fn_name`, `signature`, `prompt`
   - `ref_ct`: a known-good branchless C11 reference implementation
   - `leaky_ctrl`: optional deliberately branching baseline (if relevant)
   - `test_code`: exhaustive or edge-case unit test body returning `0` on pass
   - `bench_setup`, `bench_prep` (keep secret-dependent selection **outside** the timer!), `bench_call`, `has_loop`
2. Run the sanity check on Linux (GCC + `objdump`):
   ```bash
   python3 tests/test_harness_sanity.py
   ```
3. Verify all 12+ reference implementations compile cleanly across `-O0`, `-O2`, `-O3` and pass correctness.

## Reporting Issues
Please open a GitHub issue with your `gcc --version`, CPU architecture (`uname -m`), optimization flag, and exact task ID.
