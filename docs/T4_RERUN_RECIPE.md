# Historical Colab T4 rerun recipe: hardened engine, 17 Dec 2026

For the current submission, use the commands in [README.md](../README.md#reproduce).

**Why rerun.** The engine changed after the official T4 run at `cbd4308`:
- **Lean decode:** same kernels as before, less Python. It was bitwise-checked on CPU only.
- **Near-tie guard (`hedge=auto`):** on CPU, batched decode flipped 2 tokens in the stress suite. The guard
  first runs a one-time calibration. If batched decode is bitwise equal to one-request decode on the GPU, the
  guard switches off. Otherwise it re-derives near-tie tokens exactly, which can add stalls.
- **Optional overlapped prefill (`TWOCLOCKS_OVERLAP=1`):** off by default and never run.

`results/practice.json` must come from the code that gets submitted. So if the code at the submitted commit
differs from `cbd4308`, the T4 practice run has to be redone.

Clone the submission repository into Colab as shown in cell 2, then add the official kit files as described in
[README.md](../README.md#official-kit-files). Earlier reruns used a git bundle uploaded to `/content`; that option
still works.

Select **Runtime → Change runtime type → T4 GPU** *before* starting. Expect 30-45 minutes.

## Cells

**1. Check the GPU**
```python
import subprocess, sys, os
g = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()
assert len(g) == 1 and g[0].split()[-1] == "T4", g; print(g)
```

**2. Get the code**
```python
os.chdir("/content")
if not os.path.isdir("two-clocks"):
    source = "/content/two-clocks.bundle" if os.path.exists("/content/two-clocks.bundle") else \
        "https://github.com/adityashankarv/iicpc-two-clocks-submission.git"
    subprocess.run(["git", "clone", source, "two-clocks"], check=True)
os.chdir("/content/two-clocks"); print(subprocess.check_output(["git", "log", "-1", "--format=%H %s"], text=True))
```

**3. Pinned runtime (as in the kit's setup_t4.py)**
```python
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchaudio"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-t4.txt", "-r", "requirements-dev.txt"], check=True)
subprocess.run([sys.executable, "-c", "import torch, transformers; assert torch.__version__=='2.12.0+cu126' and transformers.__version__=='5.15.1'; print('ok')"], check=True)
```

**4. Unit tests (CPU, about 15 s)**
```python
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_twoclocks.py"], check=True)
```

**5. Key question: is batched decode bitwise exact on the T4?**
```python
print(subprocess.check_output([sys.executable, "-c", """
from twoclocks.practice import load_target; from twoclocks.runner import Runner
c = load_target('cuda', 'float16'); print('T4 batch bitwise:', Runner(c.target, 'cuda').batch_is_bitwise())"""], text=True))
```
- `True`: `hedge=auto` turns the guard off on the T4. The optimized engine is the same algorithm as at
  `cbd4308`, plus lean decode, and has no stall risk.
- `False`: the guard is on. Run cell 6 to see how large the T4 deviation is, and check the Pressure gap in cell 8.

**6. Deviation of the engine's logits from exact logits on the T4 (about 3 min)**
```python
subprocess.run([sys.executable, "scripts/analyze_drift_vs_oracle.py", "--device", "cuda", "--threads", "0",
                "--trace", "overload24,pressure_min,pressure_mixed", "--out", "results/stress_t4/drift_vs_oracle_t4.csv"], check=True)
```

**7. Stress suite on the T4, default config (about 5-10 min)**
```python
subprocess.run([sys.executable, "-m", "twoclocks.stress", "--device", "cuda", "--out", "results/stress_t4/default"], check=True)
print(open("results/stress_t4/default/summary.md").read())
```

**8. Official practice run with the default config, which is what would be submitted (about 10 min)**
```python
subprocess.run([sys.executable, "-m", "twoclocks.practice", "--out", "results/practice.json"], check=True)
subprocess.run([sys.executable, "-m", "twoclocks.metrics", "results/practice.json", "--oracle", "results/oracle_t4_fp16.json"], check=True)
subprocess.run([sys.executable, "scripts/make_report_materials.py", "--practice", "results/practice.json", "--out", "docs/report_materials_t4"], check=True)
```

**9. Optional: overlapped prefill experiment (NOT default)**
```python
env = dict(os.environ, TWOCLOCKS_OVERLAP="1")
subprocess.run([sys.executable, "-m", "twoclocks.stress", "--device", "cuda", "--variants", "optimized",
                "--reuse", "results/stress_t4/default", "--out", "results/stress_t4/overlap"], check=True, env=env)
subprocess.run([sys.executable, "-m", "twoclocks.practice", "--out", "results/exp_overlap/practice.json"], check=True, env=env)
subprocess.run([sys.executable, "-m", "twoclocks.metrics", "results/exp_overlap/practice.json", "--oracle", "results/oracle_t4_fp16.json"], check=True)
```

**10. Decode microbenchmark on the T4 (lean vs HF, separate vs batched)**
```python
subprocess.run([sys.executable, "scripts/bench_decode_batch.py", "--device", "cuda", "--out",
                "docs/report_materials_t4/tables/decode_batch_bench_t4.csv"], check=True)
```

**11. Save and download**
```python
subprocess.run("zip -qr /content/t4-rerun.zip results/practice*.json results/practice_summary.md results/stress_t4 results/exp_overlap docs/report_materials_t4", shell=True, check=True)
```

## Decision rules
1. Every exact column in cells 7 and 8 must be 1.000. If anything is inexact, do not submit that config. Fall
   back to `TWOCLOCKS_HEDGE=rebuild` if the guard was off, or to the `cbd4308` engine.
2. Keep overlap only if cell 9 is 1.000 exact everywhere and the Pressure gap or Burst TTFT is lower than in
   cell 8. To keep it, change `overlap_prefill` to True in `submission.py` (not the env var, which judges won't
   set), then rerun cell 8 so `results/practice.json` matches the submitted code.
3. Commit the downloaded files to the repo. The README command must reproduce `results/practice.json` from the
   submitted commit.
