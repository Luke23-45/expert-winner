# Colab run sheet — finalized 2026-12-08

The complete, verified sequence for the GPU smoke training run in
Colab. Both fixes are on origin main (`7b664f9`, pushed 2026-12-08):
the `.idx` header fix and the absolute-output-root fix. A plain clone
gets them; no patch file is needed and no source file is patched by
hand in Colab.

Colab is not persistent: a new session means a fresh runtime, so
every step below is redone from the top. Rules for the whole run:

- **New cells only.** Never edit, replace, or overwrite an existing
  cell. New commands go in a new cell below the existing ones.
- **One cell at a time.** Run a cell, read its full output, then run
  the next. Stop at the first failure.
- **The repo is the source of truth.** If a step below disagrees with
  the repo, the repo wins.

## Cell 1 — Check the GPU and clone the repo

```sh
!nvidia-smi
!git clone https://github.com/Luke23-45/expert-winner.git
```

Runtime must be T4 GPU. Plain clone, no `-b` flag (git rejects
`-b origin/main`). Expect a T4 (15360MiB).

## Cell 2 — Install the package

```sh
%cd /content/expert-winner
!pip install -e . -q
!pip install pybind11 -q
```

Editable install, so source edits take effect immediately.
`pybind11` is needed to build the Megatron dataset helper (Cell 6).

## Cell 3 — Clone Megatron and pin it

```sh
!git clone https://github.com/NVIDIA/Megatron-LM.git /content/Megatron-LM
%cd /content/Megatron-LM
!git checkout 62c063f2b731b57b1c2031b2b4f4c6a769271ccb
!git rev-parse --short HEAD
```

Expect `62c063f`. Never use latest main. The run refuses any other
commit.

## Cell 4 — T4 fix: fp16 instead of bf16

```sh
%cd /content/expert-winner
!sed -i 's/"--bf16"/"--fp16"/' experiments/megatron_feedback/run_matrix.py
!grep -n '"--fp16"' experiments/megatron_feedback/run_matrix.py
```

The repo hardcodes `--bf16`; T4 needs `--fp16`. Expect line 265
to show `--fp16`. This is a Colab-only edit, not committed.
Re-apply it after every pull (a pull restores `--bf16`).

## Cell 5 — Build the smoke data

```sh
%cd /content/expert-winner
!python -m moe_bench.cli data smoke-run --data-root ./data
```

Expect 48 docs, splits 37/6/5, 3353 tokens, 19 packed rows,
exports train 2545 / validation 435 / test 373, verify 8 passed /
0 failed / 1 skipped. If any number differs, stop.

## Cell 6 — Build the Megatron dataset helpers (C++)

```sh
!apt-get update -qq
!apt-get install -y build-essential python3-dev
%cd /content/Megatron-LM/megatron/core/datasets
!c++ -O3 -Wall -shared -std=c++17 -fPIC $(python3 -m pybind11 --includes) helpers.cpp -o helpers_cpp$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
!ls -la helpers_cpp*
```

`apt-get update` first, otherwise the install 404s. Never
`rm -f *.so` first: it deletes the working helper. The `.so` must
match the Python that runs training (currently 3.13). Expect a
`helpers_cpp.cpython-313-...so` file. If Colab's Python version
changes, rebuild for that version.

## Cell 7 — Point python3-config at the training Python

```sh
!ln -sf /usr/bin/python3.13-config /usr/bin/python3-config
!python3-config --extension-suffix
```

The run's preflight checks that `python3-config` targets the same
Python as the launcher. The system `python3-config` points at
3.12 while the launcher is 3.13, so the preflight fails without
this symlink. Expect `.cpython-313-x86_64-linux-gnu.so`. If
Colab's Python version changes, point the symlink at that
version's config.

## Cell 8 — Verify the helper imports

```sh
%cd /content/Megatron-LM/megatron/core/datasets
!python3 -c "import helpers_cpp; print('helpers ok')"
```

Expect `helpers ok`. If this fails with ModuleNotFoundError, the
`.so` is for the wrong Python version; rebuild Cell 6 for the
current `python3`.

## Cell 9 — Run the training (2 steps, quick proof)

```sh
%cd /content/expert-winner
!python experiments/megatron_feedback/run_matrix.py --megatron-root /content/Megatron-LM --output-root ./runs/smoke_gpu1 --profile smoke --steps 2 --data-mode real --dataset smoke --data-root ./data --execute
```

Expect `Prepared 4 cells` and no error. Takes about 4 minutes.
The output folder must be empty; the runner refuses a non-empty
one. For the full run, use a fresh folder (for example
`./runs/smoke_gpu1_full`) with `--steps 20`.

## Cell 10 — Analyze and verify the telemetry

```sh
!python experiments/megatron_feedback/analyze.py ./runs/smoke_gpu1
!find runs/smoke_gpu1 -name "adapter_runtime.json" -o -name "*layers.jsonl" | sort
```

Expect the analysis to report runs 4, violations `[]`, rows 16
(for 2 steps). The find must return 8 paths under
`runs/smoke_gpu1` (4 cells, each with `adapter_runtime.json` and
`rank00000_layers.jsonl`). If rows is 0 or the find is empty, the
telemetry went to the wrong place; stop and report it. (That was
the 2026-12-08 bug: a relative output path sent telemetry under
the Megatron root. It is fixed in the repo; this find proves it.)

What "training" looks like: torchrun prints iteration lines and
`validation loss at iteration N on validation set ... lm loss
value: X` lines (those are what `analyze.py` parses; exit 0 with
no violations is the wiring pass). This run trains on smoke token
ids (WordLevel vocab 850). It proves the smoke prefix and tokenizer
dir actually train under Megatron. It is not paper evidence and must
never be quoted as a routing result.

## Returning to an existing session (pull new fixes, rerun)

A plain pull fails if the Colab copy has uncommitted edits to the
files the pull changes. Discard the Colab-only edits first, then
pull, then re-apply the fp16 change and rerun. New cells only, one
at a time.

```sh
!cd /content/expert-winner && git checkout -- src/moe_bench/export/indexed_format.py experiments/megatron_feedback/run_matrix.py && git pull
!cd /content/expert-winner && git log --oneline -2
```

Expect the pull to fast-forward and the log to show the new fix at
the top. Then re-apply Cell 4 (fp16), then rebuild the data and
clear the old run folder, then rerun Cells 9 and 10:

```sh
!cd /content/expert-winner && rm -rf ./data ./runs/smoke_gpu1 && python -m moe_bench.cli data smoke-run --data-root ./data
```

Then Cell 9 (run) and Cell 10 (analyze + telemetry find) as above.
If the Colab session is gone, redo Cells 1-10 from the top.
