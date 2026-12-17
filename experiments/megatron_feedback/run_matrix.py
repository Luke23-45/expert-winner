"""Launch paired Megatron-Core training cells with the feedback adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import shlex
import subprocess
import sys
import sysconfig
from datetime import datetime, timezone
from pathlib import Path

import yaml

from gpu_autodetect import GPUConfigError, resolve_devices


ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DIR = Path(__file__).resolve().parent
MEGATRON_COMPAT_PATCH = ADAPTER_DIR / "patches" / "megatron-mlp-view-safe-output-bias.patch"
MEGATRON_SDPA_PATCH = ADAPTER_DIR / "patches" / "megatron-sdpa-attention.patch"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--megatron-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--nproc-per-node", type=int, default=None,
                        help="Workers per node. If omitted, auto-detected from visible GPUs.")
    parser.add_argument("--profile", choices=("smoke", "paper"), default="smoke")
    parser.add_argument("--data-mode", choices=("mock", "real"), default="mock")
    parser.add_argument("--dataset", choices=("fineweb", "smoke"), default=None,
                        help="Dataset selection for real-mode runs: fills Megatron "
                        "data/tokenizer arguments from the conventional layout "
                        "(smoke only; fineweb fills nothing). Requires "
                        "--data-mode real; explicit --megatron-arg values win "
                        "over filled defaults.")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Data root for --dataset filling (default: ./data, "
                        "resolved to an absolute path so the torchrun working "
                        "directory cannot redirect it).")
    parser.add_argument("--data-fingerprint", default=None,
                        help="Precomputed dataset/tokenizer manifest digest for the paper profile.")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override training iterations; required for paper profile.")
    parser.add_argument("--execute", action="store_true",
                        help="Actually launch runs. Without this flag, print a manifest only.")
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save a final checkpoint for every run; can require substantial storage.")
    parser.add_argument("--megatron-arg", action="append", default=[],
                        help="One additional Megatron CLI argument. Repeat for each token.")
    parser.add_argument("--torchrun-arg", action="append", default=[],
                        help="One extra torchrun argument, e.g. --rdzv-backend=c10d.")
    parser.add_argument("--device-ids", default=None,
                        help="Optional CUDA_VISIBLE_DEVICES value, e.g. 0,1,2,3. "
                             "If omitted, auto-detected from visible GPUs.")
    return parser.parse_args()


def git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def ensure_megatron_compat_patch(root: Path) -> str:
    """Apply, or verify, the one-line autograd-safe fix for the pinned MLP."""
    # Combined exact diff: MLP compat patch + SDPA attention patch
    # (env-gated MOE_SDPA=1, validated T4 2026-12-15: 27.7s vs 38.3s/iter,
    # validation loss identical). Order matches git diff path order.
    patch_bytes = MEGATRON_SDPA_PATCH.read_bytes() + MEGATRON_COMPAT_PATCH.read_bytes()
    patch_text = patch_bytes.decode("utf-8")
    changed_paths = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    ).splitlines()
    current_diff = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--binary", "--no-ext-diff"],
    )
    expected_status = [" M megatron/core/transformer/dot_product_attention.py",
                       " M megatron/core/transformer/mlp.py"]

    if not changed_paths:
        for patch in (MEGATRON_COMPAT_PATCH, MEGATRON_SDPA_PATCH):
            subprocess.run(["git", "-C", str(root), "apply", "--check", str(patch)], check=True)
            subprocess.run(["git", "-C", str(root), "apply", str(patch)], check=True)
    elif changed_paths != expected_status or current_diff != patch_bytes:
        raise SystemExit(
            "Megatron checkout has local changes beyond the experiment's exact compatibility patch. "
            "Restore it to the pinned commit and rerun; do not hand-edit Megatron files."
        )

    applied_diff = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--binary", "--no-ext-diff"],
    )
    if applied_diff != patch_bytes:
        raise SystemExit(
            "Megatron compatibility patch did not produce the expected diff; "
            "the pinned source or line endings may differ."
        )
    return hashlib.sha256(patch_text.encode("utf-8")).hexdigest()


def runtime_metadata() -> dict:
    info = {"python": sys.version, "platform": platform.platform()}
    try:
        import torch
        info.update({"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                     "cuda_available": torch.cuda.is_available()})
        if torch.cuda.is_available():
            info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        info["torch_probe_error"] = repr(exc)
    try:
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        info["nvidia_smi"] = probe.stdout.strip() if probe.returncode == 0 else None
    except FileNotFoundError:
        info["nvidia_smi"] = None
    return info


def require_cuda(nproc_per_node: int | None, device_ids: str | None) -> tuple[list[int], int]:
    """Validate GPU config, auto-detecting when args are omitted.

    Returns (resolved_device_ids, resolved_nproc).
    Raises SystemExit with a clear message on any misconfiguration.
    """
    try:
        ids, nproc = resolve_devices(device_ids, nproc_per_node)
    except GPUConfigError as exc:
        raise SystemExit(str(exc)) from exc
    return ids, nproc


def megatron_build_env() -> dict[str, str]:
    """Make Megatron's Makefile use this process's Python environment."""
    env = os.environ.copy()
    python_bin_dir = str(Path(sys.executable).resolve().parent)
    env["PATH"] = os.pathsep.join([python_bin_dir, env.get("PATH", "")])
    return env


def preflight_dataset_helper(megatron_root: Path) -> None:
    """Validate and compile the pinned Megatron C++ dataset helper before a run."""
    env = megatron_build_env()
    python3 = shutil.which("python3", path=env["PATH"])
    python3_config = shutil.which("python3-config", path=env["PATH"])
    make = shutil.which("make", path=env["PATH"])
    compiler = shutil.which("g++", path=env["PATH"])
    missing = [name for name, value in (
        ("python3", python3), ("python3-config", python3_config),
        ("make", make), ("g++", compiler),
    ) if value is None]
    if missing:
        raise SystemExit(
            "Megatron's dataset helper needs these build tools: " + ", ".join(missing)
            + ". On Colab, install build-essential and the matching python3-dev package."
        )

    try:
        suffix = subprocess.check_output(
            [python3_config, "--extension-suffix"], text=True, env=env
        ).strip()
        expected_suffix = sysconfig.get_config_var("EXT_SUFFIX")
        if suffix != expected_suffix:
            raise SystemExit(
                "python3-config targets a different Python ABI than the launcher: "
                f"{suffix!r} != {expected_suffix!r}. Install the matching Python development headers."
            )
        includes = subprocess.check_output(
            [sys.executable, "-m", "pybind11", "--includes"],
            text=True, stderr=subprocess.STDOUT, env=env,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            "Megatron's dataset helper prerequisites are incomplete. Install pybind11 into "
            f"{sys.executable} and matching Python development headers. Probe output:\n"
            f"{exc.output}"
        ) from exc
    if not includes:
        raise SystemExit("pybind11 returned no C++ include flags for the active Python environment.")

    dataset_dir = megatron_root / "megatron" / "core" / "datasets"
    built = subprocess.run(
        [make, "-C", str(dataset_dir)], text=True, capture_output=True, env=env, check=False
    )
    if built.returncode != 0:
        raise SystemExit(
            "Megatron's C++ dataset-helper preflight failed before any run directory was created.\n"
            f"{built.stdout}{built.stderr}"
        )
    print("Megatron dataset-helper build preflight passed.")


def cells(protocol: dict, profile: str) -> list[dict]:
    design = protocol["design"]
    if profile == "smoke":
        result = [
            {**cell, "seed": seed, "steps": design["smoke_profile"]["steps"]}
            for seed in design["smoke_profile"]["seeds"]
            for cell in design["smoke_profile"]["cells"]
        ]
    else:
        seeds = design["paper_profile"]["seeds"]
        all_cells = []
        for capacity in design["factors"]["capacity_factor"]:
            for feedback in ("none", "aux_loss", "native_admitted"):
                all_cells.append({"capacity_factor": capacity, "feedback": feedback, "scope": "global"})
            for feedback in ("requested", "admitted"):
                for scope in ("local", "global"):
                    all_cells.append({"capacity_factor": capacity, "feedback": feedback, "scope": scope})
        steps = design["paper_profile"].get("steps")
        result = [
            {**cell, "seed": seed, "steps": steps}
            for seed in seeds for cell in all_cells
        ]
    for cell in result:
        cell["experts"] = design["model"]["experts"]
        cell["top_k"] = design["model"]["top_k"]
        cell["router_score_function"] = design["model"]["router_score_function"]
        profile_model = design["smoke_model"] if profile == "smoke" else design["model"]
        cell["sequence_length"] = profile_model["sequence_length"]
        cell["global_batch_size"] = profile_model["global_batch_size"]
    return result


def cell_id(cell: dict) -> str:
    cap = "off" if cell["capacity_factor"] == "disabled" else f"cf{cell['capacity_factor']}"
    return f"seed{cell['seed']}_{cap}_{cell['feedback']}_{cell['scope']}_s{cell['steps']}"


def run_command(cell: dict, args: argparse.Namespace, out: Path) -> list[str]:
    megatron_root = args.megatron_root.resolve()
    train_script = megatron_root / "pretrain_gpt.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"Expected Megatron entry point at {train_script}")
    model = ({"layers": 2, "hidden": 128, "heads": 4, "sequence": 128,
              "micro_batch": 1, "global_batch": 4}
             if args.profile == "smoke" else
             {"layers": 12, "hidden": 768, "heads": 12, "sequence": 2048,
              "micro_batch": 2, "global_batch": 64})
    eval_interval = max(1, min(100, cell["steps"]))
    command = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={args.nproc_per_node}", *args.torchrun_arg,
        str(train_script),
        "--num-layers", str(model["layers"]), "--hidden-size", str(model["hidden"]),
        "--num-attention-heads", str(model["heads"]),
        "--seq-length", str(model["sequence"]), "--max-position-embeddings", str(model["sequence"]),
        "--micro-batch-size", str(model["micro_batch"]), "--global-batch-size", str(model["global_batch"]),
        "--train-iters", str(cell["steps"]), "--num-experts", "8", "--moe-router-topk", "2",
        "--moe-router-score-function", cell["router_score_function"],
        "--moe-router-load-balancing-type", "aux_loss", "--seed", str(cell["seed"]), "--log-throughput",
        "--log-interval", "10", "--eval-interval", str(eval_interval), "--eval-iters", "10",
        # D0 precision freeze (2026-12-15): T4/SM75 has no BF16 tensor cores,
        # so fp16 is the hardware precision. Megatron's fp16 initial loss
        # scale defaults to 2**32, which overflowed the first 10 pilot
        # iterations (skipped optimizer steps, expert-bias drift, lazy Adam
        # state). 65536 is the starting point; Stage 0 must verify
        # skipped_iters == 0 and tune from there. --disable-bias-linear
        # matches the pilot parameter count (521,614,848); Megatron defaults
        # add_bias_linear=True, which would add 405,504 parameters.
        "--fp16", "--initial-loss-scale", "65536", "--disable-bias-linear",
        "--lr", "3e-4", "--min-lr", "3e-5", "--lr-decay-style", "cosine",
        "--lr-warmup-iters", str(max(1, min(100, cell["steps"] // 10))),
        "--weight-decay", "0.1", "--clip-grad", "1.0", "--deterministic-mode",
        "--moe-token-drop-policy", "probs",
        # Defaults audit (2026-12-15, pinned Megatron 62c063f): transformer_impl
        # defaults to transformer_engine (absent/unsupported on T4), and the
        # legacy store_false flags leave gradient_accumulation_fusion,
        # masked_softmax_fusion, persist_layer_norm, and bias_dropout_fusion
        # ON by default despite dataclass False values. The first two require
        # Apex/CUDA extensions and crash without them. Freeze local impl and
        # all four fusions off in every profile, not only smoke.
        "--transformer-impl", "local",
        "--no-gradient-accumulation-fusion", "--no-masked-softmax-fusion",
        "--no-persist-layer-norm", "--no-bias-dropout-fusion",
        "--no-bias-gelu-fusion",
        # Quality decisions (2026-12-15 triple-check, Krishna: no compromise):
        # fp16 does not auto-enable fp32 grad accumulation (only bf16 does,
        # arguments.py:1122-1134), so 64 micro-batches would sum into an
        # fp16 main_grad buffer. Accumulate in fp32 instead (+0.97 GiB).
        # Attention softmax in fp32: legacy flag defaults False despite
        # dataclass True; SDPA computes softmax statistics in fp32, so fp32
        # here also keeps baseline and SDPA arithmetic aligned.
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
    ]
    if args.profile != "smoke":
        # Explicit protocol freezes: values equal current Megatron defaults
        # (ffn/moe_ffn 3072 via 4*hidden fallback, dropout 0.1/0.1, Adam
        # 0.9/0.999/1e-8, init std 0.02, learned absolute positions,
        # allgather dispatcher). Stating them prevents silent drift if
        # upstream defaults change. lr-decay-iters equals train-iters,
        # matching the lr_decay_iters=None fallback, so the cosine schedule
        # is tied to the declared step budget explicitly.
        command += [
            "--ffn-hidden-size", "3072", "--moe-ffn-hidden-size", "3072",
            "--hidden-dropout", "0.1", "--attention-dropout", "0.1",
            "--init-method-std", "0.02",
            "--position-embedding-type", "learned_absolute",
            "--adam-beta1", "0.9", "--adam-beta2", "0.999", "--adam-eps", "1e-8",
            "--lr-decay-iters", str(cell["steps"]),
            "--moe-token-dispatcher-type", "allgather",
            # D6 boundary handling ON: ~2.94 docs/row packed; without these,
            # tokens attend across documents, positions never reset, and EOD
            # labels train next-document prediction. Local DotProductAttention
            # honors the supplied mask (attn_mask_type unused,
            # dot_product_attention.py:176, mask applied in scale_mask_softmax);
            # the silent-ignore trap is the fused-softmax path, disabled above.
            # SDPA stage must probe with materialized boundary mask.
            # Router gating in fp32: default None runs sigmoid/topk in fp16,
            # increasing near-tie Top-2 flips. Cost is negligible at E=8.
            "--moe-router-dtype", "fp32",
        ]
        if args.data_mode != "mock":
            # Mock mode sets --no-create-attention-mask-in-dataloader, which
            # conflicts with reset-attention-mask. Real packed data only.
            command += ["--reset-position-ids", "--reset-attention-mask",
                        "--eod-mask-loss"]
    if args.save_checkpoints:
        # Long Colab runs must survive preemption: save every 20 steps,
        # not only at the end. Short validation stages leave this off.
        command += ["--save", str(out / "checkpoints"),
                    "--save-interval", str(min(20, cell["steps"]))]
    if args.data_mode == "mock":
        command += ["--mock-data", "--tokenizer-type", "NullTokenizer", "--vocab-size", "32000",
                    "--data-cache-path", str(out / "dataset-cache"), "--split", "99,1,0",
                    "--no-create-attention-mask-in-dataloader"]
    if cell["capacity_factor"] != "disabled":
        command += ["--moe-expert-capacity-factor", str(cell["capacity_factor"])]
    if args.profile == "smoke":
        # The smoke profile must not silently depend on optional Transformer Engine.
        # Expert MLPs receive per_token_scale. The local MLP's fused bias-SwiGLU
        # path only accepts selected activations for that case; disabling the
        # fusion selects Megatron's equivalent eager PyTorch implementation.
        command += ["--swiglu", "--no-bias-swiglu-fusion"]
    if cell["feedback"] in {"requested", "admitted", "native_admitted"}:
        command += ["--moe-router-enable-expert-bias", "--moe-router-bias-update-rate", "0.001"]
        command += ["--moe-aux-loss-coeff", "0.0"]
    elif cell["feedback"] == "aux_loss":
        command += ["--moe-aux-loss-coeff", "0.01"]
    else:
        command += ["--moe-aux-loss-coeff", "0.0"]
    command += args.megatron_arg
    return command


# Conventional smoke layout (see docs/guides/smoke-bench-howto.md): exports written
# by `moe-bench export megatron` with the section 6.1 prefix names, and
# the smoke tokenizer directory built by `moe-bench data seed-smoke`.
# The split fractions match smoke.yaml (80/10/10); Megatron requires
# them to sum to 100.
SMOKE_SPLIT = "80,10,10"


def smoke_dataset_files(data_root: Path) -> dict[str, object]:
    """Conventional smoke file locations under a data root."""
    exports = data_root / "exports"
    tokenizer_dir = data_root / "smoke" / "tokenizer" / "smoke-wordlevel"
    return {
        "data_train": exports / "smoke_train",
        "data_valid": exports / "smoke_validation",
        "data_test": exports / "smoke_test",
        "tokenizer_dir": tokenizer_dir,
        "tokenizer_manifest": tokenizer_dir / "tokenizer_manifest.json",
        "export_manifests": [
            exports / f"smoke_{split}.export_manifest.json"
            for split in ("train", "validation", "test")
        ],
    }


def compute_dataset_fingerprint(manifest_files: list[Path]) -> str:
    """SHA-256 over sorted manifest files (name + NUL + bytes + NUL each).

    The fingerprint is provenance recorded in the run manifest, not a
    verification: it names the exact export/tokenizer manifests the
    run trained on, so a later reader can tell whether the inputs
    moved. Full 64-hex (this is a manifest digest, not a 40-hex
    revision pin).
    """
    digest = hashlib.sha256()
    for path in sorted(manifest_files, key=lambda p: p.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(path.read_bytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def resolve_dataset_megatron_args(
    dataset: str | None, data_root: Path, megatron_arg: list[str]
) -> tuple[list[str], str | None]:
    """Fill Megatron data/tokenizer arguments from a dataset selection.

    Returns (merged megatron_arg, fingerprint-or-None). Only smoke
    fills: fineweb (and no selection) return the explicit args
    unchanged, because fineweb exports have no conventional location.
    Filling is per-flag: an explicitly passed flag keeps the user's
    value and only the remaining defaults are filled. Missing
    conventional files fail closed here, before any paid time is
    spent, naming the expected path.
    """
    if dataset != "smoke":
        return list(megatron_arg), None
    files = smoke_dataset_files(data_root)
    required: list[Path] = []
    for prefix in (files["data_train"], files["data_valid"], files["data_test"]):
        required.append(Path(str(prefix) + ".bin"))
        required.append(Path(str(prefix) + ".idx"))
    required.extend(files["export_manifests"])
    required.append(files["tokenizer_dir"] / "tokenizer.json")
    required.append(files["tokenizer_manifest"])
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Smoke dataset files missing under "
            f"{data_root}: {', '.join(str(p) for p in missing)}. "
            "Build the smoke exports first (docs/guides/smoke-bench-howto.md)."
        )
    explicit = set(megatron_arg)
    # An explicit --data-path is the blended source: adding split
    # paths beside it would break Megatron's one-source rule, so the
    # three path fills are skipped (the split fill still applies to
    # the blended source).
    blended = "--data-path" in explicit
    if "--split" in explicit and not blended:
        # Megatron forbids --split together with per-split paths
        # (BlendedMegatronDatasetConfig: "split and blend_per_split
        # are incompatible"); the smoke splits are fixed when the
        # data is built (80/10/10), not at training time.
        raise SystemExit(
            "--split does not apply to per-split data paths: Megatron "
            "forbids --split together with --train/--valid/--test-data-path. "
            "The smoke splits are fixed when the data is built; drop "
            "--split, or pass --data-path for a blended source instead."
        )
    defaults = [
        # Megatron forbids --data-path together with --valid/--test
        # -data-path (arguments.py: exactly one data source), so the
        # train prefix goes through --train-data-path, not --data-path.
        ("--train-data-path", str(files["data_train"])),
        ("--valid-data-path", str(files["data_valid"])),
        ("--test-data-path", str(files["data_test"])),
        ("--tokenizer-type", "HuggingFaceTokenizer"),
        ("--tokenizer-model", str(files["tokenizer_dir"])),
    ]
    if blended:
        # Only the blended source takes --split; per-split files ARE
        # their splits, so no --split is filled for them.
        defaults.insert(3, ("--split", SMOKE_SPLIT))
    filled: list[str] = []
    path_flags = {"--train-data-path", "--valid-data-path", "--test-data-path"}
    for flag, value in defaults:
        if flag in explicit:
            continue
        if blended and flag in path_flags:
            continue
        filled += [flag, value]
    fingerprint = compute_dataset_fingerprint(
        [*files["export_manifests"], files["tokenizer_manifest"]]
    )
    return filled + list(megatron_arg), fingerprint


def main() -> int:
    args = parse_args()
    if args.steps is not None and args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.profile == "paper" and args.dataset == "smoke":
        raise SystemExit(
            "The paper profile must not run on smoke data: smoke exports are "
            "a wiring check, not paper evidence. Run the paper profile on "
            "the full FineWeb dataset instead."
        )
    if args.dataset == "smoke" and args.data_mode != "real":
        raise SystemExit(
            "--dataset smoke requires --data-mode real; mock mode uses no "
            "dataset (it generates synthetic data)."
        )
    if args.dataset == "smoke":
        # Resolve now, against this process's working directory, so the
        # torchrun child (whose cwd is the Megatron root) cannot
        # redirect relative data paths.
        data_root = (
            Path(args.data_root).resolve()
            if args.data_root is not None
            else Path("data").resolve()
        )
        args.megatron_arg, fingerprint = resolve_dataset_megatron_args(
            args.dataset, data_root, args.megatron_arg
        )
        if args.data_fingerprint is None:
            args.data_fingerprint = fingerprint
    if args.profile == "paper" and args.steps is None:
        raise SystemExit("Set --steps explicitly for the paper profile before launch.")
    if args.profile == "paper" and args.data_mode != "real":
        raise SystemExit("The paper profile requires --data-mode real and explicit tokenizer/data arguments.")
    if args.profile == "paper":
        if not args.data_fingerprint:
            raise SystemExit("Paper profile requires --data-fingerprint for the fixed data/tokenizer snapshot.")
        missing = {"--data-path", "--split", "--tokenizer-type", "--tokenizer-model"} - set(args.megatron_arg)
        if missing:
            raise SystemExit("Paper profile is missing required --megatron-arg values: " + ", ".join(sorted(missing)))
    if args.execute:
        # Resolve GPU config with auto-detection. Explicit --device-ids /
        # --nproc-per-node are honored verbatim; omitted values are
        # auto-detected from visible GPUs. Any mismatch fails fast here,
        # before any training process is launched.
        resolved_ids, resolved_nproc = require_cuda(args.nproc_per_node, args.device_ids)
        args.device_ids = ",".join(str(i) for i in resolved_ids)
        args.nproc_per_node = resolved_nproc
        # Apply the selection before probing PyTorch, so the preflight
        # counts exactly the devices the torchrun workers will see.
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device_ids
        print(f"GPU auto-detect: using devices {args.device_ids} "
              f"with nproc_per_node={args.nproc_per_node}", file=sys.stderr)
    elif args.nproc_per_node is None:
        # Dry-run without explicit --nproc-per-node: default to 1 for
        # display so the printed commands are valid. Real GPU count is
        # resolved at --execute time.
        args.nproc_per_node = 1
    args.megatron_root = args.megatron_root.resolve()
    # The torchrun workers run with cwd=megatron_root. A relative output
    # root would redirect every worker-visible path derived from it
    # (MOE_FEEDBACK_OUTPUT, checkpoints, dataset cache) into the Megatron
    # tree instead of the run directory, so analyze.py would see zero
    # telemetry rows. Resolve it here, like megatron_root and data_root.
    args.output_root = args.output_root.resolve()
    expected = "62c063f2b731b57b1c2031b2b4f4c6a769271ccb"
    actual = git_value(args.megatron_root, "rev-parse", "HEAD")
    if actual != expected:
        raise SystemExit(f"Megatron SHA mismatch: expected {expected}, found {actual}")
    compatibility_patch_sha256 = None
    if args.execute:
        compatibility_patch_sha256 = ensure_megatron_compat_patch(args.megatron_root)
        preflight_dataset_helper(args.megatron_root)
    elif git_value(args.megatron_root, "status", "--porcelain", "--untracked-files=all"):
        raise SystemExit("Megatron checkout must be clean for a dry run.")
    protocol_path = ADAPTER_DIR / "protocol.yaml"
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    run_cells = cells(protocol, args.profile)
    if args.steps is not None:
        for cell in run_cells:
            cell["steps"] = args.steps
    if args.execute:
        args.output_root.mkdir(parents=True, exist_ok=True)
        if any(args.output_root.iterdir()):
            raise SystemExit(f"Output directory is not empty; choose a fresh path: {args.output_root}")
    suite_manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "megatron_sha": actual,
        "megatron_dirty": bool(git_value(args.megatron_root, "status", "--porcelain")),
        "megatron_compat_patch_sha256": compatibility_patch_sha256,
        "data_fingerprint": args.data_fingerprint,
        "adapter_sha256": sha256_file(ADAPTER_DIR / "adapter.py"),
        "run_matrix_sha256": sha256_file(ADAPTER_DIR / "run_matrix.py"),
        "analyzer_sha256": sha256_file(ADAPTER_DIR / "analyze.py"),
        "protocol_sha256": sha256_file(protocol_path),
        "runtime": runtime_metadata(),
        "cells": run_cells,
        "dry_run": not args.execute,
    }
    if args.execute:
        (args.output_root / f"suite_{args.profile}.json").write_text(
            json.dumps(suite_manifest, indent=2) + "\n", encoding="utf-8"
        )
    for cell in run_cells:
        out = args.output_root / cell_id(cell)
        command = run_command(cell, args, out)
        env = megatron_build_env()
        # Freeze allocator behavior across every cell/stage; the pilot's
        # expandable-segments-only-on-final-config was a memory confound.
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["MEGATRON_ROOT"] = str(args.megatron_root)
        env["MEGATRON_EXPECTED_SHA"] = expected
        env["MOE_FEEDBACK_EXPERIMENT"] = (
            "1" if cell["feedback"] in {"requested", "admitted"} else "0"
        )
        env["MOE_SDPA"] = "1"
        env["MOE_FEEDBACK_SIGNAL"] = cell["feedback"] if cell["feedback"] in {"requested", "admitted"} else "admitted"
        env["MOE_FEEDBACK_SCOPE"] = cell["scope"]
        env["MOE_FEEDBACK_OUTPUT"] = str(out / "telemetry")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ADAPTER_DIR), str(args.megatron_root), env.get("PYTHONPATH", "")]
        )
        if args.device_ids is not None:
            env["CUDA_VISIBLE_DEVICES"] = args.device_ids
        capture_requested = (
            cell["feedback"] == "requested"
            or (cell["capacity_factor"] == "disabled" and cell["feedback"] == "admitted")
        )
        env["MOE_FEEDBACK_CAPTURE_REQUESTED"] = "1" if capture_requested else "0"
        env["MOE_FEEDBACK_CAPACITY_FACTOR"] = str(cell["capacity_factor"])
        env["MOE_FEEDBACK_RUN_ID"] = cell_id(cell)
        if not args.execute:
            print(shlex.join(command))
            continue
        out.mkdir(parents=True, exist_ok=False)
        (out / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
        (out / "cell.json").write_text(json.dumps(cell, indent=2) + "\n", encoding="utf-8")
        run_manifest = {
            "run_id": cell_id(cell),
            "cell": cell,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "megatron_sha": actual,
            "megatron_compat_patch_sha256": compatibility_patch_sha256,
            "adapter_sha256": suite_manifest["adapter_sha256"],
            "protocol_sha256": suite_manifest["protocol_sha256"],
            "runtime": suite_manifest["runtime"],
            "command": command,
            "data_mode": args.data_mode,
            "data_fingerprint": args.data_fingerprint,
            "save_checkpoints": args.save_checkpoints,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            "world_size": args.nproc_per_node,
            "model": ({"layers": 2, "hidden": 128, "heads": 4, "sequence": 128,
                       "micro_batch": 1, "global_batch": 4, "experts": 8, "top_k": 2}
                      if args.profile == "smoke" else
                      {"layers": 12, "hidden": 768, "heads": 12, "sequence": 2048,
                       "micro_batch": 2, "global_batch": 64, "experts": 8, "top_k": 2}),
            "cwd": str(args.megatron_root),
            "git_head": git_value(ROOT, "rev-parse", "HEAD"),
            "git_status": git_value(ROOT, "status", "--short"),
            "status": "running",
        }
        (out / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
        with (out / "stdout.log").open("w", encoding="utf-8") as stdout:
            completed = subprocess.run(command, cwd=args.megatron_root, env=env,
                                        stdout=stdout, stderr=subprocess.STDOUT, check=False)
        if completed.returncode != 0:
            run_manifest["status"] = "failed"
            (out / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(f"Run {cell_id(cell)} failed; inspect {out / 'stdout.log'}")
        run_manifest["status"] = "completed"
        (out / "manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(run_cells)} cells under {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
