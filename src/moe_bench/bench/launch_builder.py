"""Cell-to-command builder: plan cell → torchrun argv + adapter environment.

The builder composes the full training command for one plan cell from the
frozen protocol, and enforces the command-integrity rules of benchmark
protocol section 13.1 ("store commands as structured argv arrays... reject
semantic overrides that conflict with the protocol"):

* **argv-only** — the output is a structured list; no shell is ever formed;
* **owned flags** — the builder emits the protocol-frozen arguments (model
  geometry, capacity factor, router score function, bias update rate, data
  paths, tokenizer, seed, token budget) and REFUSES caller arguments that
  would set any of them;
* **denied flags** — options that would invalidate the first-validation
  contract (mock data, padding-to-capacity, router fusion) are refused
  outright;
* **arm wiring** — M0, M1, M2, and M3 use their existing paths; M4 and M6
  have development adapters but remain blocked until their method-admission
  gates pass. M5, M7, and M8 have no adapter in this launcher;
* **complete-plan gate** — treatment launches require the plan's frozen
  values unless the operator passes an explicit dev-smoke allowance.

Flag spellings are transcribed from the Megatron argument surface and are
concentrated in the constants below — the single place to fix them if the
Gate-1 audit or the first smoke run against the pinned checkout disagrees.
"""

from __future__ import annotations

import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from moe_bench.bench.launcher import prepare_run_dir
from moe_bench.bench.protocol import RunCell, load_plan
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Megatron flag spellings (verify against the pinned checkout at Gate 1).
# ---------------------------------------------------------------------------

FLAG_NUM_EXPERTS = "--num-experts"
FLAG_ROUTER_TOPK = "--moe-router-topk"
FLAG_SEQ_LENGTH = "--seq-length"
FLAG_CAPACITY_FACTOR = "--moe-expert-capacity-factor"
FLAG_SCORE_FUNCTION = "--moe-router-score-function"
FLAG_SCORE_SIGMOID = "sigmoid"
FLAG_LOAD_BALANCING_TYPE = "--moe-router-load-balancing-type"
FLAG_AUX_LOSS_COEFF = "--moe-aux-loss-coeff"
FLAG_ENABLE_EXPERT_BIAS = "--moe-router-enable-expert-bias"
FLAG_BIAS_UPDATE_RATE = "--moe-router-bias-update-rate"
FLAG_DATA_PATH = "--data-path"
FLAG_TRAIN_DATA_PATH = "--train-data-path"
FLAG_VALID_DATA_PATH = "--valid-data-path"
FLAG_TEST_DATA_PATH = "--test-data-path"
FLAG_TOKENIZER_TYPE = "--tokenizer-type"
FLAG_TOKENIZER_HF = "HuggingFaceTokenizer"
FLAG_TOKENIZER_MODEL = "--tokenizer-model"
FLAG_TRAIN_SAMPLES = "--train-samples"
FLAG_SEED = "--seed"

OWNED_FLAGS: frozenset[str] = frozenset(
    {
        FLAG_NUM_EXPERTS,
        FLAG_ROUTER_TOPK,
        FLAG_SEQ_LENGTH,
        FLAG_CAPACITY_FACTOR,
        FLAG_SCORE_FUNCTION,
        FLAG_LOAD_BALANCING_TYPE,
        FLAG_AUX_LOSS_COEFF,
        FLAG_ENABLE_EXPERT_BIAS,
        FLAG_BIAS_UPDATE_RATE,
        # --data-path stays owned (rejected in extras) even though the
        # builder no longer emits it: Megatron forbids --data-path
        # together with the split paths below, and the builder emits
        # split paths, so an extra --data-path could only break the
        # command.
        FLAG_DATA_PATH,
        FLAG_TRAIN_DATA_PATH,
        FLAG_VALID_DATA_PATH,
        FLAG_TEST_DATA_PATH,
        FLAG_TOKENIZER_TYPE,
        FLAG_TOKENIZER_MODEL,
        FLAG_TRAIN_SAMPLES,
        FLAG_SEED,
    }
)

DENIED_FLAGS: frozenset[str] = frozenset(
    {
        "--mock-data",  # mock data never enters a results table (protocol 4.2)
        "--moe-pad-expert-input-to-capacity",  # changes capacity semantics
        "--moe-router-fusion",  # first validation is the unfused path
        "--moe-router-pre-softmax",  # protocol pins sigmoid without pre-softmax
        "--moe-router-num-groups",  # protocol excludes group-limited routing
        "--moe-router-group-topk",  # protocol excludes group-limited routing
        "--moe-enable-routing-replay",  # excluded by adapter routing guards
        "--moe-router-force-load-balancing",  # benchmark override disallowed
        "--moe-router-force-biased",  # benchmark override disallowed
    }
)

# Arm id -> adapter contract. M1 (aux loss) is deliberately absent: its
# native Megatron flag cannot be verified against the pinned checkout from
# here, and silently launching M1 without its loss would make it an
# unlabeled copy of M0. It becomes buildable at Gate 1 together with the
# flag verification.
ARM_SIGNAL_MAP: dict[str, str] = {
    "M0": "none",
    "M2": "admitted",
    "M3": "requested",
    "M4": "qb",
    "M6": "id_requested",
}


@dataclass(frozen=True)
class LaunchConfig:
    """Everything the builder needs beyond the plan itself."""

    megatron_root: Path
    megatron_script: Path | None
    nproc_per_node: int
    device_ids: str | None
    data_train_prefix: Path
    data_valid_prefix: Path
    data_test_prefix: Path
    tokenizer_dir: Path
    sitecustomize_dir: Path
    extra_args: tuple[str, ...] = ()
    scope: str = "global"
    allow_incomplete_plan: bool = False

    def validate(self) -> None:
        if self.nproc_per_node < 1:
            raise BenchError("nproc_per_node must be a positive integer.")
        if self.scope not in ("global", "local"):
            raise BenchError(f"scope must be 'global' or 'local', got {self.scope!r}.")
        if not self.megatron_root.is_dir():
            raise BenchError(f"megatron root {self.megatron_root} does not exist.")
        script = self.megatron_script or (self.megatron_root / "pretrain_gpt.py")
        if not script.is_file():
            raise BenchError(
                f"megatron training script {script} not found; pass "
                "--megatron-script explicitly."
            )
        # Prefixes are Megatron MMap prefixes: the artifacts are
        # <prefix>.bin / <prefix>.idx, never a file at the bare prefix
        # (the exporter writes no such file). Requiring the bare prefix
        # to exist made bench launch unusable with real exports.
        for name, prefix in (
            ("data-train", self.data_train_prefix),
            ("data-valid", self.data_valid_prefix),
            ("data-test", self.data_test_prefix),
        ):
            for suffix in (".bin", ".idx"):
                artifact = Path(str(prefix) + suffix)
                if not artifact.is_file():
                    raise BenchError(
                        f"{name} artifact {artifact} does not exist; pass "
                        "the export prefix (its .bin/.idx files must exist)."
                    )
        if not Path(self.tokenizer_dir).exists():
            raise BenchError(f"tokenizer path {self.tokenizer_dir} does not exist.")
        if not (self.sitecustomize_dir / "sitecustomize.py").is_file():
            raise BenchError(
                f"sitecustomize bootstrap not found at {self.sitecustomize_dir}; "
                "the adapter is installed through it."
            )
        _validate_extra_args(self.extra_args)


def _validate_extra_args(extra: Sequence[str]) -> None:
    for item in extra:
        if not isinstance(item, str) or not item.startswith("-"):
            raise BenchError(
                f"extra megatron arguments must be flag strings, got {item!r}."
            )
        flag_name = item.split("=", 1)[0]
        if flag_name in OWNED_FLAGS:
            raise BenchError(
                f"{flag_name} is owned by the builder (it is protocol-frozen for "
                "the cell); remove it from --extra-arg."
            )
        if flag_name in DENIED_FLAGS:
            raise BenchError(
                f"{flag_name} is denied outright: it would invalidate the "
                "first-validation contract (benchmark protocol section 13.3)."
            )


def build_run_command(
    plan: Mapping,
    cell_id: str,
    config: LaunchConfig,
) -> dict:
    """Compose {argv, env, cell, run_dir} for one plan cell.

    The command is returned, not executed; the CLI prints it for review
    (``bench build-command``) or executes it via the launcher
    (``bench launch-megatron``).
    """
    config.validate()
    protocol = plan["protocol"]
    cells = {cell["cell_id"]: cell for cell in plan["cells"]}
    if cell_id not in cells:
        raise BenchError(f"cell {cell_id!r} is not in the plan.")
    cell = RunCell.from_dict(cells[cell_id])

    if not plan.get("complete", False) and not config.allow_incomplete_plan:
        raise BenchError(
            "the plan is incomplete (token budget / data manifest / seed "
            "provenance unfrozen); treatment launches require a complete "
            "plan, or an explicit dev-smoke allowance."
        )
    if cell.capacity_factor == 0.75 and not plan.get("complete", False):
        # The primary stress cell is a treatment cell even in a dev matrix.
        raise BenchError(
            "refusing to launch the primary stress cell from an incomplete plan."
        )

    arm_id = cell.arm_id
    if arm_id not in ARM_SIGNAL_MAP:
        raise BenchError(
            f"arm {arm_id} is not wired into the launcher builder yet: its "
            "method adapter must pass the method-admission gates first "
            "(comparison design section 3)."
        )
    signal = ARM_SIGNAL_MAP[arm_id]
    scope = config.scope
    if arm_id not in ("M2", "M3") and scope != "global":
        raise BenchError(
            "only the matched controller arms (M2/M3) have a scope factor; "
            "the native arms run the framework default (global)."
        )

    token_budget = protocol.get("token_budget")
    if token_budget is None:
        if not config.allow_incomplete_plan:
            raise BenchError("token budget is not frozen; cannot derive train samples.")
        train_samples = 1  # dev smoke only
    else:
        sequence_length = int(protocol["model"]["sequence_length"])
        train_samples = int(token_budget) // sequence_length
        if train_samples < 1:
            raise BenchError(
                f"token budget {token_budget} is below one sequence "
                f"({sequence_length}); the plan cannot be launched."
            )

    model = protocol["model"]
    base_args: list[str] = [
        FLAG_NUM_EXPERTS, str(model["experts"]),
        FLAG_ROUTER_TOPK, str(model["top_k"]),
        FLAG_SEQ_LENGTH, str(model["sequence_length"]),
        FLAG_SCORE_FUNCTION, FLAG_SCORE_SIGMOID,
        FLAG_LOAD_BALANCING_TYPE, "none",
        FLAG_AUX_LOSS_COEFF, "0.0",
        FLAG_TOKENIZER_TYPE, FLAG_TOKENIZER_HF,
        FLAG_TOKENIZER_MODEL, str(config.tokenizer_dir),
        FLAG_TRAIN_DATA_PATH, str(config.data_train_prefix),
        FLAG_VALID_DATA_PATH, str(config.data_valid_prefix),
        FLAG_TEST_DATA_PATH, str(config.data_test_prefix),
        FLAG_TRAIN_SAMPLES, str(train_samples),
        FLAG_SEED, str(cell.seed),
    ]
    if cell.capacity_factor is not None:
        base_args += [FLAG_CAPACITY_FACTOR, str(cell.capacity_factor)]
    if arm_id in ("M2", "M3"):
        arm_params = protocol["arm_params"].get(arm_id, {})
        rate = arm_params.get("bias_update_rate")
        if rate is None:
            raise BenchError(f"arm {arm_id} has no frozen bias_update_rate.")
        base_args += [FLAG_BIAS_UPDATE_RATE, str(rate)]
    if arm_id in ("M2", "M3", "M4", "M6"):
        base_args.append(FLAG_ENABLE_EXPERT_BIAS)
    base_args += list(config.extra_args)

    script = config.megatron_script or (
        config.megatron_root / "pretrain_gpt.py"
    )
    argv = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc-per-node={config.nproc_per_node}",
    ]
    if config.device_ids:
        argv.append(f"--device-ids={config.device_ids}")
    argv += [str(script), *base_args]

    env = {
        "MOE_BENCH_EXPERIMENT": "1",
        "MOE_BENCH_ARM": signal,
        "MOE_BENCH_SCOPE": scope,
        "MOE_BENCH_RUN_ID": cell_id,
        "MOE_BENCH_SEED": str(cell.seed),
        "MEGATRON_ROOT": str(config.megatron_root),
    }
    arm_params = protocol.get("arm_params", {}).get(arm_id, {})
    if arm_id == "M4":
        bins = arm_params.get("histogram_bins")
        if type(bins) is not int or bins < 1:
            raise BenchError("M4 requires a positive frozen histogram_bins value.")
        env["MOE_BENCH_QB_HISTOGRAM_BINS"] = str(bins)
    elif arm_id == "M6":
        integral_gain = arm_params.get("integral_gain")
        derivative_gain = arm_params.get("derivative_gain")
        gains = (integral_gain, derivative_gain)
        if any(type(gain) not in (int, float) for gain in gains):
            raise BenchError("M6 requires frozen numeric integral_gain and derivative_gain values.")
        if any(not math.isfinite(gain) or gain < 0 for gain in gains):
            raise BenchError("M6 gains must be finite and nonnegative.")
        if sum(gains) == 0:
            raise BenchError("At least one M6 gain must be positive.")
        env["MOE_BENCH_ID_INTEGRAL_GAIN"] = str(integral_gain)
        env["MOE_BENCH_ID_DERIVATIVE_GAIN"] = str(derivative_gain)
    command = {
        "cell_id": cell_id,
        "arm_id": arm_id,
        "signal": signal,
        "scope": scope,
        "argv": argv,
        "env": env,
        "telemetry_dir_template": "<run_dir>/telemetry",
        "built_at_utc": utc_now_iso(),
    }
    logger.info("built command for cell %s (arm %s)", cell_id, arm_id)
    return command


def bind_run_environment(command: Mapping, run_dir: Path) -> dict:
    """Bind the launcher-bound env values (telemetry dir) for execution."""
    env = dict(command["env"])
    telemetry_dir = Path(run_dir) / "telemetry"
    env["MOE_BENCH_TELEMETRY_DIR"] = str(telemetry_dir)
    return env


def build_and_launch(
    plan_path: Path,
    cell_id: str,
    config: LaunchConfig,
    out_root: Path,
    *,
    timeout_s: float | None = None,
) -> dict:
    """Build the command, prepare the immutable run dir, and launch."""
    import os

    plan = load_plan(plan_path)
    command = build_run_command(plan, cell_id, config)
    run_dir = prepare_run_dir(Path(out_root), cell_id, plan)
    env = bind_run_environment(command, run_dir)
    sitecustomize_dir = str(config.sitecustomize_dir)
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{sitecustomize_dir}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else sitecustomize_dir
    )
    from moe_bench.bench.launcher import launch

    state = launch(command["argv"], run_dir, env_extra=env, timeout_s=timeout_s)
    return {"run_dir": str(run_dir), "state": state}
