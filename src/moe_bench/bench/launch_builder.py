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
* **extra-arg allowlist** — caller-supplied Megatron extras are a strict
  ALLOWLIST (``ALLOWED_EXTRA_ARGS``), never a denylist: only the few
  explicitly justified operator flags below may pass, spelled exactly.
  Everything else is refused, including owned/denied flags, argparse
  abbreviations, unknown/future flags, and wholesale-override families
  (yaml/spec/config files, modelopt, MTP, transformer-impl, freeze,
  init-method, add-bias-linear, finetune-*). A denylist cannot keep up
  with the pinned argument surface: any flag it forgot to name (present
  or future) would silently override the frozen protocol;
* **arm wiring** — M0-M4 and M6 are wired (M1 via the pinned Megatron
  aux-loss flags below); gated arms sit in the locked confirmatory
  plan with pending evidence, but their confirmatory cells refuse to
  launch until gates pass; a dev plan (``plan_kind="dev"``, seed 999)
  is how their gate smoke runs. M5, M7,
  and M8 have no adapter in this launcher;
* **complete-plan gate** — treatment launches require the plan's frozen
  values unless the operator passes an explicit dev-smoke allowance;
* **protocol validation** — the plan dict is parsed and validated
  (gate evidence, frozen contracts, cell re-expansion, derived
  completeness) before any command is built, so a raw/tampered dict
  cannot bypass the gate by claiming ``complete`` or ``gate_passed``.

Flag spellings are transcribed from the Megatron argument surface and are
concentrated in the constants below — the single place to fix them if the
Gate-1 audit or the first smoke run against the pinned checkout disagrees.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from moe_bench.bench.launcher import prepare_run_dir
from moe_bench.bench.protocol import (
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPS,
    ATTENTION_DROPOUT,
    AUX_LOSS_COEFF,
    ARM_BY_ID,
    AUX_LOSS_SCOPE,
    CLIP_GRAD,
    DEV_SEED,
    EVAL_INTERVAL,
    EVAL_ITERS,
    FFN_HIDDEN_SIZE,
    GLOBAL_BATCH_SIZE,
    HIDDEN_DROPOUT,
    ID_DERIVATIVE_GAIN,
    ID_INTEGRAL_GAIN,
    INIT_METHOD_STD,
    LEARNING_RATE,
    LOG_INTERVAL,
    LR_DECAY_ITERS,
    LR_DECAY_STYLE,
    LR_WARMUP_ITERS,
    MAX_POSITION_EMBEDDINGS,
    MICRO_BATCH_SIZE,
    MIN_LEARNING_RATE,
    MOE_FFN_HIDDEN_SIZE,
    MOE_TOKEN_DISPATCHER_TYPE,
    MOE_TOKEN_DROP_POLICY,
    NUM_ATTENTION_HEADS,
    POSITION_EMBEDDING_TYPE,
    PLAN_KIND_CONFIRMATORY,
    PLAN_KIND_DEV,
    QB_HISTOGRAM_BINS,
    SCORE_SPACE,
    TRAIN_ITERS,
    TRANSFORMER_IMPL,
    WEIGHT_DECAY,
    ExperimentProtocol,
    RunCell,
    load_plan,
    plan_matrix,
)
from moe_bench.data.errors import BenchError
from moe_bench.data.manifest import utc_now_iso

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Megatron flag spellings (verify against the pinned checkout at Gate 1).
# ---------------------------------------------------------------------------

FLAG_NUM_EXPERTS = "--num-experts"
FLAG_NUM_LAYERS = "--num-layers"
FLAG_HIDDEN_SIZE = "--hidden-size"
FLAG_ROUTER_TOPK = "--moe-router-topk"
FLAG_SEQ_LENGTH = "--seq-length"
FLAG_CAPACITY_FACTOR = "--moe-expert-capacity-factor"
FLAG_SCORE_FUNCTION = "--moe-router-score-function"
FLAG_SCORE_SIGMOID = "sigmoid"
FLAG_LOAD_BALANCING_TYPE = "--moe-router-load-balancing-type"
# Pinned flag spellings/values verified against the repo's pinned-revision
# launcher (experiments/megatron_feedback/run_matrix.py, same commit):
# every arm there passes --moe-router-load-balancing-type, the aux_loss
# arm passes --moe-aux-loss-coeff 0.01, and the source audit anchors
# switch_load_balancing_loss_func + moe_router_load_balancing_type in the
# pinned checkout. M1 is the only arm with type "aux_loss"; all other
# wired arms run type "none" with coeff 0.0 so no aux loss can leak in.
LOAD_BALANCING_AUX_LOSS = "aux_loss"
LOAD_BALANCING_NONE = "none"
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
FLAG_EVAL_INTERVAL = "--eval-interval"
FLAG_EVAL_ITERS = "--eval-iters"
# --split is owned-and-never-emitted: split proportions would re-derive
# train/valid/test from one path and could touch the test split; the
# frozen design passes explicit split paths only (Step 4).
FLAG_SPLIT = "--split"
FLAG_SEED = "--seed"
# LR schedule (protocol-frozen, Krishna 24 Dec 2026): peak 3e-4,
# min 3e-5, warmup 10, cosine decay over 100 steps. All builder-owned;
# no operator override in any plan kind.
FLAG_LR = "--lr"
FLAG_MIN_LR = "--min-lr"
FLAG_LR_WARMUP_ITERS = "--lr-warmup-iters"
FLAG_LR_DECAY_ITERS = "--lr-decay-iters"
FLAG_LR_DECAY_STYLE = "--lr-decay-style"
# D0 precision freeze (2026-12-15, older pinned launcher): T4 fp16,
# initial loss scale 65536 (Megatron default 2**32 overflowed the
# first pilot iterations), no linear biases (pilot parameter count).
FLAG_FP16 = "--fp16"
FLAG_INITIAL_LOSS_SCALE = "--initial-loss-scale"
INITIAL_LOSS_SCALE = 65536
FLAG_DISABLE_BIAS_LINEAR = "--disable-bias-linear"
# D6 document boundaries ON: packed rows hold ~3 documents; reset
# position ids + attention mask at EOD and mask the EOD label, so
# tokens never attend/train across documents. The dataloader must
# create the mask: --no-create-attention-mask-in-dataloader is
# refused by the allowlist (never emitted, not allowlisted).
FLAG_RESET_POSITION_IDS = "--reset-position-ids"
FLAG_RESET_ATTENTION_MASK = "--reset-attention-mask"
FLAG_EOD_MASK_LOSS = "--eod-mask-loss"
FLAG_NO_CREATE_ATTENTION_MASK = "--no-create-attention-mask-in-dataloader"
# D7 fp32 paths: grad accumulation (fp16 does not auto-enable it,
# only bf16 does), attention softmax, router gating dtype.
FLAG_ACCUMULATE_GRADS_FP32 = "--accumulate-allreduce-grads-in-fp32"
FLAG_ATTENTION_SOFTMAX_FP32 = "--attention-softmax-in-fp32"
FLAG_MOE_ROUTER_DTYPE = "--moe-router-dtype"
# D4 per-token loss is deliberately NOT emitted and NOT allowlisted:
# whether packed rows vary in real-token count is a Wave 0 dev-seed
# check (24 Dec 2026); freezing it either way now would pre-decide
# that check. It stays owned-and-never-emitted until Wave 0 decides.
FLAG_CALCULATE_PER_TOKEN_LOSS = "--calculate-per-token-loss"

# Builder-completeness freeze (24 Dec 2026): full winner/paper config,
# spellings verified against pinned Megatron 62c063f (arguments.py /
# dataclass-factory surface) and the older pinned launcher. Winner
# conflicts: micro-batch 1 (paper profile 2 OOMs), SDPA via MOE_SDPA=1
# env (below), no recompute = recompute flags owned-and-never-emitted.
FLAG_NUM_ATTENTION_HEADS = "--num-attention-heads"
FLAG_MAX_POSITION_EMBEDDINGS = "--max-position-embeddings"
FLAG_FFN_HIDDEN_SIZE = "--ffn-hidden-size"
FLAG_MOE_FFN_HIDDEN_SIZE = "--moe-ffn-hidden-size"
FLAG_MICRO_BATCH_SIZE = "--micro-batch-size"
FLAG_GLOBAL_BATCH_SIZE = "--global-batch-size"
FLAG_TRAIN_ITERS = "--train-iters"
FLAG_TRANSFORMER_IMPL = "--transformer-impl"
FLAG_WEIGHT_DECAY = "--weight-decay"
FLAG_CLIP_GRAD = "--clip-grad"
FLAG_HIDDEN_DROPOUT = "--hidden-dropout"
FLAG_ATTENTION_DROPOUT = "--attention-dropout"
FLAG_ADAM_BETA1 = "--adam-beta1"
FLAG_ADAM_BETA2 = "--adam-beta2"
FLAG_ADAM_EPS = "--adam-eps"
FLAG_INIT_METHOD_STD = "--init-method-std"
FLAG_POSITION_EMBEDDING_TYPE = "--position-embedding-type"
FLAG_MOE_TOKEN_DISPATCHER_TYPE = "--moe-token-dispatcher-type"
FLAG_MOE_TOKEN_DROP_POLICY = "--moe-token-drop-policy"
FLAG_LOG_INTERVAL = "--log-interval"
FLAG_LOG_THROUGHPUT = "--log-throughput"
FLAG_DETERMINISTIC_MODE = "--deterministic-mode"
# Fusion-off (older launcher defaults audit: legacy store_false flags
# leave these ON by default; first two need Apex/CUDA extensions).
FLAG_NO_GRADIENT_ACCUMULATION_FUSION = "--no-gradient-accumulation-fusion"
FLAG_NO_MASKED_SOFTMAX_FUSION = "--no-masked-softmax-fusion"
FLAG_NO_PERSIST_LAYER_NORM = "--no-persist-layer-norm"
FLAG_NO_BIAS_DROPOUT_FUSION = "--no-bias-dropout-fusion"
FLAG_NO_BIAS_GELU_FUSION = "--no-bias-gelu-fusion"
# Owned-and-never-emitted: sample-based training/LR (pinned Megatron
# asserts these conflict with --train-iters + iteration LR flags; the
# builder previously emitted --train-samples with --lr-decay-iters,
# which would assert at startup) and recompute (winner: none).
FLAG_LR_DECAY_SAMPLES = "--lr-decay-samples"
FLAG_LR_WARMUP_SAMPLES = "--lr-warmup-samples"
FLAG_LR_WARMUP_FRACTION = "--lr-warmup-fraction"
FLAG_RECOMPUTE_GRANULARITY = "--recompute-granularity"
FLAG_RECOMPUTE_METHOD = "--recompute-method"
FLAG_RECOMPUTE_NUM_LAYERS = "--recompute-num-layers"

OWNED_FLAGS: frozenset[str] = frozenset(
    {
        FLAG_NUM_EXPERTS,
        FLAG_NUM_LAYERS,
        FLAG_HIDDEN_SIZE,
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
        FLAG_EVAL_INTERVAL,
        FLAG_EVAL_ITERS,
        FLAG_SPLIT,
        FLAG_LR,
        FLAG_MIN_LR,
        FLAG_LR_WARMUP_ITERS,
        FLAG_LR_DECAY_ITERS,
        FLAG_LR_DECAY_STYLE,
        FLAG_FP16,
        FLAG_INITIAL_LOSS_SCALE,
        FLAG_DISABLE_BIAS_LINEAR,
        FLAG_RESET_POSITION_IDS,
        FLAG_RESET_ATTENTION_MASK,
        FLAG_EOD_MASK_LOSS,
        FLAG_NO_CREATE_ATTENTION_MASK,
        FLAG_ACCUMULATE_GRADS_FP32,
        FLAG_ATTENTION_SOFTMAX_FP32,
        FLAG_MOE_ROUTER_DTYPE,
        FLAG_CALCULATE_PER_TOKEN_LOSS,
        FLAG_NUM_ATTENTION_HEADS,
        FLAG_MAX_POSITION_EMBEDDINGS,
        FLAG_FFN_HIDDEN_SIZE,
        FLAG_MOE_FFN_HIDDEN_SIZE,
        FLAG_MICRO_BATCH_SIZE,
        FLAG_GLOBAL_BATCH_SIZE,
        FLAG_TRAIN_ITERS,
        FLAG_TRANSFORMER_IMPL,
        FLAG_WEIGHT_DECAY,
        FLAG_CLIP_GRAD,
        FLAG_HIDDEN_DROPOUT,
        FLAG_ATTENTION_DROPOUT,
        FLAG_ADAM_BETA1,
        FLAG_ADAM_BETA2,
        FLAG_ADAM_EPS,
        FLAG_INIT_METHOD_STD,
        FLAG_POSITION_EMBEDDING_TYPE,
        FLAG_MOE_TOKEN_DISPATCHER_TYPE,
        FLAG_MOE_TOKEN_DROP_POLICY,
        FLAG_LOG_INTERVAL,
        FLAG_LOG_THROUGHPUT,
        FLAG_DETERMINISTIC_MODE,
        FLAG_NO_GRADIENT_ACCUMULATION_FUSION,
        FLAG_NO_MASKED_SOFTMAX_FUSION,
        FLAG_NO_PERSIST_LAYER_NORM,
        FLAG_NO_BIAS_DROPOUT_FUSION,
        FLAG_NO_BIAS_GELU_FUSION,
        FLAG_LR_DECAY_SAMPLES,
        FLAG_LR_WARMUP_SAMPLES,
        FLAG_LR_WARMUP_FRACTION,
        FLAG_RECOMPUTE_GRANULARITY,
        FLAG_RECOMPUTE_METHOD,
        FLAG_RECOMPUTE_NUM_LAYERS,
    }
)

# ---------------------------------------------------------------------------
# Extra-arg ALLOWLIST (strict; replaces the former denylist).
#
# History: --lr left at the LR freeze; batch sizes and
# --log-throughput left at the builder-completeness freeze (both
# 24 Dec 2026) when the builder began emitting them. The allowlist
# is now EMPTY: no operator extra is justified.
#
# EVERYTHING else is rejected, whether or not it is named anywhere in
# this module: owned flags (OWNED_FLAGS, kept only to give the precise
# "owned by the builder" error), routing/model/data/tokenizer/checkpoint
# flags, precision/optimizer/dropout/schedule/eval/save flags, argparse
# abbreviations of any flag, and wholesale-override families that would
# replace the frozen argument set or semantics in one extra -- e.g.
# --yaml-cfg/--yaml-*/--config/--cfg/*-config* (config-file injection),
# --spec/*-spec* (module-spec injection), --modelopt-*/--enable-modelopt*,
# --mtp-*, --transformer-impl, --freeze-*, --init-method*,
# --add-bias-linear, --finetune/--finetune-*, --load*, --mock-data,
# --train-iters, --lr-decay-*. Needing another operator flag is a
# protocol/builder change: add it here with a justification and a test,
# never by widening extras back into a denylist.
# ---------------------------------------------------------------------------

# Builder-completeness freeze (24 Dec 2026): batch sizes and
# --log-throughput are now builder-emitted owned flags, so NO operator
# extra remains justified. The allowlist is empty: every extra-arg is
# refused. Adding one back needs a justification here and a test.
ALLOWED_EXTRA_ARGS: dict[str, str] = {}

# Expert-bias decision (Step 3, resolving the plan-vs-Step-1 conflict):
# the plan said expert bias OFF for M0/M1; Step 1 turned it ON for
# telemetry. Telemetry capture does NOT work with bias off in this
# adapter: the pinned router only provisions expert_bias /
# local_tokens_per_expert when bias is enabled, collect_router_modules
# filters on expert_bias presence, and the update hook (which stages
# every telemetry row, requested + admitted) returns early with no
# modules. Bias-off M0/M1 would emit no rows at all, making the Step 1
# requested-count metrics unmeasurable for those arms. So bias stays ON
# as zero-init MEASUREMENT-ONLY state for M0/M1: the adapter replaces
# the native finalizer update, never mutates the zero bias for
# none/aux_loss (and raises if it is ever nonzero), and adding an exact
# zero vector to sigmoid scores cannot change Top-K selection or the
# unbiased mixture weights. Routing is therefore unmodified; this is
# tested in tests/bench/test_adapter_controllers.py.
EXPERT_BIAS_ARMS: tuple[str, ...] = ("M0", "M1", "M2", "M3", "M4", "M6")

ARM_SIGNAL_MAP: dict[str, str] = {
    "M0": "none",
    "M1": "aux_loss",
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
    tokenizer_dir: Path
    sitecustomize_dir: Path
    # Step 4: no test prefix in a confirmatory launch, ever. Optional
    # and dev-only; build_run_command rejects it for confirmatory
    # plans and never emits --test-data-path there.
    data_test_prefix: Path | None = None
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
        prefixes = [
            ("data-train", self.data_train_prefix),
            ("data-valid", self.data_valid_prefix),
        ]
        if self.data_test_prefix is not None:
            prefixes.append(("data-test", self.data_test_prefix))
        for name, prefix in prefixes:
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


_TEST_SPLIT_COMPONENT = re.compile(r"(^|[_.\-])test([_.\-]|$)", re.IGNORECASE)


def _names_test_split(prefix: Path) -> bool:
    """True when the prefix NAME names a test split (data_test,
    fineweb-test...). Only the final component is judged: parent
    directories (a checkout under ``test_runs/``, pytest tmp dirs)
    must not false-positive, and ``latest``/``contest`` do not match."""
    return bool(_TEST_SPLIT_COMPONENT.search(Path(prefix).name))


def _validate_extra_args(extra: Sequence[str]) -> None:
    """Strict ALLOWLIST validation for caller-supplied Megatron extras.

    Only the exact flag spellings in ``ALLOWED_EXTRA_ARGS`` pass (with a
    validated ``=value`` where the flag takes one; a bare value-flag is
    left for Megatron's argparse to consume/reject, as before). Every
    other flag string is denied: owned flags, abbreviations, unknown or
    future flags, and wholesale-override families alike. There is no
    denylist to fall behind the pinned argument surface.
    """
    if isinstance(extra, (str, bytes)) or not isinstance(extra, (tuple, list)):
        raise BenchError(
            "extra megatron arguments must be a tuple/list of flag "
            f"strings, got {extra!r}."
        )
    seen: set[str] = set()
    for item in extra:
        if not isinstance(item, str) or not item.startswith("-"):
            raise BenchError(
                f"extra megatron arguments must be flag strings, got {item!r}."
            )
        flag_name, separator, value = item.partition("=")
        if flag_name in seen:
            raise BenchError(
                f"{flag_name} is denied: duplicate extra-arg flags are "
                "ambiguous (argparse would silently take the last); "
                "pass it once."
            )
        seen.add(flag_name)
        if flag_name not in ALLOWED_EXTRA_ARGS:
            if flag_name in OWNED_FLAGS:
                raise BenchError(
                    f"{flag_name} is owned by the builder (it is "
                    "protocol-frozen for the cell) and denied in "
                    "--extra-arg; remove it."
                )
            raise BenchError(
                f"{flag_name} is denied: extra megatron arguments are a "
                "strict allowlist (empty: the builder emits the full "
                "frozen config); every flag -- owned, abbreviated, unknown, "
                "or a wholesale config/spec/model override -- is "
                "refused (benchmark protocol section 13.3). Remove it "
                "from --extra-arg."
            )
        if not separator:
            continue
        # "=value" forms are validated here so an allowlisted flag
        # cannot smuggle a nonsensical/poisoned value past the builder.
        raise BenchError(
            f"{flag_name} value {value!r} is denied: no extra-arg "
            "takes a value (the allowlist is empty)."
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
    # Validate the protocol/gate BEFORE building anything: a raw dict
    # cannot bypass method-admission gates, frozen contracts, or the
    # completeness freeze by asserting flags. File-level integrity
    # (protocol hash over the stored payload) is load_plan's check;
    # here the protocol itself must validate, the stored cells must
    # equal the deterministic re-expansion, and completeness is
    # DERIVED from the protocol, never taken from the dict's claim.
    if not isinstance(plan, Mapping) or not isinstance(
        plan.get("protocol"), Mapping
    ):
        raise BenchError("plan must be a mapping with a protocol object.")
    protocol_obj = ExperimentProtocol.from_dict(plan["protocol"])
    protocol_obj.validate()
    protocol = protocol_obj.to_dict()
    plan_kind = protocol_obj.plan_kind
    if "plan_kind" in plan and plan["plan_kind"] != plan_kind:
        raise BenchError(
            "plan plan_kind marking disagrees with its protocol payload."
        )
    complete = protocol_obj.complete
    if "complete" in plan and plan["complete"] is not complete:
        raise BenchError(
            f"plan claims complete={plan['complete']!r} but the protocol "
            f"derives complete={complete}; subset/dev plans are never "
            "complete and completeness cannot be asserted."
        )
    # The stored protocol_hash must match the recomputed hash of the
    # stored protocol payload (the same check load_plan makes on the
    # raw file). Without it, a raw dict could edit the protocol and
    # re-expand cells under the old hash, laundering a tampered plan
    # into cell identities that look plan-issued.
    from moe_bench.data import hashing, jsonlio

    protocol_hash = plan.get("protocol_hash")
    recomputed_hash = hashing.sha256_text(
        jsonlio.dumps_json_canonical(plan["protocol"])
    )
    if protocol_hash != recomputed_hash:
        raise BenchError(
            "plan protocol_hash does not match the recomputed hash of "
            "its protocol payload; refusing to build from a tampered "
            "or hash-less raw plan."
        )
    expected_cells = [
        cell.to_dict()
        for cell in plan_matrix(protocol_obj, protocol_hash=protocol_hash)
    ]
    stored_cells = plan.get("cells")
    if stored_cells != expected_cells:
        raise BenchError(
            "plan cells differ from the deterministic re-expansion of "
            "its protocol; refusing to build from a tampered/raw plan."
        )
    cells = {cell["cell_id"]: cell for cell in expected_cells}
    if cell_id not in cells:
        raise BenchError(f"cell {cell_id!r} is not in the plan.")
    cell = RunCell.from_dict(cells[cell_id])
    if plan_kind == PLAN_KIND_CONFIRMATORY and cell.seed == DEV_SEED:
        raise BenchError(
            f"seed {DEV_SEED} is reserved for development; refusing to "
            "launch it from a confirmatory plan."
        )
    if plan_kind == PLAN_KIND_DEV and cell.seed != DEV_SEED:
        raise BenchError(
            f"a dev plan uses seed {DEV_SEED} only; cell seed is {cell.seed}."
        )
    if plan_kind == PLAN_KIND_CONFIRMATORY:
        # Step 4: the test split is untouched by the 120-run sweep.
        # A test prefix in the config, or a train/valid prefix that
        # names a test split, fails closed before any argv is built;
        # --split/--test-data-path in extras are already refused by
        # the allowlist (owned flags).
        if config.data_test_prefix is not None:
            raise BenchError(
                "confirmatory launches must not carry a test data "
                f"prefix (got {config.data_test_prefix}); the test "
                "split stays untouched until after the sweep (Step 4)."
            )
        for name, prefix in (
            ("data-train", config.data_train_prefix),
            ("data-valid", config.data_valid_prefix),
        ):
            if _names_test_split(prefix):
                raise BenchError(
                    f"{name} prefix {prefix} names a test split; "
                    "confirmatory launches take explicit train/valid "
                    "prefixes only (Step 4)."
                )
    # Gate outcome is evidence, not design: a gated arm sits in the
    # locked confirmatory plan with pending evidence, but its
    # confirmatory cells never launch until evidence passes, even
    # under the incomplete-plan allowance. Dev seed-999 cells are the
    # gate smoke itself and remain launchable under that allowance.
    cell_spec = ARM_BY_ID.get(cell.arm_id)
    if (
        plan_kind == PLAN_KIND_CONFIRMATORY
        and cell_spec is not None
        and cell_spec.requires_gate
        and protocol_obj.arm_params[cell.arm_id].get("gate_passed") is not True
    ):
        raise BenchError(
            f"arm {cell.arm_id} has not passed its method-admission "
            "gate; refusing to launch its confirmatory cell. Run the "
            "dev seed-999 gate smoke and record passed evidence first."
        )
    if not complete and not config.allow_incomplete_plan:
        raise BenchError(
            "the plan is incomplete (subset/dev plan, or token budget / "
            "data manifest / seed provenance unfrozen); treatment "
            "launches require a complete plan, or an explicit dev-smoke "
            "allowance."
        )
    if (
        cell.capacity_factor == 0.75
        and not complete
        and plan_kind == PLAN_KIND_CONFIRMATORY
    ):
        # The primary stress cell is a treatment cell in a confirmatory
        # matrix. In an explicitly marked dev plan (seed 999) the same
        # cell is the gate smoke, launched only under the explicit
        # dev-smoke allowance above.
        raise BenchError(
            "refusing to launch the primary stress cell from an incomplete "
            "confirmatory plan."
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
    if scope == "local" and (
        complete or plan_kind == PLAN_KIND_CONFIRMATORY
    ):
        # The protocol's scope is frozen global for the confirmatory
        # matrix (analysis binds telemetry scope to global); a local
        # M2/M3 run is an exploratory variant, never a confirmatory
        # or complete-plan cell. Dev plans may still smoke it.
        raise BenchError(
            "scope 'local' is rejected for confirmatory/complete "
            "M2/M3 cells: the protocol scope is frozen 'global'."
        )

    token_budget = protocol.get("token_budget")
    if token_budget is None and not config.allow_incomplete_plan:
        raise BenchError("token budget is not frozen; cannot launch.")
    # Iteration-based training (--train-iters 100): pinned Megatron
    # asserts --train-samples conflicts with iteration LR flags, so
    # the token budget is plan metadata (100 x gb64 x 2048 =
    # 13,107,200), never emitted as --train-samples.

    arm_params = protocol.get("arm_params", {}).get(arm_id, {})
    if arm_params.get("score_space") != SCORE_SPACE:
        raise BenchError(
            f"arm {arm_id} score_space is frozen at {SCORE_SPACE!r}; "
            f"plan carries {arm_params.get('score_space')!r}."
        )
    if arm_id == "M1":
        if arm_params.get("aux_loss_coeff") != AUX_LOSS_COEFF or type(
            arm_params.get("aux_loss_coeff")
        ) is bool:
            raise BenchError(
                f"M1 aux_loss_coeff is frozen at {AUX_LOSS_COEFF}; "
                f"plan carries {arm_params.get('aux_loss_coeff')!r}."
            )
        if arm_params.get("aux_loss_scope") != AUX_LOSS_SCOPE:
            raise BenchError(
                f"M1 aux_loss_scope is frozen at {AUX_LOSS_SCOPE!r}; "
                f"plan carries {arm_params.get('aux_loss_scope')!r}."
            )
        load_balancing_type = LOAD_BALANCING_AUX_LOSS
        aux_loss_coeff = str(AUX_LOSS_COEFF)
    else:
        load_balancing_type = LOAD_BALANCING_NONE
        aux_loss_coeff = "0.0"
    model = protocol["model"]
    base_args: list[str] = [
        FLAG_NUM_EXPERTS, str(model["experts"]),
        FLAG_NUM_LAYERS, str(model["moe_layers"]),
        FLAG_HIDDEN_SIZE, str(model["hidden_size"]),
        FLAG_ROUTER_TOPK, str(model["top_k"]),
        FLAG_SEQ_LENGTH, str(model["sequence_length"]),
        FLAG_SCORE_FUNCTION, FLAG_SCORE_SIGMOID,
        FLAG_LOAD_BALANCING_TYPE, load_balancing_type,
        FLAG_AUX_LOSS_COEFF, aux_loss_coeff,
        FLAG_TOKENIZER_TYPE, FLAG_TOKENIZER_HF,
        FLAG_TOKENIZER_MODEL, str(config.tokenizer_dir),
        FLAG_TRAIN_DATA_PATH, str(config.data_train_prefix),
        FLAG_VALID_DATA_PATH, str(config.data_valid_prefix),
        FLAG_EVAL_INTERVAL, str(EVAL_INTERVAL),
        FLAG_EVAL_ITERS, str(EVAL_ITERS),
        FLAG_TRAIN_ITERS, str(TRAIN_ITERS),
        FLAG_NUM_ATTENTION_HEADS, str(NUM_ATTENTION_HEADS),
        FLAG_MAX_POSITION_EMBEDDINGS, str(MAX_POSITION_EMBEDDINGS),
        FLAG_FFN_HIDDEN_SIZE, str(FFN_HIDDEN_SIZE),
        FLAG_MOE_FFN_HIDDEN_SIZE, str(MOE_FFN_HIDDEN_SIZE),
        FLAG_MICRO_BATCH_SIZE, str(MICRO_BATCH_SIZE),
        FLAG_GLOBAL_BATCH_SIZE, str(GLOBAL_BATCH_SIZE),
        FLAG_TRANSFORMER_IMPL, TRANSFORMER_IMPL,
        FLAG_WEIGHT_DECAY, str(WEIGHT_DECAY),
        FLAG_CLIP_GRAD, str(CLIP_GRAD),
        FLAG_HIDDEN_DROPOUT, str(HIDDEN_DROPOUT),
        FLAG_ATTENTION_DROPOUT, str(ATTENTION_DROPOUT),
        FLAG_ADAM_BETA1, str(ADAM_BETA1),
        FLAG_ADAM_BETA2, str(ADAM_BETA2),
        FLAG_ADAM_EPS, str(ADAM_EPS),
        FLAG_INIT_METHOD_STD, str(INIT_METHOD_STD),
        FLAG_POSITION_EMBEDDING_TYPE, POSITION_EMBEDDING_TYPE,
        FLAG_MOE_TOKEN_DISPATCHER_TYPE, MOE_TOKEN_DISPATCHER_TYPE,
        FLAG_MOE_TOKEN_DROP_POLICY, MOE_TOKEN_DROP_POLICY,
        FLAG_LOG_INTERVAL, str(LOG_INTERVAL),
        FLAG_LOG_THROUGHPUT,
        FLAG_DETERMINISTIC_MODE,
        FLAG_NO_GRADIENT_ACCUMULATION_FUSION,
        FLAG_NO_MASKED_SOFTMAX_FUSION,
        FLAG_NO_PERSIST_LAYER_NORM,
        FLAG_NO_BIAS_DROPOUT_FUSION,
        FLAG_NO_BIAS_GELU_FUSION,
        FLAG_SEED, str(cell.seed),
        FLAG_LR, str(LEARNING_RATE),
        FLAG_MIN_LR, str(MIN_LEARNING_RATE),
        FLAG_LR_WARMUP_ITERS, str(LR_WARMUP_ITERS),
        FLAG_LR_DECAY_ITERS, str(LR_DECAY_ITERS),
        FLAG_LR_DECAY_STYLE, LR_DECAY_STYLE,
        FLAG_FP16,
        FLAG_INITIAL_LOSS_SCALE, str(INITIAL_LOSS_SCALE),
        FLAG_DISABLE_BIAS_LINEAR,
        FLAG_RESET_POSITION_IDS,
        FLAG_RESET_ATTENTION_MASK,
        FLAG_EOD_MASK_LOSS,
        FLAG_ACCUMULATE_GRADS_FP32,
        FLAG_ATTENTION_SOFTMAX_FP32,
        FLAG_MOE_ROUTER_DTYPE, "fp32",
        # D4 --calculate-per-token-loss deliberately absent: Wave 0
        # dev-seed check decides; see FLAG_CALCULATE_PER_TOKEN_LOSS.
    ]
    if config.data_test_prefix is not None:
        base_args += [FLAG_TEST_DATA_PATH, str(config.data_test_prefix)]
    if cell.capacity_factor is not None:
        base_args += [FLAG_CAPACITY_FACTOR, str(cell.capacity_factor)]
    if arm_id in ("M2", "M3"):
        rate = arm_params.get("bias_update_rate")
        if rate is None:
            raise BenchError(f"arm {arm_id} has no frozen bias_update_rate.")
        base_args += [FLAG_BIAS_UPDATE_RATE, str(rate)]
    else:
        base_args += [FLAG_BIAS_UPDATE_RATE, "0.0"]
    if arm_id in EXPERT_BIAS_ARMS:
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
        "MOE_BENCH_PLAN_KIND": plan_kind,
        "MEGATRON_ROOT": str(config.megatron_root),
        # GPU winner (15 Dec 2026): SDPA attention patch env gate +
        # frozen allocator, as in the older pinned launcher.
        "MOE_SDPA": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if arm_id == "M1":
        env["MOE_BENCH_AUX_LOSS_COEFF"] = str(AUX_LOSS_COEFF)
    elif arm_id == "M4":
        bins = arm_params.get("histogram_bins")
        if bins != QB_HISTOGRAM_BINS or type(bins) is not int:
            raise BenchError(
                f"M4 histogram_bins is frozen at {QB_HISTOGRAM_BINS}; "
                f"plan carries {bins!r}."
            )
        env["MOE_BENCH_QB_HISTOGRAM_BINS"] = str(bins)
    elif arm_id == "M6":
        integral_gain = arm_params.get("integral_gain")
        derivative_gain = arm_params.get("derivative_gain")
        if (
            integral_gain != ID_INTEGRAL_GAIN
            or derivative_gain != ID_DERIVATIVE_GAIN
            or type(integral_gain) is bool
            or type(derivative_gain) is bool
        ):
            raise BenchError(
                f"M6 gains are frozen at Ki={ID_INTEGRAL_GAIN}, "
                f"Kd={ID_DERIVATIVE_GAIN} (sigmoid score space); plan "
                f"carries Ki={integral_gain!r}, Kd={derivative_gain!r}."
            )
        env["MOE_BENCH_ID_INTEGRAL_GAIN"] = str(integral_gain)
        env["MOE_BENCH_ID_DERIVATIVE_GAIN"] = str(derivative_gain)
    command = {
        "cell_id": cell_id,
        "arm_id": arm_id,
        "plan_kind": plan_kind,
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
    parts = [str(config.sitecustomize_dir), str(config.megatron_root)]
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    if existing_pythonpath:
        parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    from moe_bench.bench.launcher import launch

    state = launch(command["argv"], run_dir, env_extra=env, timeout_s=timeout_s)
    return {"run_dir": str(run_dir), "state": state}
