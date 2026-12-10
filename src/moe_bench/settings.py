"""Typed, fail-closed configuration for the moe-bench data build.

The Hydra YAML tree under ``moe_bench/config`` is the editable surface; this
module is the typed contract the stages actually consume. Conversion from the
composed OmegaConf tree is explicit and strict: unknown keys, missing keys,
wrong scalar types, and semantically invalid combinations raise
:class:`~moe_bench.data.errors.ConfigError` before any I/O happens. Nothing in
the pipeline reads YAML directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from omegaconf import DictConfig, ListConfig, OmegaConf

from moe_bench.data.errors import ConfigError

_FULL_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

# Dataset selector registry: user-facing name -> (data group, tokenizer group).
# The groups must exist under moe_bench/config/data/ and config/tokenizer/.
# Pairing is enforced here: a dataset name always selects its tokenizer
# group too, so --dataset can never silently pair smoke data with the
# GPT-2 tokenizer (or vice versa).
DATASET_GROUPS: dict[str, tuple[str, str]] = {
    "fineweb": ("fineweb_10bt", "gpt2"),
    "smoke": ("smoke", "smoke-wordlevel"),
}


def dataset_overrides(name: str) -> list[str]:
    """Hydra group overrides selecting a dataset and its paired tokenizer.

    Raises ConfigError on unknown names; Hydra itself also fails closed
    listing the available groups.
    """
    try:
        data_group, tokenizer_group = DATASET_GROUPS[name]
    except KeyError:
        raise ConfigError(
            f"unknown dataset {name!r}; available datasets: {sorted(DATASET_GROUPS)}"
        ) from None
    return [f"data={data_group}", f"tokenizer={tokenizer_group}"]

_TOP_LEVEL_SECTIONS = ("protocol", "data", "tokenizer", "build")
# compose() may include hydra's own node; it is not part of the settings.
_ALLOWED_TOP_LEVEL = frozenset(_TOP_LEVEL_SECTIONS) | {"hydra"}


def is_full_commit_sha(value: str) -> bool:
    """True for a full 40-character lowercase hex commit SHA."""
    return bool(_FULL_COMMIT_RE.fullmatch(value))


@dataclass(frozen=True)
class ProtocolConfig:
    """Data-protocol identity (main.yaml ``protocol``)."""

    name: str
    version: int


@dataclass(frozen=True)
class SaltsConfig:
    """Versioned protocol salts used verbatim by the digest formulas."""

    shard: str
    split: str
    order: str


@dataclass(frozen=True)
class SplitFractionsConfig:
    """Document-hash split boundaries (dataset protocol section 4.2)."""

    train_max: float
    validation_max: float


@dataclass(frozen=True)
class DataConfig:
    name: str
    repo_id: str
    dataset_config: str
    source_prefix: str
    revision: str | None
    license: str
    card_url: str
    text_field: str
    id_field: str
    token_count_field: str
    salts: SaltsConfig
    split_fractions: SplitFractionsConfig
    sequence_length: int
    token_budget: int | None
    eod_appended: bool
    dedup_policy: str


@dataclass(frozen=True)
class TokenizerConfig:
    name: str
    repo_id: str
    revision: str | None
    files: tuple[str, ...]
    # EOS token string, declared when the pinned tokenizer's own config does
    # not expose eos_token_id (GPT-2's tokenizer_config.json is minimal).
    # None means "derive from the loaded tokenizer"; the EOD policy still
    # requires a resolvable EOS id at acquire time.
    eos_token: str | None = None


@dataclass(frozen=True)
class BuildConfig:
    name: str
    flush_documents: int
    flush_rows: int
    dtype: str


@dataclass(frozen=True)
class Settings:
    protocol: ProtocolConfig
    data: DataConfig
    tokenizer: TokenizerConfig
    build: BuildConfig


def load_settings(overrides: Sequence[str] | None = None) -> Settings:
    """Compose the Hydra tree and convert it to typed settings."""
    try:
        from hydra import compose, initialize_config_module

        with initialize_config_module(
            config_module="moe_bench.config", version_base="1.3"
        ):
            cfg = compose(config_name="main", overrides=list(overrides or []))
    except Exception as exc:  # hydra raises many exception types; all are config errors
        raise ConfigError(f"failed to compose moe_bench config: {exc}") from exc
    return settings_from_config(cfg)


def settings_from_config(cfg: Any) -> Settings:
    """Convert a composed DictConfig into validated settings."""
    if not isinstance(cfg, DictConfig):
        try:
            cfg = OmegaConf.create(cfg)
        except Exception as exc:
            raise ConfigError(f"config is not a mapping: {exc}") from exc
    unknown = set(cfg.keys()) - _ALLOWED_TOP_LEVEL
    if unknown:
        raise ConfigError(f"unknown top-level config keys: {sorted(unknown)}")

    protocol = _protocol_section(_section(cfg, "protocol", ("name", "version")))
    data = _data_section(
        _section(
            cfg,
            "data",
            (
                "name", "repo_id", "dataset_config", "source_prefix", "revision",
                "license", "card_url", "text_field", "id_field",
                "token_count_field", "salts", "split_fractions",
                "sequence_length", "token_budget", "eod_appended",
                "dedup",
            ),
        )
    )
    tokenizer = _tokenizer_section(
        _section(
            cfg,
            "tokenizer",
            ("name", "repo_id", "revision", "files"),
            optional=("eos_token",),
        )
    )
    build = _build_section(
        _section(cfg, "build", ("name", "flush_documents", "flush_rows", "dtype"))
    )
    return Settings(protocol=protocol, data=data, tokenizer=tokenizer, build=build)


def _section(
    cfg: DictConfig,
    name: str,
    expected: Iterable[str],
    optional: Iterable[str] = (),
) -> DictConfig:
    if name not in cfg:
        raise ConfigError(f"missing required config section {name!r}.")
    node = cfg[name]
    if not isinstance(node, DictConfig):
        raise ConfigError(f"config section {name!r} must be a mapping.")
    expected_set = set(expected)
    optional_set = set(optional)
    keys = set(node.keys())
    unknown = keys - expected_set - optional_set
    missing = expected_set - keys
    if unknown:
        raise ConfigError(f"unknown keys in config section {name!r}: {sorted(unknown)}")
    if missing:
        raise ConfigError(f"missing keys in config section {name!r}: {sorted(missing)}")
    return node


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _get_str(node: DictConfig, key: str) -> str:
    value = node[key]
    _require(isinstance(value, str) and value != "", f"{key} must be a non-empty string.")
    return str(value)


def _get_opt_str(node: DictConfig, key: str) -> str | None:
    value = node[key]
    if value is None:
        return None
    _require(isinstance(value, str) and value != "", f"{key} must be null or a non-empty string.")
    return str(value)


def _get_opt_commit(node: DictConfig, key: str) -> str | None:
    value = _get_opt_str(node, key)
    if value is not None and not is_full_commit_sha(value):
        raise ConfigError(
            f"{key} must be a full 40-character lowercase hex commit SHA "
            f"(branches and abbreviated SHAs are rejected), got {value!r}."
        )
    return value


def _get_int(node: DictConfig, key: str) -> int:
    value = node[key]
    _require(type(value) is int, f"{key} must be an integer.")
    return int(value)


def _get_opt_int(node: DictConfig, key: str) -> int | None:
    value = node[key]
    if value is None:
        return None
    _require(type(value) is int, f"{key} must be null or an integer.")
    return int(value)


def _get_float(node: DictConfig, key: str) -> float:
    value = node[key]
    _require(type(value) in (int, float), f"{key} must be a number.")
    return float(value)


def _get_bool(node: DictConfig, key: str) -> bool:
    value = node[key]
    _require(type(value) is bool, f"{key} must be a boolean.")
    return bool(value)


def _get_str_list(node: DictConfig, key: str) -> tuple[str, ...]:
    value = node[key]
    _require(
        isinstance(value, (list, tuple, ListConfig)) and len(value) > 0
        and all(isinstance(item, str) and item for item in value),
        f"{key} must be a non-empty list of non-empty strings.",
    )
    items = tuple(str(item) for item in value)
    _require(len(set(items)) == len(items), f"{key} must not contain duplicates.")
    return items


def _protocol_section(node: DictConfig) -> ProtocolConfig:
    name = _get_str(node, "name")
    version = _get_int(node, "version")
    _require(version >= 1, "protocol.version must be >= 1.")
    return ProtocolConfig(name=name, version=version)


def _data_section(node: DictConfig) -> DataConfig:
    name = _get_str(node, "name")
    repo_id = _get_str(node, "repo_id")
    dataset_config = _get_str(node, "dataset_config")
    source_prefix = _get_str(node, "source_prefix")
    _require(
        source_prefix.endswith("/") and not source_prefix.startswith("/"),
        "source_prefix must be a relative directory prefix ending with '/'.",
    )
    revision = _get_opt_commit(node, "revision")
    license_name = _get_str(node, "license")
    card_url = _get_str(node, "card_url")
    _require(
        card_url.startswith("http://") or card_url.startswith("https://"),
        "card_url must be an http(s) URL.",
    )
    text_field = _get_str(node, "text_field")
    id_field = _get_str(node, "id_field")
    token_count_field = _get_str(node, "token_count_field")

    salts_node = _section(node, "salts", ("shard", "split", "order"))
    salts = SaltsConfig(
        shard=_get_str(salts_node, "shard"),
        split=_get_str(salts_node, "split"),
        order=_get_str(salts_node, "order"),
    )
    _require(
        len({salts.shard, salts.split, salts.order}) == 3,
        "salts.shard, salts.split, and salts.order must be distinct.",
    )

    fractions_node = _section(node, "split_fractions", ("train_max", "validation_max"))
    train_max = _get_float(fractions_node, "train_max")
    validation_max = _get_float(fractions_node, "validation_max")
    _require(0.0 < train_max <= 1.0, "split_fractions.train_max must be in (0, 1].")
    _require(
        0.0 < validation_max <= 1.0, "split_fractions.validation_max must be in (0, 1]."
    )
    _require(
        train_max < validation_max,
        "split_fractions.train_max must be strictly less than validation_max.",
    )

    sequence_length = _get_int(node, "sequence_length")
    _require(sequence_length >= 1, "sequence_length must be >= 1.")
    token_budget = _get_opt_int(node, "token_budget")
    _require(token_budget is None or token_budget >= 1, "token_budget must be null or >= 1.")

    eod_appended = _get_bool(node, "eod_appended")
    _require(
        eod_appended,
        "eod_appended=false is not implemented: the pipeline declares and appends "
        "the end-of-document token consistently (dataset protocol section 5). "
        "A different EOD policy is a new data-protocol version.",
    )

    dedup_node = _section(node, "dedup", ("policy",))
    dedup_policy = _get_str(dedup_node, "policy")
    _require(
        dedup_policy == "exact-normalized-text-before-split",
        "dedup.policy must be 'exact-normalized-text-before-split' "
        "(dataset protocol section 4.1).",
    )

    return DataConfig(
        name=name,
        repo_id=repo_id,
        dataset_config=dataset_config,
        source_prefix=source_prefix,
        revision=revision,
        license=license_name,
        card_url=card_url,
        text_field=text_field,
        id_field=id_field,
        token_count_field=token_count_field,
        salts=salts,
        split_fractions=SplitFractionsConfig(
            train_max=train_max, validation_max=validation_max
        ),
        sequence_length=sequence_length,
        token_budget=token_budget,
        eod_appended=eod_appended,
        dedup_policy=dedup_policy,
    )


def _tokenizer_section(node: DictConfig) -> TokenizerConfig:
    name = _get_str(node, "name")
    repo_id = _get_str(node, "repo_id")
    revision = _get_opt_commit(node, "revision")
    files = _get_str_list(node, "files")
    for item in files:
        _require(
            not item.startswith("/") and ".." not in item.split("/"),
            f"tokenizer file {item!r} must be a relative path without '..'.",
        )
    # eos_token is optional: older configs (e.g. smoke-wordlevel) omit it.
    eos_token = _get_opt_str(node, "eos_token") if "eos_token" in node else None
    return TokenizerConfig(
        name=name, repo_id=repo_id, revision=revision, files=files, eos_token=eos_token
    )


def _build_section(node: DictConfig) -> BuildConfig:
    name = _get_str(node, "name")
    flush_documents = _get_int(node, "flush_documents")
    _require(flush_documents >= 1, "build.flush_documents must be >= 1.")
    flush_rows = _get_int(node, "flush_rows")
    _require(flush_rows >= 1, "build.flush_rows must be >= 1.")
    dtype = _get_str(node, "dtype")
    _require(dtype == "int32", "build.dtype must be 'int32' (the implemented storage dtype).")
    return BuildConfig(
        name=name, flush_documents=flush_documents, flush_rows=flush_rows, dtype=dtype
    )
