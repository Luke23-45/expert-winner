#!/usr/bin/env python3
"""
Robust config-driven builder for extracting a balanced ~500M-token subset
across all 15 FineWeb sample-10BT Parquet shards.

Requires only Python stdlib + pyarrow (optional pyyaml for .yaml configs).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

LOGGER = logging.getLogger("build_fineweb_subset")


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    suffix = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")

    if suffix == ".json":
        cfg = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "YAML config provided, but PyYAML is not installed. "
                "Use a .json config or install pyyaml."
            ) from exc
        cfg = yaml.safe_load(raw_text)
    else:
        raise ValueError(f"Unsupported config extension '{suffix}'. Use .json or .yaml.")

    if not isinstance(cfg, dict):
        raise ValueError("Top-level config must be a JSON/YAML object.")
    return cfg


def validate_config(cfg: Dict[str, Any], overwrite_cli: bool) -> Dict[str, Any]:
    required = ["data_root", "shards", "output_dir", "target_total_tokens"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    out = dict(cfg)
    out["data_root"] = Path(cfg["data_root"]).expanduser().resolve()
    out["output_dir"] = Path(cfg["output_dir"]).expanduser().resolve()

    if not out["data_root"].is_dir():
        raise NotADirectoryError(f"data_root does not exist: {out['data_root']}")

    shards = cfg["shards"]
    if not isinstance(shards, list) or not all(isinstance(s, str) and s.strip() for s in shards):
        raise ValueError("'shards' must be a non-empty list of shard path/filename strings.")

    expected_n = int(cfg.get("expected_num_shards", len(shards)))
    if len(shards) != expected_n:
        raise ValueError(
            f"Expected {expected_n} shards in config, but found {len(shards)}."
        )
    out["expected_num_shards"] = expected_n

    target_tokens = int(cfg["target_total_tokens"])
    if target_tokens <= 0:
        raise ValueError(f"'target_total_tokens' must be > 0, got {target_tokens}")
    out["target_total_tokens"] = target_tokens

    output_mode = cfg.get("output_mode", "per_shard")
    if output_mode not in {"per_shard", "single_file"}:
        raise ValueError(f"Invalid output_mode '{output_mode}'. Use 'per_shard' or 'single_file'.")
    out["output_mode"] = output_mode
    out["single_file_name"] = str(cfg.get("single_file_name", "fineweb_subset_500m.parquet"))

    strategy = cfg.get("strategy", "even_row_groups")
    if strategy not in {"even_row_groups", "prefix"}:
        raise ValueError(f"Invalid strategy '{strategy}'. Use 'even_row_groups' or 'prefix'.")
    out["strategy"] = strategy

    out["allow_recursive_lookup"] = bool(cfg.get("allow_recursive_lookup", True))
    out["compression"] = str(cfg.get("compression", "zstd"))
    out["batch_size"] = max(256, int(cfg.get("batch_size", 4096)))
    out["overwrite"] = bool(overwrite_cli or cfg.get("overwrite", False))
    out["verify_output"] = bool(cfg.get("verify_output", True))
    out["min_free_disk_gb"] = float(cfg.get("min_free_disk_gb", 3.0))

    on_dup = cfg.get("on_duplicate_id", "error")
    if on_dup not in {"error", "skip"}:
        raise ValueError(f"Invalid on_duplicate_id '{on_dup}'. Use 'error' or 'skip'.")
    out["on_duplicate_id"] = on_dup

    cols = cfg.get("columns", {})
    out["columns"] = {
        "id": str(cols.get("id", "id")),
        "text": str(cols.get("text", "text")),
        "token_count": str(cols.get("token_count", "token_count")),
        "dump": str(cols.get("dump", "dump")),
    }
    return out


def _is_within(path: Path, parent: Path) -> bool:
    try:
        Path(os.path.abspath(path)).relative_to(Path(os.path.abspath(parent)))
        return True
    except ValueError:
        return False


def resolve_shards(cfg: Dict[str, Any]) -> List[Path]:
    data_root: Path = cfg["data_root"]
    output_dir: Path = cfg["output_dir"]
    allow_recursive: bool = cfg["allow_recursive_lookup"]
    resolved: List[Path] = []

    for spec in cfg["shards"]:
        candidate = Path(spec).expanduser()
        match: Optional[Path] = None

        if candidate.is_absolute():
            if candidate.is_file():
                match = Path(os.path.abspath(candidate))
        else:
            direct = Path(os.path.abspath(data_root / candidate))
            if direct.is_file() and not _is_within(direct, output_dir):
                match = direct
            elif allow_recursive:
                hits = [
                    Path(os.path.abspath(p))
                    for p in data_root.rglob(candidate.name)
                    if p.is_file() and not _is_within(p, output_dir)
                ]
                if len(hits) == 1:
                    match = hits[0]
                elif len(hits) > 1:
                    raise ValueError(
                        f"Ambiguous shard '{spec}' under {data_root}; found {len(hits)} matches: {hits}"
                    )

        if match is None:
            raise FileNotFoundError(
                f"Could not locate shard '{spec}' under {data_root}."
            )
        if match.stat().st_size <= 0:
            raise ValueError(f"Shard file is empty (0 bytes): {match}")

        resolved.append(match)

    if len({p.resolve() for p in resolved}) != len(resolved):
        raise ValueError("Shard paths resolved with duplicates; all shards must be distinct files.")

    return resolved


def inspect_shards(
    shard_paths: Sequence[Path],
    id_col: str,
    text_col: str,
    tok_col: str,
    require_identical_schema: bool,
) -> Tuple[List[Dict[str, Any]], pa.Schema]:
    infos: List[Dict[str, Any]] = []
    base_schema: Optional[pa.Schema] = None

    for idx, path in enumerate(shard_paths):
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        names = set(schema.names)

        for req_col in (id_col, text_col, tok_col):
            if req_col not in names:
                raise KeyError(f"Shard {path.name} missing required column '{req_col}'. Found: {schema.names}")

        if base_schema is None:
            base_schema = schema
        elif require_identical_schema:
            # Compare field names & types (ignoring file-level metadata differences).
            b_types = [(f.name, f.type) for f in base_schema]
            s_types = [(f.name, f.type) for f in schema]
            if b_types != s_types:
                raise ValueError(
                    f"Schema mismatch in {path.name} for single_file mode.\n"
                    f"Expected: {b_types}\nGot: {s_types}"
                )

        num_rgs = pf.num_row_groups
        if num_rgs <= 0 or pf.metadata.num_rows <= 0:
            raise ValueError(f"Shard {path.name} has 0 rows or 0 row groups.")

        rg_tokens: List[int] = []
        rg_rows: List[int] = []
        for g in range(num_rgs):
            tbl = pf.read_row_group(g, columns=[tok_col])
            vals = tbl.column(0).to_pylist()
            rg_sum = 0
            for v in vals:
                if v is None or v < 0:
                    raise ValueError(
                        f"Invalid '{tok_col}' value ({v}) in {path.name}, row_group={g}."
                    )
                rg_sum += int(v)
            rg_tokens.append(rg_sum)
            rg_rows.append(len(vals))

        total_tokens = sum(rg_tokens)
        total_rows = sum(rg_rows)
        infos.append(
            {
                "shard_index": idx,
                "path": path,
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "num_row_groups": num_rgs,
                "total_rows": total_rows,
                "total_tokens": total_tokens,
                "rg_tokens": rg_tokens,
                "rg_rows": rg_rows,
                "schema": schema,
            }
        )
        LOGGER.info(
            "Inspected [%02d/%02d] %-18s | rows=%9d | tokens=%11d | rgs=%d",
            idx + 1,
            len(shard_paths),
            path.name,
            total_rows,
            total_tokens,
            num_rgs,
        )

    assert base_schema is not None
    return infos, base_schema


def allocate_shard_quotas(shard_totals: Sequence[int], target_total: int) -> List[int]:
    available = sum(shard_totals)
    if available < target_total:
        raise ValueError(
            f"Requested target_total_tokens={target_total:,}, but total available across "
            f"shards is only {available:,}."
        )

    n = len(shard_totals)
    quotas = [0] * n
    remaining = target_total

    while remaining > 0:
        eligible = [i for i in range(n) if quotas[i] < shard_totals[i]]
        if not eligible:
            break
        share = remaining // len(eligible)
        if share == 0:
            for i in eligible[:remaining]:
                quotas[i] += 1
            remaining = 0
            break

        added = 0
        for i in eligible:
            take = min(shard_totals[i] - quotas[i], share)
            quotas[i] += take
            added += take
        remaining -= added

    if sum(quotas) != target_total:
        raise RuntimeError(f"Internal quota allocation error: {sum(quotas)} != {target_total}")
    return quotas


def _strided_order(items: Sequence[int], est_needed: int) -> List[int]:
    if not items:
        return []
    stride = max(1, len(items) // max(1, est_needed))
    ordered: List[int] = []
    for offset in range(stride):
        ordered.extend(items[offset::stride])
    return ordered


def select_row_groups(
    rg_tokens: Sequence[int],
    quota: int,
    strategy: str,
) -> Tuple[List[int], List[int]]:
    num_rgs = len(rg_tokens)
    if quota <= 0:
        return [], list(range(num_rgs))

    total_tok = sum(rg_tokens)
    if quota >= total_tok:
        return list(range(num_rgs)), []

    if strategy == "prefix":
        chosen: List[int] = []
        acc = 0
        for g in range(num_rgs):
            chosen.append(g)
            acc += rg_tokens[g]
            if acc >= quota:
                break
        chosen_set = set(chosen)
        unused = [g for g in range(num_rgs) if g not in chosen_set]
        return chosen, unused

    # strategy == "even_row_groups"
    mean_rg = total_tok / max(1, num_rgs)
    est_rgs = min(num_rgs, max(1, math.ceil(quota / max(1.0, mean_rg))))

    # Strictly increasing, evenly spaced initial row-group indices.
    primary = [(k * num_rgs) // est_rgs for k in range(est_rgs)]
    primary_set = set(primary)
    rest = [g for g in range(num_rgs) if g not in primary_set]

    acc = 0
    chosen = []
    for g in primary:
        chosen.append(g)
        acc += rg_tokens[g]
        if acc >= quota:
            break

    if acc < quota and rest:
        extra_needed = math.ceil((quota - acc) / max(1.0, mean_rg))
        for g in _strided_order(rest, extra_needed):
            chosen.append(g)
            acc += rg_tokens[g]
            if acc >= quota:
                break

    chosen_set = set(chosen)
    unused = [g for g in range(num_rgs) if g not in chosen_set]
    return sorted(chosen), unused


def write_shard_subset(
    shard_info: Dict[str, Any],
    quota: int,
    strategy: str,
    writer: pq.ParquetWriter,
    batch_size: int,
    id_col: str,
    tok_col: str,
    seen_ids: set[bytes],
    on_duplicate_id: str,
) -> Dict[str, Any]:
    path: Path = shard_info["path"]
    rg_tokens: List[int] = shard_info["rg_tokens"]
    chosen_rgs, unused_rgs = select_row_groups(rg_tokens, quota, strategy)
    rg_plan = chosen_rgs + unused_rgs

    pf = pq.ParquetFile(path)
    written_tokens = 0
    written_rows = 0
    skipped_dups = 0
    rgs_used = 0

    for rg_idx in rg_plan:
        if written_tokens >= quota:
            break
        rgs_used += 1

        for batch in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx]):
            ids = batch.column(id_col).to_pylist()
            toks = batch.column(tok_col).to_pylist()

            keep_indices: List[int] = []
            batch_tokens = 0
            hit_quota = False

            for idx, (doc_id, tok) in enumerate(zip(ids, toks)):
                if doc_id is None or not isinstance(doc_id, str) or not doc_id:
                    raise ValueError(f"Empty/null '{id_col}' in {path.name} row_group={rg_idx}.")
                if tok is None or tok < 0:
                    raise ValueError(f"Invalid '{tok_col}' ({tok}) in {path.name} row_group={rg_idx}.")

                digest = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=16).digest()
                if digest in seen_ids:
                    if on_duplicate_id == "error":
                        raise ValueError(f"Duplicate document id '{doc_id}' found in {path.name}.")
                    skipped_dups += 1
                    continue

                seen_ids.add(digest)
                keep_indices.append(idx)
                batch_tokens += int(tok)

                if written_tokens + batch_tokens >= quota:
                    hit_quota = True
                    break

            if keep_indices:
                if len(keep_indices) == batch.num_rows:
                    out_batch = batch
                elif skipped_dups == 0 and keep_indices[-1] == len(keep_indices) - 1:
                    out_batch = batch.slice(0, len(keep_indices))
                else:
                    out_batch = batch.take(keep_indices)

                writer.write_table(pa.Table.from_batches([out_batch], schema=batch.schema))
                written_rows += out_batch.num_rows
                written_tokens += batch_tokens

            if hit_quota:
                break

    return {
        "shard_name": shard_info["name"],
        "source_path": str(path),
        "quota_tokens": quota,
        "selected_rgs_initial": len(chosen_rgs),
        "rgs_actually_touched": rgs_used,
        "rows_written": written_rows,
        "tokens_written": written_tokens,
        "duplicate_ids_skipped": skipped_dups,
    }


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_parquet_output(
    path: Path,
    tok_col: str,
    dump_col: Optional[str],
) -> Dict[str, Any]:
    pf = pq.ParquetFile(path)
    cols = [tok_col]
    has_dump = bool(dump_col and dump_col in pf.schema_arrow.names)
    if has_dump and dump_col:
        cols.append(dump_col)

    total_rows = 0
    total_tokens = 0
    dump_counts: Counter[str] = Counter()

    for g in range(pf.num_row_groups):
        tbl = pf.read_row_group(g, columns=cols)
        toks = tbl.column(tok_col).to_pylist()
        total_rows += len(toks)
        total_tokens += sum(int(t) for t in toks)
        if has_dump and dump_col:
            dumps = tbl.column(dump_col).to_pylist()
            dump_counts.update(str(d) for d in dumps)

    if total_rows != pf.metadata.num_rows:
        raise RuntimeError(
            f"Row-count verification failed for {path.name}: {total_rows} != {pf.metadata.num_rows}"
        )

    return {
        "file": path.name,
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "num_rows": total_rows,
        "total_tokens": total_tokens,
        "num_row_groups": pf.num_row_groups,
        "unique_dumps": len(dump_counts) if has_dump else None,
        "top_dumps": dict(dump_counts.most_common(10)) if has_dump else None,
    }


def check_free_disk(output_dir: Path, min_free_gb: float) -> float:
    probe = output_dir if output_dir.exists() else output_dir.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise OSError(
            f"Insufficient free disk at {probe}: {free_gb:.2f} GiB free, "
            f"need >= {min_free_gb:.2f} GiB."
        )
    return free_gb


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        existing = list(output_dir.iterdir())
        if existing and not overwrite:
            raise FileExistsError(
                f"Output directory is non-empty ({len(existing)} entries): {output_dir}. "
                "Set 'overwrite': true or pass --overwrite."
            )
    else:
        output_dir.mkdir(parents=True, exist_ok=True)


def run(cfg: Dict[str, Any], dry_run: bool) -> int:
    t0 = time.monotonic()
    shard_paths = resolve_shards(cfg)
    cols = cfg["columns"]
    single_mode = cfg["output_mode"] == "single_file"

    LOGGER.info(
        "Resolved %d shards under %s (mode=%s, strategy=%s, target=%s tokens)",
        len(shard_paths),
        cfg["data_root"],
        cfg["output_mode"],
        cfg["strategy"],
        f"{cfg['target_total_tokens']:,}",
    )

    shard_infos, base_schema = inspect_shards(
        shard_paths=shard_paths,
        id_col=cols["id"],
        text_col=cols["text"],
        tok_col=cols["token_count"],
        require_identical_schema=single_mode,
    )

    shard_totals = [info["total_tokens"] for info in shard_infos]
    quotas = allocate_shard_quotas(shard_totals, cfg["target_total_tokens"])

    total_avail = sum(shard_totals)
    LOGGER.info(
        "Total available across %d shards: %s tokens | Target: %s tokens",
        len(shard_infos),
        f"{total_avail:,}",
        f"{sum(quotas):,}",
    )

    for info, q in zip(shard_infos, quotas):
        chosen_rgs, _ = select_row_groups(info["rg_tokens"], q, cfg["strategy"])
        est_rg_tok = sum(info["rg_tokens"][g] for g in chosen_rgs)
        LOGGER.info(
            "Plan [%02d/%02d] %-18s | quota=%10d | selected_rgs=%3d/%d (rg_sum=%10d)",
            info["shard_index"] + 1,
            len(shard_infos),
            info["name"],
            q,
            len(chosen_rgs),
            info["num_row_groups"],
            est_rg_tok,
        )

    free_gb = check_free_disk(cfg["output_dir"], cfg["min_free_disk_gb"])
    LOGGER.info("Free disk at %s: %.2f GiB", cfg["output_dir"], free_gb)

    if dry_run:
        LOGGER.info("Dry-run complete. No files were written.")
        return 0

    prepare_output_dir(cfg["output_dir"], cfg["overwrite"])

    seen_ids: set[bytes] = set()
    shard_stats: List[Dict[str, Any]] = []
    output_files: List[Path] = []
    tmp_files: List[Path] = []

    try:
        if cfg["output_mode"] == "per_shard":
            for info, quota in zip(shard_infos, quotas):
                out_path = cfg["output_dir"] / info["name"]
                tmp_path = out_path.with_suffix(".parquet.tmp")
                tmp_files.append(tmp_path)
                if tmp_path.exists():
                    tmp_path.unlink()

                writer = pq.ParquetWriter(
                    tmp_path,
                    info["schema"],
                    compression=cfg["compression"],
                    use_dictionary=True,
                )
                try:
                    st = write_shard_subset(
                        shard_info=info,
                        quota=quota,
                        strategy=cfg["strategy"],
                        writer=writer,
                        batch_size=cfg["batch_size"],
                        id_col=cols["id"],
                        tok_col=cols["token_count"],
                        seen_ids=seen_ids,
                        on_duplicate_id=cfg["on_duplicate_id"],
                    )
                finally:
                    writer.close()

                tmp_path.replace(out_path)
                tmp_files.remove(tmp_path)
                output_files.append(out_path)
                shard_stats.append(st)
                LOGGER.info(
                    "Wrote %-18s | rows=%7d | tokens=%10d (quota=%10d)",
                    out_path.name,
                    st["rows_written"],
                    st["tokens_written"],
                    quota,
                )
        else:
            out_path = cfg["output_dir"] / cfg["single_file_name"]
            tmp_path = out_path.with_suffix(".parquet.tmp")
            tmp_files.append(tmp_path)
            if tmp_path.exists():
                tmp_path.unlink()

            writer = pq.ParquetWriter(
                tmp_path,
                base_schema,
                compression=cfg["compression"],
                use_dictionary=True,
            )
            try:
                for info, quota in zip(shard_infos, quotas):
                    st = write_shard_subset(
                        shard_info=info,
                        quota=quota,
                        strategy=cfg["strategy"],
                        writer=writer,
                        batch_size=cfg["batch_size"],
                        id_col=cols["id"],
                        tok_col=cols["token_count"],
                        seen_ids=seen_ids,
                        on_duplicate_id=cfg["on_duplicate_id"],
                    )
                    shard_stats.append(st)
                    LOGGER.info(
                        "Appended %-18s | rows=%7d | tokens=%10d",
                        info["name"],
                        st["rows_written"],
                        st["tokens_written"],
                    )
            finally:
                writer.close()

            tmp_path.replace(out_path)
            tmp_files.remove(tmp_path)
            output_files.append(out_path)

    finally:
        for leftover_tmp in tmp_files:
            if leftover_tmp.exists():
                leftover_tmp.unlink()

    verified_files: List[Dict[str, Any]] = []
    if cfg["verify_output"]:
        LOGGER.info("Verifying %d output Parquet file(s)...", len(output_files))
        for out_path in output_files:
            v = verify_parquet_output(
                out_path,
                tok_col=cols["token_count"],
                dump_col=cols["dump"],
            )
            verified_files.append(v)

        total_rows_verified = sum(v["num_rows"] for v in verified_files)
        total_toks_verified = sum(v["total_tokens"] for v in verified_files)
        total_bytes_verified = sum(v["size_bytes"] for v in verified_files)
        LOGGER.info(
            "Verified subset: files=%d | rows=%s | tokens=%s | size=%.2f GiB",
            len(verified_files),
            f"{total_rows_verified:,}",
            f"{total_toks_verified:,}",
            total_bytes_verified / (1024 ** 3),
        )
    else:
        total_rows_verified = sum(s["rows_written"] for s in shard_stats)
        total_toks_verified = sum(s["tokens_written"] for s in shard_stats)
        total_bytes_verified = sum(p.stat().st_size for p in output_files)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "config": {
            **cfg,
            "data_root": str(cfg["data_root"]),
            "output_dir": str(cfg["output_dir"]),
        },
        "summary": {
            "num_input_shards": len(shard_infos),
            "total_input_tokens": total_avail,
            "target_total_tokens": cfg["target_total_tokens"],
            "total_rows_written": total_rows_verified,
            "total_tokens_written": total_toks_verified,
            "total_output_bytes": total_bytes_verified,
        },
        "per_shard": shard_stats,
        "verified_outputs": verified_files,
    }

    manifest_path = cfg["output_dir"] / "subset_manifest.json"
    manifest_tmp = cfg["output_dir"] / "subset_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(manifest_path)

    if verified_files:
        sums_lines = [f"{v['sha256']}  {v['file']}\n" for v in verified_files]
        sums_lines.append(f"{sha256_file(manifest_path)}  {manifest_path.name}\n")
        sums_path = cfg["output_dir"] / "SHA256SUMS.txt"
        sums_tmp = cfg["output_dir"] / "SHA256SUMS.txt.tmp"
        sums_tmp.write_text("".join(sums_lines), encoding="utf-8")
        sums_tmp.replace(sums_path)

    LOGGER.info("Done in %.2fs. Manifest saved to %s", time.monotonic() - t0, manifest_path)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a deterministic ~500M-token subset across 15 FineWeb Parquet shards."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON or YAML subset config file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate shards, inspect token counts, and print plan without writing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing non-empty output_dir.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    try:
        raw_cfg = load_config(args.config)
        cfg = validate_config(raw_cfg, overwrite_cli=args.overwrite)
        return run(cfg, dry_run=args.dry_run)
    except Exception as exc:
        LOGGER.error("Failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
