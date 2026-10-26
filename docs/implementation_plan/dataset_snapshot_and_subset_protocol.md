# Dataset snapshot, subset, and token-order protocol

**Status:** proposed data protocol for the real-workload benchmark; no dataset has been downloaded, preprocessed, or frozen for a scientific run by this document.
**Recommended primary source:** `HuggingFaceFW/fineweb`, configuration `sample-10BT`.
**Decision still required before treatment runs:** record the full dataset commit SHA, final selected-file manifest, tokenizer commit, split manifest, and final training-token budget. Gate 0 freezes the source snapshot and selection rules; a baseline-only pilot then determines the feasible budget and final subset size.
**Research review date:** 2026-10-19.

This document specifies how to use a small, fixed portion of a public pretraining corpus while keeping the requested/admitted controller comparison paired and reproducible. It complements [the real-workload benchmark protocol](real_workload_benchmark_protocol.md). It is a plan, not evidence that these data-processing steps have run.

## 1. Dataset decision

Use the broad-domain English web corpus **FineWeb**, from the Hugging Face dataset repository [`HuggingFaceFW/fineweb`](https://huggingface.co/datasets/HuggingFaceFW/fineweb), and use its **`sample-10BT`** configuration as the finite source pool. Do not use FineWeb-Edu as the primary corpus. FineWeb is derived from Common Crawl and is intended as general pretraining data; FineWeb-Edu applies an educational-content filter and was evaluated particularly on knowledge- and reasoning-oriented benchmarks. Choosing the broad corpus avoids making the primary training distribution deliberately education-heavy.

The current FineWeb card describes `sample-10BT` as a random subset of about 10 billion GPT-2 tokens and 27.6 GB, sampled from the larger FineWeb sample. This is a source-card estimate, not the experiment's token budget or a fixed byte count. The actual experiment must record the pinned revision, selected file list, file hashes, and byte totals. The dataset card lists ODC-By 1.0; preserve the dataset attribution and licensing information in the data manifest.

**Important:** `sample-10BT` is a source pool, not a requirement to train for 10 billion tokens or download and retain every upstream file. The actual token budget is selected after the no-balancing baseline pilot and then frozen for all treatment arms. The number of tokens is counted with the experiment's pinned model tokenizer, not FineWeb's GPT-2 `token_count` field.

## 2. Principles for the benchmark

1. **Immutable source identity.** Never identify data as `main`, `latest`, or only by a dataset name. Resolve the dataset repository to a full commit SHA and record it. Hugging Face supports loading and downloading a dataset at an exact repository revision; the full revision is the reproducible identity.
2. **One data build for every arm.** Acquire, select, deduplicate, split, tokenize, pack, and index the corpus once. All paired arms read the exact same preprocessed files and index/order mapping. Do not stream a fresh sample independently for each controller.
3. **Selection independent of outcomes.** Choose the subset and training-token budget using a predeclared rule and baseline-only resource pilot. Never inspect requested-versus-admitted treatment outcomes to pick documents, shards, token budget, or validation checkpoints.
4. **Document-level split integrity.** Assign a document wholly to train, validation, or test before packing sequences. No document, exact duplicate, or packed cross-boundary text may leak across splits.
5. **Exact input parity.** Within each paired seed, the controller arms see the same sequence of token IDs, batch boundaries, sample count, and evaluation examples. Model states can diverge after routing treatments differ; matching data does not imply bitwise-identical training trajectories.
6. **Provenance is part of the result.** Preserve a manifest, preprocessing source hash, tokenizer hash, split ID hashes, per-shard checksums, token counts, Megatron index hashes, and the final run-plan hash.

## 3. Gate 0: freeze the source snapshot

Before the baseline pilot, freeze the source identity and the rules that will determine both the pilot subset and final subset. The final training-token budget is deliberately set after the pilot, then frozen before any requested/admitted treatment result is inspected.

1. Query the Hugging Face Hub for repository metadata and resolve `HuggingFaceFW/fineweb` to a full 40-character dataset commit SHA. Do not put a moving branch or abbreviated SHA in the manifest.
2. Confirm that the pinned revision contains `sample/10BT/` and record the complete relative Parquet path listing and Hub-provided hashes/sizes. Save the dataset card at that revision, repository URL, resolved commit, access date, declared license, and acquisition-tool versions. The complete listing is the source manifest; the final selected-file manifest is written after the baseline pilot using the frozen rule below.
3. Verify every acquired file against the Hub metadata. Store `source_files.jsonl` with one row per acquired file: relative path, byte count, Hub hash if exposed, local SHA-256, and download result. Fail closed on missing, extra, or mismatched files.
4. Store data outside the Git working tree. The compact manifests and preprocessing code are reviewable; raw source and tokenized data are not committed.

Use `snapshot_download` or `hf_hub_download` with `repo_type="dataset"`, the full pinned `revision`, and explicit `allow_patterns` for the chosen files. This allows the acquisition step to request only the files in the reviewed manifest. Avoid downloading the entire FineWeb repository. Do not rely on the Hub cache as the only provenance record.

### Source-file selection rule

Do not simply take the first N file paths. Prefer acquiring the complete `sample-10BT` pool for one-time preprocessing if storage and I/O allow it. If resource limits require a shard subset, choose pilot and final shards with this predeclared deterministic rule: compute `SHA256(UTF8("moe-feedback-shard-v1" + NUL + dataset_commit + NUL + relative_path))` for every shard; sort ascending by digest bytes, breaking ties by UTF-8 relative path; then consume shards in that order until the pinned model tokenizer confirms enough usable tokens for the pilot or final budget plus the exact maximum sequence/batch remainder. The final selected shard list and token count are frozen before treatment runs. Do not estimate final training tokens from FineWeb's GPT-2 `token_count` when the model tokenizer is known. The source is already a random FineWeb sample; shard-level selection is still a cluster sample, so report selected shards and do not claim equivalence to a document-uniform sample of all FineWeb.

The deterministic hash order avoids dependence on upstream filename ordering; it does not guarantee statistical representativeness of the shard subset. If the source metadata cannot estimate token supply well enough to select K, acquire the complete pool for preprocessing and reduce the *training token budget*, rather than choosing shards after viewing model outcomes. In either case, every final run uses only the frozen local preprocessed subset; no per-arm network streaming is allowed.

## 4. Gate 1: deterministic document selection and splits

FineWeb provides document-level identifiers and metadata. Use the stable source document `id` as the primary key. Normalize it only as specified in the preprocessing code and retain it in a sidecar manifest; never use input row order as document identity. If an input record lacks a usable ID, form a fallback ID as SHA-256 of a documented UTF-8 normalization of its text and record that fallback was used.

### 4.1 Canonical text and duplicate handling

For deterministic hashing, define canonical document text as Unicode NFC normalization followed by conversion of CRLF and bare CR line endings to LF, encoded as UTF-8. Do not trim whitespace, case-fold, strip markup, or apply other normalization unless the protocol version explicitly changes. Hash these canonical bytes with SHA-256. Keep original source text for tokenization unless the model's documented input pipeline requires a separately declared transformation; record both transformations and their code hash.

- Keep the source's own filtering and deduplication as part of the pinned source version; do not silently add quality filters.
- Before the split, remove exact duplicate normalized documents within the selected pool using a content hash. For collisions, retain the record with lexicographically smallest stable source ID and log every discarded ID.
- Run a train/validation/test cross-split exact-duplicate audit on normalized text hashes. If any cross-split duplicate remains, fail the manifest build.
- Do not claim near-duplicate decontamination unless a named, versioned near-duplicate algorithm and threshold are run and its outputs are saved. If an external evaluation benchmark is used, report the overlap audit and whether it is exact-only or near-duplicate-aware.

### 4.2 Stable split assignment

Assign each unique document using a fixed, recorded split salt and a stable digest. The `document_id` bytes below are the UTF-8 encoding of the source ID as stored; the fallback ID, when needed, is the lowercase hexadecimal SHA-256 digest of canonical text bytes.

```text
digest = SHA256(UTF8("moe-feedback-data-split-v1" + NUL + dataset_commit + NUL + document_id))
u = unsigned_big_endian_integer(digest[0:8])
u / 2^64 < 0.98       -> train
0.98 <= u / 2^64 < .99 -> validation
otherwise              -> test
```

The nominal split is 98/1/1 by document ID, not by bytes or tokens. The NUL separators, UTF-8 encoding, digest, byte slice, and big-endian conversion make the rule unambiguous across languages. Report realized document counts and realized tokenizer-token counts for each split. The test split is held until final reporting; use validation only for predeclared checkpoint and pilot decisions. The exact split salt and boundaries are versioned and cannot change between arms.

If the model tokenizer or available pool yields too few validation/test tokens for stable evaluation, change the split only before treatment runs, increment the data-protocol version, regenerate all manifests, and explain the change. Do not tune split ratios from controller outcomes.

## 5. Gate 2: select a feasible, reproducible training subset

The final subset should be large enough to supply the full training-token budget without repeating documents. Run a short baseline-only pilot on a separate, deterministically selected pilot subset. Use it to measure throughput, memory, loss behavior, and validation variation, then choose the feasible final token budget and checkpoint cadence. The pilot may not compare requested/admitted treatment outcomes. Apply the frozen shard and document rules to create the final subset, then hash and freeze its manifest before launching any treatment arm.

Use this build sequence:

1. Apply the frozen document split and duplicate rule.
2. Tokenize train, validation, and test documents using the exact tokenizer that the model run will use. Record tokenizer repository, full revision, tokenizer-file hashes, special-token IDs, normalization behavior, and any dependency versions.
3. Append the declared end-of-document token consistently. Use the exact same document packing/truncation rule in all splits. Never pack a train document into a validation or test sequence.
4. Compute exact token counts with the model tokenizer. The FineWeb `token_count` metadata is useful for planning but is not the authoritative count for this experiment.
5. Establish a deterministic train-document order by sorting on `SHA256(UTF8("moe-feedback-data-order-v1" + NUL + decimal_seed + NUL + document_id))`, with document ID as a collision tie-breaker. For each paired controller seed, materialize the same ordered token stream. Different seeds may use different predeclared orders, but both controllers within a seed must use identical order.
6. Retain enough ordered training tokens for the preregistered run budget plus the final incomplete-sequence/batch remainder. Fail if the selected pool cannot supply the budget without repetition. Record the exact number of documents and token IDs retained.
7. Build Megatron-compatible indexed data once per tokenizer/configuration and split. Store the `.bin`/`.idx` files, preprocessing logs, sample counts, and SHA-256 hashes outside Git. Do not separately preprocess each arm.

The final exact token budget, global batch size, sequence length, tokenizer, EOD policy, and data-order seed are written into the frozen run plan after the baseline pilot and before treatment runs. Keep model architecture, tokenizer, global batch, sequence packing, and number of training tokens identical across all arms.

## 6. Megatron input order and paired fairness

Use the pinned Megatron revision's dataset and sampler implementation, not a newly introduced loader for one treatment arm. Megatron's dataset path constructs document/sample/shuffle indices from the dataset, split, sample count, sequence length, and seed; its loader documentation describes deterministic index mappings and data-parallel sharding. The exact behavior must be checked against the experiment's pinned SHA because the upstream `main` documentation can move.

For each paired seed:

- start every arm from the same saved initialization checkpoint;
- use identical preprocessed split prefixes, tokenizer, sequence length, global batch size, data seed, and training token count;
- prebuild the Megatron dataset cache once and record the hashes of document, sample, and shuffle index arrays (or the equivalent cache manifest exposed by the pinned version);
- verify that the first several batches and a deterministic sample of later batches have identical token IDs across arms before the full run;
- record consumed samples/tokens at every checkpoint and require equality across paired arms;
- use a dedicated data sampler RNG where the pinned stack supports it; do not claim bitwise repeatability if model dropout or distributed kernels remain nondeterministic;
- keep validation examples, evaluation cadence, and loss aggregation identical across arms.

Hugging Face streaming can reduce peak storage, but its shuffle is shard ordering plus a finite example buffer, not a global random permutation. It also has resume semantics involving the shuffle buffer. Therefore, streaming is acceptable for the one-time deterministic acquisition/preprocessing pass, but the final training comparison must consume the frozen local indexed dataset/order. Do not use a fresh `IterableDataset.shuffle()` in each controller arm and call the resulting runs paired.

## 7. Validation and fail-closed checks

The data build is accepted only if all checks pass:

1. Full dataset commit SHA and all selected source files match the acquisition manifest.
2. Every source row has a unique stable document ID after the duplicate policy, and all split IDs are disjoint.
3. Exact normalized-text hashes do not overlap across train/validation/test.
4. Tokenizer revision and file hashes match the run plan; all recorded token counts were computed with that tokenizer.
5. No split sequence crosses a document or split boundary; EOD handling is identical.
6. The selected train pool contains at least the preregistered training-token budget, with no unintended sample repetition.
7. The preprocessed `.bin`/`.idx` and Megatron index/cache hashes are stable across independent rebuilds under the pinned software environment, or any nondeterminism is explained and resolved before treatment.
8. Paired arms produce the same token-ID batches and consumed-token counts for the same seed.
9. Evaluation data is never included in training and is not used to tune controller hyperparameters outside the declared validation protocol.

Any failure invalidates the affected plan and prevents paper-profile training. Rebuild under a new protocol/data-manifest version; do not repair a run in place or overwrite its artifacts.

## 8. Required data manifest

Commit a small manifest with at least:

```yaml
protocol: moe-feedback-data-v1
dataset:
  repo_id: HuggingFaceFW/fineweb
  config: sample-10BT
  split: train
  revision: FULL_40_CHARACTER_COMMIT_SHA
  license: ODC-By-1.0
  card_url: https://huggingface.co/datasets/HuggingFaceFW/fineweb
  files_manifest: source_files.jsonl
  selected_file_count: null  # fill after baseline-only pilot and before treatment runs
  selected_document_count: null
  selected_token_count_model_tokenizer: null
selection:
  method: stable-document-hash
  duplicate_policy: exact-normalized-text-before-split
  split_salt: moe-feedback-data-split-v1
  split_document_fractions: {train: 0.98, validation: 0.01, test: 0.01}
  order_method: stable-document-hash-per-seed
tokenizer:
  repo_id: SET_WITH_MODEL
  revision: FULL_COMMIT_SHA
  files_sha256: tokenizer_files.json
  append_eod: true  # confirm against pinned model/data implementation
training:
  token_budget: null  # set after baseline-only pilot, before treatment runs
  sequence_length: 2048
  global_batch_size: SET_FROM_FROZEN_RUN_PLAN
```

The manifest is not complete while any `null` or placeholder remains. Link the resolved manifest hash from every run's `manifest.json`. Do not put private paths, credentials, or signed download URLs in the committed manifest.

## 9. Why this procedure is fair for the controller comparison

The intervention is the feedback signal/controller arm. The training corpus, exact token sequence, initialization, optimizer schedule, capacity policy, and measurement code are held fixed within each seed pair. This prevents the requested arm from seeing a different document sample, tokenizer, sample order, or effective token budget. Across seeds, data order and initialization may vary to estimate seed-level variability; each seed still forms a matched requested/admitted pair.

The corpus subset is a resource-control decision, not an experimental factor. The result must be described as a training comparison on the pinned FineWeb subset and token budget, not as a result on all of FineWeb. If the study later compares FineWeb with FineWeb-Edu, that is a separate data-by-controller factorial experiment with its own preregistration and additional compute; do not mix it into the primary signal comparison.

## 10. Benchmark evaluation parity

Training on a fixed subset does not by itself make a result directly comparable with published benchmark scores. For every reported evaluation benchmark, freeze the benchmark dataset revision/split, evaluation-harness commit, task configuration/version, prompt/template, few-shot sample IDs and order, metric implementation, generation parameters, and checkpoint-selection rule. Evaluate every controller arm with the same harness and exact examples. Report benchmark results separately from held-out FineWeb validation loss; do not use test benchmark scores to choose the token budget, controller settings, or checkpoint. If a published benchmark's canonical protocol requires a particular dataset or harness version, follow that protocol and state any deviation explicitly. Save raw predictions or per-example scores where licensing permits.

The project's primary training corpus is the same for every controller arm. Adding a second training corpus is a separate data-by-controller experiment, not a way to improve or select the primary result after observing outcomes.

## 11. Research and implementation references

- FineWeb dataset card and current configs, sample size, fields, and license: [HuggingFaceFW/fineweb README](https://huggingface.co/datasets/HuggingFaceFW/fineweb/blob/main/README.md).
- FineWeb and FineWeb-Edu construction and intended distinction: [The FineWeb Datasets paper](https://arxiv.org/abs/2406.17557).
- Pinning a dataset revision and selecting only required files: [Hugging Face Hub download guide](https://huggingface.co/docs/huggingface_hub/en/guides/download).
- Dataset `revision` support and streaming behavior: [Hugging Face Datasets loading guide](https://huggingface.co/docs/datasets/loading) and [streaming guide](https://huggingface.co/docs/datasets/stream).
- Megatron indexed datasets and sample/index mapping: [Megatron Core dataset README](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/datasets/readme.md) and [Megatron data loading guide](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/data-loading.md).
- Megatron preprocessing interface and document/EOD handling: [Megatron `preprocess_data.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/preprocess_data.py).
- Megatron deterministic-training controls: [Megatron deterministic training guide](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/deterministic-training.md); enable only if supported by the pinned stack, and still report remaining nondeterministic kernels.
- Standardized language-model task configuration and versioning: [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).

The Hugging Face and Megatron `main` documentation links are explanatory references, not run identities. The experiment's dataset and framework commits must be pinned independently in the manifest.
