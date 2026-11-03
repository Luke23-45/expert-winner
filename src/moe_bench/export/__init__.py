"""Track B data exports: Megatron-compatible indexed datasets.

The frozen tokenized build (``tokens.bin`` + index + split assignment) is
exported to Megatron MMap indexed-dataset prefixes — one per split — so the
pinned Megatron stack consumes exactly the token stream the benchmark froze,
with no per-arm re-preprocessing (dataset protocol section 5, item 7).
"""
