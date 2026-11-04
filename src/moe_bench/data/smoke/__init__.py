"""Smoke datamodule (Phase 1).

A dataset's source + tokenizer + build configuration for the local
smoke corpus, producing the same build layout the FineWeb path
produces. See docs/implementation_plan/smoke_datamodule_plan.md.

Phase 1 note: tokenization still uses the module-owned word-level
encoder (see tokenizer.py) through the pipeline's documented
injection point. Phase 2 replaces it with a real HuggingFace
WordLevel tokenizer.json so the CLI `tokenize` leaf and Megatron
load it unchanged. Nothing in this subpackage imports the prototype
scripts; the prototype is retired in Phase 4 of the plan.
"""

from __future__ import annotations
