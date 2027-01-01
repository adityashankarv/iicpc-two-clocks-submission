"""Drafts on Two Clocks: request scheduler and engines for the IICPC Algorithmic Inference track."""

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DRAFT = "Qwen/Qwen2.5-0.5B"
DRAFT_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CHUNK = 128  # reference/oracle prefill chunk size; keeping it preserves exact numerics
