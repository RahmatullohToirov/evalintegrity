"""Recheck item-level Olmo and Llama comparisons on MMLU-ProX."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUBJECTS = (
    "biology",
    "business",
    "chemistry",
    "computer_science",
    "economics",
    "engineering",
    "health",
    "history",
    "law",
    "math",
    "other",
    "philosophy",
    "physics",
    "psychology",
)
MODELS = ("allenai/Olmo-3-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct")
