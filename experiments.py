from __future__ import annotations

from config import get_config
from train import run_ablation_suite


if __name__ == "__main__":
    run_ablation_suite(get_config("transformer"))
