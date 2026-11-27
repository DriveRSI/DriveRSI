from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from configs import VA_CONFIGS
from modules.initialization import (
    initialize_from_simulator,
    load_simulator_checkpoint,
    save_initialization_payload,
)
from modules.world_action_model import ModelConfig, WorldActionModel


def main() -> None:
    config = VA_CONFIGS["navsim_cfg"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-checkpoint", default=config.transformer_pretrained_model_name_or_path)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=config.seed)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = WorldActionModel(ModelConfig(video_patch_size=tuple(config.patch_size)))
    action_time_loaded = load_simulator_checkpoint(model, args.init_checkpoint)
    initialize_from_simulator(model, action_time_loaded=action_time_loaded)
    save_initialization_payload(model, args.output)
    print(f"[driversi-init] saved complete payload to {args.output} (source {args.init_checkpoint})")


if __name__ == "__main__":
    main()
