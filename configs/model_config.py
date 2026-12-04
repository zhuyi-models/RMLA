"""Pretrained checkpoint paths used by RMLA."""

import os
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_WEIGHTS_DIR = Path("MAE_And_CLIP_Joint_Pretrain_PT")


def _checkpoint_path(environment_variable, relative_path):
    """Resolve a configured checkpoint relative to the code directory."""
    path = Path(os.environ.get(environment_variable, str(relative_path))).expanduser()
    return str(path if path.is_absolute() else _PROJECT_ROOT / path)


class ModelConfig:
    """Override checkpoint locations with environment variables."""

    Long_CLIP_Model_Path = _checkpoint_path(
        "RMLA_LONGCLIP_WEIGHTS",
        _WEIGHTS_DIR / "Long_CLIP/checkpoints/trainVisionMLP_and_LastVit_on_all_data"
        / (
            "rank0-09-14--03_39_52_epoch2-num_batches_per_epoch24922-"
            "loss11.357364654541016-longclip.pt"
        ),
    )
    InfMAE_Model_Path = _checkpoint_path(
        "RMLA_INFMAE_WEIGHTS",
        _WEIGHTS_DIR / "InfMAE/outputs/train_mae_all_data/checkpoint-299.pth",
    )
