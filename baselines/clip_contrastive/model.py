"""Single-hidden-layer projection model.

A small MLP that maps a raw input embedding to a lower-dimensional latent
embedding. It is trained with a supervised contrastive loss (see ``losses.py``)
so that items belonging to the same group land close together in the latent
space under cosine similarity.

The model and its hyper-parameters are persisted to a directory as two files:

    <model_dir>/model.pt      # torch.save(state_dict())
    <model_dir>/config.json   # the ConfigSingleHiddenLayerModel fields

so it can be rebuilt from disk without any external configuration.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Self

import torch
from torch import nn

MODEL_WEIGHT_FILE_NAME = "model.pt"
MODEL_CONFIG_FILE_NAME = "config.json"


@dataclass
class ConfigSingleHiddenLayerModel:
    """Hyper-parameters that fully determine the model architecture."""

    input_dim: int
    output_dim: int
    hidden_dim: int
    dropout: float = 0.0
    layer_norm: bool = False


class SingleHiddenLayerModel(nn.Module):
    """``input_dim -> hidden_dim -> [LayerNorm] -> ReLU -> [Dropout] -> output_dim``."""

    def __init__(self, config: ConfigSingleHiddenLayerModel):
        super().__init__()
        self.config = config

        layers: List[nn.Module] = [nn.Linear(config.input_dim, config.hidden_dim)]
        if config.layer_norm:
            layers.append(nn.LayerNorm(config.hidden_dim))
        layers.append(nn.ReLU())
        if config.dropout > 0:
            layers.append(nn.Dropout(p=config.dropout))
        layers.append(nn.Linear(config.hidden_dim, config.output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def save(self, model_dir: Path) -> List[Path]:
        """Persist weights (``model.pt``) and config (``config.json``)."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / MODEL_WEIGHT_FILE_NAME
        config_path = model_dir / MODEL_CONFIG_FILE_NAME
        torch.save(self.state_dict(), model_path)
        with config_path.open("w") as f:
            json.dump(asdict(self.config), f, indent=2)
        return [model_path, config_path]

    @classmethod
    def from_disk(cls, model_dir: Path, device: Optional[str] = None) -> Self:
        """Rebuild the model from ``config.json`` + ``model.pt`` and set it to eval mode."""
        model_dir = Path(model_dir)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        with (model_dir / MODEL_CONFIG_FILE_NAME).open() as f:
            config = ConfigSingleHiddenLayerModel(**json.load(f))
        model = cls(config)
        state_dict = torch.load(model_dir / MODEL_WEIGHT_FILE_NAME, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        return model
