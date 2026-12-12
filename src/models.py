"""Deep tabular neural architectures and portable ensemble loader."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Dict, Tuple

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from src.calibration import apply_temperature  # noqa: E402
from src.data import REPO_ROOT  # noqa: E402
from src.features import PortableNeuralPreprocessor  # noqa: E402

DEFAULT_MODELS_DIR = REPO_ROOT / "models"
ENSEMBLE_WEIGHTS: Tuple[float, float, float] = (0.8, 0.1, 0.1)


class ResidualBlock(nn.Module):
    """Two-layer residual MLP block with BatchNorm and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.fc(x))


class ExoplanetResNetMLP(nn.Module):
    """Residual Multi-Layer Perceptron for standardized tabular KOI features."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.block1 = ResidualBlock(hidden_dim, dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.block1(self.stem(x))).squeeze(-1)


class ExoplanetFTTransformer(nn.Module):
    """Feature Tokenizer Self-Attention Transformer for tabular KOI features."""

    def __init__(
        self,
        in_features: int,
        d_token: int = 32,
        n_blocks: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_token = d_token
        self.weight = nn.Parameter(torch.randn(in_features, d_token) * 0.02)
        self.bias = nn.Parameter(torch.zeros(in_features, d_token))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_blocks,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1)
        encoded = self.encoder(seq)
        return self.head(encoded[:, 0, :]).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


@dataclass
class LoadedEnsemble:
    """Portable wrapper around exported XGBoost, ResNet-MLP, and FT-Transformer artifacts."""

    xgb_booster: xgb.Booster
    preprocessor: PortableNeuralPreprocessor
    resnet_model: ExoplanetResNetMLP
    resnet_temperature: float
    ft_model: ExoplanetFTTransformer
    ft_temperature: float
    device: torch.device
    weights: Tuple[float, float, float] = ENSEMBLE_WEIGHTS

    @classmethod
    def from_directory(
        cls,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        device: str | torch.device = "cpu",
    ) -> "LoadedEnsemble":
        directory = Path(models_dir)
        torch_device = torch.device(device)

        # Single-threaded Booster avoids dual-libomp collisions with PyTorch on macOS ARM64.
        booster = xgb.Booster(params={"nthread": 1})
        booster.load_model(str(directory / "final_xgboost_model.json"))

        preprocessor = PortableNeuralPreprocessor.from_json(
            directory / "final_neural_preprocessor_stats.json"
        )

        rn_ckpt = torch.load(
            directory / "final_resnet_mlp.pt",
            map_location=torch_device,
            weights_only=True,
        )
        resnet = ExoplanetResNetMLP(int(rn_ckpt["in_features"])).to(torch_device)
        resnet.load_state_dict(rn_ckpt["model_state_dict"])
        resnet.eval()

        ft_ckpt = torch.load(
            directory / "final_ft_transformer.pt",
            map_location=torch_device,
            weights_only=True,
        )
        ft = ExoplanetFTTransformer(int(ft_ckpt["in_features"])).to(torch_device)
        ft.load_state_dict(ft_ckpt["model_state_dict"])
        ft.eval()

        return cls(
            xgb_booster=booster,
            preprocessor=preprocessor,
            resnet_model=resnet,
            resnet_temperature=float(rn_ckpt["temperature"]),
            ft_model=ft,
            ft_temperature=float(ft_ckpt["temperature"]),
            device=torch_device,
        )

    def predict_all(self, features_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return calibrated positive-class probabilities for each model and the locked ensemble."""
        ordered = features_df[self.preprocessor.feature_names]
        dmat = xgb.DMatrix(ordered, nthread=1)
        xgb_probs = self.xgb_booster.predict(dmat).astype(np.float64)

        scaled = self.preprocessor.transform(ordered)
        tensor_x = torch.tensor(scaled, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            rn_logits = self.resnet_model(tensor_x).cpu().numpy()
            ft_logits = self.ft_model(tensor_x).cpu().numpy()

        rn_probs = apply_temperature(rn_logits, self.resnet_temperature)
        ft_probs = apply_temperature(ft_logits, self.ft_temperature)

        w_xgb, w_rn, w_ft = self.weights
        ens_probs = w_xgb * xgb_probs + w_rn * rn_probs + w_ft * ft_probs

        return {
            "xgboost": xgb_probs,
            "resnet_mlp": rn_probs,
            "ft_transformer": ft_probs,
            "ensemble": ens_probs,
        }
