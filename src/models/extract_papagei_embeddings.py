from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SOURCE_DIR = os.path.join(_PROJECT_ROOT, "src")
_PAPAGEI_DIR = os.path.join(_SOURCE_DIR, "models", "papagei-foundation-model")
for path in (_SOURCE_DIR, _PAPAGEI_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from config import DATA_PROCESSED_DIR
from models.resnet import ResNet1DMoE


def load_papagei_state_dict_on_device(model: torch.nn.Module, checkpoint_path: str, device: str) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    new_state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in checkpoint.items()
    }
    model.load_state_dict(new_state_dict)
    return model


def build_papagei_model(weights_path: str, device: str) -> torch.nn.Module:
    """Создаёт PaPaGei-S и загружает веса."""
    model_config = {
        "base_filters": 32,
        "kernel_size": 3,
        "stride": 2,
        "groups": 1,
        "n_block": 18,
        "n_classes": 512,
        "n_experts": 3,
    }
    model = ResNet1DMoE(
        in_channels=1,
        base_filters=model_config["base_filters"],
        kernel_size=model_config["kernel_size"],
        stride=model_config["stride"],
        groups=model_config["groups"],
        n_block=model_config["n_block"],
        n_classes=model_config["n_classes"],
        n_experts=model_config["n_experts"],
    )
    model = load_papagei_state_dict_on_device(model, weights_path, device)
    model.to(device)
    model.eval()
    return model


def extract_embeddings(model: torch.nn.Module, signals: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    """Извлекает эмбеддинги PaPaGei (N, 512) батчами"""
    embeddings: list[np.ndarray] = []
    with torch.inference_mode():
        for start_index in range(0, len(signals), batch_size):
            batch = torch.tensor(signals[start_index:start_index + batch_size], dtype=torch.float32, device=device)
            outputs = model(batch)
            batch_embeddings = outputs[0].detach().cpu().numpy()
            embeddings.append(batch_embeddings)
    return np.vstack(embeddings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Извлечение эмбеддингов PaPaGei-S")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_PROCESSED_DIR, "windows_for_papagei.npz"))
    parser.add_argument("--output", type=str, default=os.path.join(DATA_PROCESSED_DIR, "embeddings_papagei_s.npz"))
    parser.add_argument("--weights", type=str, default=os.path.join(_PAPAGEI_DIR, "weights", "papagei_s.pt"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число окон (для smoke-проверки)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(args.input)
    signals = data["signal"]
    if args.limit is not None:
        signals = signals[:args.limit]

    model = build_papagei_model(args.weights, device)
    embeddings = extract_embeddings(model, signals, device=device, batch_size=args.batch_size)

    limit = len(signals)
    np.savez_compressed(
        args.output,
        embeddings=embeddings.astype(np.float32),
        participant_id=data["participant_id"][:limit],
        hr=data["hr"][:limit],
        windowNumber=data["windowNumber"][:limit],
    )
    print(f"===== embeddings: {embeddings.shape} -> {args.output}")
    print(f"===== NaN: {np.isnan(embeddings).any()}")


if __name__ == "__main__":
    main()
