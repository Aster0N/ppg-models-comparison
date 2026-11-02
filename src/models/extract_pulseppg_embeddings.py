from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SOURCE_DIR = os.path.join(_PROJECT_ROOT, "src")
_PULSEPPG_DIR = os.path.join(_SOURCE_DIR, "models", "pulseppg")
for path in (_SOURCE_DIR, _PULSEPPG_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from pulseppg.nets.ResNet1D.ResNet1D_Net import Net

from config import DATA_PROCESSED_DIR


def build_pulseppg_model(weights_path: str, device: str) -> torch.nn.Module:
    """Создаёт PulsePPG ResNet1D и загружает веса из checkpoint['net']."""
    model = Net(
        in_channels=1,
        base_filters=128,
        kernel_size=11,
        stride=2,
        groups=1,
        n_block=12,
        finalpool="max",
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint["net"] if isinstance(checkpoint, dict) and "net" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def extract_embeddings(model: torch.nn.Module, signals: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    """Извлекает эмбеддинги PulsePPG (N, 512) батчами"""
    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start_index in range(0, len(signals), batch_size):
            batch = torch.tensor(signals[start_index:start_index + batch_size], dtype=torch.float32, device=device)
            batch_embeddings = model(batch).detach().cpu().numpy()
            embeddings.append(batch_embeddings)
    return np.vstack(embeddings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Извлечение эмбеддингов PulsePPG")
    parser.add_argument("--input", type=str, default=os.path.join(DATA_PROCESSED_DIR, "windows_for_pulseppg.npz"))
    parser.add_argument("--output", type=str, default=os.path.join(DATA_PROCESSED_DIR, "embeddings_pulseppg.npz"))
    parser.add_argument("--weights", type=str, default=os.path.join(_PULSEPPG_DIR, "weights", "pulseppg", "checkpoint_best.pkl"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число окон (для smoke-проверки)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(args.input)
    signals = data["signal"]
    if args.limit is not None:
        signals = signals[:args.limit]

    model = build_pulseppg_model(args.weights, device)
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
