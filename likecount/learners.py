"""Train one MLP per seed and average the log-count predictions."""

import numpy as np


def fit_mlp(x, log_counts, z, seeds):
    """Return validation predictions and the fitted layers for browser inference."""
    try:
        import torch
        from torch import nn
    except ModuleNotFoundError as exc:
        raise ImportError("Install requirements-mlp.txt for training") from exc

    center, spread = float(log_counts.mean()), float(log_counts.std())
    predictions, runs = [], []
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            x = torch.tensor(x, dtype=torch.float32)
            z = torch.tensor(z, dtype=torch.float32)
            target = torch.tensor((log_counts - center) / (spread or 1.0), dtype=torch.float32)
            for seed in seeds:
                torch.random.default_generator.manual_seed(int(seed))
                model = nn.Sequential(
                    nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
                ).float()
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
                for _ in range(60):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.mse_loss(model(x).squeeze(1), target)
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    scores = model(z).squeeze(1).numpy().astype(float)
                    predictions.append(scores * spread + center)
                    runs.append(
                        {
                            "w1": model[0].weight.tolist(),
                            "b1": model[0].bias.tolist(),
                            "w2": model[3].weight[0].tolist(),
                            "b2": model[3].bias.item(),
                        }
                    )
    finally:
        torch.set_num_threads(threads)
    return np.mean(predictions, axis=0), {"mean": center, "std": spread, "runs": runs}
