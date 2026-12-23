"""Train one model per player role and score them on weeks they never saw.

    python -m trajectories.train --data "path/to/nfl-big-data-bowl-2026-prediction"
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import baselines, extend, rmse
from .features import FEATURES, HORIZON, INTERACTION, build_histories, build_targets, load_weeks
from .model import HybridGRUTransformer

TRAIN_WEEKS, VALIDATION_WEEKS, TEST_WEEKS = range(1, 15), range(15, 17), range(17, 19)


def load_split(data_dir, weeks):
    history, future = load_weeks(data_dir, weeks)
    players, X = build_histories(history)
    Y, mask = build_targets(players, future)
    return players, X, Y, mask


def fit(train, validation, seed=0, epochs=40, patience=6, batch_size=256, learning_rate=1e-3):
    """Train on `train`, keeping the weights from the epoch that did best on `validation`."""
    torch.manual_seed(seed)
    X, velocity, Y, mask = (torch.as_tensor(a) for a in train)
    model = HybridGRUTransformer(input_dim=X.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    best, best_state, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(X)).split(batch_size):
            error = ((model(X[batch], velocity[batch]) - Y[batch]) ** 2).mean(dim=2)
            loss = error[mask[batch]].mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = rmse(predict(model, *validation[:2]), *validation[2:])
        schedule.step(score)
        if score < best:
            best, waited = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X, velocity):
    model.eval()
    batches = zip(torch.as_tensor(X).split(4096), torch.as_tensor(velocity).split(4096))
    return torch.cat([model(x, v) for x, v in batches]).numpy()


def run(splits, features=FEATURES, per_role=True, seed=0):
    """Fit on the training weeks. Return test-week paths, and each role's model and scaling."""
    columns = [FEATURES.index(f) for f in features]
    train_X = splits["train"][1][:, :, columns]
    mean, std = train_X.mean(axis=(0, 1)), train_X.std(axis=(0, 1)) + 1e-6

    def arrays(name, rows):
        players, X, Y, mask = splits[name]
        velocity = players.select("v_x", "v_y").to_numpy().astype(np.float32)
        return (X[rows][:, :, columns] - mean) / std, velocity[rows], Y[rows, :HORIZON], mask[rows, :HORIZON]

    role_of = {name: split[0]["player_role"].to_numpy() for name, split in splits.items()}
    groups = [[role] for role in np.unique(role_of["train"])] if per_role else [list(np.unique(role_of["train"]))]
    paths, models = np.zeros((len(splits["test"][0]), HORIZON, 2), dtype=np.float32), {}
    for roles in groups:
        rows = {name: np.isin(role, roles) for name, role in role_of.items()}
        model = fit(arrays("train", rows["train"]), arrays("validation", rows["validation"]), seed=seed)
        paths[rows["test"]] = predict(model, *arrays("test", rows["test"])[:2])
        models["+".join(roles)] = model
    return paths, models, (mean, std)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder that holds the competition's train/ folder")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    splits = {
        "train": load_split(args.data, TRAIN_WEEKS),
        "validation": load_split(args.data, VALIDATION_WEEKS),
        "test": load_split(args.data, TEST_WEEKS),
    }
    players, _, Y, mask = splits["test"]
    steps = Y.shape[1]
    roles = {"All": np.ones(len(players), dtype=bool)}
    roles |= {r: (players["player_role"] == r).to_numpy() for r in players["player_role"].unique().sort()}

    def score(paths):
        return {name: rmse(paths[rows], Y[rows], mask[rows]) for name, rows in roles.items()}

    results = {name: [score(paths)] for name, paths in baselines(players, steps).items()}
    motion_only = [f for f in FEATURES if f not in INTERACTION]
    variants = {
        "One model per role": {},
        "One shared model": {"per_role": False},
        "One model per role, no nearby players": {"features": motion_only},
    }
    for name, options in variants.items():
        results[name] = []
        for seed in range(args.seeds):
            paths, models, scaling = run(splits, seed=seed, **options)
            paths = extend(paths, steps)
            results[name].append(score(paths))
            print(name, seed, results[name][-1], flush=True)
            if name == "One model per role" and seed == 0:
                np.savez_compressed(out / "test_paths.npz", paths=paths, actual=Y, mask=mask)
                players.write_parquet(out / "test_players.parquet")
                torch.save({"models": {k: m.state_dict() for k, m in models.items()},
                            "mean": torch.as_tensor(scaling[0]), "std": torch.as_tensor(scaling[1])},
                           out / "models.pt")
    summary = {
        "players": {name: len(split[0]) for name, split in splits.items()},
        "test_frames": int(mask.sum()),
        "rmse_yards": results,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
