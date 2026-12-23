"""The competition's error measure, and the simple rules the model has to beat."""

import numpy as np

from .features import FRAME_SECONDS


def rmse(predicted, actual, mask):
    """Root mean squared error in yards, averaged over x and y, as the competition scores it."""
    return float(np.sqrt(np.mean((predicted - actual)[mask] ** 2)))


def extend(paths, steps):
    """Hold the last predicted position for the rare throws longer than the model's horizon."""
    if paths.shape[1] >= steps:
        return paths[:, :steps]
    return np.concatenate([paths, np.repeat(paths[:, -1:], steps - paths.shape[1], axis=1)], axis=1)


def baselines(players, steps):
    """Displacements from three rules that need no training."""
    frames = np.arange(1, steps + 1)[None, :, None]
    velocity = players.select("v_x", "v_y").to_numpy()[:, None]
    to_ball = (players.select("ball_land_x", "ball_land_y").to_numpy() - players.select("x", "y").to_numpy())[:, None]
    in_air = players["num_frames_output"].to_numpy()[:, None, None]
    straight = velocity * FRAME_SECONDS * frames
    receiver = (players["player_role"] == "Targeted Receiver").to_numpy()[:, None, None]
    return {
        "Stands still": np.zeros_like(straight),
        "Keeps the same speed and direction": straight,
        "Same, but the receiver runs to the ball": np.where(
            receiver, to_ball * np.minimum(frames / in_air, 1), straight
        ),
    }
