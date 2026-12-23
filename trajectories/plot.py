"""Draw the README's figures from the files that trajectories.train saves.

    python -m trajectories.plot --data "path/to/nfl-big-data-bowl-2026-prediction"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from .evaluate import baselines, rmse
from .features import PLAY, WINDOW, flip_left_plays, load_weeks
from .train import TEST_WEEKS

INK, MUTED, OFFENSE, DEFENSE, STRAIGHT = "#1f2933", "#6b7683", "#c2410c", "#1d4ed8", "#9aa5b1"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cbd2d9")
    ax.tick_params(colors=MUTED, length=0)


def plot_error_by_time(players, saved, path, frames=25):
    """Error at each moment of the throw, for the model and for constant velocity."""
    actual, mask = saved["actual"], saved["mask"]
    straight = baselines(players, actual.shape[1])["Keeps the same speed and direction"]
    seconds = np.arange(1, frames + 1) / 10
    fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
    for name, paths, color in (("Same speed and direction", straight, MUTED), ("This model", saved["paths"], OFFENSE)):
        error = [rmse(paths[:, t], actual[:, t], mask[:, t]) for t in range(frames)]
        ax.plot(seconds, error, color=color, lw=2.2)
        ax.text(seconds[-1] + 0.04, error[-1], name, color=INK, va="center")
    ax.set(xlabel="Seconds after the throw", ylabel="Error (yards, RMSE)", xlim=(0, 3.3), ylim=(0, None))
    ax.set_title("The longer the ball is in the air, the more the model helps", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color="#e4e7eb", lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_play(players, saved, history, play, path):
    """One throw from above: where each player was, went, and was predicted to go."""
    game_id, play_id = play
    rows = np.flatnonzero(((players["game_id"] == game_id) & (players["play_id"] == play_id)).to_numpy())
    straight = baselines(players, saved["actual"].shape[1])["Keeps the same speed and direction"]
    before = flip_left_plays(history.filter((pl.col("game_id") == game_id) & (pl.col("play_id") == play_id)))
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for row in rows:
        player = players.row(int(row), named=True)
        start, on = np.array([player["x"], player["y"]]), saved["mask"][row]
        color = OFFENSE if player["player_role"] == "Targeted Receiver" else DEFENSE
        past = before.filter(pl.col("nfl_id") == player["nfl_id"]).sort("frame_id").tail(WINDOW)
        ax.plot(past["x"], past["y"], color=color, lw=1.2, alpha=0.35)
        ax.plot(*(start + straight[row][on]).T, color=STRAIGHT, lw=1.4, ls=":")
        ax.plot(*(start + saved["actual"][row][on]).T, color=color, lw=2.4)
        ax.plot(*(start + saved["paths"][row][on]).T, color=INK, lw=1.6, ls="--")
        ax.scatter(*start, color=color, s=36, zorder=3, edgecolor="white")
    ball = players.row(int(rows[0]), named=True)
    ax.scatter(ball["ball_land_x"], ball["ball_land_y"], marker="X", s=90, color=INK, zorder=4, edgecolor="white")
    key = [("Receiver, actual path", OFFENSE, "-"), ("Defender, actual path", DEFENSE, "-"),
           ("This model", INK, "--"), ("Same speed and direction", STRAIGHT, ":")]
    handles = [plt.Line2D([], [], color=c, ls=s, lw=2, label=n) for n, c, s in key]
    handles.append(plt.Line2D([], [], color=INK, marker="X", ls="", ms=8, label="Where the ball lands"))
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, labelcolor=INK)
    ax.set_aspect("equal")
    ax.set(xlabel="Yards down the field", ylabel="Yards across")
    clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def typical_play(players, saved, minimum_players=4, minimum_frames=15):
    """The play whose error is closest to the median among long throws with several players."""
    error = np.sqrt((((saved["paths"] - saved["actual"]) ** 2).mean(axis=2) * saved["mask"]).sum(axis=1) / saved["mask"].sum(axis=1))
    plays = (
        players.select([*PLAY, "num_frames_output"]).with_columns(error=pl.Series(error))
        .group_by(PLAY).agg(pl.len(), pl.col("num_frames_output").first(), pl.col("error").mean())
        .filter((pl.col("len") >= minimum_players) & (pl.col("num_frames_output") >= minimum_frames))
        .sort("error", *PLAY)
    )
    return plays.select(PLAY).row(len(plays) // 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="images")
    args = parser.parse_args()
    players = pl.read_parquet(Path(args.results) / "test_players.parquet")
    saved = dict(np.load(Path(args.results) / "test_paths.npz"))
    history, _ = load_weeks(args.data, TEST_WEEKS)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    plot_error_by_time(players, saved, out / "error_by_time.png")
    play = typical_play(players, saved)
    print("Example play:", play)
    plot_play(players, saved, history, play, out / "example_play.png")


if __name__ == "__main__":
    main()
