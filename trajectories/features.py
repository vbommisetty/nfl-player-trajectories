"""Turn raw tracking data into one fixed-size history per player.

Coordinates are yards. `dir` and `o` are degrees clockwise from the +y axis, so the
x component of a velocity uses sin and the y component uses cos.
"""

from pathlib import Path

import numpy as np
import polars as pl

FIELD_LENGTH, FIELD_WIDTH = 120.0, 53.3
FRAME_SECONDS = 0.1
WINDOW = 10
HORIZON = 40  # Only 16 of the 46,045 player histories run longer than this.

PLAY = ["game_id", "play_id"]
PLAYER = [*PLAY, "nfl_id"]
FRAME = [*PLAY, "frame_id"]

MOTION = [
    "x_rel", "y_rel", "x", "y", "s", "a", "v_x", "v_y", "a_x", "a_y",
    "sin_dir", "cos_dir", "sin_o", "cos_o", "dir_o_diff",
    "ball_dx", "ball_dy", "ball_dist", "num_frames_output", "player_weight",
]
INTERACTION = [
    *(f"{side}_{value}_{i}" for side in ("opp", "team") for i in (0, 1)
      for value in ("dx", "dy", "dist", "dvx", "dvy")),
    "receiver_dx", "receiver_dy", "opp_influence", "team_influence", "team_share",
]
FEATURES = MOTION + INTERACTION


def load_weeks(data_dir, weeks):
    """Read the input (before the throw) and output (after the throw) files."""
    train = Path(data_dir) / "train"
    history = [pl.read_csv(train / f"input_2023_w{w:02d}.csv", infer_schema_length=20000) for w in weeks]
    future = [pl.read_csv(train / f"output_2023_w{w:02d}.csv") for w in weeks]
    return pl.concat(history), pl.concat(future)


def flip_left_plays(df):
    """Rotate plays that move left by 180 degrees, so every offense moves right."""
    left = pl.col("play_direction") == "left"

    def where_left(column, flipped):
        return pl.when(left).then(flipped).otherwise(pl.col(column)).alias(column)

    return df.with_columns(
        where_left("x", FIELD_LENGTH - pl.col("x")),
        where_left("y", FIELD_WIDTH - pl.col("y")),
        where_left("ball_land_x", FIELD_LENGTH - pl.col("ball_land_x")),
        where_left("ball_land_y", FIELD_WIDTH - pl.col("ball_land_y")),
        where_left("dir", (pl.col("dir") + 180) % 360),
        where_left("o", (pl.col("o") + 180) % 360),
    )


def add_motion(df):
    turn = (pl.col("dir") - pl.col("o")).abs()
    df = df.with_columns(
        sin_dir=pl.col("dir").radians().sin(),
        cos_dir=pl.col("dir").radians().cos(),
        sin_o=pl.col("o").radians().sin(),
        cos_o=pl.col("o").radians().cos(),
        dir_o_diff=pl.min_horizontal(turn, 360 - turn),
        ball_dx=pl.col("ball_land_x") - pl.col("x"),
        ball_dy=pl.col("ball_land_y") - pl.col("y"),
    )
    return df.with_columns(
        v_x=pl.col("s") * pl.col("sin_dir"),
        v_y=pl.col("s") * pl.col("cos_dir"),
        a_x=pl.col("a") * pl.col("sin_dir"),
        a_y=pl.col("a") * pl.col("cos_dir"),
        ball_dist=(pl.col("ball_dx") ** 2 + pl.col("ball_dy") ** 2).sqrt(),
    )


def add_interactions(df):
    """Describe the two nearest opponents and teammates, and how crowded a player is."""
    me = df.select([*FRAME, "nfl_id", "player_side", "x", "y", "v_x", "v_y"])
    pairs = (
        me.join(me, on=FRAME, suffix="_other")
        .filter(pl.col("nfl_id") != pl.col("nfl_id_other"))
        .with_columns(
            dx=pl.col("x_other") - pl.col("x"),
            dy=pl.col("y_other") - pl.col("y"),
            dvx=pl.col("v_x_other") - pl.col("v_x"),
            dvy=pl.col("v_y_other") - pl.col("v_y"),
            teammate=pl.col("player_side") == pl.col("player_side_other"),
        )
        .with_columns(dist=(pl.col("dx") ** 2 + pl.col("dy") ** 2).sqrt())
    )
    far_away = {"dist": 50.0}
    neighbours = []
    for side, mask in (("opp", ~pl.col("teammate")), ("team", pl.col("teammate"))):
        # Influence falls off with the square of distance, so it is dominated by whoever is closest.
        neighbours.append((1 / (pl.col("dist") ** 2 + 0.01)).filter(mask).sum().alias(f"{side}_influence"))
        for i in (0, 1):
            for value in ("dx", "dy", "dist", "dvx", "dvy"):
                nearest = pl.col(value).filter(mask).sort_by(pl.col("dist").filter(mask))
                neighbours.append(
                    nearest.slice(i, 1).first().fill_null(far_away.get(value, 0.0)).alias(f"{side}_{value}_{i}")
                )
    neighbours = pairs.group_by([*FRAME, "nfl_id"]).agg(neighbours)
    neighbour_columns = [c for c in neighbours.columns if c not in (*FRAME, "nfl_id")]
    receiver = df.filter(pl.col("player_role") == "Targeted Receiver").select(
        [*FRAME, pl.col("x").alias("receiver_x"), pl.col("y").alias("receiver_y")]
    )
    return (
        df.join(neighbours, on=[*FRAME, "nfl_id"], how="left")
        .join(receiver, on=FRAME, how="left")
        .with_columns(
            receiver_dx=(pl.col("receiver_x") - pl.col("x")).fill_null(0),
            receiver_dy=(pl.col("receiver_y") - pl.col("y")).fill_null(0),
            # One play tracks a single player, who has no neighbours to join.
            *(pl.col(f).fill_null(far_away.get(f.split("_")[1], 0.0)) for f in neighbour_columns),
        )
        .with_columns(
            team_share=(pl.col("team_influence") / (pl.col("team_influence") + pl.col("opp_influence"))).fill_nan(0.5),
        )
    )


def build_histories(history):
    """Return (players, X): one row per player to predict, and their last WINDOW frames.

    X has shape [players, WINDOW, len(FEATURES)].
    """
    last = pl.col("frame_id").max().over(PLAY)
    df = flip_left_plays(history.filter(pl.col("frame_id") > last - WINDOW))
    df = add_interactions(add_motion(df)).filter(pl.col("player_to_predict")).sort([*PLAYER, "frame_id"])

    # A short history is padded by repeating its first frame.
    frames = pl.DataFrame({"step": range(WINDOW)})
    df = df.with_columns(step=WINDOW - 1 - (last - pl.col("frame_id")))
    df = df.with_columns(
        x_rel=pl.col("x") - pl.col("x").last().over(PLAYER),
        y_rel=pl.col("y") - pl.col("y").last().over(PLAYER),
    )
    grid = df.select(PLAYER).unique().join(frames, how="cross").with_columns(pl.col("step").cast(df["step"].dtype))
    df = (
        grid.join(df, on=[*PLAYER, "step"], how="left")
        .sort([*PLAYER, "step"])
        .with_columns(pl.exclude([*PLAYER, "step"]).backward_fill().over(PLAYER))
    )
    players = df.filter(pl.col("step") == WINDOW - 1).select(
        [*PLAYER, "player_role", "play_direction", "num_frames_output",
         "x", "y", "v_x", "v_y", "ball_land_x", "ball_land_y"]
    )
    X = df.select(FEATURES).cast(pl.Float32).to_numpy().reshape(len(players), WINDOW, len(FEATURES))
    return players, X


def build_targets(players, future):
    """Return (Y, mask): the true displacement at each future frame, and which frames exist."""
    steps = int(max(HORIZON, players["num_frames_output"].max()))
    Y = np.zeros((len(players), steps, 2), dtype=np.float32)
    mask = np.zeros((len(players), steps), dtype=bool)
    rows = future.join(
        players.with_row_index("row").select(["row", *PLAYER, "play_direction", pl.col("x").alias("x0"), pl.col("y").alias("y0")]),
        on=PLAYER,
    )
    # Going left to right is a 180-degree rotation, so displacements change sign.
    left = rows["play_direction"].to_numpy() == "left"
    x = np.where(left, FIELD_LENGTH - rows["x"].to_numpy(), rows["x"].to_numpy())
    y = np.where(left, FIELD_WIDTH - rows["y"].to_numpy(), rows["y"].to_numpy())
    row, step = rows["row"].to_numpy(), rows["frame_id"].to_numpy() - 1
    Y[row, step, 0] = x - rows["x0"].to_numpy()
    Y[row, step, 1] = y - rows["y0"].to_numpy()
    mask[row, step] = True
    return Y, mask
