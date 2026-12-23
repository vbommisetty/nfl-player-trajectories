import numpy as np
import polars as pl
import torch

from trajectories.evaluate import baselines, extend, rmse
from trajectories.features import FEATURES, HORIZON, WINDOW, build_histories, build_targets
from trajectories.model import HybridGRUTransformer


def make_play(direction, frames=15, future=5):
    """A receiver running upfield at 5 yards a second, a defender 3 yards behind, and a passer."""
    sign = 1 if direction == "right" else -1
    x0, y0, facing = (30.0, 20.0, 90.0) if sign == 1 else (90.0, 33.3, 270.0)
    rows, out = [], []
    cast = [(1, "Offense", "Targeted Receiver", 0.0, 5.0, True),
            (2, "Defense", "Defensive Coverage", -3.0, 5.0, True),
            (3, "Offense", "Passer", -20.0, 0.0, False)]
    for nfl_id, side, role, offset, speed, predict in cast:
        for f in range(1, frames + future + 1):
            x = x0 + sign * (offset + speed * 0.1 * f)
            if f <= frames:
                rows.append(dict(game_id=1, play_id=1, nfl_id=nfl_id, frame_id=f, player_to_predict=predict,
                                 play_direction=direction, player_side=side, player_role=role, player_weight=200,
                                 x=x, y=y0, s=speed, a=0.0, dir=facing, o=facing, num_frames_output=future,
                                 ball_land_x=x0 + sign * 10.0, ball_land_y=y0))
            elif predict:
                out.append(dict(game_id=1, play_id=1, nfl_id=nfl_id, frame_id=f - frames, x=x, y=y0))
    return pl.DataFrame(rows), pl.DataFrame(out)


def test_left_and_right_plays_look_the_same():
    right, left = (build_histories(make_play(d)[0]) for d in ("right", "left"))
    np.testing.assert_allclose(right[1], left[1], atol=1e-4)
    targets = [build_targets(p, make_play(d)[1])[0] for (p, _), d in ((right, "right"), (left, "left"))]
    np.testing.assert_allclose(*targets, atol=1e-4)


def test_history_shape_and_neighbours():
    players, X = build_histories(make_play("right")[0])
    assert X.shape == (2, WINDOW, len(FEATURES))
    assert np.isfinite(X).all()
    receiver = X[players["player_role"].to_list().index("Targeted Receiver"), -1]
    value = dict(zip(FEATURES, receiver))
    assert np.isclose(value["opp_dist_0"], 3) and np.isclose(value["opp_dx_0"], -3)
    assert value["opp_dist_1"] == 50  # there is no second opponent
    assert np.isclose(value["v_x"], 5) and np.isclose(value["v_y"], 0, atol=1e-5)
    assert value["x_rel"] == 0


def test_short_history_is_padded():
    _, X = build_histories(make_play("right", frames=6)[0])
    assert X.shape[1] == WINDOW
    np.testing.assert_allclose(X[:, 0], X[:, WINDOW - 6])


def test_constant_velocity_is_exact_for_a_straight_run():
    history, future = make_play("left")
    players, _ = build_histories(history)
    Y, mask = build_targets(players, future)
    assert mask.sum() == 10
    paths = baselines(players, Y.shape[1])["Keeps the same speed and direction"]
    assert rmse(paths, Y, mask) < 1e-4


def test_untrained_model_predicts_constant_velocity():
    velocity = torch.tensor([[5.0, 0.0]])
    path = HybridGRUTransformer().eval()(torch.randn(1, WINDOW, len(FEATURES)), velocity)
    assert path.shape == (1, HORIZON, 2)
    assert torch.allclose(path[0, 9], torch.tensor([5.0, 0.0]))


def test_rmse_averages_x_and_y_and_ignores_padding():
    actual = np.zeros((1, 2, 2))
    predicted = np.array([[[3.0, 4.0], [100.0, 100.0]]])
    assert np.isclose(rmse(predicted, actual, np.array([[True, False]])), np.sqrt(12.5))


def test_extend_holds_the_last_position():
    longer = extend(np.arange(4.0).reshape(1, 2, 2), 4)
    np.testing.assert_array_equal(longer[0, 2:], [[2, 3], [2, 3]])


def test_player_tracked_alone_gets_usable_features():
    # Game 2023112606, play 4180 lists only the targeted receiver.
    history = make_play("right")[0].filter(pl.col("nfl_id") == 1)
    _, X = build_histories(history)
    assert np.isfinite(X).all()
    value = dict(zip(FEATURES, X[0, -1]))
    assert value["opp_dist_0"] == value["team_dist_1"] == 50
    assert value["team_share"] == 0.5
