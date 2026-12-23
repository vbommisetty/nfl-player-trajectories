# Where will they be when the ball lands?

When a pass leaves the quarterback's hand, the receiver and the defenders around the play have a second or so to get to the ball. This project predicts each player's path during that time, from NFL tracking data that records everyone's position ten times a second. The data comes from the [NFL Big Data Bowl 2026](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction) on Kaggle.

![One play seen from above. The model's dashed paths bend toward the ball with the receiver and defenders, while straight-line guesses run past.](images/example_play.png)

*A play from the test weeks, picked because its error is the median for long throws. Every play is drawn moving left to right.*

## Results

I trained on weeks 1 to 14 of the 2023 season, used weeks 15 and 16 to decide when to stop, and tested on weeks 17 and 18: 5,038 player paths the model had never seen. The error is RMSE in yards, measured the way the competition measures it. Lower is better.

| | All players | Receivers | Defenders |
|---|---|---|---|
| Player stands still | 4.32 | 4.79 | 4.11 |
| Player keeps the same speed and direction | 1.65 | 1.34 | 1.75 |
| **This model** | **0.74** | **0.52** | **0.82** |

The model's error is 55% lower than assuming everyone keeps running the way they were. Its scores are averages of three training runs, which ranged from 0.72 to 0.76 for all players. This is my own test on past weeks, not a leaderboard score.

![Error grows with time for both, but about half as fast for the model.](images/error_by_time.png)

## How it works

The model sees the last second before the throw. For each player it gets position, speed, acceleration, the direction they are moving and facing, and where they are relative to the ball's landing spot. It also gets the two nearest opponents and teammates, and a measure of how crowded the player is. The competition supplies the landing spot and the time in the air.

A GRU reads that second in order, which captures momentum. A Transformer looks at all ten frames at once. A small network combines them and predicts a correction to a straight-line path at each future tenth of a second. Receivers and defenders each get their own model.

## What didn't help

I tested two ideas the project started with, and neither one paid off:

| | All players | Range over three runs |
|---|---|---|
| One model per role, as above | 0.74 | 0.72 to 0.76 |
| One model for everyone | 0.72 | 0.72 to 0.74 |
| One model per role, without the nearby players | 0.71 | 0.70 to 0.72 |

Separate models per role did no better than one shared model. The nearby-player features did not help either, and my guess is that the landing spot already explains most of where people run. The simpler versions are at least as good, and I would start from one of them next time.

## What was wrong with the first version

Quennie Zeng and I worked on the competition in late 2025. In December 2026 I went back, scored our notebook on weeks 17 and 18, and found its predictions were about 50 yards off:

- It added each player's predicted step to a *standardized* position (a number near zero) instead of a position in yards.
- It rotated left-moving plays so that all offenses faced the same way, then never rotated the predictions back.
- It predicted one tenth of a second and reused that answer for the whole throw. Even with the first two bugs fixed, the error was 4.0 yards, barely better than standing still.

Nothing crashed, so none of this was visible until I compared it with a baseline. The version here keeps the GRU and Transformer idea, and predicts the full path. Its tests check that a play and the same play run the other way look the same to the model, and that a player running in a straight line is predicted exactly by the straight-line rule.

## Run it

Download the data from Kaggle, then:

```
pip install -r requirements.txt
python -m trajectories.train --data path/to/data
python -m trajectories.plot --data path/to/data
python -m pytest tests
```

`path/to/data` is the folder that holds `train/`. Training all nine models takes about an hour on a four-core CPU. The data isn't in this repo.
