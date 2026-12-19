# Defensive integrity and danger: which attacking patterns break a defence?

**Authors:** Daniel Lee ([@dlee07](https://github.com/dlee07)) and Ilya Yurchenko ([@misoverfitting](https://github.com/misoverfitting))

## The question

Can tracking data measure how well a defensive shape holds, and which open-play attacks break it? We build two scores per moment and brief each A-League Men defence in SkillCorner's 2024/25 open data (20 matches).

## How we do it: integrity and danger

- **Integrity** is the share of the valuable space between ball and goal that the attack can reach neither by passing nor carrying. It works as a **ball-recovery** score: high integrity means the defence is close to winning the ball back.
- **Danger** is the value of the two most dangerous uncovered attackers, projected 3 s ahead. It predicts how dangerous the next few actions get if the attack keeps the ball.

## Development

**Fitting.** Settings are learned from 15 matches; 5 are held out.

**Pitch control.** For each 1 m cell, every player's arrival time from position, velocity, top speed and acceleration (SkillCorner's physical aggregates), with reaction and turning costs. The fastest attacker and defender race; the gap becomes a pass-success probability. Ten settings are fitted to real pass outcomes.

**Actions included.** Ground and lofted passes, and carries: a survival model where each defender able to reach the carrier within about a second adds risk.

**Calculating value.** A location surface from SkillCorner's possession EPV, times a context term (nearest defender's time and distance, defenders goal-side), regressed on EPV at possession starts. A pass's **target** is the intended receiver (SkillCorner's targeted passing option, so failed passes count) at his **predicted location** along his off-ball run or velocity, rather than where the ball was received.

**Integrity as a ball-recovery score.** I = Σ V·(1 − max(P_pass, P_carry)) / Σ V over cells from 5 m behind the ball to goal. It tracked recoveries, not danger, so we test it as a recovery score.

**Implementing danger.** Attackers are projected 3 s ahead and paired with defenders; a spot is covered if its defender arrives within the ball's travel time plus 1 s (half if not goal-side). Danger sums value × (1 − coverage) over the top two.

## Performance (latest versions, held-out matches)

| Check | Result |
|---|---|
| Pass completion AUC (4,045 passes) | **0.885** (SkillCorner 0.910) |
| Value if completed vs SkillCorner `xthreat` | Spearman ρ **0.61** |
| Attack picks the model's best real option | **47%** of passes, against 40% by chance |
| Integrity predicts the defence winning the next action | AUC 0.505 (ball location) → **0.650** |
| … regaining within 5 s | AUC 0.522 → **0.642** |
| Danger vs peak EPV over the next 2 / 4 actions, if kept | ρ beyond location **0.220 / 0.152** (integrity ≈ 0) |

**Ball location** is the baseline: the value of the ball's spot on a pitch map of average SkillCorner EPV, ignoring every player. Integrity's AUC adds it to a location-only logistic regression; danger's ρ removes location's trend first.

## Application: an opposition defence brief

**Nine play types**, ported from our viewer's pattern catalogue: runs in behind, overlaps, underlaps, line-breaking passes, direct long passes, defender-beating carries, cutbacks, 1–2s and third-man runs. All 2,734 are scored at start and end, with 4,000 ordinary passes, carries and runs per kind as baseline.

**Mean change vs other actions**, after subtracting what ball movement alone predicts (a regression on ordinary actions of the same kind):

![Integrity and danger change by play type](docs/play_type_effects.png)

- **Defender-beating carries do the most damage**: integrity −0.043, danger +0.039; 61% end in high danger.
- **Runs in behind come next** (−0.025 / +0.028). Overlaps and 1–2s cost integrity only.
- **Direct long passes are the reverse** (+0.021 / −0.026): the defence recovers while the ball travels.
- **Cutbacks look safe, yet 28% lead to a shot**: the ball is already in the box, and neither score models shots.

**Danger attribution.** Each defender alone is moved to the best spot he could have reached, and danger at the pattern's end is recomputed; the largest cut names him. As in the scouting app, his time to move is the **move window**, the pattern's first to last frame; carries, lacking reviewed take-on frames, use a **1 s look-back**. The named defender ends up nearer the ball 2 s later than his distance now predicts (within-action ρ 0.130; 1 s method 0.153).

**Worked example: Auckland FC** (7 matches). 17.5% of pattern actions they faced ended in high danger, fourth-lowest of 13. Runs in behind and carries reach high danger as often as league-wide but add more danger when they do (+0.039 and +0.055, against +0.028 and +0.039). Overlaps lead to a shot 23% of the time (league 15%). D. Hall (RCB) is named 1.6× as often as other centre-backs, in 18 high-danger actions; H. Sakai (RB) 1.2×.

**Opposition Scout.** Every team's brief is a web app ([live](https://soccerdata-scoutingreport.up.railway.app/); code in `scout_app/`). Its animated example replays are not included: they are excerpts of SkillCorner tracking data, which competition rules bar us from sharing. `python -m scout_app.build --replays` rebuilds them locally.

**Limitations.** Neither score beats ball location for shots; danger adds little against high blocks; samples are small (2–7 matches per team).

## Reproducing the results

Requires Python 3.10+ and Git LFS (Node 18+ for the app). The data is not included; to keep it elsewhere, set `SKILLCORNER_DATA` to its `data` folder.

```sh
git clone <this repository> && cd <repository folder>
git clone https://github.com/SkillCorner/opendata.git opendata
(cd opendata && git lfs pull)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 submission.ipynb
```

`submission.ipynb` runs everything from the raw data. Fast mode (`REFIT = False`, default) uses the fitted settings in `models/` and recomputes the rest in about 45 minutes on two cores. `REFIT = True` re-fits all models first (about an hour more).

Then run `node scout_app/server.mjs` and open http://localhost:3000.

Code: `defence_metrics/` (model, pipeline), `models/` (fitted settings), `scout_app/`. MIT licence (`LICENSE.md`).
