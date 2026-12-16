"""Build the Opposition Scout report bundle (public/reports.json) from the submission pipeline.

Run from the repository root after the submission notebook (or `python -m scout_app.build`, which runs the pipeline
steps it needs from the cache). With --replays it also writes tracking replays for two example actions per team and
pattern to public/examples/. Both outputs are derived from SkillCorner data and are not committed (see .gitignore).
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from defence_metrics.config import CACHE
from defence_metrics.play_types.analysis import NICE, adjust, defender_table, names, positions

APP = Path(__file__).resolve().parent
PUBLIC = APP / "public"
MIN_ACTIONS = 20


def number(value):
    return None if value != value else round(float(value), 6)


def metrics(rows, high):
    measured = rows.D_b.dropna()
    return dict(
        actions=len(rows), matches=rows.match.nunique(), scored=len(measured),
        high=int((measured >= high).sum()),
        shots=int(rows.shot10.sum()), regains=int(rows.regain10.sum()),
        danger=number(rows.dD_adj.mean()), integrity=number(rows.dI_adj.mean()), epv=number(rows.dEPV_adj.mean()),
    )


def rate(metrics, key):
    denominator = metrics["scored" if key == "high" else "actions"]
    return metrics[key] / denominator if denominator else None


def percent(value):
    return f"{value:.1%}".replace(".0%", "%")


def percentage_pair(team, league, key):
    return f"{percent(rate(team, key))} here versus {percent(rate(league, key))} across the sample"


def findings(patterns):
    eligible = [p for p in patterns if p["team"]["actions"] >= MIN_ACTIONS and p["team"]["matches"] >= 3]
    insights = []
    for title, key, candidates in [
        ("Patterns ending in high danger", "high", [p for p in eligible if p["id"] != "cutback" and p["team"]["scored"] >= MIN_ACTIONS]),
        ("Patterns leading to shots", "shots", eligible),
    ]:
        def gap(pattern):
            return rate(pattern["team"], key) - rate(pattern["league"], key)

        if candidates:
            lead = max(candidates, key=gap)
            if gap(lead) > 0:
                team, league = lead["team"], lead["league"]
                subject = "ended in high danger" if key == "high" else "led to a shot within 10 seconds"
                sample = team["scored" if key == "high" else "actions"]
                insights.append(dict(title=title, pattern=lead["id"],
                                     text=f"{team[key]} of {sample} {lead['name'].lower()} actions {subject}, "
                                          f"{percentage_pair(team, league, key)}."))
    adjusted = [p for p in eligible if p["id"] != "cutback" and p["team"]["scored"] >= MIN_ACTIONS
                and p["team"]["danger"] is not None and p["league"]["danger"] is not None]
    if adjusted:
        gain = max(adjusted, key=lambda p: p["team"]["danger"] - p["league"]["danger"])
        team, league = gain["team"], gain["league"]
        if team["danger"] > max(0, league["danger"]):
            insights.append(dict(title="Where danger builds", pattern=gain["id"],
                                 text=f"Adjusted danger changed by {team['danger']:+.3f} across {team['scored']} scored actions "
                                      f"versus {league['danger']:+.3f} for this pattern across the sample."))
    if eligible:
        hold = min(eligible, key=lambda p: rate(p["team"], "shots") - rate(p["league"], "shots"))
        team, league = hold["team"], hold["league"]
        if rate(team, "shots") < rate(league, "shots"):
            insights.append(dict(title="Where they limited shots", pattern=hold["id"],
                                 text=f"{team['shots']} of {team['actions']} {hold['name'].lower()} actions led to a shot "
                                      f"within 10 seconds, {percentage_pair(team, league, 'shots')}."))
    if not insights:
        common = max(patterns, key=lambda p: p["team"]["actions"])
        team = common["team"]
        insights.append(dict(title="Most frequent pattern", pattern=common["id"],
                             text=f"Faced {team['actions']} {common['name'].lower()} actions across {team['matches']} matches."))
        recovery = max(patterns, key=lambda p: (p["team"]["regains"], p["team"]["actions"]))
        team, league = recovery["team"], recovery["league"]
        insights.append(dict(title="Where they won the ball back", pattern=recovery["id"],
                             text=f"Regained possession within 10 seconds on {team['regains']} of {team['actions']} actions, "
                                  f"{percentage_pair(team, league, 'regains')}."))
    return insights


def defenders(rows, team_name, high, player_names, player_positions):
    named = rows[rows.top_def.notna()]
    team_rows = named[named.def_team == team_name]
    result = []
    for player in defender_table(rows, team_name, high, player_names, player_positions).itertuples():
        high_cases = team_rows[(team_rows.top_def == player.player_id) & (team_rows.D_b >= high)]
        result.append(dict(
            name=str(player.name) if isinstance(player.name, str) else f"Player {int(player.player_id)}",
            position=player.pos if isinstance(player.pos, str) else "—",
            faced=int(player.faced), named=int(player.top), matches=int(player.matches),
            vsPosition=number(player.vs_pos), high=int(player.hi), meanCut=number(player.cut / player.top),
            patterns=[dict(name=NICE[key], count=int(count)) for key, count in high_cases.label.value_counts().head(3).items()],
        ))
    return result


def regains_within_10(actions, events):
    """Find the first opposing possession at or after the end, within the same half."""
    possessions = events[events.event_type == "player_possession"]
    for (match, period, team), rows in actions.groupby(["match", "period", "team_id"]):
        starts = np.sort(possessions.loc[
            (possessions.match == match) & (possessions.period == period) &
            (possessions.team_id != str(team)), "frame_start"].to_numpy())
        starts = np.append(starts, np.inf)
        ends = rows.frame_b.fillna(rows.frame_a).to_numpy()
        yield pd.Series(starts[np.searchsorted(starts, ends)] <= ends + 100, index=rows.index)


def build(actions, scored, events):
    """actions: classified actions with outcomes; scored: the scored set with integrity, danger, EPV and attribution
    (top_def / top_cut from set_attribution); events: all dynamic events (classify.load_events)."""
    high = float(scored.loc[scored.label == "other", "D_b"].quantile(0.9))
    if not 0 < high < 1:
        raise ValueError("Missing high-danger calibration")
    adjusted = adjust(scored)
    actions = actions[actions.label != "other"].copy()
    actions["regain10"] = pd.concat(regains_within_10(actions, events))
    columns = ["aid", "match", "D_b", "dD_adj", "dI_adj", "dEPV_adj", "top_def", "top_cut"]
    rows = actions.merge(adjusted[columns], on=["aid", "match"], how="left", validate="one_to_one")
    if rows.empty or set(rows.label) != set(NICE) - {"other"} or rows[["shot10", "regain10"]].isna().any().any():
        raise ValueError("Incomplete play-type or outcome data")
    example_dir = PUBLIC / "examples"
    rows["has_example"] = rows.aid.map(lambda aid: (example_dir / f"{aid}.json").is_file())
    league_patterns = {key: metrics(group, high) for key, group in rows.groupby("label")}
    player_names, player_positions = names(), positions()
    teams = []
    for team_name, team in rows.groupby("def_team"):
        patterns = [
            dict(id=key, name=NICE[key], team=metrics(group, high), league=league_patterns[key],
                 examples=group.loc[group.has_example, "aid"].astype(int).tolist())
            for key, group in team.groupby("label")
        ]
        patterns.sort(key=lambda p: (-(rate(p["team"], "high") if p["team"]["scored"] else -1), p["name"]))
        teams.append(dict(
            id=re.sub("[^a-z0-9]+", "-", team_name.lower()).strip("-"), name=team_name,
            summary=metrics(team, high), patterns=patterns, insights=findings(patterns),
            attributed=int(team.top_def.notna().sum()),
            defenders=defenders(rows, team_name, high, player_names, player_positions),
        ))
    digest = hashlib.sha256(pd.util.hash_pandas_object(rows[columns].fillna(-1), index=False).values.tobytes())
    report = dict(season="2024/25", competition="A-League Men", source=digest.hexdigest()[:12],
                  threshold=number(high), sampleMinimum=MIN_ACTIONS, league=metrics(rows, high), teams=teams)
    PUBLIC.mkdir(exist_ok=True)
    destination = PUBLIC / "reports.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Published {len(teams)} team reports from {len(rows):,} tagged actions to scout_app/public/reports.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", action="store_true", help="also write example tracking replays (slow: about 10 min)")
    args = parser.parse_args()
    from defence_metrics import pipeline
    P = pipeline.play_types()
    if args.replays:
        from scout_app import replays
        replays.write(P["actions"])
    build(P["actions"], P["X"], P["events"])


if __name__ == "__main__":
    main()
