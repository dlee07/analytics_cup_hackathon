# Opposition Scout

A small web app that turns the play-type analysis into a scouting report for each of the 13 A-League Men defences in the
20-match SkillCorner sample: which of the nine open-play attacking patterns end in high danger or a shot against them,
how that compares with the league, and which defenders could most often have cut the danger (move-window attribution;
defender-beating carries use the 1 s look-back). Example replays show the tracking data with integrity and danger.

The report data is derived from SkillCorner data, so it is not in this repository. Build it locally:

```sh
# from the repository root, after following the main README's setup
python -m scout_app.build              # writes scout_app/public/reports.json (uses cache/ if the notebook has run)
python -m scout_app.build --replays    # also writes example replays to scout_app/public/examples/ (about 10 min more)
node scout_app/server.mjs              # then open http://localhost:3000  (Node 18+; no npm packages needed)
```

The submission notebook also writes `reports.json` in its last section. `server.mjs` serves the static files in
`public/` and a `/health` route; the `Dockerfile` packages the server with whatever is in `public/` at build time.

Code: the web app (`server.mjs`, `public/*.mjs`, `public/*.css`, `public/index.html`) and the report builder
(`build.py`, adapted from the original `build_reports.py`) were written by the project's collaborators; `replays.py` is
adapted from the original `move_windows.py`.
