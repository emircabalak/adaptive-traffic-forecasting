# Dashboard

Run from the repository root:

    .venv\Scripts\python -m pip install -r app\requirements.txt
    .venv\Scripts\python -m streamlit run app\Home.py

Reads only `results/*.csv` (no torch, no dataset), except the Live replay page, which runs the model. Tests: `python -m pytest tests -q`.

### Stack

| Part | Choice |
|---|---|
| App framework | Streamlit (multipage: `app/Home.py` plus `app/pages/`) |
| Charts | Plotly |
| Data handling | pandas, NumPy |
| Tests | pytest, Streamlit `AppTest` |

### Design principles

- **Minimal interface.** One idea per page, a sidebar only where there are filters, no decoration.
- **Results only.** The dashboard never runs the model. Every number comes from a CSV or JSON in
  `results/` and is computed on load, so nothing is typed in by hand.
- **Same definitions as the report.** Gain, normal-period delta and the 0.005 mph limit are the
  ones from `docs/EXPERIMENTS.md`, and each method keeps the same colour on every chart.
- **Honest reporting.** Caveats are shown next to the results: the incidents are synthetic, the
  gains are small, the finalists were compared on the test split, and MAPE is not meaningful in
  disrupted periods.
- **Logic separated from the interface.** Calculations live in `app/dash_lib/analysis.py` (plain
  pandas, unit-tested), figures in `plots.py`, cached file loading in `data.py`. Pages only
  arrange them.
- **Fails softly.** A missing results file shows a clear message instead of a crash.

### Pages

| Page | What you can do |
|---|---|
| **Home** | Read what the project does in three steps, check the frozen baseline against the Graph WaveNet paper, see the headline table (gain and normal-period change for 45-minute and 2-hour blockages, mean ± std over seeds, within-limit flag), compare methods on a chart, open the list of caveats and short descriptions of every method. |
| **Experiments** | Choose the blockage length, the methods and the seeds. See MAE by horizon for normal and disrupted periods, gain against the static model (with the normal-period limit line), gain by horizon, and a full table that can be downloaded as CSV. |
| **Error sources** | See how much of the error comes from forecasts issued before an incident, during it and after it clears, which bounds what any online update can achieve. |
| **Detector** | Inspect detection rate, delay, false alarms per day, recovery time and update cost per method on the test replay. Browse every detector configuration tried on validation, colour them by detector, signal or aggregation, and list the best ones under a chosen false-alarm limit. |
| **Tuning** | Filter all tuning runs by blockage length, limit compliance and text. See gain against normal-period cost, progress through the experiments, and a table of runs that can be downloaded as CSV. |
| **Incidents** | View example forecasts around incidents (best and typical cases) and browse the incident schedule for each seed and blockage length with start and end times. |
| **Live replay** | Replay a METR-LA test-period day step by step with the trained model: a synthetic blockage (two ready examples or one you place), a real slowdown from the data, or normal traffic. Watch the static model, the node adapter and EWMA forecast live, with detector alarms and running errors. It can also replay recent Bay Area traffic with the PEMS-BAY model (see below). Unlike the other pages this one runs the model, so it needs the data files and PyTorch. |

### Layout

```
app/
  Home.py              overview page
  pages/               Experiments, Error sources, Detector, Tuning, Incidents
  dash_lib/            config, analysis, data loading, plots, UI helpers
  requirements.txt
.streamlit/config.toml light theme
tests/                 calculation tests and page smoke tests
```

## Recent Bay Area traffic on the Live replay page

`scripts/collect_pems.py` saves the public Caltrans PeMS District 4 feed (one snapshot every
5 minutes) to `data_live/raw/`. The server keeps only about 35 minutes, so history builds up while
the collector runs. Start it with `powershell -ExecutionPolicy Bypass -File scripts\start_collector.ps1`
(safe to run twice; after a shutdown run it again, gaps stay missing and are masked). About a day of
data is needed before the drift detector has a full warm-up.

The page then uses the PEMS-BAY checkpoint (`checkpoints/bay_exp1_best_*.pth`), its adjacency in
`data_bay/sensor_graph/`, `results/bay/profile.npz` and `results/bay/scaler.json`. All METR-LA settings
are kept, as in `scripts/bay_check.py`. Stations from 2017 that no longer report are read as missing.
