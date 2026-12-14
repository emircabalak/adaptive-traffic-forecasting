"""Live replay: the frozen model and two online methods, run step by step, either on the METR-LA
test period or on recent Bay Area traffic saved from the PeMS feed by scripts/collect_pems.py.

Unlike the other pages this one runs the model. It needs the data files and PyTorch, so it only
works on a machine where the experiments themselves run.
"""
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dash_lib.config import color, label  # noqa: E402
from dash_lib.ui import setup_page  # noqa: E402

setup_page("Live replay")
st.title("Live replay")
st.markdown(
    "The data is replayed 5 minutes at a time, as if it were live. At every step the frozen "
    "Graph WaveNet forecasts the next hour, and each online method corrects that forecast using only "
    "what it has seen so far. A forecast is compared with the real speed only once its time has come."
)

LIVE = "Bay Area, recent days (PeMS feed)"
source = st.sidebar.radio("Data", ["METR-LA test period (2012)", LIVE])
BAY_ADJ = ROOT / "data_bay" / "sensor_graph" / "adj_mx_bay.pkl"
if source == LIVE:
    NEEDED = [BAY_ADJ, ROOT / "results" / "bay" / "profile.npz", ROOT / "results" / "bay" / "scaler.json",
              ROOT / "results" / "detector.json", ROOT / "data_live"]
else:
    NEEDED = [ROOT / "data" / "metr-la.h5", ROOT / "data" / "METR-LA" / "train.npz",
              ROOT / "results" / "detector.json", ROOT / "results" / "residual_stats.npz"]
missing = [str(p.relative_to(ROOT)) for p in NEEDED if not p.exists()]
try:
    import torch  # noqa: F401
except ImportError:
    missing.append("PyTorch (pip install torch)")
if missing:
    st.error("This page runs the model and needs: " + ", ".join(f"`{m}`" for m in missing) +
             ". See the README for the data setup. The other pages work without them.")
    st.stop()

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import adapt  # noqa: E402
import data  # noqa: E402
import drift  # noqa: E402
import gwn  # noqa: E402
import incidents  # noqa: E402
import replay  # noqa: E402
from live import LiveReplay  # noqa: E402
from run_experiments import detector_config  # noqa: E402

METHODS = {"static": color("static"), "node-global": color("node-global"), "ewma": "#8e6bbf"}
LABELS = {"static": label("static"), "node-global": label("node-global"), "ewma": "EWMA bias correction"}
ACTUAL = "#1f1f1e"
WARMUP = 288  # steps (one day) replayed before the shown window so the detector has a baseline
# Two blockages from the test runs (incident seed 2) where the adapter gained most among those with
# no network-wide data outage nearby: best cases, picked so the effect is visible. "Custom" lets you
# place a blockage anywhere.
PRESETS = {
    "Example: 2-hour blockage": dict(sensor=116, dur=24, onset="2012-06-13 17:20",
                                     note="Sensor 717572 and 4 neighbours, Wed 13 June 17:20. A best case from the test runs."),
    "Example: 45-min blockage": dict(sensor=116, dur=9, onset="2012-06-13 18:30",
                                     note="Sensor 717572 and 4 neighbours, Wed 13 June 18:30. A best case from the test runs."),
}
REAL_EVENT = dict(sensor="717462", start="2012-06-18 12:30", end="2012-06-18 19:30")


@st.cache_resource(show_spinner="Loading the data and the trained model...")
def load(source):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfgs = {}
    for f in ("test_variants.jsonl", "test_variants_ewma.jsonl"):
        for line in (ROOT / "results" / f).read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                c = json.loads(line)
                cfgs[c["name"]] = c
    det = detector_config()
    if source != LIVE:
        ckpt = sorted((ROOT / "checkpoints").glob("metr_exp1_best_*.pth"))[-1]
        _, adj = data.load_adj()
        return dict(dev=dev, model=gwn.build(dev, ckpt), scaler=data.official_scaler(),
                    nbrs=incidents.neighbours(adj), det=det, cfgs=cfgs)
    # PEMS-BAY model with the METR-LA settings, as in scripts/bay_check.py. Its error profile is
    # stored shifted by the 12 steps PEMS-BAY lost to DST; roll it back to wall-clock slots.
    ckpt = sorted((ROOT / "checkpoints").glob("bay_exp1_best_*.pth"))[-1]
    ids, adj = data.load_adj(BAY_ADJ)
    z = np.load(ROOT / "results" / "bay" / "profile.npz")
    det.update(norm=(np.roll(z["mu"], 12, 0), np.roll(z["sd"], 12, 0)), nbrs=drift.neighbour_index(adj))
    sc = json.loads((ROOT / "results" / "bay" / "scaler.json").read_text())
    return dict(dev=dev, model=gwn.build(dev, ckpt, adj_pkl=BAY_ADJ, nodes=len(ids)), ids=ids,
                scaler=(sc["mean"], sc["std"]), nbrs=incidents.neighbours(adj), det=det, cfgs=cfgs)


@st.cache_data(ttl=300, show_spinner="Reading the saved feed...")
def load_series(source):
    if source == LIVE:
        df = data.load_pems_feed(ROOT / "data_live", load(source)["ids"])
        return df, 0
    df = data.load_speed_df()
    return df, data.test_start(len(df))


R = dict(load(source))
R["df"], R["test_start"] = load_series(source)
R["speed"], R["tod"] = R["df"].values, replay.time_of_day(R["df"].index)
df, index = R["df"], R["df"].index
sensors = list(df.columns)


def make_policies():
    out = {"static": replay.Static()}
    for name in ("node-global", "ewma"):
        c = dict(R["cfgs"][name])
        c.pop("name")
        kind = c.pop("policy")
        det = {**R["det"], **c.pop("det", {})}
        out[name] = adapt.POLICIES[kind](R["model"], R["tod"], R["scaler"], R["dev"], **det, **c)
    return out


# ---------------------------------------------------------------- controls
st.sidebar.header("Scenario")
RECENT = "Recent traffic"
if source == LIVE:
    scenario = st.sidebar.radio("What to replay", [RECENT, "Synthetic blockage"])
    days = sorted({d for d in index[R["test_start"] + 12:].normalize()})
else:
    scenario = st.sidebar.radio("What to replay", ["Synthetic blockage", "Real slowdown in the data", "Normal traffic"])
    days = sorted({d for d in index[R["test_start"] + 288: len(df) - 300].normalize()})

if scenario == RECENT:
    hours = st.sidebar.slider("Hours to replay", 1, 12, 12)
    # the newest data without a gap that is long enough; if today is still too short (the day
    # file of yesterday comes out the next morning), this falls back to the last full day
    has = np.r_[False, R["speed"].any(1), False]
    starts, ends = np.flatnonzero(has[1:] & ~has[:-1]), np.flatnonzero(~has[1:] & has[:-1]) - 1
    long_enough = [(a, e) for a, e in zip(starts, ends) if e - a >= hours * 12 + replay.SEQ]
    first, t_end = map(int, (long_enough or list(zip(starts, ends)))[-1])
    t_show = min(max(t_end - hours * 12, first + replay.SEQ), t_end - 1)
    # sensors sorted by their lowest speed in the window, so real slowdowns come first
    low = np.where(R["speed"][t_show:] > 0, R["speed"][t_show:], np.inf).min(0)
    order = [i for i in np.argsort(low) if np.isfinite(low[i])]
    sensor = st.sidebar.selectbox("Sensor (slowest first)", order,
                                  format_func=lambda i: f"{sensors[i]} (min {low[i]:.0f} mph)")
    event = None
    st.sidebar.caption(f"Shown: {index[t_show]:%a %d %b %H:%M} to {index[t_end]:%H:%M} Pacific time. "
                       f"Newest snapshot: {index[-1]:%a %d %b %H:%M}.")
elif scenario == "Real slowdown in the data":
    sensor = sensors.index(REAL_EVENT["sensor"])
    t_show, t_end = index.get_loc(REAL_EVENT["start"]), index.get_loc(REAL_EVENT["end"])
    event = None
    st.sidebar.caption(f"Sensor {REAL_EVENT['sensor']}, 18 June 2012: speed falls from about 68 to about "
                       "5 mph in the early afternoon and stays low for hours. Nothing is injected.")
else:
    preset = None
    if scenario == "Synthetic blockage":
        preset = st.sidebar.selectbox("Start from", (list(PRESETS) if source != LIVE else []) + ["Custom"])
    if preset in PRESETS:
        p = PRESETS[preset]
        sensor, dur = p["sensor"], p["dur"]
        onset = index.get_loc(p["onset"])
        st.sidebar.caption(p["note"])
    else:
        day = st.sidebar.selectbox("Day", days, index=min(8, len(days) - 1),
                                   format_func=lambda d: d.strftime("%a %d %b %Y"))
        sensor = st.sidebar.selectbox("Sensor", range(len(sensors)), index=3,
                                      format_func=lambda i: f"{sensors[i]} (index {i})")
        hour = st.sidebar.slider("Start of the blockage" if scenario == "Synthetic blockage" else "Start time",
                                 6.0, 19.0, 11.0, 0.25, format="%.2f h")
        onset = index.get_loc(day) + int(round(hour * 12))
        if scenario == "Synthetic blockage":
            dur = st.sidebar.radio("Length", [9, 24], format_func=lambda d: "45 min" if d == 9 else "2 hours",
                                   horizontal=True)
    if scenario == "Synthetic blockage":
        cluster = incidents.bfs_cluster(R["nbrs"], sensor, 5) or [sensor]
        event = pd.DataFrame([dict(onset=onset, end=onset + dur + 3, sensors=cluster, factor=0.15, duration=dur, ramp=2)])
        t_show, t_end = onset - 12, onset + dur + 4 + 30
    else:
        event, t_show, t_end = None, onset, onset + 60
    t_end = min(t_end, len(df) - 1)
    if t_show >= t_end:
        st.warning("No saved data after that time yet. Pick an earlier start.")
        st.stop()

st.sidebar.header("Display")
h = st.sidebar.radio("Forecast horizon", [3, 6], format_func=lambda k: f"{k * 5} min ahead", horizontal=True)
pause = st.sidebar.slider("Seconds per step", 0.0, 0.5, 0.02, 0.02)
run = st.sidebar.button("Run", type="primary")

speed = incidents.inject(R["speed"], event) if event is not None else R["speed"]
if event is not None:
    e = event.iloc[0]
    st.caption(f"Blockage: {len(e.sensors)} neighbouring sensors drop to 0.15x their speed from "
               f"{index[e.onset]:%H:%M} for {e.duration * 5} minutes (with a short ramp in and out). "
               f"Shown: sensor {sensors[sensor]}.")


# ---------------------------------------------------------------- drawing
def figure(times, hist, now_t, current, alarms):
    fig = go.Figure()
    shown = [t for t in times if t <= now_t]
    x = index[shown]
    if event is not None:
        e = event.iloc[0]
        fig.add_vrect(x0=index[e.onset], x1=index[e.end], fillcolor="#e34948", opacity=0.08, line_width=0)
    y = speed[shown, sensor]
    fig.add_trace(go.Scatter(x=x, y=np.where(y == 0, np.nan, y), name="Actual speed",
                             line=dict(color=ACTUAL, width=3), hovertemplate="%{y:.1f} mph"))
    for name, c in METHODS.items():
        fig.add_trace(go.Scatter(x=x, y=[hist[name].get(t, np.nan) for t in shown], name=LABELS[name],
                                 line=dict(color=c, width=2), hovertemplate="%{y:.1f} mph"))
        if current.get(name) is not None:  # what the method expects next, issued at the current step
            ahead = index[now_t] + pd.to_timedelta(5 * np.arange(h + 1), "min")  # may run past the data
            yy = [speed[now_t, sensor] or np.nan] + list(current[name][:h])
            fig.add_trace(go.Scatter(x=ahead, y=yy, showlegend=False, hoverinfo="skip",
                                     line=dict(color=c, width=1.5, dash="dot")))
    for a in alarms:
        fig.add_vline(x=index[a], line_color=color("node-global"), line_dash="dot", line_width=1)
    fig.add_vline(x=index[now_t], line_color="#6b6a64", line_width=1)
    fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.12), font=dict(size=13),
                      xaxis=dict(range=[index[times[0]], index[times[-1]] + pd.Timedelta(minutes=5 * h)], showline=True),
                      yaxis=dict(title="Speed (mph)", range=[0, 80], gridcolor="#e6e5e0"))
    return fig


def errors(times, hist, now_t):
    """MAE on the shown sensor so far, over the blockage window (or the whole window without one)."""
    if event is not None:
        e = event.iloc[0]
        window = [t for t in times if e.onset <= t <= e.end + 12 and t <= now_t]
    else:
        window = [t for t in times if t <= now_t]
    out = {}
    for name in METHODS:
        pairs = [(hist[name][t], speed[t, sensor]) for t in window if t in hist[name] and speed[t, sensor] != 0]
        out[name] = np.mean([abs(p - a) for p, a in pairs]) if pairs else np.nan
    return out


chart, stats = st.empty(), st.empty()
settings = (source, scenario, sensor, h, t_show, t_end)  # a saved run is only redrawn for the same choices


def show_stats(err):
    with stats.container():
        what = "during the blockage" if event is not None else "so far"
        st.markdown(f"**Mean error on the shown sensor {what}** ({h * 5}-minute-ahead forecasts)")
        for col, (name, v) in zip(st.columns(len(METHODS)), err.items()):
            col.metric(LABELS[name], "–" if np.isnan(v) else f"{v:.1f} mph")


@st.cache_resource(max_entries=8, show_spinner=False)
def warmed(key, _speed, t_show):
    """The replay advanced to just before the window. Cached, so a second run of the same window
    (another sensor or horizon too) starts at once; each run steps a deep copy."""
    live = LiveReplay(R["model"], _speed, R["tod"], R["scaler"], make_policies(), max(t_show - WARMUP, replay.SEQ), R["dev"])
    while live.now < t_show - 1:
        live.step()
    return live


if run:
    key = (source, len(df), t_show, None if event is None else event.to_json())
    with st.spinner("Warming up the detector on the day before the window (first run of a window only)..."):
        live = copy.deepcopy(warmed(key, speed, t_show))
    times, hist, alarms = list(range(t_show, t_end + 1)), {n: {} for n in METHODS}, []
    for now_t in times:
        _, raised = live.step()
        if raised.get("node-global"):
            alarms.append(now_t)
        for name in METHODS:
            v = live.forecast_for(name, now_t, h)
            if v is not None:
                hist[name][now_t] = v[sensor]
        current = {n: live.preds[n][now_t][:, sensor] for n in METHODS}
        chart.plotly_chart(figure(times, hist, now_t, current, alarms), width="stretch")
        show_stats(errors(times, hist, now_t))
        if pause:
            time.sleep(pause)
    st.session_state["live_last"] = (settings, times, hist, alarms, current)
elif st.session_state.get("live_last") and st.session_state["live_last"][0] == settings:
    _, times, hist, alarms, current = st.session_state["live_last"]
    chart.plotly_chart(figure(times, hist, times[-1], current, alarms), width="stretch")
    show_stats(errors(times, hist, times[-1]))
else:
    st.info("Choose a scenario in the sidebar and press **Run**.")

st.caption(
    f"Solid lines: each method's forecast made {h * 5} minutes earlier, drawn at the time it was for. "
    "Dotted lines: what each method expects next. Dotted vertical lines: alarms of the drift detector "
    "that triggers the adapter. EWMA has no detector, it corrects all the time. Shaded: the blockage. "
    "Each run first replays up to 24 hours before the window without drawing them, so the detector "
    "has a baseline."
)
