"""Interactive dashboard.

    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from sds import Scenario, make_policy, run_once, summarise
from sds.config import PACKAGE_LABELS, PACKAGES, effector_types_for, with_package
from sds.metrics import KILL_CHAIN_STEPS
from sds.viewer3d import build_payload, render_html

POLICY_LABELS = {
    "sapk": "SAP-K (final): keyed challenge + self-check + SI-governed engagement",
    "wta_greedy": "Greedy WTA (strong baseline)",
    "wta_opt": "Exact per-step WTA, Hungarian (baseline)",
    "cridaa": "Criticality-driven assignment, after Pandey & Muniraj 2026 (baseline)",
    "bbo": "Learned priority policy (baseline)",
    "sap4": "Proposed v4: kinematic response signature",
    "sap3": "Proposed v3: behavioural-baseline challenge-response",
    "sap2": "Proposed v2: time-locked challenge-response",
    "sap": "Proposed v1: saturation-adaptive probing",
    "cost_aware": "Cost-aware (baseline)",
    "threat": "Threat-first (baseline)",
    "naive": "Naive FCFS (baseline)",
    "sap_no_probe": "Proposed without probing (ablation)",
    "sap_fixed": "Proposed with probing always on (ablation)",
}
try:   # the deep-RL agent needs PyTorch and a trained model (run_drl.py)
    import torch  # noqa: F401

    from sds.rl_env import MODEL_FILE
    if MODEL_FILE.exists():
        POLICY_LABELS["drl"] = "Deep RL agent, maskable PPO (baseline)"
except ImportError:
    pass
BEAM_COLORS = {"missile": "#1e88e5", "gun": "#fbc02d", "laser": "#8e24aa", "jammer": "#43a047"}

st.set_page_config(page_title="Counter-Swarm Defence Simulator", layout="wide")
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Rajdhani:wght@600;700&display=swap" rel="stylesheet">
<style>
  .block-container { padding-top: 1.6rem; max-width: 1500px; }
  h1, h2, h3 { font-family: Rajdhani, sans-serif !important; letter-spacing: 0.06em; }
  .hero { border: 1px solid rgba(110,170,205,0.22); border-radius: 8px; padding: 14px 18px; margin-bottom: 14px;
          background: linear-gradient(90deg, rgba(63,216,255,0.08), rgba(5,8,13,0) 70%); }
  .hero .t { font-family: Rajdhani, sans-serif; font-weight: 700; font-size: 28px; letter-spacing: 0.12em; color: #e8f6ff; }
  .hero .s { font-family: 'JetBrains Mono', monospace; color: #7f98a8; font-size: 12.5px; margin-top: 2px; }
  [data-testid="stMetric"] { background: #0a121b; border: 1px solid rgba(110,170,205,0.18); border-radius: 6px; padding: 10px 14px; }
  [data-testid="stMetricLabel"] p { font-family: 'JetBrains Mono', monospace; font-size: 11px; letter-spacing: 0.08em;
          text-transform: uppercase; color: #7f98a8; }
  [data-testid="stMetricValue"] { font-family: Rajdhani, sans-serif; font-weight: 700; }
  .stTabs [data-baseweb="tab"] { font-family: 'JetBrains Mono', monospace; letter-spacing: 0.06em; }
  section[data-testid="stSidebar"] { border-right: 1px solid rgba(110,170,205,0.15); }
</style>
<div class="hero"><div class="t">LAYERED AIR DEFENCE // COUNTER-SWARM SIMULATOR</div>
<div class="s">Six-step kill chain · saturation-adaptive active probing for decoy discrimination · all values notional</div></div>
""", unsafe_allow_html=True)
DARK = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#070d15",
            font=dict(family="JetBrains Mono, monospace", size=11))

with st.sidebar:
    st.header("Defence package")
    package = st.selectbox("Unit size", list(PACKAGES), format_func=PACKAGE_LABELS.get,
                           help="Sized after publicly reported units; see docs/ASSUMPTIONS.md")
    st.header("Scenario")
    swarm = st.slider("Swarm size", 10, 250, 100, 10)
    decoys = st.slider("Decoy share", 0.0, 0.9, 0.5, 0.05)
    waves = st.slider("Waves", 1, 5, 2)
    sector = st.slider("Attack sector (degrees)", 30, 360, 120, 10)
    weather = st.slider("Visibility (1 = clear)", 0.3, 1.0, 1.0, 0.05)
    reaction = st.slider("Command reaction time (s)", 0.5, 10.0, 2.0, 0.5)
    missile_scale = st.slider("Missile stock (x baseline)", 0.0, 3.0, 1.0, 0.25)
    radar = st.slider("Radar range (m)", 2000, 9000, 5000, 250)
    environment = st.radio("Environment", ["realistic", "simple"], horizontal=True,
                           help="Realistic: altitude, terrain masking, weaving approaches, route turns.")
    behaviour = st.radio("Decoy behaviour", ["passive", "scripted", "reactive"], horizontal=True,
                         help="Scripted decoys jink at random times; reactive decoys sense the probe "
                              "and respond at real-drone latency.")
    jink = st.slider("Decoy jink rate (per s)", 0.05, 1.6, 0.35, 0.05, disabled=behaviour != "scripted")
    key_match = st.slider("Decoys' chance of matching the key", 0.25, 0.95, 0.25, 0.05,
                          disabled=behaviour != "reactive",
                          help="0.25 = guessing one of four directions. Higher = decoys that can "
                               "read the keyed challenge (SAP-K's self-check should then stop probing).")
    sensor_attack = st.checkbox("Attacker degrades radar with each real leak")
    st.header("Defence policy")
    policy = st.selectbox("Policy", list(POLICY_LABELS), format_func=POLICY_LABELS.get)
    seed = st.number_input("Random seed", 0, 10_000, 7)

base = with_package(Scenario(), package)
scenario = base.with_(swarm_size=swarm, decoy_fraction=decoys, waves=waves,
                      attack_sector_deg=sector, weather_visibility=weather,
                      reaction_time=reaction, effector_scale={"missile": missile_scale},
                      sensor=replace(base.sensor, radar_range=radar), decoy_behaviour=behaviour,
                      jink_rate=jink, sensor_attack=sensor_attack, environment=environment,
                      decoy_key_match=None if key_match <= 0.25 else key_match)


@st.cache_data(show_spinner="Running simulation...")
def simulate(sc: Scenario, policy_name: str, seed_: int):
    res = run_once(sc, make_policy(policy_name), seed=seed_, record_frames=True, frame_every=2.0)
    return res, summarise(res)


@st.cache_data(show_spinner="Building 3D engagement...")
def engagement_3d(sc: Scenario, policy_name: str, seed_: int) -> str:
    payload, _ = build_payload(sc, make_policy(policy_name), seed=seed_)
    return render_html(payload)


res, summary = simulate(scenario, policy, int(seed))

c = st.columns(6)
c[0].metric("Real drones leaked", summary["leaked_real"], help="Real drones that reached the base")
c[1].metric("Real drones killed", summary["killed_real"])
c[2].metric("Missiles fired", summary["missiles_used"])
c[3].metric("Missiles on decoys", summary["missiles_on_decoys"])
c[4].metric("Probes", summary["probes"])
c[5].metric("Cost per real kill (lakh)", f"{summary['cost_per_real_kill']:.1f}")

tab_3d, tab_map, tab_chain, tab_si, tab_cmp = st.tabs(
    ["3D engagement", "2D top view", "Kill chain", "Saturation index", "Compare policies"])

with tab_3d:
    html = engagement_3d(scenario, policy, int(seed))
    components.html(html, height=820, scrolling=False)
    st.download_button("Download this engagement as a standalone 3D file", html,
                       file_name=f"engagement_{policy}_{swarm}drones_seed{seed}.html", mime="text/html")
    st.caption("Drag to orbit, scroll to zoom, right-drag to pan. Colours show what the defender believes; "
               "switch to ground truth to see which drones really were decoys. Altitude is shown ×3 (each drone's simulated altitude in the realistic environment).")


def frame_traces(fr):
    groups = {
        "Real, inbound": ([], [], [], "#e53935", "circle", 9),
        "Decoy, inbound": ([], [], [], "#90a4ae", "circle", 9),
        "Killed": ([], [], [], "#a1887f", "x", 7),
        "Leaked": ([], [], [], "#ff6f00", "star", 13),
    }
    for _id, x, y, state, is_decoy, p in fr.drones:
        if state == "killed":
            key = "Killed"
        elif state == "leaked":
            key = "Leaked"
        else:
            key = "Decoy, inbound" if is_decoy else "Real, inbound"
        groups[key][0].append(x)
        groups[key][1].append(y)
        groups[key][2].append(f"drone {_id}<br>P(decoy) = {p:.2f}")
    traces = [go.Scatter(x=g[0], y=g[1], mode="markers", name=name, text=g[2],
                         hoverinfo="text", marker=dict(color=g[3], symbol=g[4], size=g[5]))
              for name, g in groups.items()]
    for eff, color in BEAM_COLORS.items():
        xs, ys = [], []
        for e, x, y, _action in fr.beams:
            if e == eff:
                xs += [0, x, None]
                ys += [0, y, None]
        dash = "dot" if eff == "jammer" else "solid"
        traces.append(go.Scatter(x=xs, y=ys, mode="lines", name=f"{eff} engagement",
                                 line=dict(color=color, width=1.5, dash=dash), hoverinfo="skip"))
    return traces


with tab_map:
    if not res.frames:
        st.info("No frames recorded.")
    else:
        lim = scenario.spawn_radius * 1.08
        shapes = []
        for name, et in effector_types_for(scenario).items():
            r = et.max_range * (scenario.weather_visibility if name == "laser" else 1.0)
            shapes.append(dict(type="circle", x0=-r, y0=-r, x1=r, y1=r,
                               line=dict(color=BEAM_COLORS[name], width=1, dash="dash")))
        shapes.append(dict(type="circle", x0=-radar, y0=-radar, x1=radar, y1=radar,
                           line=dict(color="#607d8b", width=1, dash="dot")))

        def title(fr):
            return f"t = {fr.t:.0f} s   |   SI = {fr.si:.2f}   |   mode: {fr.mode}"

        base_marker = go.Scatter(x=[0], y=[0], mode="markers", name="Protected base",
                                 marker=dict(symbol="square", size=16, color="#00897b"))
        axes = dict(xaxis=dict(range=[-lim, lim], scaleanchor="y", title="metres"),
                    yaxis=dict(range=[-lim, lim], title="metres"))
        view = st.radio("View", ["Snapshot (pick a moment)", "Animation"], horizontal=True)

        if view.startswith("Snapshot"):
            times = [fr.t for fr in res.frames]
            busiest = max(res.frames, key=lambda fr: len(fr.beams))
            t_pick = st.select_slider("Time (s)", options=times, value=busiest.t,
                                      format_func=lambda v: f"{v:.0f}")
            fr = res.frames[times.index(t_pick)]
            fig = go.Figure(data=frame_traces(fr) + [base_marker])
            fig.update_layout(height=720, shapes=shapes, title=title(fr), **axes, **DARK)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Starts at the busiest moment of the attack. Drag the slider to step through time.")
        else:
            frames = [go.Frame(data=frame_traces(fr), name=f"{fr.t:.0f}",
                               layout=go.Layout(title=title(fr)))
                      for fr in res.frames]
            first = next((fr for fr in res.frames if fr.drones), res.frames[0])
            fig = go.Figure(data=frame_traces(first), frames=frames)
            fig.add_trace(base_marker)
            fig.update_layout(
                height=720, shapes=shapes, title=title(first), **axes, **DARK,
                updatemenus=[dict(type="buttons", x=0.0, y=1.08, direction="left", buttons=[
                    dict(label="Play", method="animate",
                         args=[None, dict(frame=dict(duration=60, redraw=True),
                                          transition=dict(duration=0), fromcurrent=True)]),
                    dict(label="Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ])],
                sliders=[dict(steps=[dict(method="animate", label=f.name,
                                          args=[[f.name], dict(mode="immediate",
                                                               frame=dict(duration=0, redraw=True))])
                                     for f in frames], currentvalue=dict(prefix="t = ", suffix=" s"))],
            )
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Dashed rings: effector ranges for the selected defence package. "
                   "Dotted ring: radar. Green dotted lines are jamming probes or jamming engagements.")

with tab_chain:
    st.subheader("Performance of each step in the kill chain")
    rows = [{"Step": step, "Measure": desc, "Value": round(summary[col], 3)}
            for step, col, desc in KILL_CHAIN_STEPS]
    st.table(pd.DataFrame(rows))
    st.subheader("Where the leaks came from")
    st.write({
        "Real drones never detected": summary["undetected_leaks"],
        "Real drones detected but never engaged": summary["unengaged_real_leaks"],
        "Real drones engaged but missed": summary["leaked_real"] - summary["undetected_leaks"]
        - summary["unengaged_real_leaks"],
    })
    shots = pd.DataFrame({"effector": list(res.shots), "shots": list(res.shots.values())})
    st.bar_chart(shots, x="effector", y="shots")

with tab_si:
    si = pd.DataFrame(res.si_trace, columns=["t", "si", "mode"])
    fig = go.Figure(go.Scatter(x=si["t"], y=si["si"], mode="lines", name="SI",
                               line=dict(color="#d84315")))
    top = max(si["si"].max(), scenario.sap.theta_collapse) * 1.1
    for y0, y1, color, label in [
        (0, scenario.sap.theta_stress, "rgba(76,175,80,0.12)", "NORMAL"),
        (scenario.sap.theta_stress, scenario.sap.theta_collapse, "rgba(255,152,0,0.15)", "STRESS"),
        (scenario.sap.theta_collapse, top, "rgba(244,67,54,0.12)", "COLLAPSE"),
    ]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, annotation_text=label,
                      annotation_position="top left")
    fig.update_layout(height=420, xaxis_title="time (s)", yaxis_title="saturation index", **DARK)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "**SI** = expected real threats arriving within the next "
        f"{scenario.sap.window:.0f} s ÷ expected kills the defence can still deliver in that window "
        "(limited by channels, service time, time-in-range and remaining ammunition). "
        "The proposed policy probes freely in NORMAL, probes only the most uncertain targets in STRESS, "
        "and stops probing to triage in COLLAPSE.")

with tab_cmp:
    st.subheader("Monte Carlo comparison on the current scenario")
    runs = st.slider("Runs per policy", 5, 100, 20, 5)
    chosen = st.multiselect("Policies", list(POLICY_LABELS),
                            default=["cost_aware", "wta_greedy", "sap3", "sapk"], format_func=POLICY_LABELS.get)
    if st.button("Run comparison"):
        rows = []
        bar = st.progress(0.0)
        total = runs * len(chosen)
        for i, p in enumerate(chosen):
            for s in range(runs):
                rows.append(summarise(run_once(scenario, make_policy(p), seed=s)))
                bar.progress((i * runs + s + 1) / total)
        df = pd.DataFrame(rows)
        agg = df.groupby("policy")[["leaked_real", "missiles_on_decoys", "cost_per_real_kill",
                                    "classification_accuracy", "probes"]].mean().round(2)
        st.dataframe(agg)
        cols = st.columns(3)
        for col, metric, title in zip(cols, ["leaked_real", "missiles_on_decoys", "cost_per_real_kill"],
                                      ["Real drones leaked", "Missiles on decoys", "Cost per real kill"]):
            col.bar_chart(agg[metric], y_label=title)
