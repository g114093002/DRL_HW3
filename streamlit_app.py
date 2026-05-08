from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.dqn_agents import TrainConfig, train


st.set_page_config(page_title="HW3 DQN GridWorld", layout="wide")
st.title("HW3 DQN GridWorld")

with st.sidebar:
    st.header("Experiment")
    agent = st.selectbox("Agent", ["dqn", "double", "dueling", "rainbow"], index=0)
    mode = st.selectbox("Mode", ["static", "player", "random"], index=0)
    episodes = st.slider("Episodes", min_value=50, max_value=2000, value=300, step=50)
    seed = st.number_input("Seed", min_value=0, value=7, step=1)
    run_clicked = st.button("Run training", type="primary")

if run_clicked:
    with st.spinner("Training..."):
        out = train(TrainConfig(agent=agent, mode=mode, episodes=int(episodes), seed=int(seed)))
    st.success(f"Saved {out}")

run_files = sorted(Path("runs").glob("*.csv"))
if not run_files:
    st.info("No runs yet. Start one from the sidebar or run `python train.py`.")
    st.stop()

frames = [pd.read_csv(path).assign(file=path.name) for path in run_files]
df = pd.concat(frames, ignore_index=True)

left, right = st.columns([2, 1])
with left:
    st.subheader("Reward")
    chart_df = df.copy()
    chart_df["series"] = chart_df["agent"] + " / " + chart_df["mode"] + " / seed " + chart_df["file"].str.extract(r"seed(\d+)")[0]
    st.line_chart(chart_df, x="episode", y="reward", color="series")

with right:
    st.subheader("Summary")
    summary = (
        df.groupby(["agent", "mode", "file"], as_index=False)
        .tail(50)
        .groupby(["agent", "mode"], as_index=False)
        .agg(avg_reward=("reward", "mean"), success_rate=("success", "mean"), avg_steps=("steps", "mean"))
        .sort_values(["mode", "avg_reward"], ascending=[True, False])
    )
    st.dataframe(summary, use_container_width=True)

st.subheader("Loss")
loss_df = df.dropna(subset=["loss"]).copy()
if loss_df.empty:
    st.caption("Loss appears after the replay buffer has enough samples.")
else:
    loss_df["series"] = loss_df["agent"] + " / " + loss_df["mode"]
    st.line_chart(loss_df, x="episode", y="loss", color="series")

st.subheader("Raw Results")
st.dataframe(df, use_container_width=True)
