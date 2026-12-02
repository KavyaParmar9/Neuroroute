"""NeuroRoute demo dashboard:  streamlit run app.py"""
import json
import tempfile

import pandas as pd
import plotly.express as px
import streamlit as st

from bench.run import RUNS, summary
from neuroroute.router import NeuroRoute

st.set_page_config(page_title="NeuroRoute", layout="wide")
st.title("NeuroRoute — self-optimizing inference")


@st.cache_resource
def router(allow_cloud: bool):
    return NeuroRoute(allow_cloud=allow_cloud)


tab_live, tab_bench = st.tabs(["Live routing", "Benchmark"])

with tab_live:
    allow_cloud = st.toggle("Allow cloud escalation (DeepSeek)", value=False)
    q = st.text_area("Query", "A shop sells pens at 12 rupees each. Ravi buys 7 pens and pays with a 100 rupee "
                              "note. How much change does he get?")
    up_img, up_audio = st.columns(2)
    img = up_img.file_uploader("Image (optional): routes to the vision models", type=["png", "jpg", "jpeg"])
    aud = up_audio.file_uploader("Audio question (optional): transcribed first", type=["wav", "mp3", "m4a"])

    def _save(f):
        if f is None:
            return None
        with tempfile.NamedTemporaryFile(delete=False, suffix="." + f.name.rsplit(".", 1)[-1]) as tmp:
            tmp.write(f.getvalue())
        return tmp.name

    if st.button("Route & answer", type="primary") and (q.strip() or aud):
        nr = router(allow_cloud)
        media = {"image": _save(img), "audio": _save(aud)}
        if media["audio"]:
            q = ""                          # the spoken question replaces the typed one
        with st.spinner("running..."):
            tr = nr.answer(q, **media)
        est = nr.estimator.estimate(tr.query, has_image=bool(img))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final tier", tr.final_tier)
        c2.metric("Latency", f"{tr.latency_s:.2f} s")
        c3.metric("Cost", f"${tr.cost_usd:.6f}")
        c4.metric("Confidence", f"{tr.confidence:.2f}")
        st.subheader("Answer")
        st.write(tr.answer)
        left, right = st.columns(2)
        with left:
            st.subheader("Complexity estimate")
            st.json({"task_type": est.task_type, "difficulty": est.difficulty, "risk": est.risk,
                     "needs_retrieval": est.needs_retrieval, "start_tier": est.start_tier, "features": est.features})
        with right:
            st.subheader("Plan")
            st.json(tr.plan)
        st.subheader("Execution trace")
        st.dataframe(pd.DataFrame([s.__dict__ for s in tr.steps]), use_container_width=True)
        st.caption(f"Stop reason: {tr.stop_reason}")

with tab_bench:
    s = summary()
    if s.empty:
        st.info("No benchmark runs yet: `python -m bench.run --system fixed:S --per-type 10`")
    else:
        st.dataframe(s, use_container_width=True)
        d = s.reset_index()
        fig = px.scatter(d, x="cost_per_1k_queries_usd", y="accuracy", text="system", size="n",
                         title="Cost vs accuracy (up-left is better)")
        fig.update_traces(textposition="top center")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.scatter(d, x="mean_latency_s", y="accuracy", text="system", title="Latency vs accuracy")
        fig2.update_traces(textposition="top center")
        st.plotly_chart(fig2, use_container_width=True)
        rows = [json.loads(l) for p in RUNS.glob("*.jsonl") for l in p.read_text().splitlines() if l.strip()]
        df = pd.DataFrame(rows)
        st.plotly_chart(px.histogram(df[df.system == "router"], x="final_tier", color="type",
                                     title="Router: where queries ended up"), use_container_width=True)
