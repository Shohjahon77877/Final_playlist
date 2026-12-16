"""Skip-Proof Playlist: Streamlit site.  Run:  streamlit run app.py"""
import json, os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from src.config import CONTEXTS
from src.data import load_or_make
from src.search import beam_search, shuffle_playlist

st.set_page_config(page_title="Skip-Proof Playlist", page_icon="🎧", layout="wide")


@st.cache_resource(show_spinner="First start: training the models (about 15 seconds)...")
def load():
    if not os.path.exists("artifacts/bundle.joblib"):
        from src.pipeline import run
        os.makedirs("artifacts", exist_ok=True)
        run()
    tracks, _ = load_or_make("data")
    bundle = joblib.load("artifacts/bundle.joblib")
    metrics = json.load(open("artifacts/metrics.json"))
    return tracks, bundle["fb"], bundle["model"], bundle["space"], metrics


tracks, fb, model, space, metrics = load()
CTX_LABEL = {"editorial_playlist": "Curated playlist", "user_collection": "My own library",
             "charts": "Charts", "radio": "Radio"}

st.title("🎧 Skip-Proof Playlist")
st.caption("Predicts how likely you are to skip each song, finds similar songs with vectors, k-means clusters and kNN, "
           "then plans the order with beam search.")
st.info("Songs, artists and audio features are **real** (public Spotify dataset). Listening sessions and skips are "
        "**simulated**, so the numbers show that the pipeline works, not how it performs on real listeners. "
        "The app recommends and orders songs from this catalog; it does not play music.")

with st.sidebar:
    st.header("Your session")
    q = st.text_input("Search for a seed song or artist", "love")
    matches = tracks[tracks.name.str.contains(q, case=False, regex=False)].head(200) if q else tracks.head(200)
    if matches.empty:
        st.warning("No song matches. Showing the first songs instead.")
        matches = tracks.head(200)
    seed = int(st.selectbox("Seed song", matches.track_id, format_func=lambda i: tracks.name[i]))
    ctx_name = st.selectbox("Listening context", CONTEXTS, format_func=CTX_LABEL.get)
    hour = st.slider("Hour of day", 0, 23, 21)
    premium = st.checkbox("Premium account", True)
    length = st.slider("Playlist length", 5, 20, 10)
    var = st.slider("Variety strength", 0.0, 0.6, 0.2, 0.05,
                    help="0 = stay as close to the seed as possible. Higher = visit more clusters.")
    go = st.button("Build playlist", type="primary", width="stretch")

tab1, tab2, tab3 = st.tabs(["Playlist", "Evaluation", "How it works"])
ctx = CONTEXTS.index(ctx_name)

with tab1:
    if not go and "last" not in st.session_state:
        st.write("Pick a seed song on the left and press **Build playlist**.")
    if go:
        path, probs = beam_search(space, fb, model, seed, length, ctx, hour, int(premium), lam_var=var)
        rng = np.random.default_rng(0)
        shuf = []
        for _ in range(30):
            sp = shuffle_playlist(len(tracks), seed, length, rng)
            X = fb.build(np.array(sp[1:]), np.array(sp[:-1]), np.full(length - 1, seed), np.arange(1, length),
                         ctx, hour, int(premium))
            shuf.append((1 - model.predict_proba(X)[:, 1]).sum())
        st.session_state["last"] = (path, probs, float(np.mean(shuf)))
    if "last" in st.session_state:
        path, probs, shuf_keep = st.session_state["last"]
        keep = np.array(probs[1:])
        kept = float((1 - keep).sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Songs expected to be kept", f"{kept:.1f} / {len(path) - 1}")
        c2.metric("Shuffle would keep", f"{shuf_keep:.1f} / {len(path) - 1}", f"{kept - shuf_keep:+.1f} with this playlist")
        c3.metric("Clusters visited", len(set(space.cluster[path])))
        t = tracks.loc[path]
        out = pd.DataFrame({
            "#": range(1, len(path) + 1), "Song": t.name.values,
            "Keep chance": ["seed" if i == 0 else f"{100 * (1 - probs[i]):.0f}%" for i in range(len(path))],
            "Genre": t.subgenre.values if "subgenre" in t else "",
            "Sounds like": [space.cluster_desc[c] for c in space.cluster[path]],
            "Cluster": space.cluster[path],
            "Tempo": t.tempo.round().astype(int).values, "Energy": t.energy.round(2).values})
        has_audio = "spotify_id" in t
        if has_audio:
            out["Listen"] = ["https://open.spotify.com/track/" + s for s in t.spotify_id]
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={"Listen": st.column_config.LinkColumn("Listen", display_text="\u25b6 Open")}
                     if has_audio else None)
        if has_audio:
            pick = st.selectbox("Listen to a song from the playlist", range(len(path)),
                                format_func=lambda i: f"{i + 1}. {t.name.values[i]}")
            embed = f"https://open.spotify.com/embed/track/{t.spotify_id.values[pick]}"
            if hasattr(st, "iframe"):
                st.iframe(embed, height=152)
            else:   # older Streamlit versions
                components.html(f'<iframe src="{embed}" width="100%" height="152" frameborder="0" '
                                'allow="encrypted-media" style="border-radius:12px"></iframe>', height=160)
            st.caption("Plays through Spotify: a 30-second preview, or the full song if you are logged in to Spotify in this browser. "
                       "The app itself stores no audio.")
        st.caption("Keep chance = 1 − predicted skip probability, given the previous song, the position, and your context.")
        st.bar_chart(pd.DataFrame({"Keep chance": 1 - keep}, index=[f"{i + 2}" for i in range(len(keep))]))

with tab2:
    st.subheader("Skip model (held-out sessions, split by session)")
    sm = pd.DataFrame(metrics["skip_model"]).T.rename(columns={"auc": "ROC-AUC", "logloss": "Log loss"})
    st.dataframe(sm.style.format("{:.3f}"), width="stretch")
    st.caption(f"Best model: {metrics['best_model']}. {metrics['n_plays']:,} plays, {metrics['n_tracks']:,} tracks, "
               f"skip rate {metrics['skip_rate']:.0%}.")
    st.subheader("Vectors and clusters")
    sil = pd.Series(metrics["silhouette_by_k"]); sil.index = sil.index.astype(int)
    st.bar_chart(sil.rename("Silhouette score"))
    st.caption(f"K = {metrics['k']} chosen by the best silhouette score. Songs per cluster: {metrics['cluster_sizes']}.")
    st.subheader("Playlist methods (100 random seeds, length 10, simulated listener)")
    pe = pd.DataFrame(metrics["playlist_eval"]).T.rename(columns={
        "model_keep": "Kept (model)", "true_keep": "Kept (simulator)", "clusters": "Clusters", "step_dist": "Step distance"})
    st.dataframe(pe.style.format("{:.2f}"), width="stretch")
    st.caption("Out of 9 songs after the seed. Variety costs some keep chance: the full method trades a few kept songs "
               "for more clusters. On real skip logs, use the replay test and a blind user test instead of the simulator.")

with tab3:
    st.markdown("""
**1. Skip model (Classical ML).** Logistic regression and gradient boosting predict the chance that a song is skipped,
using its audio features, the previous song, the position in the session, how far it is from the seed, and the context.

**2. Vectors, clusters, similarity (Classical ML).** Each song becomes a vector (scaled audio features and acoustic vector, reduced by PCA).
K-means groups songs into clusters, and kNN finds the most similar songs to any song.

**3. Beam search (Search and planning).** From the seed, the search tries the nearest neighbours of each song (plus a few songs from the closest
other cluster), scores each step by *skip probability + distance + a variety penalty*, and keeps the best 8 partial playlists at every step.
""")
