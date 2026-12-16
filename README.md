# Skip-Proof Playlist

CSAI-3210 Introduction to AI, Fall 2026 (Webster University in Tashkent).

A website that predicts which songs you will skip, finds similar songs, and plans a playlist that keeps you listening.

| Part | Area | What it does |
|---|---|---|
| `src/skipmodel.py` | Classical ML | Logistic regression + gradient boosting predict `skip_2` |
| `src/vectors.py` | Classical ML | Track vectors (scaling + PCA), k-means clusters, kNN similarity |
| `src/search.py` | Search and planning | Beam search; step cost = skip probability + distance + variety penalty |
| `app.py` | App | Streamlit site |

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
The first start trains everything (about 15 seconds). To retrain and print the metrics: `python -m src.pipeline`.

## Data (important)
- **Tracks are real.** `data/tracks.csv` holds 8,000 real Spotify tracks (title, artist, audio features, popularity, release year), sampled from the public
  TidyTuesday `spotify_songs` dataset (https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21, collected with the spotifyr package).
  Cite it, and check its terms before reusing it. If `tracks.csv` is missing, `src/real_tracks.py` downloads and prepares it.
- **Listening sessions and skips are simulated.** `src/data.py` generates 15,000 sessions with a hidden skip rule (position, distance from the previous song,
  closeness to the first song, context, time of day, popularity). Real skip logs exist only in the Spotify Sequential Skip Prediction Challenge (AIcrowd), which is too
  large to use here. So the skip model's scores and the playlist results show that the pipeline works, not how it performs on real listeners.
- The app recommends and orders songs from this catalog. It does not search the internet or play audio.

To use real skip logs, save `data/plays.csv` with columns `session_id, pos, track, prev, first, ctx, hour, premium, skip_2`
(`track`, `prev`, `first` are `track_id`s from `tracks.csv`; `ctx` is an index into `CONTEXTS`; at position 0, `prev` = `first` = `track`).

## Evaluation
- Skip model: ROC-AUC and log loss on held-out sessions (split by session); baselines = most common outcome, skip rate by position.
- Vectors: silhouette score to choose K; baseline for similarity = random neighbours.
- Playlists: expected songs kept vs shuffle, most popular, and search with random candidates; variety = clusters visited.

## Deploy
Push to this repo, then create an app on Streamlit Community Cloud pointing at `app.py`.
