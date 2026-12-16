"""Data.

Tracks: real Spotify tracks (titles, artists, audio features) from a public dataset, see real_tracks.py.
        If the download fails, a fully synthetic catalog is generated instead.
Plays:  SIMULATED listening sessions with a hidden skip rule (true_skip_prob). Real skip logs come only
        from the Spotify Sequential Skip Prediction Challenge (AIcrowd), which is too large to use here.
To use real skip data, save data/tracks.csv and data/plays.csv with the columns described in the README.
"""
import numpy as np
import pandas as pd
from .config import AUDIO, ACOUSTIC, EXTRA, CONTEXTS

GENRES = ["Chill Acoustic", "Lo-fi Beats", "Indie Pop", "Dance Floor", "Rock Classics",
          "Hip-Hop Cuts", "Late-Night Jazz", "Folk Stories", "Electronic Focus",
          "Latin Groove", "Soft Piano", "Workout Metal"]
CTX_EFFECT = np.array([0.0, -0.5, -0.2, 0.4])   # editorial, own library, charts, radio


def core_matrix(tracks: pd.DataFrame) -> np.ndarray:
    """Audio features rescaled to roughly 0..1 so distances are comparable."""
    c = tracks[AUDIO].to_numpy(float).copy()
    c[:, AUDIO.index("tempo")] = (c[:, AUDIO.index("tempo")] - 60) / 130
    c[:, AUDIO.index("loudness")] = (c[:, AUDIO.index("loudness")] + 30) / 30
    return np.clip(c, 0, 1)


def make_tracks(n_tracks=4000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    k = len(GENRES)
    centers = rng.uniform(0.1, 0.9, size=(k, 8))
    ac_centers = rng.normal(0, 1, size=(k, 8))
    year_c = rng.integers(1975, 2022, size=k)
    genre = rng.integers(0, k, size=n_tracks)
    core = np.clip(centers[genre] + rng.normal(0, 0.09, size=(n_tracks, 8)), 0, 1)
    df = pd.DataFrame(core, columns=AUDIO)
    df["tempo"] = 60 + 130 * df["tempo"]
    df["loudness"] = -30 + 30 * df["loudness"]
    df["liveness"] = rng.beta(1.5, 6, n_tracks)
    df["duration_min"] = np.clip(rng.normal(3.6, 0.8, n_tracks), 1.5, 8)
    df["mode"] = rng.integers(0, 2, n_tracks).astype(float)
    df["release_year"] = np.clip(year_c[genre] + rng.normal(0, 6, n_tracks), 1960, 2026).round()
    df["popularity"] = rng.beta(2, 3, n_tracks)
    df["genre_id"] = genre                      # synthetic ground truth, never used as a model feature
    df["name"] = [f"{GENRES[g]} #{i:04d}" for i, g in enumerate(genre)]
    df.insert(0, "track_id", np.arange(n_tracks))
    return df


def true_skip_prob(tracks, cur, prev, first, pos, ctx, hour, premium):
    """The hidden rule that generates skips in the synthetic data (vectorised)."""
    core = core_matrix(tracks)
    d_prev = np.linalg.norm(core[cur] - core[prev], axis=-1)
    genre = tracks["genre_id"].to_numpy()
    same_taste = (genre[cur] == genre[first]).astype(float)
    pop = tracks["popularity"].to_numpy()[cur]
    energy = core[cur][..., AUDIO.index("energy")]
    night = ((np.asarray(hour) >= 22) | (np.asarray(hour) <= 5)).astype(float)
    logit = (-0.6 + 0.04 * pos + 1.7 * d_prev - 1.0 * same_taste - 0.8 * (pop - 0.4)
             + CTX_EFFECT[ctx] + 0.25 * night + 0.9 * night * (energy - 0.5)
             - 0.25 * premium)
    return 1 / (1 + np.exp(-logit))


def make_plays(tracks, n_sessions=15000, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    core = core_matrix(tracks)
    n = len(tracks)
    # neighbours used to build realistic sessions (songs in a session tend to be related)
    from sklearn.neighbors import NearestNeighbors
    nbr = NearestNeighbors(n_neighbors=21).fit(core).kneighbors(core, return_distance=False)[:, 1:]
    rows = []
    for s in range(n_sessions):
        length = int(rng.integers(8, 21))
        ctx = int(rng.integers(0, 4)); hour = int(rng.integers(0, 24)); prem = int(rng.random() < 0.6)
        first = int(rng.integers(0, n)); prev = first
        for pos in range(length):
            if pos == 0:
                cur = first
            elif rng.random() < 0.55:
                cur = int(nbr[prev, rng.integers(0, 20)])
            else:
                cur = int(rng.integers(0, n))
            rows.append((s, pos, cur, prev if pos else cur, first, ctx, hour, prem))
            prev = cur
    p = pd.DataFrame(rows, columns=["session_id", "pos", "track", "prev", "first", "ctx", "hour", "premium"])
    prob = true_skip_prob(tracks, p.track.to_numpy(), p.prev.to_numpy(), p["first"].to_numpy(),
                          p.pos.to_numpy(), p.ctx.to_numpy(), p.hour.to_numpy(), p.premium.to_numpy())
    p["skip_2"] = (rng.random(len(p)) < prob).astype(int)
    return p


def load_or_make(data_dir="data"):
    import os
    tp, pp = f"{data_dir}/tracks.csv", f"{data_dir}/plays.csv"
    if os.path.exists(tp) and os.path.exists(pp):
        return pd.read_csv(tp), pd.read_csv(pp)
    os.makedirs(data_dir, exist_ok=True)
    if os.path.exists(tp):
        tracks = pd.read_csv(tp)                      # real tracks already prepared
    else:
        try:
            from .real_tracks import make_real_tracks
            tracks = make_real_tracks(data_dir)       # real Spotify tracks (public dataset)
        except Exception as e:                        # no network: fall back to fully synthetic tracks
            print("Could not load real tracks, using synthetic ones:", e)
            tracks = make_tracks()
    plays = make_plays(tracks)
    tracks.to_csv(tp, index=False); plays.to_csv(pp, index=False)
    return tracks, plays
