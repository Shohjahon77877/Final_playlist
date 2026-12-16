"""Search and planning: beam search over song sequences.

State = partial playlist. A step adds one song. Step cost =
    predicted skip probability (from the skip model)
  + lam_dist * cosine distance to the previous song (smooth transitions)
  + lam_var  * how many of the last 3 songs are in the same cluster (variety rule)
Candidates for the next song are the 20 kNN neighbours of the current song plus 10 'bridge' songs
from the closest other cluster (so the variety rule has somewhere to go).
"""
import numpy as np


def beam_search(space, fb, model, seed_track, length, ctx, hour, premium, beam=8,
                lam_dist=0.4, lam_var=0.2, use_knn=True, rng=None):
    rng = rng or np.random.default_rng(0)
    n_tracks = len(space.cluster)
    beams = [(0.0, [seed_track], [np.nan])]
    for step in range(1, length):
        rows_cur, rows_prev, meta = [], [], []
        for b, (cost, path, probs) in enumerate(beams):
            last = path[-1]
            if use_knn:
                cands = [c for c in list(space.nbr_idx[last]) + list(space.bridge_idx[last]) if c not in path]
            else:
                cands = [c for c in rng.choice(n_tracks, 40, replace=False) if c not in path][:30]
            for c in cands:
                rows_cur.append(c); rows_prev.append(last); meta.append(b)
        cur, prev = np.array(rows_cur), np.array(rows_prev)
        X = fb.build(cur, prev, np.full(len(cur), seed_track), step, ctx, hour, premium)
        p = model.predict_proba(X)[:, 1]
        dist = space.cos_dist(cur, prev)
        new = []
        for i in range(len(cur)):
            cost, path, probs = beams[meta[i]]
            var = sum(space.cluster[cur[i]] == space.cluster[t] for t in path[-3:]) if lam_var else 0
            new.append((cost + p[i] + lam_dist * dist[i] + lam_var * var, path + [int(cur[i])], probs + [float(p[i])]))
        new.sort(key=lambda t: t[0])
        beams = new[:beam]
    return beams[0][1], beams[0][2]


def shuffle_playlist(n_tracks, seed_track, length, rng):
    others = rng.choice(np.delete(np.arange(n_tracks), seed_track), length - 1, replace=False)
    return [seed_track] + others.tolist()


def popular_playlist(tracks, seed_track, length):
    order = tracks.sort_values("popularity", ascending=False).track_id.tolist()
    return [seed_track] + [t for t in order if t != seed_track][:length - 1]
