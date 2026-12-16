"""Run everything: data -> skip model -> vectors/clusters/kNN -> playlist evaluation -> artifacts/."""
import json, time, joblib
import numpy as np
from .data import load_or_make, true_skip_prob
from .skipmodel import train
from .vectors import TrackSpace
from .search import beam_search, shuffle_playlist, popular_playlist


def playlist_stats(path, tracks, space, fb, model, seed, ctx, hour, prem):
    cur = np.array(path[1:]); prev = np.array(path[:-1])
    pos = np.arange(1, len(path))
    X = fb.build(cur, prev, np.full(len(cur), seed), pos, ctx, hour, prem)
    model_keep = float((1 - model.predict_proba(X)[:, 1]).sum())
    true_keep = float((1 - true_skip_prob(tracks, cur, prev, np.full(len(cur), seed), pos, ctx, hour, prem)).sum())
    return {"model_keep": model_keep, "true_keep": true_keep,
            "clusters": len(set(space.cluster[path])), "step_dist": float(space.cos_dist(cur, prev).mean())}


def evaluate_playlists(tracks, space, fb, model, n_seeds=100, length=10, seed=0):
    rng = np.random.default_rng(seed)
    methods = {
        "Shuffle": lambda s, c, h, p: shuffle_playlist(len(tracks), s, length, rng),
        "Most popular": lambda s, c, h, p: popular_playlist(tracks, s, length),
        "Search, random candidates": lambda s, c, h, p: beam_search(space, fb, model, s, length, c, h, p, use_knn=False, rng=rng)[0],
        "Search + kNN (no variety rule)": lambda s, c, h, p: beam_search(space, fb, model, s, length, c, h, p, lam_var=0)[0],
        "Full: kNN + clusters + skip model": lambda s, c, h, p: beam_search(space, fb, model, s, length, c, h, p)[0],
    }
    acc = {m: [] for m in methods}
    for _ in range(n_seeds):
        s, c, h, p = int(rng.integers(len(tracks))), int(rng.integers(4)), int(rng.integers(24)), int(rng.integers(2))
        for m, f in methods.items():
            acc[m].append(playlist_stats(f(s, c, h, p), tracks, space, fb, model, s, c, h, p))
    return {m: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for m, rs in acc.items()}


def run(data_dir="data", out_dir="artifacts"):
    t0 = time.time()
    tracks, plays = load_or_make(data_dir)
    fb, model, best, skip_res, skip_rate = train(tracks, plays)
    space = TrackSpace(tracks)
    pl = evaluate_playlists(tracks, space, fb, model)
    metrics = {"n_tracks": len(tracks), "n_plays": len(plays), "skip_rate": skip_rate, "best_model": best,
               "skip_model": skip_res, "k": space.k, "silhouette_by_k": space.silhouette_by_k,
               "cluster_sizes": space.sizes, "playlist_eval": pl, "seconds": round(time.time() - t0, 1)}
    if hasattr(space, "ari_vs_synthetic_genre"):
        metrics["ari_vs_synthetic_genre"] = space.ari_vs_synthetic_genre
    joblib.dump({"fb": fb, "model": model, "space": space}, f"{out_dir}/bundle.joblib")
    json.dump(metrics, open(f"{out_dir}/metrics.json", "w"), indent=2)
    return metrics


if __name__ == "__main__":
    m = run()
    print(json.dumps(m, indent=2))
