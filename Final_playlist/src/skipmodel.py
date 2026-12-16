"""Classical ML part (a): predict whether a track will be skipped."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import AUDIO, EXTRA
from .data import core_matrix


class FeatureBuilder:
    """Turns (current track, previous track, session context) into one feature row."""
    def __init__(self, tracks):
        self.A = tracks[AUDIO].to_numpy(float)
        self.E = tracks[EXTRA].to_numpy(float)
        self.core = core_matrix(tracks)

    def build(self, cur, prev, first, pos, ctx, hour, premium):
        cur, prev, first = (np.asarray(x, int) for x in (cur, prev, first))
        n = len(cur)
        pos, ctx, hour, premium = (np.broadcast_to(np.asarray(x), (n,)) for x in (pos, ctx, hour, premium))
        d_prev = np.linalg.norm(self.core[cur] - self.core[prev], axis=1)
        d_first = np.linalg.norm(self.core[cur] - self.core[first], axis=1)
        onehot = np.eye(4)[ctx.astype(int)]
        night = ((hour >= 22) | (hour <= 5)).astype(float)
        return np.column_stack([
            self.A[cur], self.E[cur], self.A[prev], np.abs(self.A[cur] - self.A[prev]),
            d_prev, d_first, pos, (pos == 0).astype(float), onehot, hour, night, premium])


def make_X(fb, plays):
    return fb.build(plays.track, plays.prev, plays["first"], plays.pos, plays.ctx, plays.hour, plays.premium)


def train(tracks, plays, seed=0):
    fb = FeatureBuilder(tracks)
    X, y = make_X(fb, plays), plays.skip_2.to_numpy()
    tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(X, y, plays.session_id))
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed),
    }
    res = {}
    # baselines
    prior = y[tr].mean()
    res["Baseline: most common outcome"] = {"auc": 0.5, "logloss": float(log_loss(y[te], np.full(len(te), prior)))}
    pos_rate = plays.iloc[tr].groupby("pos").skip_2.mean()
    pp = plays.iloc[te].pos.map(pos_rate).fillna(prior).to_numpy()
    res["Baseline: skip rate by position"] = {"auc": float(roc_auc_score(y[te], pp)), "logloss": float(log_loss(y[te], pp))}
    for name, m in models.items():
        m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
        res[name] = {"auc": float(roc_auc_score(y[te], p)), "logloss": float(log_loss(y[te], p))}
    best = max(models, key=lambda k: res[k]["auc"])
    return fb, models[best], best, res, float(y.mean())
