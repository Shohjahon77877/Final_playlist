"""Classical ML part (b): vectorisation, k-means clusters and kNN similarity search."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from .config import AUDIO, ACOUSTIC, EXTRA

LABELS = {"danceability": "danceable", "energy": "high energy", "valence": "upbeat", "tempo": "fast",
          "acousticness": "acoustic", "loudness": "loud", "instrumentalness": "instrumental",
          "speechiness": "speech-heavy"}


NEG = {"danceability": "less danceable", "energy": "calm", "valence": "moody", "tempo": "slow",
       "acousticness": "electronic", "loudness": "quiet", "instrumentalness": "vocal", "speechiness": "melodic"}


class TrackSpace:
    def __init__(self, tracks, n_neighbors=20, k_range=(6, 8, 10, 12, 14, 16, 18), seed=0):
        cols = AUDIO + ACOUSTIC + EXTRA
        Z = StandardScaler().fit_transform(tracks[cols].to_numpy(float))
        V = PCA(n_components=8, random_state=seed).fit_transform(Z)
        self.vec = V / np.linalg.norm(V, axis=1, keepdims=True)          # unit vectors -> cosine
        rng = np.random.default_rng(seed)
        sample = rng.choice(len(V), size=min(2000, len(V)), replace=False)
        self.silhouette_by_k = {}
        for k in k_range:
            lab = KMeans(k, n_init=5, random_state=seed).fit_predict(self.vec)
            self.silhouette_by_k[k] = float(silhouette_score(self.vec[sample], lab[sample]))
        self.k = max(self.silhouette_by_k, key=self.silhouette_by_k.get)
        self.cluster = KMeans(self.k, n_init=10, random_state=seed).fit_predict(self.vec)
        dist, idx = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine").fit(self.vec).kneighbors(self.vec)
        self.nbr_idx, self.nbr_dist = idx[:, 1:], dist[:, 1:]
        # "bridge" candidates: for each song, its 10 nearest songs inside the closest OTHER cluster,
        # so the search can move to a new cluster when the variety rule asks for it
        cent = np.vstack([self.vec[self.cluster == c].mean(0) for c in range(self.k)])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        members = [np.where(self.cluster == c)[0] for c in range(self.k)]
        self.bridge_idx = np.zeros((len(self.vec), 10), dtype=int)
        for c in range(self.k):
            sims = cent @ cent[c]; sims[c] = -9
            other = members[int(sims.argmax())]
            for i in members[c]:
                self.bridge_idx[i] = other[np.argsort(-(self.vec[other] @ self.vec[i]))[:10]]
        # human-readable cluster descriptions from the audio features
        A = tracks[AUDIO]; z = (A - A.mean()) / A.std()
        self.cluster_desc = {}
        for c in range(self.k):
            dev = z[self.cluster == c].mean().sort_values(key=abs, ascending=False)[:2]
            self.cluster_desc[c] = ", ".join(LABELS[f] if v > 0 else NEG[f] for f, v in dev.items())
        self.sizes = np.bincount(self.cluster, minlength=self.k).tolist()
        if "genre_id" in tracks:   # sanity check on synthetic data only
            self.ari_vs_synthetic_genre = float(adjusted_rand_score(tracks.genre_id, self.cluster))

    def cos_dist(self, a, b):
        return 1 - np.sum(self.vec[a] * self.vec[b], axis=-1)
