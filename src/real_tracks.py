"""Real Spotify tracks (titles, artists, audio features) from the public TidyTuesday dataset.

Source: https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21
(Spotify audio features collected with the spotifyr package). Educational use; cite the source and check its terms.
"""
import os
import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv"


def make_real_tracks(data_dir="data", n_tracks=8000, seed=0) -> pd.DataFrame:
    raw = pd.read_csv(URL)
    raw = raw.dropna(subset=["track_name", "track_artist"]).drop_duplicates(["track_name", "track_artist"])
    raw = raw.sample(min(n_tracks, len(raw)), random_state=seed).reset_index(drop=True)
    df = pd.DataFrame({"track_id": np.arange(len(raw))})
    for col in ["danceability", "energy", "valence", "tempo", "acousticness", "loudness",
                "instrumentalness", "speechiness", "liveness", "mode"]:
        df[col] = raw[col].astype(float)
    df["duration_min"] = raw.duration_ms / 60000
    df["release_year"] = pd.to_numeric(raw.track_album_release_date.astype(str).str[:4], errors="coerce").fillna(2010)
    df["popularity"] = raw.track_popularity / 100
    df["genre_id"] = pd.factorize(raw.playlist_subgenre)[0]       # used only by the skip simulator
    df["genre"] = raw.playlist_genre.values
    df["subgenre"] = raw.playlist_subgenre.values
    df["spotify_id"] = raw.track_id.values                         # lets the app link to / embed the real song
    df["name"] = (raw.track_name.str.slice(0, 60) + " \u2014 " + raw.track_artist.str.slice(0, 40)).values
    return df
