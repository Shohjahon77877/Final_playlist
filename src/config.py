"""Shared constants for the Skip-Proof Playlist project."""
AUDIO = ["danceability", "energy", "valence", "tempo", "acousticness",
         "loudness", "instrumentalness", "speechiness"]
# extra numeric columns used only for the track vectors (not for the skip model)
ACOUSTIC = ["liveness", "duration_min", "mode"]
EXTRA = ["release_year", "popularity"]
CONTEXTS = ["editorial_playlist", "user_collection", "charts", "radio"]
