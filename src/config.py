"""Shared constants for the Skip-Proof Playlist project."""
AUDIO = ["danceability", "energy", "valence", "tempo", "acousticness",
         "loudness", "instrumentalness", "speechiness"]
ACOUSTIC = [f"acoustic_vector_{i}" for i in range(8)]
EXTRA = ["release_year", "popularity"]
CONTEXTS = ["editorial_playlist", "user_collection", "charts", "radio"]
