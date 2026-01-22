"""
td_anytime.py — robust helpers for Anytime TD predictions
- No dependency on rusher/receiver *_player_position columns.
- Positions come from weekly rosters when available; otherwise inferred.
- Compact, fast(ish) features with rolling means.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV


# ---------- utilities ----------

def _roster_positions(seasons: list[int]) -> pd.DataFrame:
    """Return minimal mapping player_id -> position from weekly rosters (best effort)."""
    import nfl_data_py as nfl
    try:
        ro = nfl.import_weekly_rosters(seasons)
        keep = ro[["player_id", "position"]].dropna().drop_duplicates("player_id")
        return keep
    except Exception:
        return pd.DataFrame(columns=["player_id", "position"])


def _name_map_from_pbp(pbp: pd.DataFrame) -> dict:
    """Build best-effort player_id -> name map from rusher/receiver name columns when present."""
    mp: dict = {}
    if {"rusher_player_id", "rusher_player_name"}.issubset(pbp.columns):
        mp.update(
            pbp[["rusher_player_id", "rusher_player_name"]]
            .dropna().drop_duplicates()
            .set_index("rusher_player_id")["rusher_player_name"].to_dict()
        )
    if {"receiver_player_id", "receiver_player_name"}.issubset(pbp.columns):
        mp.update(
            pbp[["receiver_player_id", "receiver_player_name"]]
            .dropna().drop_duplicates()
            .set_index("receiver_player_id")["receiver_player_name"].to_dict()
        )
    return mp


# ---------- feature builder ----------

def build_td_features(season: int, window: int = 5, extra_seasons=None) -> pd.DataFrame:
    """
    Build per-player, per-team-week features to predict anytime TDs.
    - Uses carries (rush attempts) and targets (pass attempts to a named receiver)
    - Rolling means over the given window (shifted to avoid peeking)
    - Snap-share proxy from usage / team plays (also rolling)
    """
    import nfl_data_py as nfl

    seasons = [season]
    if extra_seasons:
        seasons = sorted(set(seasons + list(extra_seasons)))

    # Play-by-play (first call per season may download/cache)
    pbp = nfl.import_pbp_data(seasons)

    # Restrict to plays where TDs happen and offense is defined
    pbp = pbp[pbp["play_type"].isin(["run", "pass"])].copy()
    pbp = pbp[pbp["posteam"].notna()].copy()

    # TD flag
    pbp["scored_td"] = (pbp.get("touchdown", 0) == 1).astype(int)

    # Involvement
    pbp["carry"]  = (pbp.get("rush_attempt", 0) == 1) & pbp.get("rusher_player_id").notna()
    pbp["target"] = (pbp.get("pass_attempt", 0) == 1) & pbp.get("receiver_player_id").notna()

    # Aggregate rushers
    rush = (
        pbp[pbp["carry"]]
        .groupby(["season", "week", "posteam", "defteam", "rusher_player_id"], dropna=True)
        .agg(carries=("carry", "sum"), td_rush=("scored_td", "sum"))
        .reset_index()
        .rename(columns={"posteam":"team","defteam":"opponent","rusher_player_id":"player_id"})
    )

    # Aggregate receivers (targets)
    rec = (
        pbp[pbp["target"]]
        .groupby(["season", "week", "posteam", "defteam", "receiver_player_id"], dropna=True)
        .agg(targets=("target", "sum"), td_rec=("scored_td", "sum"))
        .reset_index()
        .rename(columns={"posteam":"team","defteam":"opponent","receiver_player_id":"player_id"})
    )

    # Merge; keep players that appear as either rusher or receiver
    df = rush.merge(rec, on=["season","week","team","opponent","player_id"], how="outer")
    df[["carries","targets","td_rush","td_rec"]] = df[["carries","targets","td_rush","td_rec"]].fillna(0).astype(int)
    df["tds"] = df["td_rush"] + df["td_rec"]

    # Player names best-effort
    name_map = _name_map_from_pbp(pbp)
    df["player_name"] = df["player_id"].map(name_map).fillna("Unknown")

    # Team plays per week (to compute usage share)
    team_plays = (
        pbp.groupby(["season","week","posteam"], dropna=True)
        .agg(team_plays=("play_id","count"))
        .reset_index()
        .rename(columns={"posteam":"team"})
    )
    df = df.merge(team_plays, on=["season","week","team"], how="left")
    df["usage"] = df["carries"] + df["targets"]
    df["usage_share"] = df["usage"] / df["team_plays"].replace(0, np.nan)

    # Positions from rosters (if available)
    pos_map = _roster_positions(seasons)
    if not pos_map.empty:
        df = df.merge(pos_map, on="player_id", how="left")

    # Fallback positions by simple heuristic
    fallback = pd.Series(
        np.where(
            df["carries"] > df["targets"], "RB",
            np.where(df["targets"] > 0, "WR", "TE")
        ),
        index=df.index,
    )
    df["position"] = df.get("position").astype("object")
    mask = df["position"].isna()
    df.loc[mask, "position"] = fallback[mask]

    # Sort and make rolling features per player (shifted)
    df.sort_values(["player_id","season","week"], inplace=True)

    def roll(s):
        return s.shift().rolling(window, min_periods=1).mean()

    df["usage_roll"]    = df.groupby("player_id")["usage"].transform(roll)
    df["td_roll"]       = df.groupby("player_id")["tds"].transform(roll)
    df["snap_share_roll_mean"] = df.groupby("player_id")["usage_share"].transform(roll)

    # Label for training (did they score this week?)
    df["scored_td"] = (df["tds"] > 0).astype(int)

    # Keep minimal columns the app uses
    return df[
        [
            "season","week","team","opponent",
            "player_id","player_name","position",
            "carries","targets","tds",
            "usage","usage_share","usage_roll","td_roll","snap_share_roll_mean",
            "scored_td"
        ]
    ]


# ---------- model ----------

FEATURES = ["usage_roll", "td_roll", "snap_share_roll_mean"]

def train_td_model(df: pd.DataFrame) -> CalibratedClassifierCV:
    """Calibrated logistic regression (fast ‘sigmoid’)."""
    X = df[FEATURES].fillna(0.0).values
    y = df["scored_td"].astype(int).values

    num = ColumnTransformer([("scale", StandardScaler(), [0,1,2])], remainder="drop")
    base = Pipeline([("prep", num), ("clf", LogisticRegression(max_iter=300, solver="lbfgs"))])

    # Faster than isotonic; good enough for this task
    model = CalibratedClassifierCV(base, cv=2, method="sigmoid")
    model.fit(X, y)
    model._feature_names = FEATURES  # stash for inference
    return model


# ---------- inference ----------

def predict_anytime_td(
    model: CalibratedClassifierCV,
    feats: pd.DataFrame,
    season: int,
    week: int,
    top_k: int = 6,
) -> pd.DataFrame:
    """Return top-k anytime TD probabilities per game (team vs opponent)."""
    df = feats[feats["season"] == season].copy()
    if week > 0:
        df = df[df["week"] == week]

    if df.empty:
        return pd.DataFrame(columns=["season","week","team","opponent","player_name","position","td_prob","player_id"])

    X = df[model._feature_names].fillna(0.0).values
    df["td_prob"] = model.predict_proba(X)[:, 1]

    # Build a game key to do top-K per game
    df["game_key"] = df["season"].astype(str) + "_" + df["week"].astype(str) + "_" + df["team"] + "_" + df["opponent"]
    df = df.sort_values(["game_key","td_prob"], ascending=[True, False]).groupby("game_key").head(top_k)

    df["prediction"] = df.apply(
        lambda r: f"{r['player_name']} ({r['position']}, {r['team']}) — {r['td_prob']*100:.1f}% TD",
        axis=1,
    )

    return df[
        ["season","week","team","opponent","player_name","position","td_prob","prediction","player_id","snap_share_roll_mean"]
    ]
