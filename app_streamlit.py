"""
Streamlit GUI for the NFL Game Outcome Predictor + Anytime TD Scorer Predictor
-----------------------------------------------------------------------------
Quick, friendly app to train/evaluate models and get:
1) Win probabilities for games (+ ATS & totals helper picks)
2) Anytime TD probabilities for players with filters

How to run
----------
# 1) Install deps (inside your chosen venv / interpreter)
python -m pip install streamlit nfl_data_py pandas numpy scikit-learn xgboost matplotlib joblib

# 2) Launch app from your project folder
streamlit run app_streamlit.py

Notes
-----
- If xgboost isn't available on your machine, the app will automatically fall back to Logistic Regression.
- First data load may take ~30s depending on your connection (it pulls from nfl_data_py). Subsequent loads are cached.
"""
from __future__ import annotations
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---- Session state initialization (safe defaults) ----
for key, default in [
    ("models", None),
    ("td_feats", None),
    ("td_model", None),
    ("td_models", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


@st.cache_data(show_spinner=False)
def future_week_candidates(feats_full: pd.DataFrame, season: int, week: int, lookback_weeks: int = 3) -> pd.DataFrame:
    """
    Build candidates for a week that doesn't have full stats yet.

    Strategy:
      A) Build opponent map from the official schedule (no game_type filter).
      B) Take each player's latest row from feats_full THIS SEASON (features-first).
      C) Keep players whose TEAM is playing this week; map opponent; left-keep features.
      D) If that somehow yields empty, fall back to weekly rosters for the week.
    """
    import nfl_data_py as nfl

    # --- A) Schedule opponent map ---
    sched = nfl.import_schedules([season]).copy()
    sched = sched[(sched["season"] == season) & (sched["week"] == week)].copy()
    if sched.empty:
        return pd.DataFrame(columns=[
            "season","week","team","opponent","player_id","player_name","position",
            "usage_roll","td_roll","snap_share_roll_mean","game_key"
        ])

    team_vs = pd.concat(
        [
            sched[["home_team","away_team"]].rename(columns={"home_team":"team","away_team":"opponent"}),
            sched[["away_team","home_team"]].rename(columns={"away_team":"team","home_team":"opponent"}),
        ],
        ignore_index=True,
    )
    team_vs["team"]     = team_vs["team"].astype(str).str.upper().str.strip()
    team_vs["opponent"] = team_vs["opponent"].astype(str).str.upper().str.strip()
    teams_playing = set(team_vs["team"])
    team_to_opp   = team_vs.set_index("team")["opponent"]

    # --- B) Latest per-player this season from feats_full (features-first) ---
    latest = pd.DataFrame()
    if feats_full is not None and not feats_full.empty:
        cur = feats_full[feats_full.get("season") == season].copy()
        if not cur.empty:
            cur = cur.sort_values(["player_id","week"]).groupby("player_id").tail(lookback_weeks)
            latest = (
                cur.sort_values(["player_id","week"])
                   .groupby("player_id")
                   .tail(1)[["player_id","team","player_name","position","usage_roll","td_roll","snap_share_roll_mean"]]
                   .copy()
            )
            for c in ["team","player_name","position"]:
                if c in latest.columns:
                    latest[c] = latest[c].astype(str).str.upper().str.strip()

    # Keep only players whose TEAM plays this week, then map opponent
    cands = pd.DataFrame()
    if not latest.empty:
        cands = latest[latest["team"].isin(teams_playing)].copy()
        cands["opponent"] = cands["team"].map(team_to_opp)

    # --- D) Hard fallback to rosters if features-first produced nothing (or only 1 matchup) ---
    def _roster_fallback() -> pd.DataFrame:
        try:
            ro = nfl.import_weekly_rosters([season])
        except Exception:
            ro = pd.DataFrame()
        if ro.empty:
            return pd.DataFrame()
        ro_wk = ro[(ro.get("season", season) == season) & (ro.get("week", week) == week)].copy()
        if ro_wk.empty:
            return pd.DataFrame()
        keep = [c for c in ["player_id","team","position","player_name"] if c in ro_wk.columns]
        dfp = ro_wk[keep].dropna(subset=["player_id","team"]).copy()
        for c in ["team","position","player_name"]:
            if c in dfp.columns:
                dfp[c] = dfp[c].astype(str).str.upper().str.strip()
        dfp = dfp[dfp["team"].isin(teams_playing)].copy()
        dfp["opponent"] = dfp["team"].map(team_to_opp)
        # left-join latest features if we have them
        if not latest.empty:
            dfp = dfp.merge(latest[["player_id","usage_roll","td_roll","snap_share_roll_mean"]], on="player_id", how="left")
        return dfp

    # If empty or suspiciously small (≤2 teams → likely just TNF), use roster fallback
    if cands.empty or cands["team"].nunique() <= 2:
        cands = _roster_fallback()

    # Final keys/columns
    if cands.empty:
        return pd.DataFrame(columns=[
            "season","week","team","opponent","player_id","player_name","position",
            "usage_roll","td_roll","snap_share_roll_mean","game_key"
        ])

    cands["season"] = season
    cands["week"]   = week
    cands["game_key"] = (
        cands["season"].astype(str) + "_" +
        cands["week"].astype(str) + "_" +
        cands["team"].astype(str) + "_" +
        cands["opponent"].astype(str)
    )

    for col in ["usage_roll","td_roll","snap_share_roll_mean","player_name","position"]:
        if col not in cands.columns:
            cands[col] = np.nan

    return cands[[
        "season","week","team","opponent","player_id","player_name","position",
        "usage_roll","td_roll","snap_share_roll_mean","game_key"
    ]]



@st.cache_data(show_spinner=True)
def get_td_feats_cached(season: int, window: int, extra: list[int]) -> pd.DataFrame:
    return build_td_features(season=season, window=window, extra_seasons=extra or [])

# Optional import of xgboost with graceful fallback
try:
    from xgboost import XGBClassifier  # type: ignore
    HAS_XGB = True
except Exception:
    XGBClassifier = None  # type: ignore
    HAS_XGB = False

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score

# Import TD scorer predictor helpers (save this as td_anytime.py in the same folder)
from td_anytime import build_td_features, train_td_model, predict_anytime_td

# ------------------------------
# Data utilities
# ------------------------------
@st.cache_data(show_spinner=False)
def load_schedules(seasons: List[int]) -> pd.DataFrame:
    import nfl_data_py as nfl
    df = nfl.import_schedules(seasons)

    # Normalize column name if present, but DO NOT FILTER by game_type
    if "game_type" not in df.columns and "season_type" in df.columns:
        df = df.rename(columns={"season_type": "game_type"})
    if "game_type" in df.columns:
        df["game_type"] = (
            df["game_type"]
            .astype(str)
            .str.strip()
        )

    # Ensure required columns exist
    for c in [
        "game_id","season","week","home_team","away_team","home_score","away_score",
        "spread_line","total_line","game_type"
    ]:
        if c not in df.columns:
            df[c] = np.nan

    # Types
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df["week"]   = pd.to_numeric(df["week"],   errors="coerce").astype("Int64")
    for col in ["spread_line","total_line"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Outcome
    df["home_win"] = np.where(
        df["home_score"] > df["away_score"], 1,
        np.where(df["home_score"].notna(), 0, np.nan)
    )

    # De-dupe just in case
    if "game_id" in df.columns:
        df = df.sort_values(["season","week","game_id"]).drop_duplicates("game_id", keep="last")

    return df




# ✅ ✅ ✅  ADD THIS NEW FUNCTION BELOW  ✅ ✅ ✅
def build_week_slate_from_schedule(schedules: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """
    Builds a long-form slate for a given season/week, duplicating each game
    so both teams appear (columns: team, opponent, is_home, spread_line, total_line, etc.)
    """
    base = schedules.query("season == @season and week == @week").copy()
    if base.empty:
        return base.assign(
            team=pd.Series(dtype='object'),
            opponent=pd.Series(dtype='object'),
            is_home=pd.Series(dtype='bool'),
            team_spread=pd.Series(dtype='float')
        )

    home_rows = base.assign(
        team=base["home_team"],
        opponent=base["away_team"],
        is_home=True,
        team_spread=-base["spread_line"]  # home team sees spread as negative
    )
    away_rows = base.assign(
        team=base["away_team"],
        opponent=base["home_team"],
        is_home=False,
        team_spread=base["spread_line"]   # away team sees spread as positive
    )

    slate = pd.concat([home_rows, away_rows], ignore_index=True)
    cols = [
        "game_id","season","week","team","opponent","is_home",
        "home_team","away_team","spread_line","total_line","team_spread","game_type"
    ]
    return slate[cols]


def build_team_form_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    home = df[["game_id","season","week","home_team","away_team","home_score","away_score"]].copy()
    home["team"], home["opp"], home["is_home"] = home["home_team"], home["away_team"], 1
    home["pd"] = home["home_score"] - home["away_score"]

    away = df[["game_id","season","week","home_team","away_team","home_score","away_score"]].copy()
    away["team"], away["opp"], away["is_home"] = away["away_team"], away["home_team"], 0
    away["pd"] = away["away_score"] - away["home_score"]

    team_games = pd.concat([home, away], ignore_index=True)
    team_games.sort_values(["team","season","week"], inplace=True)

    team_games["pd_roll_sum"] = team_games.groupby("team")["pd"].transform(
        lambda s: s.shift().rolling(window, min_periods=1).sum()
    )
    team_games["pd_roll_mean"] = team_games.groupby("team")["pd"].transform(
        lambda s: s.shift().rolling(window, min_periods=1).mean()
    )

    home_feats = team_games[team_games["is_home"]==1][["game_id","team","pd_roll_sum","pd_roll_mean"]]
    home_feats = home_feats.rename(columns={"team":"home_team","pd_roll_sum":"home_form_sum","pd_roll_mean":"home_form_mean"})
    away_feats = team_games[team_games["is_home"]==0][["game_id","team","pd_roll_sum","pd_roll_mean"]]
    away_feats = away_feats.rename(columns={"team":"away_team","pd_roll_sum":"away_form_sum","pd_roll_mean":"away_form_mean"})

    merged = df.merge(home_feats, on=["game_id","home_team"], how="left")\
               .merge(away_feats, on=["game_id","away_team"], how="left")
    for c in ["home_form_sum","home_form_mean","away_form_sum","away_form_mean"]:
        merged[c] = merged[c].fillna(0.0)
    return merged


def elo_like_rating(df: pd.DataFrame, k: float = 20.0) -> pd.DataFrame:
    teams = pd.unique(pd.concat([df["home_team"], df["away_team"]], ignore_index=True)).tolist()
    ratings = {t:1500.0 for t in teams}
    rows = []
    tmp = df.dropna(subset=["home_score","away_score"]).sort_values(["season","week"])
    for _, r in tmp.iterrows():
        h, a = r["home_team"], r["away_team"]
        hs, as_ = r["home_score"], r["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        Rh, Ra = ratings[h], ratings[a]
        Eh = 1.0/(1.0+10**((Ra-Rh)/400.0))
        out_h = 1.0 if hs>as_ else 0.0 if hs<as_ else 0.5
        ratings[h] = Rh + k*(out_h - Eh)
        ratings[a] = Ra + k*((1.0-out_h) - (1.0-Eh))
        rows.append({"season":r["season"],"team":h,"elo":ratings[h]})
        rows.append({"season":r["season"],"team":a,"elo":ratings[a]})
    return pd.DataFrame(rows).drop_duplicates(["season","team"], keep="last")


def make_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    a = 0.23
    out["mkt_home_prob"] = 1.0/(1.0+np.exp(a * out["spread_line"].fillna(0)))
    out["is_neutral"] = 0 if "neutral_site" not in out.columns else (out["neutral_site"].fillna(0).astype(int))
    return out


def build_points_rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Add rolling average points for and against for home/away teams.
    Used to derive naive expected totals/margins for Over/Under and ATS suggestions.
    """
    home = df[["game_id","season","week","home_team","away_team","home_score","away_score"]].copy()
    home["team"], home["opp"], home["pts_for"], home["pts_against"], home["is_home"] = (
        home["home_team"], home["away_team"], home["home_score"], home["away_score"], 1
    )
    away = df[["game_id","season","week","home_team","away_team","home_score","away_score"]].copy()
    away["team"], away["opp"], away["pts_for"], away["pts_against"], away["is_home"] = (
        away["away_team"], away["home_team"], away["away_score"], away["home_score"], 0
    )
    tg = pd.concat([home, away], ignore_index=True).sort_values(["team","season","week"])
    tg["pf_roll_mean"] = tg.groupby("team")["pts_for"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    tg["pa_roll_mean"] = tg.groupby("team")["pts_against"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())
    h = tg[tg["is_home"]==1][["game_id","team","pf_roll_mean","pa_roll_mean"]].rename(
        columns={"team":"home_team","pf_roll_mean":"home_pf_mean","pa_roll_mean":"home_pa_mean"}
    )
    a = tg[tg["is_home"]==0][["game_id","team","pf_roll_mean","pa_roll_mean"]].rename(
        columns={"team":"away_team","pf_roll_mean":"away_pf_mean","pa_roll_mean":"away_pa_mean"}
    )
    out = df.merge(h, on=["game_id","home_team"], how="left").merge(a, on=["game_id","away_team"], how="left")
    for c in ["home_pf_mean","home_pa_mean","away_pf_mean","away_pa_mean"]:
        out[c] = out[c].fillna(0.0)
    return out

# ------------------------------
# Injury utilities (robust)
# ------------------------------
@st.cache_data(show_spinner=False)
def load_weekly_injuries(season: int) -> pd.DataFrame:
    """Fetch injuries for a season; fail-open on any API error."""
    import pandas as pd
    try:
        import nfl_data_py as nfl
        inj = nfl.import_injuries([season])
    except Exception as e:
        st.caption(f"⚠️ Injury feed unavailable for {season} ({e}). Continuing without injury filter.")
        return pd.DataFrame()

    # Normalize common fields
    for c in ["status", "team", "player_name", "position", "week", "season"]:
        if c in inj.columns:
            inj[c] = inj[c].astype(str)

    # Canonical uppercase
    inj["STATUS_UP"] = inj.get("status", "").str.upper()

    # Some feeds have week as float/str; coerce to Int64
    if "week" in inj.columns:
        inj["week"] = pd.to_numeric(inj["week"], errors="coerce").astype("Int64")

    if "season" in inj.columns:
        inj["season"] = pd.to_numeric(inj["season"], errors="coerce").astype("Int64")

    return inj


def filter_out_injured_players(
    slate: pd.DataFrame,
    season: int,
    week: int,
    statuses: tuple[str, ...] = ("OUT", "DOUBTFUL", "IR", "PUP", "RESERVE/INJURED", "INJURED RESERVE")
) -> tuple[pd.DataFrame, int, pd.DataFrame]:
    """
    Remove players in `slate` who are listed with a 'bad' injury status for (season, week).
    Tries ID match first (player_id/gsis_id/nfl_player_id). Falls back to (player_name, team).
    Returns (filtered_slate, removed_count, diagnostics_df).
    """
    inj = load_weekly_injuries(season)
    if inj.empty:
        return slate, 0, inj

    # Restrict to this week
    wmask = (inj.get("season", season).astype("Int64") == season) & (inj.get("week").astype("Int64") == week)
    inj_wk = inj[wmask].copy()
    if inj_wk.empty:
        return slate, 0, inj

    # Filter to 'bad' statuses (substring match; handles IR variations)
    pat = "|".join(map(lambda s: s.upper(), statuses))
    bad = inj_wk[inj_wk["STATUS_UP"].str.contains(pat, regex=True, na=False)].copy()
    if bad.empty:
        return slate, 0, inj_wk

    # Try ID-based match
    id_pairs = [
        ("player_id", "player_id"),
        ("gsis_id", "player_id"),
        ("nfl_player_id", "player_id"),
    ]
    filtered = slate.copy()
    removed = 0
    matched = False

    for inj_col, sl_col in id_pairs:
        if inj_col in bad.columns and sl_col in filtered.columns:
            bad_ids = set(bad[inj_col].dropna().astype(str))
            if bad_ids:
                before = len(filtered)
                filtered = filtered[~filtered[sl_col].astype(str).isin(bad_ids)]
                removed = before - len(filtered)
                matched = True
                break

    # Fallback: name + team match (normalized)
    if not matched and {"player_name", "team"}.issubset(bad.columns) and {"player_name", "team"}.issubset(filtered.columns):
        bad_pairs = set(
            zip(
                bad["player_name"].str.strip().str.upper(),
                bad["team"].str.strip().str.upper(),
            )
        )
        if bad_pairs:
            before = len(filtered)
            mask = filtered.apply(
                lambda r: (str(r["player_name"]).strip().upper(), str(r["team"]).strip().upper()) in bad_pairs,
                axis=1,
            )
            filtered = filtered[~mask]
            removed = before - len(filtered)

    return filtered, removed, bad[["player_name", "team", "position", "STATUS_UP", "week", "season"]]



# ------------------------------
# Modeling helpers
# ------------------------------
NUM_FEATURES = [
    "spread_line","total_line","home_form_sum","home_form_mean",
    "away_form_sum","away_form_mean","mkt_home_prob","home_elo","away_elo"
]


def build_pipelines():
    num_transform = ColumnTransformer([
        ("scale", StandardScaler(), NUM_FEATURES)
    ], remainder="drop")

    logreg = Pipeline([
        ("prep", num_transform),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    logreg_cal = CalibratedClassifierCV(logreg, cv=3, method="isotonic")

    if HAS_XGB:
        xgb = Pipeline([
            ("prep", num_transform),
            ("clf", XGBClassifier(
                n_estimators=600, learning_rate=0.05, max_depth=4,
                subsample=0.9, colsample_bytree=0.9, objective="binary:logistic",
                reg_lambda=1.0, n_jobs=0, eval_metric="logloss", verbosity=0,
            ))
        ])
        xgb_cal = CalibratedClassifierCV(xgb, cv=3, method="isotonic")
    else:
        xgb_cal = None
    return logreg_cal, xgb_cal


def evaluate(y_true: np.ndarray, p: np.ndarray) -> dict:
    m = ~np.isnan(y_true)
    y = y_true[m]
    pp = p[m]
    return {
        "logloss": float(log_loss(y, pp)),
        "brier": float(brier_score_loss(y, pp)),
        "roc_auc": float(roc_auc_score(y, pp)),
        "accuracy@0.5": float((pp>=0.5).astype(int).mean()),
        "n": int(len(y))
    }


# Cache trained models by (train_start, train_end, valid_season)
@st.cache_resource(show_spinner=True)
def train_models(train_start:int, train_end:int, valid_season:int, window:int=5):
    seasons = list(range(train_start, max(train_end, valid_season)+1))
    df = load_schedules(seasons)

    df = build_team_form_features(df, window=window)
    elo = elo_like_rating(df)
    for side in ["home_team","away_team"]:
        col = f"{side.split('_')[0]}_elo"
        tmp = elo.rename(columns={"team":side,"elo":col})[["season", side, col]]
        df = df.merge(tmp, on=["season", side], how="left")
    df = make_feature_table(df)

    train = df[(df["season"]>=train_start)&(df["season"]<=train_end)].dropna(subset=["home_win"])
    train = train.dropna(subset=["spread_line","total_line"], how="all")

    X = train[NUM_FEATURES].fillna(0.0)
    y = train["home_win"].astype(int).values

    logreg_cal, xgb_cal = build_pipelines()
    logreg_cal.fit(X, y)

    models = {"Logistic (calibrated)": logreg_cal}
    if xgb_cal is not None:
        xgb_cal.fit(X, y)
        models["XGBoost (calibrated)"] = xgb_cal
    return models


# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="NFL Predictor", page_icon="🏈", layout="wide")

st.title("🏈 NFL Game Outcome Predictor + Anytime TD Scorers")
st.caption("Train models on NFL games and estimate anytime TD probabilities for players.")

with st.sidebar:
    st.header("Game Outcome Settings")
    train_start = st.number_input("Train start season", min_value=2009, max_value=2030, value=2009, step=1)
    train_end   = st.number_input("Train end season",   min_value=2009, max_value=2030, value=2022, step=1)
    valid_season= st.number_input("Validation season",  min_value=2009, max_value=2030, value=2023, step=1)
    window      = st.slider("Rolling form window (games)", 3, 10, 5)

    st.divider()
    predict_season = st.number_input("Predict season", min_value=2009, max_value=2030, value=2025, step=1)
    predict_week   = st.number_input("Predict week (0 = all)", min_value=0, max_value=25, value=1, step=1)

    st.divider()
    run_train = st.button("Train / Load Models")
    run_predict = st.button("Predict Selected Slate")

season_dbg = int(predict_season)
week_dbg   = int(predict_week)
sched_dbg  = load_schedules([season_dbg])
wk_dbg     = sched_dbg[(sched_dbg["season"]==season_dbg) & (sched_dbg["week"]==week_dbg)]
st.caption(f"S{season_dbg} W{week_dbg} — schedule rows: {len(wk_dbg)} | "
           f"unique matchups: {wk_dbg[['home_team','away_team']].drop_duplicates().shape[0]}")
if "game_type" in wk_dbg.columns:
    st.caption(f"game_type counts: {wk_dbg['game_type'].astype(str).str.upper().value_counts(dropna=False).to_dict()}")    

# ---- Schedule sanity & cache refresh ----
colA, colB = st.columns([1,1])
with colA:
    st.markdown("**Schedule sanity**")
    season_dbg = int(predict_season)
    week_dbg   = int(predict_week)
    _sched_dbg = load_schedules([season_dbg])
    wk_dbg     = _sched_dbg[(_sched_dbg["season"]==season_dbg) & (_sched_dbg["week"]==week_dbg)]
    st.caption(
        f"S{season_dbg} W{week_dbg} — schedule rows: {len(wk_dbg)} | "
        f"unique matchups: {wk_dbg[['home_team','away_team']].drop_duplicates().shape[0]}"
    )
    st.dataframe(
        wk_dbg[["game_id","game_type","home_team","away_team","spread_line","total_line"]]
        .head(30),
        use_container_width=True
    )

with colB:
    st.markdown("**Cache tools**")
    if st.button("🔄 Force refresh schedules cache"):
        try:
            import shutil, os
            import nfl_data_py as nfl
            # 1) Clear Streamlit cached data
            st.cache_data.clear()
            # 2) Remove nfl_data_py on-disk cache (common location)
            cache_dir = os.path.expanduser("~/.cache/nfl_data_py")
            shutil.rmtree(cache_dir, ignore_errors=True)
            st.success(f"Cleared nfl_data_py cache at: {cache_dir}")
        except Exception as e:
            st.error(f"Could not clear cache: {e}")

# --- SCHEDULE DIAGNOSTICS (paste after the sidebar block, before tabs) ---
season_dbg = int(predict_season)
_sched = load_schedules([season_dbg]).copy()

# Per-week counts for the chosen season (helps spot a single bad week)
wk_counts = (
    _sched[_sched["season"] == season_dbg]
    .groupby("week")[["game_id"]]
    .nunique()
    .rename(columns={"game_id":"games"})
    .sort_index()
)
st.caption(f"S{season_dbg} — per-week game counts: "
           f"{ {int(k): int(v) for k, v in wk_counts['games'].to_dict().items()} }")

# Show exactly how many games we have for the currently selected week
week_dbg = int(predict_week)
wk_df = _sched[(_sched["season"] == season_dbg) & (_sched["week"] == week_dbg)]
st.caption(f"S{season_dbg} W{week_dbg} — schedule rows: {len(wk_df)} | "
           f"unique matchups: {wk_df[['home_team','away_team']].drop_duplicates().shape[0]}")


# Tabs
tab_games, tab_td = st.tabs(["Game Outcomes", "Anytime TD Scorers"])

# ------------------------------
# Tab: Game Outcomes
# ------------------------------
with tab_games:
    st.header("Game Outcomes")

    # Training controls live in the sidebar; just trigger here
    if run_train:
        with st.spinner("Training models (first run may take a bit)..."):
            try:
                models_trained = train_models(int(train_start), int(train_end), int(valid_season), int(window))
                st.session_state.models = models_trained
                st.success(f"Trained models: {', '.join(models_trained.keys())}")
            except Exception as e:
                st.error(f"Training failed: {e}")

    # Prediction block (guarded)
    if run_predict:
        models = st.session_state.get("models")
        if not models:
            st.warning("Train or load models first (left sidebar → Train / Load Models).")
        else:
            try:
                seasons_needed = [int(predict_season)] + list(range(int(train_start), int(train_end)+1))
                df_all = load_schedules(sorted(set(seasons_needed)))
                df_all = build_team_form_features(df_all, window=int(window))
                elo = elo_like_rating(df_all)
                for side in ["home_team","away_team"]:
                    col = f"{side.split('_')[0]}_elo"
                    tmp = elo.rename(columns={"team":side,"elo":col})[["season", side, col]]
                    df_all = df_all.merge(tmp, on=["season", side], how="left")
                df_all = make_feature_table(df_all)
                df_all = build_points_rolling_features(df_all, window=int(window))

                slate = df_all[df_all["season"]==int(predict_season)].copy()
                if int(predict_week) > 0:
                    slate = slate[slate["week"]==int(predict_week)]

                Xp = slate[NUM_FEATURES].fillna(0.0)

                # Get probabilities from all models and blend if XGB available
                probs: Dict[str, np.ndarray] = {}
                for name, mdl in models.items():
                    try:
                        probs[name] = mdl.predict_proba(Xp)[:,1]
                    except Exception as e:
                        probs[name] = np.full(len(Xp), np.nan)
                        st.warning(f"Prediction issue with {name}: {e}")

                display_key = "Logistic (calibrated)"
                if HAS_XGB and "XGBoost (calibrated)" in probs:
                    probs["Blend (0.4 LR / 0.6 XGB)"] = 0.4*probs.get("Logistic (calibrated)", 0) + 0.6*probs["XGBoost (calibrated)"]
                    display_key = "Blend (0.4 LR / 0.6 XGB)"

                out = slate[[
                    "season","week","game_type","game_id",
                    "home_team","away_team","spread_line","total_line",
                    "home_pf_mean","home_pa_mean","away_pf_mean","away_pa_mean"
                ]].copy()

                out["home_win_prob"] = probs[display_key]

                # ---------- STRICT winner/score consistency ----------

                # 1) Baseline expected total from rolling offense/defense (keeps realistic totals)
                home_exp_pts = (out["home_pf_mean"] + out["away_pa_mean"]) / 2.0
                away_exp_pts = (out["away_pf_mean"] + out["home_pa_mean"]) / 2.0
                out["exp_total"] = (home_exp_pts + away_exp_pts).clip(lower=20)  # optional lower bound for sanity

                # 2) Convert win probability to a points margin (home minus away)
                #    The scale s~6.5 maps probability -> points. Increase s for bigger margins.
                def prob_to_margin(p, s=6.5):
                    p = np.clip(p, 1e-6, 1-1e-6)           # avoid inf
                    return s * np.log(p/(1-p))             # logit -> points

                out["final_margin"] = prob_to_margin(out["home_win_prob"])

                # Force integer dtypes for display (nullable Int64 to avoid NA->float)
                out["pred_home_pts"] = np.maximum(0, np.rint((out["exp_total"] + out["final_margin"]) / 2.0)).astype(int)
                out["pred_away_pts"] = np.maximum(0, np.rint(out["exp_total"] - out["pred_home_pts"])).astype(int)

                out["pred_home_pts_i"] = pd.Series(out["pred_home_pts"]).astype("Int64")
                out["pred_away_pts_i"] = pd.Series(out["pred_away_pts"]).astype("Int64")

                # Integer total string
                out["pred_total_str"] = out["exp_total"].round().astype("Int64").astype(str)

                # NEW: integer score string (no .0)
                out["pred_score_int"] = out.apply(
                    lambda r: f"{r['home_team']} {r['pred_home_pts_i']} - {r['away_team']} {r['pred_away_pts_i']}",
                    axis=1
                )

                
                # -----------------------------------------------------

                # Winner text from probability
                out["winner_text"] = out.apply(
                    lambda r: (
                        f"Winner: {r['home_team']} — {r['home_win_prob']*100:.1f}% chance"
                        if r["home_win_prob"] >= 0.5
                        else f"Winner: {r['away_team']} — {(1 - r['home_win_prob'])*100:.1f}% chance"
                    ),
                    axis=1,
                )


                # --- Correct spread math & display ---
                # Market margin is spread_line (positive = home favored by that many)
                out["market_margin"] = out["spread_line"]

                # Edge = model margin - market margin (positive => home side value)
                out["spread_edge_pts"] = (out["final_margin"] - out["market_margin"]).round(2)

                # Conventional home line display: negative when the home is favored
                out["home_line_display"] = (-out["spread_line"]).map(lambda x: f"{x:+.1f}")

                def make_spread_pick(r):
                    s = r["spread_line"]  # positive means home favored
                    if pd.isna(s):
                        return "No line"
                    if r["spread_edge_pts"] >= 0:
                        # prefer home vs market
                        return f"{r['home_team']} {(-s):+.1f}".replace("+-", "-")
                    else:
                        # prefer away vs market (opposite sign to home display)
                        return f"{r['away_team']} {s:+.1f}".replace("+-", "-")

                out["spread_pick_str"] = out.apply(make_spread_pick, axis=1)

                # Totals pick & edge
                out["total_pick"]     = np.where(out["exp_total"] > out["total_line"], "Over", "Under")
                out["total_edge_pts"] = (out["exp_total"] - out["total_line"]).round(2)

                # Pretty strings
                out["pred_total_str"] = out["exp_total"].map(lambda x: f"{x:.1f}")
                out["pred_score_str"] = out.apply(
                    lambda r: f"{r['home_team']} {r['pred_home_pts']:.1f} – {r['away_team']} {r['pred_away_pts']:.1f}",
                    axis=1,
                )

                display_cols = [
                    "season","week","home_team","away_team",
                    "winner_text",
                    "pred_score_int","pred_total_str",
                    "home_line_display","spread_pick_str","spread_edge_pts",
                    "total_line","total_pick","total_edge_pts",
                ]


                st.subheader(f"Game Outcome Predictions — Using: {display_key}")
                st.caption("Predicted winner (probability), predicted score/total, and ATS/total leans with edges.")
                st.dataframe(out[display_cols].sort_values(["week","home_team"]), use_container_width=True)

                csv = out[display_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"predictions_rich_{int(predict_season)}_week_{int(predict_week)}.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Prediction failed: {e}")



# ------------------------------
# Tab: Anytime TD Scorers
# ------------------------------

show_injury_debug = False

with tab_td:
    st.write("Build a player-level model to estimate anytime TD probabilities. Uses current-season usage features by default.")

    # Controls
    td_window = st.slider("Rolling window (games)", 3, 10, 5, key="td_window")
    # Week to predict (0 = all weeks of the season)
    td_week = st.slider("Predict week for TD model (0 = all)", 0, 25, value=int(predict_week))

    exclude_injured = st.checkbox(
    "Exclude players listed as Out/Doubtful/IR/PUP this week",
    value=True,
    help="Uses nfl_data_py injury reports for the selected season/week."
    )

    # Option: include past N seasons to boost sample size
    include_past = st.checkbox(
        "Include past seasons for TD training", value=False,
        help="Adds more samples for the TD model by pulling prior seasons."
    )
    n_past = 0
    if include_past:
        n_past = st.number_input(
            "How many past seasons?", min_value=1, max_value=10, value=2, step=1,
            help="Example: If Predict season is 2025 and you choose 2, we include 2023–2024 along with 2025."
        )

    # Option: position-specific models & calibration
    separate_models = st.checkbox(
        "Train separate models per position (RB/WR/TE/QB)", value=False,
        help="Trains distinct TD models per position for better fit."
    )
    show_calibration = st.checkbox(
        "Show calibration plot after training", value=False,
        help="Plots predicted vs. empirical TD rates on training data."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        td_topk = st.slider("Top K per game", 3, 12, 6)
    with col2:
        td_min_prob = st.slider("Min TD prob to show (%)", 0, 100, 0)
    with col3:
        td_min_snap = st.slider("Min snap share (rolling mean)", 0.0, 1.0, 0.0, 0.05)

    td_train = st.button("Train TD Model")
    td_predict = st.button("Predict TD Scorers")

    # ----- Train -----
    if td_train:
        with st.spinner("Training TD model..."):
            try:
                # Extra seasons (optional)
                extra: List[int] = []
                if include_past and int(n_past) > 0:
                    ps = int(predict_season)
                    extra = list(range(ps - int(n_past), ps))

                # Build ALL features (full) — cached if you added get_td_feats_cached
                try:
                    feats_full = get_td_feats_cached(int(predict_season), int(td_window), extra)  # all weeks
                except NameError:
                    feats_full = build_td_features(season=int(predict_season), window=int(td_window), extra_seasons=extra)

                # ✅ store the FULL features for prediction later
                st.session_state.td_feats = feats_full

                # Make a TRAINING COPY with anti-peek filter
                ps = int(predict_season)
                wk = int(td_week)  # TD tab slider
                feats_fit = feats_full.copy()
                if wk > 0:
                    feats_fit = feats_fit[(feats_fit["season"] != ps) | (feats_fit["week"] <= (wk - 1))].copy()

                # Train model(s) on feats_fit, NOT feats_full
                if separate_models:
                    models: Dict[str, CalibratedClassifierCV] = {}
                    for pos in ["RB", "WR", "TE", "QB"]:
                        sub = feats_fit[feats_fit.get("position", "") == pos]
                        if len(sub) == 0:
                            continue
                        models[pos] = train_td_model(sub)
                    st.session_state.td_models = models
                    st.session_state.td_model = None
                    if models:
                        st.success("TD models trained per position: " + ", ".join(models.keys()))
                    else:
                        st.warning("No training rows found for any position with the current settings.")
                else:
                    model = train_td_model(feats_fit)
                    st.session_state.td_model = model
                    st.session_state.td_models = None
                    st.success("TD model trained.")

            except Exception as e:
                st.error(f"TD training failed: {e}")


                # Optional calibration (uses 'feats' we just built)
                if show_calibration:
                    import matplotlib.pyplot as plt
                    if separate_models and st.session_state.get("td_models"):
                        for pos, mdl in st.session_state.td_models.items():
                            sub = feats[feats.get("position", "") == pos]
                            if len(sub) == 0:
                                continue
                            X = sub[mdl._feature_names].fillna(0.0).values
                            y = sub["scored_td"].astype(int).values
                            p = mdl.predict_proba(X)[:, 1]
                            bins = np.linspace(0, 1, 12)
                            inds = np.digitize(p, bins) - 1
                            dfc = (
                                pd.DataFrame({"bin": inds, "p": p, "y": y})
                                .groupby("bin")
                                .agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
                                .dropna()
                            )
                            fig, ax = plt.subplots(figsize=(4, 4))
                            ax.plot([0, 1], [0, 1], linestyle="--")
                            ax.scatter(dfc["p_mean"], dfc["y_rate"], s=(dfc["n"] * 3).clip(10, 200), alpha=0.7)
                            ax.set_title(f"Calibration — {pos}")
                            ax.set_xlabel("Predicted TD prob")
                            ax.set_ylabel("Empirical TD rate")
                            st.pyplot(fig)
                    else:
                        mdl = st.session_state.td_model
                        if mdl is not None:
                            X = feats[mdl._feature_names].fillna(0.0).values
                            y = feats["scored_td"].astype(int).values
                            p = mdl.predict_proba(X)[:, 1]
                            bins = np.linspace(0, 1, 12)
                            inds = np.digitize(p, bins) - 1
                            dfc = (
                                pd.DataFrame({"bin": inds, "p": p, "y": y})
                                .groupby("bin")
                                .agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
                                .dropna()
                            )
                            fig, ax = plt.subplots(figsize=(4, 4))
                            ax.plot([0, 1], [0, 1], linestyle="--")
                            ax.scatter(dfc["p_mean"], dfc["y_rate"], s=(dfc["n"] * 3).clip(10, 200), alpha=0.7)
                            ax.set_title("Calibration — TD Model")
                            ax.set_xlabel("Predicted TD prob")
                            ax.set_ylabel("Empirical TD rate")
                            st.pyplot(fig)
            except Exception as e:
                st.error(f"TD training failed: {e}")

    # ----- Predict -----

if td_predict:
    have_single = ("td_model" in st.session_state) and (st.session_state.td_model is not None)
    have_multi  = st.session_state.get("td_models") is not None and len(st.session_state.td_models) > 0

    if (not separate_models and not have_single) or (separate_models and not have_multi):
        st.warning("Train the TD model(s) first.")
    else:
        try:
            feats = st.session_state.td_feats          # full, unfiltered features
            ps    = int(predict_season)
            wk    = int(td_week)

            # --- Base prediction (current/past weeks) ---
            if separate_models and have_multi:
                frames: List[pd.DataFrame] = []
                for pos, mdl in st.session_state.td_models.items():
                    dfw = feats[
                        (feats["season"] == ps)
                        & ((feats["week"] == wk) if wk > 0 else (feats["week"] >= 1))
                        & (feats["position"] == pos)
                    ].copy()
                    if dfw.empty:
                        continue
                    X = dfw[mdl._feature_names].fillna(0.0).values
                    dfw["td_prob"] = mdl.predict_proba(X)[:, 1]
                    frames.append(
                        dfw[[
                            "season","week","team","opponent","player_name","position",
                            "td_prob","player_id","snap_share_roll_mean"
                        ]]
                    )
                slate = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
                    columns=["season","week","team","opponent","player_name","position",
                             "td_prob","player_id","snap_share_roll_mean"]
                )
            else:
                slate = predict_anytime_td(
                    st.session_state.td_model,
                    feats,
                    season=ps,
                    week=wk,
                    top_k=int(td_topk),
                )


            # --- FUTURE-WEEK COMPLETION: ensure all scheduled matchups appear ---
            import nfl_data_py as nfl

            sched = nfl.import_schedules([ps])
            sched = sched[(sched["season"] == ps) & (sched["week"] == wk)].copy()
            expected_pairs = set()
            if not sched.empty:
                team_vs = pd.concat([
                    sched[["home_team","away_team"]].rename(columns={"home_team":"team","away_team":"opponent"}),
                    sched[["away_team","home_team"]].rename(columns={"away_team":"team","home_team":"opponent"}),
                ], ignore_index=True)
                team_vs["team"] = team_vs["team"].astype(str).str.upper().str.strip()
                team_vs["opponent"] = team_vs["opponent"].astype(str).str.upper().str.strip()
                expected_pairs = set(
                    team_vs.apply(lambda r: " vs ".join(sorted([r["team"], r["opponent"]])), axis=1).unique()
                )

            present_pairs = set()
            if not slate.empty and {"team","opponent"}.issubset(slate.columns):
                present_pairs = set(
                    slate[["team","opponent"]]
                    .dropna()
                    .apply(lambda r: " vs ".join(sorted([str(r["team"]).strip().upper(), str(r["opponent"]).strip().upper()])), axis=1)
                )

            missing_pairs = sorted(list(expected_pairs - present_pairs))

            # If some scheduled games have no rows, rebuild only for those
            if missing_pairs:
                cands = future_week_candidates(st.session_state.td_feats, ps, wk, lookback_weeks=3)
                if not cands.empty:
                    cands["_pair"] = cands.apply(
                        lambda r: " vs ".join(sorted([
                            str(r.get("team","")).strip().upper(),
                            str(r.get("opponent","")).strip().upper()
                        ])),
                        axis=1,
                    )
                    add_rows = cands[cands["_pair"].isin(missing_pairs)].copy()
                    if not add_rows.empty:
                        mdl = st.session_state.td_model
                        X = add_rows[mdl._feature_names].fillna(0.0).values
                        add_rows["td_prob"] = mdl.predict_proba(X)[:, 1]
                        keep_cols = [
                            "season","week","team","opponent","player_name","position",
                            "td_prob","player_id","snap_share_roll_mean"
                        ]
                        slate = pd.concat([slate, add_rows[keep_cols]], ignore_index=True)

            st.caption(f"TD slate now includes {slate[['team','opponent']].dropna().drop_duplicates().shape[0]} matchups.")


            # Backfill opponent from official schedule when missing
            try:
                import nfl_data_py as nfl
                if wk > 0 and not slate.empty:
                    sched = nfl.import_schedules([ps])
                    sched = sched[(sched["season"] == ps) & (sched["week"] == wk)].copy()
                    if not sched.empty:
                        team_vs = pd.concat([
                            sched[["home_team","away_team"]].rename(columns={"home_team":"team","away_team":"opponent"}),
                            sched[["away_team","home_team"]].rename(columns={"away_team":"team","home_team":"opponent"}),
                        ], ignore_index=True)
                        team_vs["team"] = team_vs["team"].astype(str).str.upper().str.strip()
                        team_to_opp = team_vs.set_index("team")["opponent"]
                        if "team" in slate.columns:
                            slate["team"] = slate["team"].astype(str).str.upper().str.strip()
                            slate["opponent"] = slate.get("opponent", pd.Series(index=slate.index, dtype="object")).copy()
                            slate.loc[slate["opponent"].isna(), "opponent"] = slate.loc[slate["opponent"].isna(), "team"].map(team_to_opp)
            except Exception:
                pass

            # --- FORCE NUMERIC + PREP (before filters/sorts) ---
            for c in ("td_prob", "snap_share_roll_mean", "week"):
                if c in slate.columns:
                    slate[c] = pd.to_numeric(slate[c], errors="coerce")
            if "week" in slate.columns:
                slate["week"] = slate["week"].astype("Int64")
            if "game_key" in slate.columns:
                slate["game_key"] = slate["game_key"].astype(str)
            # --- end numeric prep ---

            # --- Injury filter (optional) ---
            if exclude_injured and wk > 0 and not slate.empty:
                try:
                    slate, removed_cnt, bad_df = filter_out_injured_players(slate, ps, wk)
                    if removed_cnt > 0:
                        st.caption(f"Excluded {removed_cnt} injured players for week {wk} (Out/Doubtful/IR/PUP).")
                except Exception as e:
                    st.caption(f"⚠️ Skipping injury filtering (error: {e}).")

            # -------------------- FILTERS (no matchup selector) --------------------
            positions = ["RB", "WR", "TE", "QB"]
            pos_sel = st.multiselect("Positions", positions, default=["RB","WR","TE","QB"])

            if not slate.empty:
                teams_series = pd.concat(
                    [
                        slate.get("team", pd.Series(dtype=object)),
                        slate.get("opponent", pd.Series(dtype=object)),
                    ],
                    ignore_index=True,
                ).dropna()
                all_teams = sorted(teams_series.astype(str).unique().tolist())
            else:
                all_teams = []

            team_sel = st.multiselect("Teams (show games involving these teams)", all_teams, default=[])

            if pos_sel:
                slate = slate[slate["position"].isin(pos_sel)]
            if team_sel:
                slate = slate[(slate["team"].isin(team_sel)) | (slate["opponent"].isin(team_sel))]
            if td_min_prob > 0 and "td_prob" in slate.columns:
                slate = slate[(slate["td_prob"] * 100) >= td_min_prob]
            if td_min_snap > 0 and "snap_share_roll_mean" in slate.columns:
                slate = slate[slate["snap_share_roll_mean"].fillna(0) >= td_min_snap]

            # ---------- Sorting (safe) ----------
            if not slate.empty:
                have_week = "week" in slate.columns
                sort_cols = (["game_key", "td_prob"] if "game_key" in slate.columns else
                            (["week", "td_prob"] if have_week else ["td_prob"]))
                sort_asc  = ([True, False] if "game_key" in slate.columns else
                            ([True, False] if have_week else [False]))
                slate = slate.sort_values(sort_cols, ascending=sort_asc, na_position="last")

            # ---------- Diagnostics ----------
            if not slate.empty and {"team","opponent"}.issubset(slate.columns):
                _m = slate[["team","opponent"]].dropna().drop_duplicates()
                st.caption(f"Showing {len(_m)} matchups in week {wk} (season {ps}).")

            # ---------- Display ----------
            st.subheader("Top Anytime TD Scorers")
            if slate.empty:
                st.info("No TD candidates found for this week/filters. Try week 0 (all), lower Min TD prob, or lower Min snap share.")
            else:
                if "td_prob" in slate.columns:
                    slate["td_prob_pct"] = (slate["td_prob"] * 100).map(lambda x: f"{x:.1f}%")
                if "snap_share_roll_mean" in slate.columns:
                    slate["snap_share_pct"] = (slate["snap_share_roll_mean"] * 100).map(lambda x: f"{x:.1f}%")

                if "td_prob" in slate.columns:
                    slate = slate.sort_values(["td_prob"], ascending=[False])

                display_cols = [
                    "season","week","team","opponent","player_name","position",
                    "td_prob_pct","snap_share_pct"
                ]
                display_cols = [c for c in display_cols if c in slate.columns]

                st.dataframe(slate[display_cols], use_container_width=True)

                csv_cols = list(dict.fromkeys(display_cols + ["player_id","td_prob","snap_share_roll_mean"]))
                csv = slate[csv_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download TD Probs CSV",
                    csv,
                    file_name=f"td_probs_{ps}_wk_{wk}.csv",
                    mime="text/csv",
                )

        except Exception as e:
            st.error(f"TD prediction failed: {e}")




st.divider()
st.caption(
    "Environment: Python " + f"{os.sys.version.split()[0]} | xgboost={'yes' if HAS_XGB else 'no'} | working dir={os.getcwd()}"
)
