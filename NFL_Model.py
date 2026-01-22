"""
NFL GAME OUTCOME PREDICTOR
---------------------------------
A clean, end‑to‑end pipeline that builds a binary classifier to predict NFL game outcomes
(home team win vs. loss) using publicly available data via `nfl_data_py` (which mirrors the
popular nflfastR data).

Highlights
- Pulls historical game + betting line data programmatically
- Feature engineering around Vegas spread/total and simple rolling team strength
- Time‑aware splits (train on older seasons, validate on recent)
- Two models out of the box: (1) Logistic Regression (strong baseline), (2) Gradient Boosted Trees
- Proper probability calibration + evaluation (LogLoss, Brier, ROC‑AUC, Accuracy)
- Saves a ready‑to‑use CSV with predicted win probabilities for a chosen season/week

Usage
1) Install deps in a fresh environment (Python 3.10+ recommended):
   pip install nfl_data_py pandas numpy scikit-learn xgboost matplotlib

2) Run the script (examples):
   # Train on 2009-2023, evaluate 2024 weeks seen so far
   python nfl_game_predictor.py

   # Or specify seasons / target week for predictions
   python nfl_game_predictor.py --train_start 2009 --train_end 2022 --valid_season 2023 \
       --predict_season 2025 --predict_week 3

Outputs
- models/best_model.pkl                      (pickled calibrated model)
- data/predictions_season_<yr>_week_<wk>.csv (probabilities for that slate)
- charts/calibration_curve.png               (how well probabilities are calibrated)

Notes
- If `nfl_data_py` can’t fetch betting lines for very old seasons/weeks, the script will
  skip those rows. Spread & total are extremely predictive; the baseline model relies on them.
- You can extend `build_team_form_features` to include EPA‑based rolling performance from play‑by‑play.
"""
from __future__ import annotations
import argparse
import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ------------------------------
# Data utilities
# ------------------------------

def ensure_dirs():
    for d in ["data", "models", "charts"]:
        os.makedirs(d, exist_ok=True)


def load_games(train_start: int, train_end: int, valid_season: int | None = None,
               predict_season: int | None = None, predict_week: int | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch schedules (games) with betting lines using nfl_data_py.

    Returns: (df_train, df_valid, df_predict)
    - df_train: seasons [train_start .. train_end]
    - df_valid: season == valid_season (if provided), else last season in [train_start..train_end]
    - df_predict: rows for predict_season (+ optional week filter); may be empty
    """
    try:
        import nfl_data_py as nfl
    except ImportError as e:
        raise SystemExit("Please install nfl_data_py: pip install nfl_data_py")

    seasons_needed = list(range(train_start, (valid_season or train_end) + 1))
    if predict_season and predict_season not in seasons_needed:
        seasons_needed.append(predict_season)

    # nfl.import_schedules returns a DataFrame with spreads/totals for most modern seasons
    schedules = nfl.import_schedules(seasons_needed)

    # Standardize column names we depend on (defensive against library changes)
    # Common columns (as of 2024/25):
    #   game_id, season, week, game_type, home_team, away_team, home_score, away_score,
    #   spread_line, total_line, result, gameday, kickoff, ...
    needed_cols = [
        "game_id", "season", "week", "game_type", "home_team", "away_team",
        "home_score", "away_score", "spread_line", "total_line"
    ]
    for c in needed_cols:
        if c not in schedules.columns:
            schedules[c] = np.nan

    # Keep only regular season and postseason
    schedules = schedules[schedules["game_type"].isin(["REG", "POST"])].copy()

    # Target: home win (1 if home_score > away_score); only known for completed games
    schedules["home_win"] = np.where(schedules["home_score"] > schedules["away_score"], 1,
                                      np.where(schedules["home_score"].notna(), 0, np.nan))

    # Basic cleaning for lines
    for col in ["spread_line", "total_line"]:
        schedules[col] = pd.to_numeric(schedules[col], errors="coerce")

    # Train/valid/predict splits
    df_train = schedules[(schedules["season"] >= train_start) & (schedules["season"] <= train_end)].copy()
    if valid_season is None:
        valid_season = train_end
    df_valid = schedules[schedules["season"] == valid_season].copy()

    df_predict = pd.DataFrame()
    if predict_season is not None:
        df_predict = schedules[schedules["season"] == predict_season].copy()
        if predict_week is not None:
            df_predict = df_predict[df_predict["week"] == predict_week]

    return df_train, df_valid, df_predict


# ------------------------------
# Feature engineering
# ------------------------------

def elo_like_rating(df: pd.DataFrame, k: float = 20.0) -> pd.DataFrame:
    """Compute a very simple Elo‑like rating per team per season based on completed games.
    Not meant to be perfect—just a quick team strength proxy when spreads are missing.
    Returns a DataFrame with columns: [season, team, elo]
    """
    teams = pd.unique(pd.concat([df["home_team"], df["away_team"]], ignore_index=True)).tolist()
    ratings = {team: 1500.0 for team in teams}

    rows = []
    # Sort by season/week so ratings evolve through a season
    tmp = df.dropna(subset=["home_score", "away_score"]).sort_values(["season", "week"]) 
    for _, row in tmp.iterrows():
        home, away = row["home_team"], row["away_team"]
        hs, as_ = row["home_score"], row["away_score"]
        if pd.isna(hs) or pd.isna(as_):
            continue
        Rh, Ra = ratings[home], ratings[away]
        Eh = 1.0 / (1.0 + 10 ** ((Ra - Rh) / 400.0))
        Ea = 1.0 - Eh
        out_h = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
        out_a = 1.0 - out_h
        ratings[home] = Rh + k * (out_h - Eh)
        ratings[away] = Ra + k * (out_a - Ea)
        rows.append({"season": row["season"], "team": home, "elo": ratings[home]})
        rows.append({"season": row["season"], "team": away, "elo": ratings[away]})
    elo_df = pd.DataFrame(rows).drop_duplicates(["season", "team"], keep="last")
    return elo_df


def build_team_form_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Construct simple rolling form features per team (last N games point differential).
    Returns long format with columns: [game_id, team, opp, is_home, form_pd_mean, form_pd_sum]
    """
    # Build team‑game rows
    home = df[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score"]].copy()
    home["team"], home["opp"], home["is_home"] = home["home_team"], home["away_team"], 1
    home["pd"] = home["home_score"] - home["away_score"]

    away = df[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score"]].copy()
    away["team"], away["opp"], away["is_home"] = away["away_team"], away["home_team"], 0
    away["pd"] = away["away_score"] - away["home_score"]

    team_games = pd.concat([home, away], ignore_index=True)
    team_games.sort_values(["team", "season", "week"], inplace=True)

    # Rolling stats excluding current game (shift)
    team_games["pd_roll_sum"] = team_games.groupby("team")["pd"].transform(lambda s: s.shift().rolling(window, min_periods=1).sum())
    team_games["pd_roll_mean"] = team_games.groupby("team")["pd"].transform(lambda s: s.shift().rolling(window, min_periods=1).mean())

    # Pivot back to game‑level (home vs away features)
    home_feats = team_games[team_games["is_home"] == 1][["game_id", "team", "pd_roll_sum", "pd_roll_mean"]]
    home_feats = home_feats.rename(columns={"team": "home_team", "pd_roll_sum": "home_form_sum", "pd_roll_mean": "home_form_mean"})

    away_feats = team_games[team_games["is_home"] == 0][["game_id", "team", "pd_roll_sum", "pd_roll_mean"]]
    away_feats = away_feats.rename(columns={"team": "away_team", "pd_roll_sum": "away_form_sum", "pd_roll_mean": "away_form_mean"})

    merged = df.merge(home_feats, on=["game_id", "home_team"], how="left") \
               .merge(away_feats, on=["game_id", "away_team"], how="left")

    # Replace NaNs (early season) with 0
    for c in ["home_form_sum", "home_form_mean", "away_form_sum", "away_form_mean"]:
        merged[c] = merged[c].fillna(0.0)
    return merged


def make_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create final feature matrix at game level."""
    out = df.copy()

    # Spread is the home spread (negative means home favored).
    # We'll also create implied market win prob via a logistic transform of spread.
    # (This is a rough mapping; the model will learn the calibration.)
    out["spread_line"] = pd.to_numeric(out["spread_line"], errors="coerce")
    out["total_line"] = pd.to_numeric(out["total_line"], errors="coerce")

    # Simple mapping: prob ≈ sigmoid(-a * spread), where a ≈ 0.23 provides a decent baseline
    a = 0.23
    out["mkt_home_prob"] = 1.0 / (1.0 + np.exp(a * out["spread_line"].fillna(0)))

    # Home field flag (some neutral games exist)
    out["is_neutral"] = np.where(out.get("neutral_site", 0) == 1, 1, 0)

    # Drop rows missing target in training
    return out


# ------------------------------
# Modeling
# ------------------------------

def build_pipelines(numeric_features: list[str]) -> Tuple[Pipeline, Pipeline]:
    """Return (logreg_pipeline, xgb_pipeline) with calibration wrappers."""
    num_transform = ColumnTransformer([
        ("scale", StandardScaler(), numeric_features)
    ], remainder="drop")

    logreg = Pipeline([
        ("prep", num_transform),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=None))
    ])
    logreg_cal = CalibratedClassifierCV(logreg, cv=3, method="isotonic")

    xgb = Pipeline([
        ("prep", num_transform),
        ("clf", XGBClassifier(
            n_estimators=800,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            reg_alpha=0.0,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=0,
            verbosity=0,
        ))
    ])
    xgb_cal = CalibratedClassifierCV(xgb, cv=3, method="isotonic")

    return logreg_cal, xgb_cal


def evaluate(y_true: np.ndarray, p_home: np.ndarray, label: str) -> dict:
    mask = ~np.isnan(y_true)
    y = y_true[mask]
    p = p_home[mask]
    return {
        "model": label,
        "logloss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "accuracy@0.5": float(accuracy_score(y, (p >= 0.5).astype(int)))
    }


# ------------------------------
# Plotting
# ------------------------------

def plot_calibration(p: np.ndarray, y: np.ndarray, out_path: str):
    import matplotlib.pyplot as plt
    mask = ~np.isnan(y)
    y = y[mask]
    p = p[mask]

    bins = np.linspace(0, 1, 12)
    inds = np.digitize(p, bins) - 1
    df = pd.DataFrame({"bin": inds, "p": p, "y": y})
    grouped = df.groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size")).dropna()

    plt.figure(figsize=(6,6))
    plt.plot([0,1],[0,1], linestyle="--")
    plt.scatter(grouped["p_mean"], grouped["y_rate"], s=grouped["n"]*3, alpha=0.7)
    plt.xlabel("Predicted home win prob")
    plt.ylabel("Empirical win rate")
    plt.title("Calibration curve (size = bin count)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# ------------------------------
# Main
# ------------------------------

def main():
    ensure_dirs()

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_start", type=int, default=2009)
    parser.add_argument("--train_end", type=int, default=2022)
    parser.add_argument("--valid_season", type=int, default=2023)
    parser.add_argument("--predict_season", type=int, default=None)
    parser.add_argument("--predict_week", type=int, default=None)
    parser.add_argument("--window", type=int, default=5, help="Rolling window for form features")
    args = parser.parse_args()

    df_train, df_valid, df_predict = load_games(
        train_start=args.train_start,
        train_end=args.train_end,
        valid_season=args.valid_season,
        predict_season=args.predict_season,
        predict_week=args.predict_week,
    )

    # Feature tables
    # Team form
    df_train = build_team_form_features(df_train, window=args.window)
    df_valid = build_team_form_features(df_valid, window=args.window)
    if len(df_predict):
        df_predict = build_team_form_features(df_predict, window=args.window)

    # Elo‑like strength (fallback)
    elo_df = elo_like_rating(pd.concat([df_train, df_valid], ignore_index=True))
    for side in ["home_team", "away_team"]:
        col = f"{side.split('_')[0]}_elo"
        tmp = elo_df.rename(columns={"team": side, "elo": col})[["season", side, col]]
        df_train = df_train.merge(tmp, on=["season", side], how="left")
        df_valid = df_valid.merge(tmp, on=["season", side], how="left")
        if len(df_predict):
            df_predict = df_predict.merge(tmp, on=["season", side], how="left")

    # Final features
    df_train = make_feature_table(df_train)
    df_valid = make_feature_table(df_valid)
    if len(df_predict):
        df_predict = make_feature_table(df_predict)

    # Training data: drop rows without target and without spread/total
    feature_cols = [
        "spread_line", "total_line",
        "home_form_sum", "home_form_mean", "away_form_sum", "away_form_mean",
        "mkt_home_prob", "home_elo", "away_elo"
    ]

    train = df_train.dropna(subset=["home_win"])  # completed games only
    train = train.dropna(subset=["spread_line", "total_line"], how="all")
    X_train = train[feature_cols].fillna(0.0)
    y_train = train["home_win"].astype(int).values

    valid = df_valid.dropna(subset=["home_win"])  # completed games only
    valid = valid.dropna(subset=["spread_line", "total_line"], how="all")
    X_valid = valid[feature_cols].fillna(0.0)
    y_valid = valid["home_win"].astype(int).values

    # Models
    logreg_cal, xgb_cal = build_pipelines(numeric_features=feature_cols)
    logreg_cal.fit(X_train, y_train)
    xgb_cal.fit(X_train, y_train)

    p_log = logreg_cal.predict_proba(X_valid)[:, 1]
    p_xgb = xgb_cal.predict_proba(X_valid)[:, 1]

    # Simple blend often helps
    p_blend = 0.4 * p_log + 0.6 * p_xgb

    # Evaluate
    res = [
        evaluate(y_valid, p_log, "LogReg"),
        evaluate(y_valid, p_xgb, "XGBoost"),
        evaluate(y_valid, p_blend, "Blend(0.4/0.6)")
    ]
    res_df = pd.DataFrame(res).sort_values("logloss")
    print("\nValidation results (lower logloss/brier is better):\n", res_df.to_string(index=False))

    # Plot calibration for blend
    plot_calibration(p_blend, y_valid, "charts/calibration_curve.png")
    print("Saved calibration plot -> charts/calibration_curve.png")

    # Choose best by logloss
    best_label = res_df.iloc[0]["model"]
    best_p = {"LogReg": p_log, "XGBoost": p_xgb, "Blend(0.4/0.6)": p_blend}[best_label]

    # Persist the *pipeline* that produced best probabilities (for simplicity, pick XGB if blended)
    import joblib
    if best_label.startswith("Blend"):
        joblib.dump(xgb_cal, "models/best_model.pkl")
        best_model_name = "XGBoost (calibrated) — used in blend"
    else:
        mdl = logreg_cal if best_label == "LogReg" else xgb_cal
        joblib.dump(mdl, "models/best_model.pkl")
        best_model_name = best_label
    print(f"Saved best model -> models/best_model.pkl ({best_model_name})")

    # Make predictions for requested slate (optional)
    if len(df_predict):
        Xp = df_predict[feature_cols].fillna(0.0)
        mdl = joblib.load("models/best_model.pkl")
        probs = mdl.predict_proba(Xp)[:, 1]
        out = df_predict[["season", "week", "game_type", "game_id", "home_team", "away_team", "spread_line", "total_line"]].copy()
        out["home_win_prob"] = probs
        out.sort_values(["week", "home_win_prob"], ascending=[True, False], inplace=True)
        season = int(df_predict["season"].iloc[0])
        wk = int(df_predict["week"].iloc[0]) if df_predict["week"].notna().any() else 0
        path = f"data/predictions_season_{season}_week_{wk}.csv"
        out.to_csv(path, index=False)
        print(f"Saved predictions -> {path}")


if __name__ == "__main__":
    main()
