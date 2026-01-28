# cfbd_models_week_runner.py
# ------------------------------------------------------------
# End-to-end: train Logistic (win prob) + Ridge (margin/total)
# Predict a target week (FBS-only by default), export CSVs.
# ------------------------------------------------------------
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

# ----------------------------
# Utilities
# ----------------------------
def read_json_maybe(path: Path):
    return pd.read_json(path) if path.exists() else None

def flatten_ppa_teams(df):
    """Flatten offense/defense dicts from ppa_teams_2025.json"""
    off = pd.json_normalize(df["offense"]); off.columns = [f"off_{c}" for c in off.columns]
    de  = pd.json_normalize(df["defense"]); de.columns  = [f"def_{c}" for c in de.columns]
    base = df[["season","conference","team"]].reset_index(drop=True)
    return pd.concat([base, off, de], axis=1)

def aggregate_ppa_from_games(ppa_games):
    """
    Fallback if ppa_teams_2025.json is missing.
    Build per-team offensive/defensive PPA splits through played games.
    """
    df = ppa_games.copy()
    # Expect columns like: season, week, offense.team, defense.team, offense.passing, ...
    off = pd.json_normalize(df["offense"])
    de  = pd.json_normalize(df["defense"])
    df = pd.concat([df[["season","week"]], off.add_prefix("off_"), de.add_prefix("def_")], axis=1)
    # Team columns: off_team, def_team
    df = df.rename(columns={"off_team":"off_team", "def_team":"def_team"})
    # Aggregate means per team-season
    off_agg = df.groupby(["season","off_team"])[["off_overall","off_passing","off_rushing","off_thirdDown"]].mean().reset_index()
    de_agg  = df.groupby(["season","def_team"])[["def_overall","def_passing","def_rushing","def_thirdDown"]].mean().reset_index()
    off_agg = off_agg.rename(columns={"off_team":"team"})
    de_agg  = de_agg.rename(columns={"def_team":"team"})
    merged  = pd.merge(off_agg, de_agg, on=["season","team"], how="outer")
    merged["conference"] = ""  # unknown here
    return merged[["season","conference","team","off_overall","off_passing","off_rushing","off_thirdDown",
                   "def_overall","def_passing","def_rushing","def_thirdDown"]]

def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean())/s.std(ddof=0) if s.std(ddof=0) not in (0, np.nan) else s*0

def build_team_frame(base_ppa, elo, talent, srs):
    """
    Merge PPA + Elo + Talent (+ optional SRS fallback) into a single team table.
    """
    out = base_ppa.copy()
    for c in ["off_overall","off_passing","off_rushing","off_thirdDown","def_overall","def_passing","def_rushing","def_thirdDown"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    if elo is not None:
        elo = elo.rename(columns={"year":"season"})
        out = out.merge(elo[["season","team","elo"]], on=["season","team"], how="left")
    else:
        out["elo"] = np.nan

    if talent is not None:
        talent = talent.rename(columns={"year":"season"})
        out = out.merge(talent[["season","team","talent"]], on=["season","team"], how="left")
    else:
        out["talent"] = np.nan

    # If Elo is missing and SRS exists, substitute SRS as an Elo-like baseline
    if out["elo"].isna().all() and srs is not None:
        srs = srs.rename(columns={"year":"season"})
        out = out.merge(srs[["season","team","rating"]].rename(columns={"rating":"srs"}), on=["season","team"], how="left")
        # Use z-scored SRS as a proxy Elo signal
        out["elo"] = zscore(out["srs"]) * 100 + 1500
        out.drop(columns=["srs"], inplace=True)

    # Impute remaining numeric columns
    for c in ["elo","talent"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in out.columns:
        if c not in ["season","team","conference"] and out[c].dtype.kind in "fc":
            out[c] = out[c].fillna(out[c].median())

    return out

def add_home_away_features(games, team_feats):
    home = team_feats.add_prefix("home_").rename(columns={"home_season":"season","home_team":"homeTeam"})
    away = team_feats.add_prefix("away_").rename(columns={"away_season":"season","away_team":"awayTeam"})
    df = games.merge(home, on=["season","homeTeam"], how="left").merge(away, on=["season","awayTeam"], how="left")
    return df

def add_diff_features(df):
    pairs = [
        ("home_off_overall","away_off_overall"),
        ("home_off_passing","away_off_passing"),
        ("home_off_rushing","away_off_rushing"),
        ("home_def_overall","away_def_overall"),
        ("home_def_passing","away_def_passing"),
        ("home_def_rushing","away_def_rushing"),
        ("home_off_thirdDown","away_off_thirdDown"),
        ("home_def_thirdDown","away_def_thirdDown"),
        ("home_elo","away_elo"),
        ("home_talent","away_talent"),
    ]
    for a,b in pairs:
        df[f"diff__{a.split('_',1)[1]}"] = pd.to_numeric(df[a], errors="coerce") - pd.to_numeric(df[b], errors="coerce")
    df["neutralSite"] = df["neutralSite"].fillna(False).astype(int)
    return df

def add_contrast_features(df):
    """
    Extra features for Ridge scoreline model (offense vs opponent defense contrasts).
    """
    contrasts = [
        ("home_off_overall","away_def_overall"),
        ("home_off_passing","away_def_passing"),
        ("home_off_rushing","away_def_rushing"),
        ("away_off_overall","home_def_overall"),
        ("away_off_passing","home_def_passing"),
        ("away_off_rushing","home_def_rushing"),
    ]
    for a,b in contrasts:
        df[f"contrast__{a.split('_',1)[1]}_v_{b.split('_',1)[1]}"] = pd.to_numeric(df[a], errors="coerce") - pd.to_numeric(df[b], errors="coerce")
    return df

def select_logit_X(df):
    return df[[c for c in df.columns if c.startswith("diff__")] + ["neutralSite"]].fillna(0.0)

def select_ridge_X(df):
    return df[[c for c in df.columns if c.startswith(("diff__","contrast__"))] + ["neutralSite"]].fillna(0.0)

def eval_logit(y_true, proba):
    out = {}
    if len(np.unique(y_true)) > 1:
        out["accuracy"] = float(accuracy_score(y_true, (proba>=0.5).astype(int)))
        out["auc"] = float(roc_auc_score(y_true, proba))
        out["brier"] = float(brier_score_loss(y_true, proba))
        out["logloss"] = float(log_loss(y_true, proba))
    return out

# ----------------------------
# Main runner
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=".", help="Folder with JSON files")
    ap.add_argument("--target_week", type=int, required=True, help="Predict this week (FBS-only)")
    ap.add_argument("--fbs_only", action="store_true", default=True, help="Filter to FBS vs FBS")
    ap.add_argument("--export_merged", action="store_true", help="Write merged prob+scoreline CSV")
    ap.add_argument("--export_reconciled", action="store_true", help="Write reconciled favorite CSV")
    args = ap.parse_args()

    p = Path(args.data_dir)

    # ---- Load core data
    games   = read_json_maybe(p/"games_regular_2025.json")
    ppa_tm  = read_json_maybe(p/"ppa_teams_2025.json")
    ppa_gms = read_json_maybe(p/"ppa_games_2025.json")
    elo     = read_json_maybe(p/"ratings_elo_2025.json")
    talent  = read_json_maybe(p/"talent_2025.json")
    srs     = read_json_maybe(p/"ratings_srs_2025.json")
    if games is None:
        raise SystemExit("Missing games_regular_2025.json")

    # ---- Build team features (PPA + Elo + Talent; fallback if needed)
    if ppa_tm is not None:
        base_ppa = flatten_ppa_teams(ppa_tm)
    elif ppa_gms is not None:
        base_ppa = aggregate_ppa_from_games(ppa_gms)
    else:
        raise SystemExit("No PPA source found (ppa_teams_2025.json or ppa_games_2025.json).")

    team_feats = build_team_frame(base_ppa, elo, talent, srs)

    # ---- Prepare training and prediction sets
    target_week = args.target_week
    train_weeks_max = target_week - 1  # leakage-safe
    games_done = games[(games["homePoints"].notna()) & (games["awayPoints"].notna()) & (games["week"]<=train_weeks_max)].copy()
    games_done["home_win"] = (games_done["homePoints"] > games_done["awayPoints"]).astype(int)

    # Join team features and build engineered features
    train_df = add_home_away_features(games_done, team_feats)
    train_df = add_diff_features(train_df)
    train_df = add_contrast_features(train_df)

    # LOGISTIC: train
    X_logit = select_logit_X(train_df)
    y = train_df["home_win"].astype(int)
    logit = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=1000))]).fit(X_logit, y)

    # Quick holdout eval on the immediate previous week (optional sanity check)
    # (Using Weeks <= W-2 to predict W-1 can be added here if desired.)

    # RIDGE: train (margin & total)
    games_done["margin"] = games_done["homePoints"] - games_done["awayPoints"]
    games_done["total"]  = games_done["homePoints"] + games_done["awayPoints"]
    ridge_df = train_df.copy()
    X_ridge = select_ridge_X(ridge_df)
    alphas = np.logspace(-3, 3, 25)
    pipe_margin = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_ridge, games_done["margin"].astype(float))
    pipe_total  = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=alphas))]).fit(X_ridge, games_done["total"].astype(float))

    # ---- Predict target week
    pred_base = games[(games["seasonType"]=="regular") & (games["week"]==target_week)].copy()
    if args.fbs_only:
        pred_base = pred_base[(pred_base["homeClassification"]=="fbs") & (pred_base["awayClassification"]=="fbs")]

    pred_df = add_home_away_features(pred_base, team_feats)
    pred_df = add_diff_features(pred_df)
    pred_df = add_contrast_features(pred_df)

    # Logistic predictions
    Xp_logit = select_logit_X(pred_df)
    p_home = logit.predict_proba(Xp_logit)[:,1] if len(Xp_logit)>0 else np.array([])

    prob_out = pred_df[["season","week","startDate","homeTeam","awayTeam","venue","neutralSite"]].copy()
    prob_out["home_win_prob"] = np.round(p_home, 3)
    prob_out["favored"] = np.where(prob_out["home_win_prob"]>=0.5, prob_out["homeTeam"], prob_out["awayTeam"])
    prob_out["favored_prob"] = np.round(np.where(prob_out["home_win_prob"]>=0.5, prob_out["home_win_prob"], 1 - prob_out["home_win_prob"]), 3)

    # Ridge predictions
    Xp_ridge = select_ridge_X(pred_df)
    pred_margin = pipe_margin.predict(Xp_ridge) if len(Xp_ridge)>0 else np.array([])
    pred_total  = pipe_total.predict(Xp_ridge)  if len(Xp_ridge)>0 else np.array([])
    home_pts = (pred_total + pred_margin)/2.0
    away_pts = pred_total - home_pts

    score_out = pred_df[["season","week","startDate","homeTeam","awayTeam","venue","neutralSite"]].copy()
    score_out["expected_margin_home_minus_away"] = np.round(pred_margin, 1)
    score_out["expected_total_points"] = np.round(pred_total, 1)
    score_out["implied_home_points"] = np.round(home_pts, 1)
    score_out["implied_away_points"] = np.round(away_pts, 1)

    # Save outputs
    out_prob = p/f"week{target_week}_fbs_logit_predictions.csv"
    out_score = p/f"week{target_week}_fbs_scores_ridge.csv"
    prob_out.sort_values(["startDate","homeTeam"]).to_csv(out_prob, index=False)
    score_out.sort_values(["startDate","homeTeam"]).to_csv(out_score, index=False)
    print(f"[OK] Saved: {out_prob}")
    print(f"[OK] Saved: {out_score}")

    # Optional: merged
    if args.export_merged or args.export_reconciled:
        merged = prob_out.merge(
            score_out,
            on=["season","week","startDate","homeTeam","awayTeam","venue","neutralSite"],
            how="left"
        )
        out_merged = p/f"week{target_week}_fbs_predictions_merged.csv"
        merged.sort_values(["startDate","homeTeam"]).to_csv(out_merged, index=False)
        print(f"[OK] Saved: {out_merged}")

    # Optional: reconciled favorite
    if args.export_reconciled:
        # Fit margin->prob mapping on completed games (Weeks <= train_weeks_max)
        comp = games[(games["homePoints"].notna()) & (games["awayPoints"].notna()) & (games["week"]<=train_weeks_max)].copy()
        comp["home_win"] = (comp["homePoints"] > comp["awayPoints"]).astype(int)
        comp["margin"] = comp["homePoints"] - comp["awayPoints"]
        # Simple logistic on raw margin
        from sklearn.linear_model import LogisticRegression as LR
        lr_cal = LR(max_iter=1000).fit(comp[["margin"]].values, comp["home_win"].values)

        merged = pd.read_csv(out_merged) if (args.export_merged or Path(out_merged).exists()) else prob_out.merge(score_out, on=["season","week","startDate","homeTeam","awayTeam","venue","neutralSite"], how="left")
        prob_from_margin = lr_cal.predict_proba(merged[["expected_margin_home_minus_away"]].values)[:,1]
        merged["prob_home_win_from_margin"] = np.round(prob_from_margin, 3)
        merged["favored_by_margin"] = np.where(merged["expected_margin_home_minus_away"]>=0, merged["homeTeam"], merged["awayTeam"])
        merged["coherent_favored"] = merged["favored_by_margin"]
        merged["coherent_favored_prob"] = np.where(
            merged["coherent_favored"]==merged["homeTeam"],
            merged["prob_home_win_from_margin"],
            1 - merged["prob_home_win_from_margin"]
        ).round(3)
        merged["consistent"] = merged["favored"] == merged["favored_by_margin"]
        out_recon = p/f"week{target_week}_fbs_predictions_reconciled.csv"
        merged.sort_values(["startDate","homeTeam"]).to_csv(out_recon, index=False)
        print(f"[OK] Saved: {out_recon}")

if __name__ == "__main__":
    main()
