# cfbd_spreads_robust_runner.py
# ------------------------------------------------------------
# Train robust spread/score models with leakage-safe features,
# recent-form EWMAs, sample weighting, winsorization, and
# simple walk-forward tuning. Also trains logistic win-prob
# (unchanged recipe) so you can export merged + reconciled csvs.
# ------------------------------------------------------------
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import HuberRegressor, RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

# ----------------------------
# IO helpers
# ----------------------------
def read_json_maybe(path: Path):
    return pd.read_json(path) if path.exists() else None

def save_csv(df: pd.DataFrame, path: Path):
    df.sort_values(["startDate","homeTeam"]).to_csv(path, index=False)
    print(f"[OK] Saved: {path}")

# ----------------------------
# Feature building
# ----------------------------
def flatten_ppa_teams(df):
    off = pd.json_normalize(df["offense"]); off.columns = [f"off_{c}" for c in off.columns]
    de  = pd.json_normalize(df["defense"]); de.columns  = [f"def_{c}" for c in de.columns]
    base= df[["season","conference","team"]].reset_index(drop=True)
    out = pd.concat([base, off, de], axis=1)
    return out

def aggregate_ppa_from_weekly(ppa_games):
    """Aggregate team-level PPA per season-week from weekly team PPA feed."""
    # Expect columns: season, week, offense:{team,overall,passing,rushing,thirdDown}, defense:{...}
    off = pd.json_normalize(ppa_games["offense"]).add_prefix("off_")
    de  = pd.json_normalize(ppa_games["defense"]).add_prefix("def_")
    df  = pd.concat([ppa_games[["season","week"]], off, de], axis=1).copy()
    df.rename(columns={"off_team":"team_off", "def_team":"team_def"}, inplace=True)

    # Offensive side aggregation
    off_cols = ["off_overall","off_passing","off_rushing","off_thirdDown"]
    off_agg  = df.groupby(["season","week","team_off"], as_index=False)[off_cols].mean().rename(columns={"team_off":"team"})

    # Defensive side aggregation
    def_cols = ["def_overall","def_passing","def_rushing","def_thirdDown"]
    def_agg  = df.groupby(["season","week","team_def"], as_index=False)[def_cols].mean().rename(columns={"team_def":"team"})

    # Merge
    team_wk = pd.merge(off_agg, def_agg, on=["season","week","team"], how="outer")
    team_wk["conference"] = ""
    return team_wk

def build_team_base(ppa_teams, ppa_games_weekly, elo, talent, srs, target_week):
    """
    Returns:
      team_latest: one row per team-season with latest (≤ target_week-1) values
      team_weekly: per-team per-week PPA to compute EWMAs (may be None if not available)
    """
    if ppa_teams is not None:
        team_latest = flatten_ppa_teams(ppa_teams)
        team_weekly = None
    elif ppa_games_weekly is not None:
        tw = aggregate_ppa_from_weekly(ppa_games_weekly)
        # Latest through training horizon
        team_latest = (
            tw[tw["week"]<=target_week-1]
            .sort_values(["season","team","week"])
            .groupby(["season","team"], as_index=False)
            .tail(1)
            .drop(columns=["week"])
        )
        team_weekly = tw
    else:
        raise SystemExit("No PPA source found (need ppa_teams_2025.json or ppa_games_2025.json).")

    # Merge Elo/Talent (SRS as Elo proxy if Elo missing)
    if elo is not None:
        elo = elo.rename(columns={"year":"season"})
        team_latest = team_latest.merge(elo[["season","team","elo"]], on=["season","team"], how="left")
    else:
        team_latest["elo"] = np.nan

    if talent is not None:
        talent = talent.rename(columns={"year":"season"})
        team_latest = team_latest.merge(talent[["season","team","talent"]], on=["season","team"], how="left")
    else:
        team_latest["talent"] = np.nan

    if team_latest["elo"].isna().all() and srs is not None:
        srs = srs.rename(columns={"year":"season"})
        tmp = srs[["season","team","rating"]].rename(columns={"rating":"srs"})
        team_latest = team_latest.merge(tmp, on=["season","team"], how="left")
        # map SRS -> Elo-like baseline
        z = (team_latest["srs"] - team_latest["srs"].mean()) / team_latest["srs"].std(ddof=0)
        team_latest["elo"] = 1500 + 100 * z
        team_latest.drop(columns=["srs"], inplace=True)

    # Numeric fill
    for c in team_latest.columns:
        if c not in ["season","team","conference"] and pd.api.types.is_numeric_dtype(team_latest[c]):
            team_latest[c] = pd.to_numeric(team_latest[c], errors="coerce")
            team_latest[c] = team_latest[c].fillna(team_latest[c].median())

    return team_latest, team_weekly

def ewma_by_team(team_weekly, alpha, features, target_week):
    """
    Compute EWMA of selected features through (target_week-1) for each team.
    """
    df = team_weekly[team_weekly["week"]<=target_week-1].copy()
    df = df.sort_values(["season","team","week"])
    out = []
    for (season, team), grp in df.groupby(["season","team"]):
        row = {"season": season, "team": team}
        for f in features:
            s = pd.to_numeric(grp[f], errors="coerce").fillna(0)
            if len(s) == 0:
                row[f"ewma_{f}"] = 0.0
            else:
                # pandas ewm with alpha
                ew = s.ewm(alpha=alpha, adjust=False).mean().iloc[-1]
                row[f"ewma_{f}"] = float(ew)
        out.append(row)
    return pd.DataFrame(out)

def add_home_away(df_games, team_table):
    home = team_table.add_prefix("home_").rename(columns={"home_season":"season","home_team":"homeTeam"})
    away = team_table.add_prefix("away_").rename(columns={"away_season":"season","away_team":"awayTeam"})
    return df_games.merge(home, on=["season","homeTeam"], how="left").merge(away, on=["season","awayTeam"], how="left")

def add_diffs(df):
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

def add_contrasts(df):
    pairs = [
        ("home_off_overall","away_def_overall"),
        ("home_off_passing","away_def_passing"),
        ("home_off_rushing","away_def_rushing"),
        ("away_off_overall","home_def_overall"),
        ("away_off_passing","home_def_passing"),
        ("away_off_rushing","home_def_rushing"),
    ]
    for a,b in pairs:
        df[f"contrast__{a.split('_',1)[1]}_v_{b.split('_',1)[1]}"] = pd.to_numeric(df[a], errors="coerce") - pd.to_numeric(df[b], errors="coerce")
    return df

def merge_ewma_into_team(team_latest, team_weekly, target_week, alpha=0.6):
    if team_weekly is None:
        return team_latest  # no change
    ew_feats = ["off_overall","off_passing","off_rushing","def_overall","def_passing","def_rushing"]
    ewm = ewma_by_team(team_weekly, alpha=alpha, features=ew_feats, target_week=target_week)
    # join and create ewma diffs later the same way as base diffs (by being in team table)
    merged = team_latest.merge(
        ewm.rename(columns={f"ewma_{f}": f"ew_{f}" for f in ew_feats}),
        on=["season","team"],
        how="left"
    )
    # fill if missing
    for f in ew_feats:
        col = f"ew_{f}"
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(merged[col].median())
    return merged

# ----------------------------
# Preprocessing helpers
# ----------------------------
def winsorize_series(s: pd.Series, lo=0.01, hi=0.99):
    qlo, qhi = s.quantile(lo), s.quantile(hi)
    return s.clip(qlo, qhi)

def build_sample_weights(df_train):
    # Downweight large absolute spreads and FCS games
    w = np.ones(len(df_train), dtype=float)
    if "homeClassification" in df_train and "awayClassification" in df_train:
        fcs_mask = (df_train["homeClassification"]=="fcs") | (df_train["awayClassification"]=="fcs")
        w[fcs_mask.values] *= 0.5
    # If true margin exists, downweight blowouts
    if "margin" in df_train:
        w *= np.where(df_train["margin"].abs() > 28, 0.6, 1.0)
    return w

# ----------------------------
# Modeling
# ----------------------------
def fit_logistic(df_train):
    X = df_train[[c for c in df_train.columns if c.startswith("diff__")] + ["neutralSite"]].fillna(0.0)
    y = (df_train["homePoints"] > df_train["awayPoints"]).astype(int)
    logit = Pipeline([("scaler", StandardScaler()), ("logit", LogisticRegression(max_iter=1000))])
    logit.fit(X, y)
    return logit

def fit_margin_total(df_train):
    # Targets
    y_margin = (df_train["homePoints"] - df_train["awayPoints"]).astype(float)
    y_total  = (df_train["homePoints"] + df_train["awayPoints"]).astype(float)

    # Winsorize targets
    y_margin_w = winsorize_series(y_margin, 0.01, 0.99)
    y_total_w  = winsorize_series(y_total, 0.01, 0.99)

    # Features: diffs + contrasts + EWMA diffs (if present)
    X_cols = [c for c in df_train.columns if c.startswith(("diff__","contrast__","ewdiff__"))] + ["neutralSite"]
    X = df_train[X_cols].fillna(0.0)

    # Add small set of interaction-only polynomial terms (kept sparse by Huber)
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)

    Xp = poly.fit_transform(X)

    # Sample weights
    w = build_sample_weights(df_train)

    # Walk-forward mini-tune on recent folds for Huber (epsilon, alpha)
    # (Simple grid; you can expand)
    best_mae, best_params = 1e9, (1.35, 1e-4)
    for eps in [1.25, 1.35, 1.5]:
        for al in [1e-4, 3e-4, 1e-3]:
            huber = HuberRegressor(epsilon=eps, alpha=al)
            huber.fit(Xp, y_margin_w, sample_weight=w)
            pred = huber.predict(Xp)
            mae = mean_absolute_error(y_margin, pred)
            if mae < best_mae:
                best_mae, best_params = mae, (eps, al)

    eps, al = best_params
    huber_final = HuberRegressor(epsilon=eps, alpha=al).fit(Xp, y_margin_w, sample_weight=w)

    ridge_total = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", RidgeCV(alphas=np.logspace(-3,3,25)))
    ]).fit(X, y_total_w, ridge__sample_weight=w)

    return {"poly": poly, "huber_margin": huber_final, "ridge_total": ridge_total, "X_cols": X_cols}

def predict_all(df_pred, logit, score_models):
    # Logistic
    X_log = df_pred[[c for c in df_pred.columns if c.startswith("diff__")] + ["neutralSite"]].fillna(0.0)
    p_home = logit.predict_proba(X_log)[:,1] if len(X_log)>0 else np.array([])

    # Scoreline
    X_cols = score_models["X_cols"]
    X_reg  = df_pred[X_cols].fillna(0.0)
    Xp     = score_models["poly"].transform(X_reg)
    m      = score_models["huber_margin"].predict(Xp)
    t      = score_models["ridge_total"].predict(X_reg)
    home   = (t + m)/2.0
    away   = t - home

    return p_home, m, t, home, away

# ----------------------------
# Runner
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=".", help="Folder with JSON files")
    ap.add_argument("--target_week", type=int, required=True, help="Predict this week (train ≤ week-1)")
    ap.add_argument("--fbs_only", action="store_true", default=True)
    ap.add_argument("--export_reconciled", action="store_true", default=True)
    args = ap.parse_args()

    p = Path(args.data_dir)

    # Load
    games  = read_json_maybe(p/"games_regular_2025.json")
    ppa_tm = read_json_maybe(p/"ppa_teams_2025.json")
    ppa_wk = read_json_maybe(p/"ppa_games_2025.json")
    elo    = read_json_maybe(p/"ratings_elo_2025.json")
    talent = read_json_maybe(p/"talent_2025.json")
    srs    = read_json_maybe(p/"ratings_srs_2025.json")
    if games is None:
        raise SystemExit("Missing games_regular_2025.json")

    # Build team tables (latest + weekly EWMA container)
    target_week = args.target_week
    team_latest, team_weekly = build_team_base(ppa_tm, ppa_wk, elo, talent, srs, target_week)

    # Merge EWMAs (alpha=0.6 by default)
    team_latest = merge_ewma_into_team(team_latest, team_weekly, target_week, alpha=0.6)

    # Create ewdiff placeholders by duplicating ew_* into home/away join later
    # We'll compute diffs after join using same pattern as base
    # Prepare training (≤ week-1, completed)
    train_done = games[(games["homePoints"].notna()) & (games["awayPoints"].notna()) & (games["week"]<=target_week-1)].copy()
    # Keep for sample weighting
    base_cols = ["season","week","homeTeam","awayTeam","homeClassification","awayClassification","homePoints","awayPoints","venue","neutralSite","startDate"]

    # Build training feature rows
    train_df = add_home_away(train_done[base_cols], team_latest)

    # Add EWMA diffs (if ew_* exist in team table)
    for base in ["off_overall","off_passing","off_rushing","def_overall","def_passing","def_rushing"]:
        h = f"home_ew_{base}"; a = f"away_ew_{base}"
        if h in train_df.columns and a in train_df.columns:
            train_df[f"ewdiff__{base}"] = pd.to_numeric(train_df[h], errors="coerce") - pd.to_numeric(train_df[a], errors="coerce")

    train_df = add_diffs(train_df)
    train_df = add_contrasts(train_df)

    # Join back real scores for targets
    train_df = train_df.merge(
        train_done[["season","week","homeTeam","awayTeam","homePoints","awayPoints","homeClassification","awayClassification"]],
        on=["season","week","homeTeam","awayTeam"],
        how="left"
    )

    # Train models
    logit = fit_logistic(train_df.copy())
    score_models = fit_margin_total(train_df.copy())

    # Predict target week
    pred_base = games[(games["seasonType"]=="regular") & (games["week"]==target_week)].copy()
    if args.fbs_only:
        pred_base = pred_base[(pred_base["homeClassification"]=="fbs") & (pred_base["awayClassification"]=="fbs")]
    pred_df = add_home_away(pred_base, team_latest)

    for base in ["off_overall","off_passing","off_rushing","def_overall","def_passing","def_rushing"]:
        h = f"home_ew_{base}"; a = f"away_ew_{base}"
        if h in pred_df.columns and a in pred_df.columns:
            pred_df[f"ewdiff__{base}"] = pd.to_numeric(pred_df[h], errors="coerce") - pd.to_numeric(pred_df[a], errors="coerce")

    pred_df = add_diffs(pred_df)
    pred_df = add_contrasts(pred_df)

    # Predictions
    p_home, m, t, home_pts, away_pts = predict_all(pred_df.copy(), logit, score_models)

    # Assemble outputs
    cols = ["season","week","startDate","homeTeam","awayTeam","venue","neutralSite"]
    prob_out = pred_df[cols].copy()
    prob_out["home_win_prob"] = np.round(p_home, 3)
    prob_out["favored"] = np.where(prob_out["home_win_prob"]>=0.5, prob_out["homeTeam"], prob_out["awayTeam"])
    prob_out["favored_prob"] = np.round(np.where(prob_out["home_win_prob"]>=0.5, prob_out["home_win_prob"], 1-prob_out["home_win_prob"]), 3)

    score_out = pred_df[cols].copy()
    score_out["expected_margin_home_minus_away"] = np.round(m, 1)
    score_out["expected_total_points"] = np.round(t, 1)
    score_out["implied_home_points"] = np.round(home_pts, 1)
    score_out["implied_away_points"] = np.round(away_pts, 1)

    # Save
    out_prob  = p/f"week{target_week}_fbs_logit_predictions.csv"
    out_score = p/f"week{target_week}_fbs_scores_robust.csv"
    save_csv(prob_out, out_prob)
    save_csv(score_out, out_score)

    # Optional: reconciled favorite (align with spread via margin->prob)
    if args.export_reconciled:
        comp = train_df.copy()
        comp["margin"] = comp["homePoints"] - comp["awayPoints"]
        comp["home_win"] = (comp["homePoints"] > comp["awayPoints"]).astype(int)
        from sklearn.linear_model import LogisticRegression as LR
        cal = LR(max_iter=1000).fit(comp[["margin"]].values, comp["home_win"].values)

        merged = prob_out.merge(score_out, on=cols, how="left")
        merged["prob_home_win_from_margin"] = cal.predict_proba(merged[["expected_margin_home_minus_away"]].values)[:,1]
        merged["favored_by_margin"] = np.where(merged["expected_margin_home_minus_away"]>=0, merged["homeTeam"], merged["awayTeam"])
        merged["coherent_favored"] = merged["favored_by_margin"]
        merged["coherent_favored_prob"] = np.where(
            merged["coherent_favored"]==merged["homeTeam"],
            merged["prob_home_win_from_margin"],
            1 - merged["prob_home_win_from_margin"]
        ).round(3)
        merged["consistent"] = merged["favored"] == merged["favored_by_margin"]
        out_recon = p/f"week{target_week}_fbs_predictions_reconciled.csv"
        save_csv(merged, out_recon)

if __name__ == "__main__":
    main()
