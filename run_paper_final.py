#!/usr/bin/env python3
"""
run_paper_final.py
==================

Single-file *authoritative* reproduction pipeline matching the notebook-style
pipeline captured in `text code.txt` and the reported key numbers in
`final_submission_sleep_paper_with_7_figures.pdf`:

- Regime counts: Home-like=573, Disruption=277
- Transition matrices with Bad->Bad ~0.516 (Home-like) vs ~0.624 (Disruption)
- Simpson panel: movements/hr ~ log(1+steps) with sign reversal by regime

Inputs (required):
  --lc_zip      LifeCycle export zip containing LC_export.csv
  --sleep_csv   SleepCycle export CSV (semicolon-separated)
  --walk_csv    Walking export (day-first Date, Steps, Distance, Floors Ascended)

Outputs:
  out_dir/
    data/processed/panel.csv
    tables/*.json
    figures/*.png

Notes:
- This is intentionally faithful to the executed logic in `text code.txt`.
- Determinism: fixed seeds (PBCI ridge uses sklearn deterministic; HMM uses seed=42).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.formula.api as smf
from scipy.stats import beta
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import TimeSeriesSplit


# ----------------------------
# IO helpers
# ----------------------------

def ensure_dirs(out_dir: Path) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = {
        "root": out_dir,
        "data": out_dir / "data" / "processed",
        "tables": out_dir / "tables",
        "fig": out_dir / "figures",
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------
# LifeCycle parsing (from text code)
# ----------------------------

def parse_dt_utc(s: str):
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None

def parse_local_with_gmt(s: str):
    s = str(s).strip()
    import re
    m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+GMT([+-]\d{1,2})(?::?(\d{2}))?$", s)
    if m:
        dt_part = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        h = int(m.group(2))
        mi = int(m.group(3) or 0)
        offset = timedelta(hours=h, minutes=mi if h >= 0 else -mi)
        return dt_part.replace(tzinfo=timezone(offset))
    m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+GMT$", s)
    if m:
        dt_part = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        return dt_part.replace(tzinfo=timezone.utc)
    return None

def parse_lc_zip(zip_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], str]:
    with zipfile.ZipFile(zip_path, "r") as z:
        names = z.namelist()
        fname = None
        for n in names:
            if n.lower().endswith("lc_export.csv"):
                fname = n
                break
        if fname is None:
            fname = names[0]
        raw = z.read(fname).decode("utf-8", errors="replace")
    lines = raw.splitlines()
    header_i = next(i for i, l in enumerate(lines) if l.strip().startswith("START DATE(UTC)"))
    header = next(csv.reader([lines[header_i]]))
    rows = []
    log = []
    reader = csv.reader(lines[header_i + 1 :], delimiter=",", skipinitialspace=True)
    for idx, fields in enumerate(reader, start=1):
        if not fields or (len(fields) == 1 and fields[0].strip() == ""):
            continue
        if len(fields) < 8:
            log.append((idx, "too_few_fields", len(fields), ",".join(fields)[:200]))
            continue
        if len(fields) > 8:
            fields = fields[:7] + [",".join(fields[7:])]
        fields = [f.strip() for f in fields]
        start_utc, end_utc, start_local, end_local, duration, name, location, note = fields
        su = parse_dt_utc(start_utc)
        eu = parse_dt_utc(end_utc)
        sl = parse_local_with_gmt(start_local)
        el = parse_local_with_gmt(end_local)
        if su is None or eu is None:
            log.append((idx, "bad_utc", start_utc, end_utc))
            continue
        try:
            dur = float(duration)
        except Exception:
            dur = np.nan
            log.append((idx, "bad_duration", duration, ""))
        rows.append(
            {
                "start_utc": su,
                "end_utc": eu,
                "start_local": sl,
                "end_local": el,
                "duration_s": dur,
                "name": name,
                "location": location if location else None,
                "note": note if note else None,
            }
        )
        if sl is None or el is None:
            log.append((idx, "bad_local", start_local, end_local))
    df = pd.DataFrame(rows)
    logdf = pd.DataFrame(log, columns=["rownum", "issue", "a", "b"])
    df["start_utc_ts"] = pd.to_datetime(df["start_utc"])
    df["end_utc_ts"] = pd.to_datetime(df["end_utc"])
    df = df.sort_values("start_utc_ts").reset_index(drop=True)

    def offset_hours(x):
        if pd.isna(x):
            return np.nan
        return x.utcoffset().total_seconds() / 3600

    df["local_gmt_offset_h"] = df["start_local"].apply(offset_hours)
    df["lc_row"] = np.arange(len(df))
    return df, logdf, header, fname


# ----------------------------
# SleepCycle parsing/cleaning (from text code)
# ----------------------------

def clean_sleep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["start_sc"] = pd.to_datetime(df["Start"], errors="coerce")
    df["end_sc"] = pd.to_datetime(df["End"], errors="coerce")
    df["sleep_quality"] = pd.to_numeric(df["Sleep Quality"].astype(str).str.replace("%", "", regex=False), errors="coerce")
    df["regularity"] = pd.to_numeric(df["Regularity"].astype(str).str.replace("%", "", regex=False), errors="coerce")
    num_cols = [
        "Awake (seconds)",
        "Dream (seconds)",
        "Light (seconds)",
        "Deep (seconds)",
        "Heart rate (bpm)",
        "Steps",
        "Air Pressure (Pa)",
        "Movements per hour",
        "Time in bed (seconds)",
        "Time asleep (seconds)",
        "Time before sleep (seconds)",
        "Snore time (seconds)",
        "Weather temperature (°C)",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["wake_date"] = df["end_sc"].dt.floor("D")
    df["bed_date"] = df["start_sc"].dt.floor("D")
    return df


# ----------------------------
# Walking parsing (from text code)
# ----------------------------

def parse_walk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["steps_walk"] = pd.to_numeric(df["Steps"], errors="coerce")
    df["distance_km"] = pd.to_numeric(df["Distance"], errors="coerce")
    df["floors"] = pd.to_numeric(df["Floors Ascended"], errors="coerce")
    return df[["date", "steps_walk", "distance_km", "floors"]].dropna(subset=["date"])


# ----------------------------
# Match SleepCycle episodes to LC Sleep blocks (tz-safe version from text code)
# ----------------------------

def match_sleep_to_lc(
    sleep_df: pd.DataFrame, lc_sleep_df: pd.DataFrame, offsets=range(-12, 15), window_hours: int = 10
) -> pd.DataFrame:
    lcS = lc_sleep_df.copy().sort_values("start_utc_ts").reset_index(drop=True)
    if lcS["start_utc_ts"].dt.tz is None:
        lcS["start_utc_ts"] = lcS["start_utc_ts"].dt.tz_localize("UTC")
        lcS["end_utc_ts"] = lcS["end_utc_ts"].dt.tz_localize("UTC")
    else:
        lcS["start_utc_ts"] = lcS["start_utc_ts"].dt.tz_convert("UTC")
        lcS["end_utc_ts"] = lcS["end_utc_ts"].dt.tz_convert("UTC")

    lc_start_ns = lcS["start_utc_ts"].astype("int64").to_numpy()
    lc_dur = lcS["dur_calc_s"].to_numpy()

    out = []
    for i, r in sleep_df.iterrows():
        s = r["start_sc"]
        if pd.isna(s):
            out.append((i, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        tib = r.get("Time in bed (seconds)", np.nan)
        best = None
        for off in offsets:
            start_guess = pd.Timestamp(s) - pd.Timedelta(hours=off)
            start_guess_utc = start_guess.tz_localize("UTC")
            lo = start_guess_utc - pd.Timedelta(hours=window_hours)
            hi = start_guess_utc + pd.Timedelta(hours=window_hours)
            lo_i = np.searchsorted(lc_start_ns, lo.value, side="left")
            hi_i = np.searchsorted(lc_start_ns, hi.value, side="right")
            if hi_i <= lo_i:
                continue
            cand_idx = np.arange(lo_i, hi_i)
            start_diff = np.abs((lcS.loc[cand_idx, "start_utc_ts"] - start_guess_utc).dt.total_seconds().to_numpy())
            dur_diff = np.abs(lc_dur[cand_idx] - tib) if not np.isnan(tib) else np.zeros_like(start_diff)
            score = start_diff + dur_diff
            k = int(np.argmin(score))
            j = int(cand_idx[k])
            cur = (off, j, float(start_diff[k]), float(dur_diff[k]), float(score[k]))
            if best is None or cur[-1] < best[-1]:
                best = cur
        if best is None:
            out.append((i, np.nan, np.nan, np.nan, np.nan, np.nan))
        else:
            off, j, sd, dd, sc = best
            out.append((i, off, j, sd, dd, sc))
    return pd.DataFrame(out, columns=["sleep_idx", "sc_offset_h", "lc_match_idx", "start_diff_s", "dur_diff_s", "score"])


# ----------------------------
# Overlap resolution and PBCI components (from text code)
# ----------------------------

def resolve_overlaps(blocks: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    b = blocks.sort_values("start_utc_ts").copy().reset_index(drop=True)
    next_start = b["start_utc_ts"].shift(-1)
    overlap = next_start.notna() & (b["end_utc_ts"] > next_start)
    b.loc[overlap, "end_utc_ts"] = next_start.loc[overlap]
    b["duration_s_clean"] = (b["end_utc_ts"] - b["start_utc_ts"]).dt.total_seconds().clip(lower=0)
    return b, int(overlap.sum())

def window_blocks(lc_df: pd.DataFrame, ws: pd.Timestamp, we: pd.Timestamp) -> pd.DataFrame:
    m = (lc_df["start_utc_ts"] < we) & (lc_df["end_utc_ts"] > ws)
    sub = lc_df.loc[m, ["start_utc_ts", "end_utc_ts", "name", "duration_s_clean"]].copy()
    if sub.empty:
        return sub
    sub["ov_start"] = sub["start_utc_ts"].where(sub["start_utc_ts"] > ws, ws)
    sub["ov_end"] = sub["end_utc_ts"].where(sub["end_utc_ts"] < we, we)
    sub["ov_s"] = (sub["ov_end"] - sub["ov_start"]).dt.total_seconds().clip(lower=0)
    sub = sub[sub["ov_s"] > 0].sort_values("ov_start")
    return sub

def shannon_entropy_timeweighted(sub: pd.DataFrame) -> float:
    weights = sub.groupby("name")["ov_s"].sum()
    total = weights.sum()
    if total <= 0:
        return np.nan
    p = (weights / total).values
    K = len(p)
    if K <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(K))

def switching_rate(sub: pd.DataFrame, window_seconds: float) -> Tuple[float, List[str]]:
    seq = sub["name"].astype(str).tolist()
    ded = []
    prev = None
    for nm in seq:
        if prev is None or nm != prev:
            ded.append(nm)
            prev = nm
    changes = max(len(ded) - 1, 0)
    rate = float(changes / (window_seconds / 3600.0)) if window_seconds > 0 else np.nan
    return rate, ded

def compression_ratio(seq: List[str]) -> float:
    s = "|".join(seq).encode("utf-8")
    if len(s) == 0:
        return np.nan
    return float(len(zlib.compress(s)) / len(s))

def pbci_basic(lc_df: pd.DataFrame, start_utc: pd.Timestamp, W_minutes: int = 180) -> Dict:
    we = pd.Timestamp(start_utc).tz_convert("UTC")
    ws = we - pd.Timedelta(minutes=W_minutes)
    sub = window_blocks(lc_df, ws, we)
    win_s = W_minutes * 60
    if sub.empty:
        return dict(entropy=np.nan, switch_rate=np.nan, lz_ratio=np.nan, unique_acts=0, n_blocks=0, window_cov=0.0, dist={})
    ent = shannon_entropy_timeweighted(sub)
    sw, ded = switching_rate(sub, win_s)
    lz = compression_ratio(ded)
    weights = sub.groupby("name")["ov_s"].sum()
    dist = (weights / weights.sum()).to_dict() if weights.sum() > 0 else {}
    cov = float(sub["ov_s"].sum() / win_s)
    return dict(entropy=ent, switch_rate=sw, lz_ratio=lz, unique_acts=int(weights.shape[0]), n_blocks=int(len(ded)), window_cov=cov, dist=dist)

def kl_divergence(p: Dict[str, float], p0: Dict[str, float], eps: float = 1e-6) -> float:
    keys = set(p.keys()) | set(p0.keys())
    kl = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        if pk <= 0:
            continue
        qk = p0.get(k, 0.0)
        kl += pk * math.log((pk + eps) / (qk + eps))
    return float(kl)


# ----------------------------
# Custom regularized 2-state Gaussian HMM (from text code)
# ----------------------------

def hmm_gaussian_diag_fit_scaled(
    X: np.ndarray,
    n_states: int = 2,
    n_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 42,
    trans_prior: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    T, D = X.shape

    # init means using random sample + kmeans refinement
    idx = rng.choice(T, size=n_states, replace=False)
    means = X[idx].copy()
    for _ in range(15):
        d2 = np.sum((X[:, None, :] - means[None, :, :]) ** 2, axis=2)
        z = np.argmin(d2, axis=1)
        for k in range(n_states):
            if np.any(z == k):
                means[k] = X[z == k].mean(axis=0)

    covars = np.zeros((n_states, D))
    for k in range(n_states):
        sel = X[z == k] if np.any(z == k) else X
        covars[k] = sel.var(axis=0) + 1e-2

    A = np.full((n_states, n_states), 1.0 / n_states)
    np.fill_diagonal(A, 0.95)
    A = A / A.sum(axis=1, keepdims=True)
    pi = np.full(n_states, 1.0 / n_states)

    loglik_prev = -np.inf
    for it in range(n_iter):
        # log emissions
        logB = np.zeros((T, n_states))
        for k in range(n_states):
            diff = X - means[k]
            logB[:, k] = -0.5 * (np.sum(np.log(2 * np.pi * covars[k])) + np.sum((diff**2) / covars[k], axis=1))

        # stabilize row-wise
        m = logB.max(axis=1, keepdims=True)
        B = np.exp(logB - m)

        # forward with scaling
        alpha = np.zeros((T, n_states))
        c = np.zeros(T)
        alpha[0] = pi * B[0]
        c[0] = alpha[0].sum()
        if c[0] == 0:
            c[0] = 1e-300
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            c[t] = alpha[t].sum()
            if c[t] == 0:
                c[t] = 1e-300
            alpha[t] /= c[t]

        loglik = float(np.sum(np.log(c) + m.ravel()))

        # backward
        beta_ = np.zeros((T, n_states))
        beta_[T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            beta_[t] = (A * (B[t + 1] * beta_[t + 1])[None, :]).sum(axis=1)
            beta_[t] /= c[t + 1]

        gamma = alpha * beta_
        gamma = gamma / gamma.sum(axis=1, keepdims=True)

        xi = np.zeros((T - 1, n_states, n_states))
        for t in range(T - 1):
            denom = (alpha[t][:, None] * A) * (B[t + 1] * beta_[t + 1])[None, :]
            s = denom.sum()
            if s == 0:
                s = 1e-300
            xi[t] = denom / s

        # M-step
        pi = gamma[0]
        A_num = xi.sum(axis=0)
        if trans_prior is not None:
            A_num = A_num + trans_prior
        A = A_num / A_num.sum(axis=1, keepdims=True)

        for k in range(n_states):
            w = gamma[:, k][:, None]
            denom = w.sum()
            means[k] = (w * X).sum(axis=0) / denom
            covars[k] = (w * (X - means[k]) ** 2).sum(axis=0) / denom + 1e-2

        if loglik - loglik_prev < tol:
            break
        loglik_prev = loglik

    return {"pi": pi, "A": A, "means": means, "covars": covars, "gamma": gamma, "loglik": np.array([loglik]), "n_iter": np.array([it + 1])}


# ----------------------------
# Dirichlet row CI (from text code)
# ----------------------------

def dirichlet_row_ci(row_counts: np.ndarray, alpha: float = 1.0, ci: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    a = row_counts.astype(float) + alpha
    a0 = a.sum()
    means = a / a0
    lo = (1 - ci) / 2
    hi = 1 - lo
    cis = []
    for j in range(len(a)):
        aj = a[j]
        bj = a0 - aj
        cis.append((float(beta.ppf(lo, aj, bj)), float(beta.ppf(hi, aj, bj))))
    return means, np.array(cis)


# ----------------------------
# Main pipeline
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc_zip", required=True)
    ap.add_argument("--sleep_csv", required=True)
    ap.add_argument("--walk_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2024-03-31")
    ap.add_argument("--W", type=int, default=180, help="Pre-bed window minutes")
    args = ap.parse_args()

    out = ensure_dirs(Path(args.out_dir))

    # Parse inputs
    lc, lc_log, lc_header, lc_fname = parse_lc_zip(Path(args.lc_zip))
    sleep_raw = pd.read_csv(Path(args.sleep_csv), sep=";", engine="python")
    sleep = clean_sleep(sleep_raw)

    walk_raw = pd.read_csv(Path(args.walk_csv))
    walk = parse_walk(walk_raw)
    walk["date"] = walk["date"].dt.floor("D")

    # Date filtering on SleepCycle episodes (matches paper window)
    start_dt = pd.to_datetime(args.start)
    end_dt = pd.to_datetime(args.end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    sleep_main = sleep[(sleep["end_sc"] >= start_dt) & (sleep["end_sc"] <= end_dt)].copy().reset_index(drop=True)

    # LC sleep blocks
    lc_sleep = lc[lc["name"].astype(str).str.lower() == "sleep"].copy()
    # duration from timestamps (authoritative)
    lc_sleep["dur_calc_s"] = (lc_sleep["end_utc_ts"] - lc_sleep["start_utc_ts"]).dt.total_seconds()

    # match
    matches = match_sleep_to_lc(sleep_main, lc_sleep, offsets=range(-12, 15), window_hours=10)

    # attach matched LC rows
    sleep_main2 = sleep_main.copy()
    sleep_main2["sleep_idx"] = sleep_main2.index
    sleep_main2 = sleep_main2.merge(matches, on="sleep_idx", how="left")

    lc_sleep_sorted = lc_sleep.sort_values("start_utc_ts").reset_index(drop=True)
    matched_lc = lc_sleep_sorted.loc[sleep_main2["lc_match_idx"].astype(int)].reset_index(drop=True)
    sleep_main2 = pd.concat(
        [
            sleep_main2.reset_index(drop=True),
            matched_lc[["lc_row", "start_utc_ts", "end_utc_ts", "start_local", "end_local", "local_gmt_offset_h", "location"]]
            .reset_index(drop=True)
            .add_prefix("lc_"),
        ],
        axis=1,
    )

    # local & home dates (home=Cyprus, but in text code they used tzinfo from LC local offsets)
    home_tz = timezone(timedelta(hours=2))  # winter Cyprus; offset_dev handles DST via min(|x-2|,|x-3|)

    def get_local_date(x):
        if pd.isna(x):
            return pd.NaT
        return pd.Timestamp(pd.Timestamp(x).date())

    sleep_main2["wake_date_local"] = sleep_main2["lc_end_local"].apply(get_local_date)
    sleep_main2["bed_date_local"] = sleep_main2["lc_start_local"].apply(get_local_date)

    # "home date" via converting lc_end_utc_ts to Cyprus by offset 2/3 is approximated in text code using tz_convert(home_tz) on pandas tz-aware.
    # We'll use Europe/Nicosia via fixed offsets? We keep consistent with text: tz_convert on UTC to a fixed offset is OK for date floor.
    sleep_main2["lc_end_utc_ts"] = pd.to_datetime(sleep_main2["lc_end_utc_ts"], utc=True)
    sleep_main2["lc_start_utc_ts"] = pd.to_datetime(sleep_main2["lc_start_utc_ts"], utc=True)
    sleep_main2["wake_date_home"] = sleep_main2["lc_end_utc_ts"].dt.tz_convert("Asia/Nicosia").dt.floor("D").dt.tz_localize(None)
    sleep_main2["bed_date_home"] = sleep_main2["lc_start_utc_ts"].dt.tz_convert("Asia/Nicosia").dt.floor("D").dt.tz_localize(None)

    # merge walk by local wake date
    walk2 = walk.copy()
    walk2["date"] = walk2["date"].dt.floor("D")
    panel = sleep_main2.merge(walk2.rename(columns={"date": "wake_date_local"}), on="wake_date_local", how="left")
    panel = panel.sort_values("wake_date_local").reset_index(drop=True)

    # LC blocks clean for PBCI
    lc_blocks = lc[["start_utc_ts", "end_utc_ts", "name"]].copy()
    lc_blocks["start_utc_ts"] = pd.to_datetime(lc_blocks["start_utc_ts"], utc=True)
    lc_blocks["end_utc_ts"] = pd.to_datetime(lc_blocks["end_utc_ts"], utc=True)
    lc_clean, n_overlap = resolve_overlaps(lc_blocks)

    # compute PBCI basic components for each episode
    W = int(args.W)
    basic_rows = []
    dists = []
    for s in panel["lc_start_utc_ts"]:
        basic = pbci_basic(lc_clean, s, W_minutes=W)
        d = basic.pop("dist")
        basic_rows.append(basic)
        dists.append(d)
    basic_df = pd.DataFrame(basic_rows)
    panel = pd.concat([panel, basic_df.add_prefix("pb_")], axis=1)
    panel["pb_window_cov"] = panel["pb_window_cov"]  # alias used in text

    # define home_proxy (from text code)
    home_city_set = {"Germasogeia", "Лимасол", "Άγιος Τύχων", "Kouklia", "Холмы Афродиты", "Agria"}
    panel["home_proxy"] = panel["lc_local_gmt_offset_h"].isin([2.0, 3.0]) & (panel["City"].isna() | panel["City"].isin(home_city_set))

    # baseline p0 for KL: equal-weight nights on baseline_mask
    baseline_mask = panel["home_proxy"] & (panel["pb_window_cov"] >= 0.8)
    acc = defaultdict(float)
    total = 0.0
    for m, dist in zip(baseline_mask.tolist(), dists):
        if (not m) or (not dist):
            continue
        for k, v in dist.items():
            acc[k] += v
        total += 1.0
    p0 = {k: v / total for k, v in acc.items()} if total > 0 else {}

    panel["pb_kl_novelty"] = [kl_divergence(d, p0) if d else np.nan for d in dists]

    # bedtime drift in home time (from text code: circular mean on base_mask)
    panel["start_home"] = panel["lc_start_utc_ts"].dt.tz_convert("Asia/Nicosia")
    panel["end_home"] = panel["lc_end_utc_ts"].dt.tz_convert("Asia/Nicosia")
    panel["bedtime_home_tod_s"] = panel["start_home"].dt.hour * 3600 + panel["start_home"].dt.minute * 60 + panel["start_home"].dt.second

    base_mask = panel["home_proxy"] & (panel["pb_window_cov"] >= 0.8)
    angles = 2 * np.pi * panel.loc[base_mask, "bedtime_home_tod_s"] / 86400.0
    mean_sin = np.mean(np.sin(angles))
    mean_cos = np.mean(np.cos(angles))
    mu = math.atan2(mean_sin, mean_cos)
    if mu < 0:
        mu += 2 * np.pi
    panel["bed_angle"] = 2 * np.pi * panel["bedtime_home_tod_s"] / 86400.0
    diff = np.angle(np.exp(1j * (panel["bed_angle"] - mu)))
    panel["bedtime_drift_min"] = diff * 86400 / (2 * np.pi) / 60
    panel["abs_drift_min"] = panel["bedtime_drift_min"].abs()

    # Learn PBCI weights via ridge to predict abs drift (from text code)
    features = ["pb_entropy", "pb_switch_rate", "pb_kl_novelty", "pb_unique_acts"]
    # rename to match text (entropy/switch_rate/etc without prefix)
    panel["entropy"] = panel["pb_entropy"]
    panel["switch_rate"] = panel["pb_switch_rate"]
    panel["unique_acts"] = panel["pb_unique_acts"]
    # ridge
    train_mask = base_mask & panel[["entropy", "switch_rate", "pb_kl_novelty", "unique_acts"]].notna().all(axis=1)
    X_train = panel.loc[train_mask, ["entropy", "switch_rate", "pb_kl_novelty", "unique_acts"]].values
    y_train = panel.loc[train_mask, "abs_drift_min"].values
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    pipe.fit(X_train, y_train)
    coef = pipe.named_steps["ridge"].coef_
    w = coef / np.sum(np.abs(coef))
    # compute z-scored features for all nights using fitted imputer/scaler
    X_all = panel[["entropy", "switch_rate", "pb_kl_novelty", "unique_acts"]].values
    X_imp = pipe.named_steps["imputer"].transform(X_all)
    Z_all = pipe.named_steps["scaler"].transform(X_imp)
    panel[["z_entropy", "z_switch_rate", "z_pb_kl_novelty", "z_unique_acts"]] = Z_all
    panel["PBCI"] = (Z_all @ w)

    # stability metrics + rolling volatility (from text code)
    panel["TST_h"] = panel["Time asleep (seconds)"] / 3600.0
    panel["TIB_h"] = panel["Time in bed (seconds)"] / 3600.0
    panel["awake_min"] = panel["Awake (seconds)"] / 60.0
    panel["efficiency"] = panel["Time asleep (seconds)"] / panel["Time in bed (seconds)"].replace(0, np.nan)
    panel["movements_hr"] = panel["Movements per hour"]
    panel["steps"] = panel["steps_walk"]

    for win in [7, 14]:
        panel[f"roll{win}_std_drift"] = panel["bedtime_drift_min"].rolling(win, min_periods=3).std()
        panel[f"roll{win}_std_steps"] = panel["steps"].rolling(win, min_periods=3).std()
        panel[f"roll{win}_std_PBCI"] = panel["PBCI"].rolling(win, min_periods=3).std()
        panel[f"roll{win}_std_mov"] = panel["movements_hr"].rolling(win, min_periods=3).std()

    # offset_dev (from text code)
    panel["offset_dev"] = panel["lc_local_gmt_offset_h"].apply(
        lambda x: np.nan if pd.isna(x) else min(abs(x - 2), abs(x - 3))
    )

    # Regime inference (custom HMM from text code)
    X_reg = panel[["abs_drift_min", "pb_kl_novelty", "offset_dev", "movements_hr", "steps"]].copy()
    X_reg = X_reg.fillna(X_reg.median(numeric_only=True))
    X_reg["abs_drift_min"] = np.log1p(X_reg["abs_drift_min"])
    X_reg["pb_kl_novelty"] = np.log1p(X_reg["pb_kl_novelty"])
    X_reg["steps"] = np.log1p(X_reg["steps"])
    X_reg["movements_hr"] = np.log1p(X_reg["movements_hr"])
    X_mat = (X_reg - X_reg.mean()) / X_reg.std(ddof=0)

    prior = np.ones((2, 2))
    np.fill_diagonal(prior, 50.0)
    hmm = hmm_gaussian_diag_fit_scaled(X_mat.to_numpy(), n_states=2, n_iter=200, tol=1e-6, seed=42, trans_prior=prior)
    means = hmm["means"]
    dis_state = int(np.argmax(means[:, 0]))
    panel["p_disruption"] = hmm["gamma"][:, dis_state]
    panel["regime"] = np.where(panel["p_disruption"] >= 0.5, "Disruption", "Home-like")

    
    # Daylight length features (from text code; lat/lon mapping captured during paper preparation)
    city_latlon = {
        "Germasogeia": (34.72207, 33.08254),
        "Лимасол": (34.70713, 33.02262),  # Limassol approx
        "Άγιος Τύχων": (34.713959, 33.124638),
        "Kouklia": (34.6983211, 32.593828),
        "Холмы Афродиты": (34.682593, 32.607695),  # Aphrodite Hills
        "Paris": (48.864716, 2.349014),
        "Amsterdam": (52.377956, 4.89707),
        "Athens": (37.98381, 23.727539),
        "Тель-Авив — Яффо": (32.109333, 34.855499),
        "Sofia": (42.698334, 23.319941),
        "אילת": (29.55805, 34.94821),  # Eilat
        "Agria": (39.340583, 23.0124855),
        "Ильинское": (56.2665113, 62.581653),  # uncertain
    }
    home_lat = 34.72207  # Germasogeia

    def day_length_hours(date, lat_deg):
        if pd.isna(date):
            return np.nan
        n = int(pd.Timestamp(date).dayofyear)
        lat = math.radians(lat_deg)
        delta = math.radians(23.44) * math.sin(2 * math.pi * (284 + n) / 365.0)
        x = -math.tan(lat) * math.tan(delta)
        if x <= -1:
            w0 = math.pi
        elif x >= 1:
            w0 = 0.0
        else:
            w0 = math.acos(x)
        return 24.0 / math.pi * w0

    panel["lat"] = panel["City"].apply(lambda c: city_latlon.get(c, (home_lat, None))[0] if pd.notna(c) else home_lat)
    panel["daylen_h"] = panel["wake_date_local"].apply(lambda d: day_length_hours(d, home_lat))
    panel["daylen_event_h"] = panel.apply(lambda r: day_length_hours(r["wake_date_local"], r["lat"]), axis=1)

# Sleep state S (from text code)
    baseline_state_mask = (panel["p_disruption"] < 0.1) & (panel["offset_dev"] == 0) & (panel["pb_window_cov"] >= 0.8)
    base_TST = panel.loc[baseline_state_mask, "TST_h"]
    base_MOV = panel.loc[baseline_state_mask, "movements_hr"]
    mu_tst, sd_tst = base_TST.mean(), base_TST.std(ddof=0)
    mu_mov, sd_mov = base_MOV.mean(), base_MOV.std(ddof=0)
    panel["z_TST"] = (panel["TST_h"] - mu_tst) / sd_tst
    panel["z_MOV"] = (panel["movements_hr"] - mu_mov) / sd_mov
    panel["stability"] = panel["z_TST"] - panel["z_MOV"]
    p30 = float(panel.loc[baseline_state_mask, "stability"].quantile(0.30))
    p70 = float(panel.loc[baseline_state_mask, "stability"].quantile(0.70))

    def state_from_stability(x):
        if pd.isna(x):
            return np.nan
        if x <= p30:
            return "Bad"
        elif x >= p70:
            return "Good"
        else:
            return "Neutral"

    panel["S"] = panel["stability"].apply(state_from_stability)

    # Transition matrices (from text code)
    states = ["Good", "Neutral", "Bad"]
    regimes = ["Home-like", "Disruption"]
    counts = {r: pd.DataFrame(0, index=states, columns=states, dtype=int) for r in regimes}
    for t in range(len(panel) - 1):
        r = panel.loc[t, "regime"]
        s0 = panel.loc[t, "S"]
        s1 = panel.loc[t + 1, "S"]
        if (r in regimes) and (s0 in states) and (s1 in states):
            counts[r].loc[s0, s1] += 1

    trans_tables = {}
    for r, mat in counts.items():
        prob = mat.copy().astype(float)
        ci_lo = mat.copy().astype(float)
        ci_hi = mat.copy().astype(float)
        for s in states:
            row = mat.loc[s].values
            means_row, cis = dirichlet_row_ci(row, alpha=1.0, ci=0.95)
            prob.loc[s] = means_row
            ci_lo.loc[s] = cis[:, 0]
            ci_hi.loc[s] = cis[:, 1]
        trans_tables[r] = (prob, ci_lo, ci_hi)

    # Simpson panel (paper focus: movements/hr ~ log_steps by regime)
    panel["log_steps"] = np.log1p(panel["steps"])
    m_over = smf.ols("movements_hr ~ log_steps", data=panel).fit()
    m_home = smf.ols("movements_hr ~ log_steps", data=panel[panel.regime == "Home-like"]).fit()
    m_dis = smf.ols("movements_hr ~ log_steps", data=panel[panel.regime == "Disruption"]).fit()

    # Early warning system (from text code)
    # Targets
    S = panel["S"].values
    y_next_bad = (np.roll(S, -1) == "Bad")[:-1].astype(int)

    y_streak = []
    for t in range(len(panel) - 3):
        cond = (S[t] != "Bad") and (S[t + 1] == "Bad") and ((S[t + 2] == "Bad") or (S[t + 3] == "Bad"))
        y_streak.append(int(cond))
    y_streak = np.array(y_streak)

    # Features
    panel["log_steps"] = np.log1p(panel["steps"])
    feat_cols = [
        "PBCI","pb_kl_novelty","entropy","switch_rate","unique_acts",
        "abs_drift_min","movements_hr","steps","log_steps",
        "roll7_std_drift","roll7_std_steps","roll7_std_PBCI","roll7_std_mov",
        "roll14_std_drift","roll14_std_steps","roll14_std_PBCI","roll14_std_mov",
        "p_disruption","offset_dev","daylen_event_h"
    ]

    # first differences
    panel["d_drift"] = panel["bedtime_drift_min"].diff()
    panel["d_steps"] = panel["steps"].diff()
    panel["d_PBCI"] = panel["PBCI"].diff()
    feat_cols += ["d_drift","d_steps","d_PBCI"]

    # state history
    state_map = {"Good":2,"Neutral":1,"Bad":0}
    panel["S_num"] = panel["S"].map(state_map)
    panel["S_num_lag1"] = panel["S_num"].shift(1)
    feat_cols += ["S_num","S_num_lag1"]

    X_full = panel[feat_cols].copy()
    X_nb = X_full.iloc[:-1].copy()
    X_st = X_full.iloc[:-3].copy()

    def eval_ts_logit(X, y, n_splits=6):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, solver="lbfgs")),
        ])
        tscv = TimeSeriesSplit(n_splits=n_splits)
        preds = np.full(len(y), np.nan)
        aucs=[]; briers=[]
        for tr, te in tscv.split(X):
            pipe.fit(X.iloc[tr], y[tr])
            p = pipe.predict_proba(X.iloc[te])[:,1]
            preds[te] = p
            if len(np.unique(y[te]))>1:
                aucs.append(float(roc_auc_score(y[te], p)))
            briers.append(float(brier_score_loss(y[te], p)))
        overall_auc = float(roc_auc_score(y[~np.isnan(preds)], preds[~np.isnan(preds)])) if len(np.unique(y))>1 else float("nan")
        return {"overall_auc": overall_auc, "mean_brier": float(np.mean(briers)), "split_auc": aucs, "split_brier": briers}

    ev_nb = eval_ts_logit(X_nb, y_next_bad, n_splits=6)
    ev_st = eval_ts_logit(X_st, y_streak, n_splits=6)

    ew = {
        "next_bad_overall_auc": ev_nb["overall_auc"],
        "next_bad_mean_brier": ev_nb["mean_brier"],
        "next_bad_mean_split_auc": float(np.mean(ev_nb["split_auc"])) if len(ev_nb["split_auc"]) else float("nan"),
        "streak_overall_auc": ev_st["overall_auc"],
        "streak_mean_brier": ev_st["mean_brier"],
        "streak_mean_split_auc": float(np.mean(ev_st["split_auc"])) if len(ev_st["split_auc"]) else float("nan"),
    }

    # calibration curve (fit on all data, quantile bins)
    pipe_cal = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, solver="lbfgs")),
    ])
    pipe_cal.fit(X_nb, y_next_bad)
    preds_cal = pipe_cal.predict_proba(X_nb)[:,1]
    prob_true, prob_pred = calibration_curve(y_next_bad, preds_cal, n_bins=10, strategy="quantile")
    ew["calibration"] = {"prob_pred": prob_pred.tolist(), "prob_true": prob_true.tolist()}

    # Save panel
    panel_out = panel.copy()
    panel_out.to_csv(out["data"] / "panel.csv", index=False)

    # Save tables
    (out["tables"] / "key_counts.json").write_text(
        json.dumps(
            {
                "N_nights": int(len(panel)),
                "regime_counts": panel["regime"].value_counts().to_dict(),
                "baseline_state_n": int(baseline_state_mask.sum()),
                "stability_thresholds": {"p30": p30, "p70": p70},
            },
            indent=2,
        )
    )
    (out["tables"] / "transition_tables.json").write_text(
        json.dumps(
            {
                "Home_like": trans_tables["Home-like"][0].to_dict(),
                "Disruption": trans_tables["Disruption"][0].to_dict(),
            },
            indent=2,
        )
    )
    (out["tables"] / "simpson_panel.json").write_text(
        json.dumps(
            {
                "overall_beta": float(m_over.params.get("log_steps", np.nan)),
                "home_like_beta": float(m_home.params.get("log_steps", np.nan)),
                "disruption_beta": float(m_dis.params.get("log_steps", np.nan)),
            },
            indent=2,
        )
    )
    (out["tables"] / "early_warning.json").write_text(json.dumps(ew, indent=2))

    # Figures (minimal set)
    dates = pd.to_datetime(panel["wake_date_local"])

    fig = plt.figure(figsize=(10, 3))
    plt.plot(dates, panel["p_disruption"], linewidth=1)
    plt.ylim(0, 1.05)
    plt.title("p(Disruption) over time")
    plt.tight_layout()
    fig.savefig(out["fig"] / "p_disruption.png", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    xx = np.linspace(panel["log_steps"].min(), panel["log_steps"].max(), 100)

    axs[0].scatter(panel["log_steps"], panel["movements_hr"], s=10, alpha=0.5)
    axs[0].plot(xx, m_over.params["Intercept"] + m_over.params["log_steps"] * xx)
    axs[0].set_title("Overall")

    sub = panel[panel.regime == "Home-like"]
    axs[1].scatter(sub["log_steps"], sub["movements_hr"], s=10, alpha=0.5)
    axs[1].plot(xx, m_home.params["Intercept"] + m_home.params["log_steps"] * xx)
    axs[1].set_title("Home-like")

    sub = panel[panel.regime == "Disruption"]
    axs[2].scatter(sub["log_steps"], sub["movements_hr"], s=10, alpha=0.5)
    axs[2].plot(xx, m_dis.params["Intercept"] + m_dis.params["log_steps"] * xx)
    axs[2].set_title("Disruption")

    for a in axs:
        a.set_xlabel("log(1+steps)")
        a.grid(True, alpha=0.3)
    axs[0].set_ylabel("Movements per hour")
    fig.suptitle("Simpson panel: movements/hr ~ log(1+steps) by regime", y=1.02)
    fig.tight_layout()
    fig.savefig(out["fig"] / "simpson_panel.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Print key outputs for conference
    print("DONE")
    print("Saved panel:", out["data"] / "panel.csv")
    print("Regime counts:", panel["regime"].value_counts().to_dict())
    print("Baseline_state_n:", int(baseline_state_mask.sum()))
    print("Transitions (Home-like) Bad->Bad:", float(trans_tables["Home-like"][0].loc["Bad", "Bad"]))
    print("Transitions (Disruption) Bad->Bad:", float(trans_tables["Disruption"][0].loc["Bad", "Bad"]))
    print("Simpson betas:", {
        "overall": float(m_over.params.get("log_steps", np.nan)),
        "home_like": float(m_home.params.get("log_steps", np.nan)),
        "disruption": float(m_dis.params.get("log_steps", np.nan)),
    })
    if "mean_auc" in ew:
        print("Early warning mean AUC:", ew["mean_auc"])


if __name__ == "__main__":
    main()
