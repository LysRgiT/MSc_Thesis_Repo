import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import re
from scipy.stats import wilcoxon

from settings_and_conditions import experiment_folder_map, experiment_clean, time_range

"""
Simplified analysis script (Option A)
------------------------------------
Assumes the *extraction* step already wrote an `Area` column into both
TR A C K E D and F I X E D per-frame CSVs. This script:
  • loads tracked/fixed CSVs (expects columns: Track, Frame, Channel, Mean, Area)
  • builds D/A pivots, computes R=A/D
  • computes per-ROI metrics incl. corr(R(t), Area(t)) and area stats
  • summarizes & saves plots/tables (no label stacks / RoiSet merges)

Outputs per experiment (in Analysis_Output/<exp_id>/):
  - per_track_metrics_TRACKED.csv / FIXED.csv (incl. Area_mean_px, Area_cv_%, corr_R_Area)
  - tracked_per_frame_with_area.csv / fixed_per_frame_with_area.csv
  - area_vs_R_correlation_TRACKED.csv / FIXED.csv (across-ROI correlation + linear fit)
  - area_vs_meanR_<exp_id>.png (scatter + fit) and corr_R_vs_Area_hist_<exp_id>.png
  - existing quality-cloud plots and SNR summaries stay as in your pipeline
"""

# === Working directories ===
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
base_dir = os.path.abspath(os.path.join(script_dir, ".."))
input_dir = os.path.join(base_dir, "CSV_Input")
repo_dir_base = os.path.join(base_dir, "Data Repository")

# ---------- Utilities ----------
def _file_safe(s: object) -> str:
    """Make a string safe for filenames on Windows/macOS/Linux."""
    # note the double backslash in the raw string to match a single backslash
    return re.sub(r'[\\/:*?"<>|]+', "_", str(s)).strip(" _")

def _norm_track_str(x: object) -> str:
    s = str(x).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    if s.endswith(".0"):
        s = s[:-2]
    return s
# ---------- SNR helpers (unchanged) ----------
def _get_method_outfolder(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, method_hint):
    return os.path.join(
        repo_dir_base,
        experiment_folder_map[experiment_clean],
        "Plots_And_NormalizedData",
        f"plots_{method_hint}_Results_ {experiment_id}.czi"
    )

def find_pertrack_snr_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, method_hint):
    folder = _get_method_outfolder(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, method_hint)
    if not os.path.isdir(folder):
        return None
    picks = []
    for fn in os.listdir(folder):
        low = fn.lower()
        if low.endswith(".csv") and any(k in low for k in ["pertrack_snr", "snr_per_track", "snr_tracks"]):
            picks.append(os.path.join(folder, fn))
    return picks[0] if picks else None

def load_pertrack_snr_csv(path, prefer="FRET"):
    if path is None or not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    idcol = None
    for c in df.columns:
        if c.strip().lower() in ("track","roi","unit"):
            idcol = c; break
    if idcol is None:
        return None
    df = df.rename(columns={idcol:"Track"})
    df["Track"] = df["Track"].map(_norm_track_str)
    if prefer.upper()=="FRET":
        candidates = ["FRET_SNR_median_dB","SNR_FRET_dB","FRET_SNR_dB","FRET_dB","FRET_SNR","SNR_dB"]
    else:
        candidates = ["CFP_SNR_median_dB","SNR_CFP_dB","CFP_SNR_dB","CFP_dB","CFP_SNR","SNR_dB"]
    snr_col = next((c for c in candidates if c in df.columns), None)
    if snr_col is None:
        for c in df.columns:
            cl = c.lower()
            if "snr" in cl and "db" in cl:
                snr_col = c; break
    if snr_col is None:
        return None
    out = df[["Track", snr_col]].copy()
    out = out.rename(columns={snr_col: "SNR_dB"})
    out["SNR_dB"] = pd.to_numeric(out["SNR_dB"], errors="coerce")
    return out


def load_pertrack_snr_both(path):
    if path is None or not os.path.isfile(path):
        return None

    def _try_read(header_opt=None):
        try:
            return pd.read_csv(path, header=header_opt)
        except Exception:
            return None

    df = _try_read(0)
    idcol = None
    if df is not None:
        for c in df.columns:
            if str(c).strip().lower() in ("track", "roi", "unit"):
                idcol = c; break

    if idcol is None:
        df = _try_read(None)
        if df is None or df.shape[1] < 2:
            return None
        cols = ["Track", "col1", "col2", "col3", "col4"][:df.shape[1]]
        df.columns = cols
        out = pd.DataFrame({"Track": df["Track"].map(_norm_track_str)})
        out["SNR_FRET_dB"] = pd.to_numeric(df["col1"], errors="coerce")
        out["SNR_CFP_dB"]  = np.nan
        return out

    df = df.rename(columns={idcol: "Track"})
    df["Track"] = df["Track"].map(_norm_track_str)
    low2orig = {str(c).strip().lower(): c for c in df.columns}

    def find_col(synonyms, must_contain=("snr", "db"), prefer=("median",)):
        pats = []
        for syn in synonyms:
            pats += [
                f"{syn}_snr_median_db",
                f"snr_{syn}_median_db",
                f"snr_{syn}_db",
                f"{syn}_snr_db",
                f"{syn}_snr",
                f"{syn}_median_db",
                f"{syn}_median",
                f"imagesnr_{syn}_median_db",
                f"median_{syn}_snr_db",
            ]
        for p in pats:
            if p in low2orig:
                return low2orig[p]
        cands = []
        for low, orig in low2orig.items():
            if all(tok in low for tok in must_contain) and any(syn in low for syn in synonyms):
                cands.append(orig)
        if not cands:
            return None
        cands.sort(key=lambda name: sum(p in str(name).lower() for p in prefer), reverse=True)
        return cands[0]

    donor_syns    = ["cfp", "donor", "d", "_d_", " d ", "d_", "_d"]
    acceptor_syns = ["fret", "yfp", "acceptor", "a", "_a_", " a ", "a_", "_a"]

    cfp_col  = find_col(donor_syns)
    fret_col = find_col(acceptor_syns)

    out = pd.DataFrame({"Track": df["Track"]})
    out["SNR_FRET_dB"] = pd.to_numeric(df[fret_col], errors="coerce") if fret_col else np.nan
    out["SNR_CFP_dB"]  = pd.to_numeric(df[cfp_col],  errors="coerce") if cfp_col  else np.nan
    return out

# ---------- Per-frame SNR (median timecourses) loaders ----------
def find_snr_median_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, method_hint):
    root = os.path.join(
        repo_dir_base,
        experiment_folder_map[experiment_clean],
        "Plots_And_NormalizedData",
        f"plots_{method_hint}_Results_ {experiment_id}.czi"
    )
    if not os.path.isdir(root):
        return None
    for fn in os.listdir(root):
        if fn.endswith("_SNR_per_frame_median.csv"):
            return os.path.join(root, fn)
    for fn in os.listdir(root):
        low = fn.lower()
        if low.endswith(".csv") and ("snr" in low or "imagesnr" in low):
            return os.path.join(root, fn)
    return None


def load_snr_median_csv(path):
    if path is None or not os.path.isfile(path):
        return None

    def _read_csv(header_opt):
        try:
            return pd.read_csv(path, header=header_opt)
        except Exception:
            return None

    df = _read_csv(0)
    low2orig = {str(c).strip().lower(): c for c in df.columns} if df is not None else {}

    def pick_time_col():
        for name in ("time_min", "time [min]", "time", "t_min", "minutes"):
            if name in low2orig:
                return low2orig[name]
        return None

    def find_med_col(channel_syns):
        if not low2orig:
            return None
        patterns = []
        for ch in channel_syns:
            patterns += [
                f"{ch}_snr_median_db",
                f"snr_{ch}_median_db",
                f"{ch}_median_db",
                f"{ch}_snr_db",
                f"imagesnr_{ch}_median_db",
                f"{ch}_median",
                f"median_{ch}_snr_db",
                f"snr_{ch}",
                f"{ch}_snr",
            ]
        for p in patterns:
            if p in low2orig:
                return low2orig[p]
        cands = []
        for low, orig in low2orig.items():
            if ("median" in low or "snr" in low or "imagesnr" in low) and any(ch in low for ch in channel_syns):
                cands.append(orig)
        if not cands:
            return None
        cands.sort(key=lambda name: ("median" in str(name).lower()), reverse=True)
        return cands[0]

    out = {"path": path}
    if df is not None:
        tcol = pick_time_col()
        out["time_min"] = pd.to_numeric(df[tcol], errors="coerce").to_numpy() if tcol else np.arange(len(df), dtype=float)
        c_m = find_med_col(["cfp", "donor", "d"])
        f_m = find_med_col(["fret", "yfp", "acceptor", "a"])
        if c_m is not None:
            out["CFP_med"] = pd.to_numeric(df[c_m], errors="coerce").to_numpy()
        if f_m is not None:
            out["FRET_med"] = pd.to_numeric(df[f_m], errors="coerce").to_numpy()
        if ("CFP_med" in out) or ("FRET_med" in out):
            return out

    df = _read_csv(None)
    if df is None or df.empty:
        return None
    ncol = df.shape[1]
    out["time_min"] = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
    if ncol >= 3:
        out["CFP_med"]  = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
        out["FRET_med"] = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy()
    elif ncol == 2:
        out["CFP_med"] = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
    else:
        return None
    return out


def _series_summary(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    n = int(finite.sum())
    n_nan = int((~finite).sum())
    if n == 0:
        return {"median": np.nan, "mean": np.nan, "std": np.nan, "IQR": np.nan, "n": 0.0, "n_nan": float(n_nan)}
    x = x[finite]
    iqr = np.nanpercentile(x, 75) - np.nanpercentile(x, 25)
    return {
        "median": float(np.nanmedian(x)),
        "mean":   float(np.nanmean(x)),
        "std":    float(np.nanstd(x, ddof=1)) if n > 1 else np.nan,
        "IQR":    float(iqr),
        "n":      float(n),
        "n_nan":  float(n_nan),
    }


def snr_summary_from_perframe(snr_dict: dict) -> pd.DataFrame:
    if snr_dict is None:
        return pd.DataFrame(columns=["median","mean","std","IQR","n","n_nan"])
    rows = {}
    if "CFP_med" in snr_dict:
        rows["SNR_CFP_dB"]  = _series_summary(snr_dict["CFP_med"])
    if "FRET_med" in snr_dict:
        rows["SNR_FRET_dB"] = _series_summary(snr_dict["FRET_med"])
    if not rows:
        return pd.DataFrame(columns=["median","mean","std","IQR","n","n_nan"])
    return pd.DataFrame(rows).T[["median","mean","std","IQR","n","n_nan"]]

# ---------- Keep/reject filter ----------
def load_keep_set(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    keep = {_norm_track_str(k) for k, v in d.items() if str(v).strip().lower() == "kept"}
    print(f"[keep-set] loaded {len(keep)} kept IDs from {os.path.basename(json_path)}")
    return keep


def apply_track_filter(piv: pd.DataFrame, keep_set: set | None) -> pd.DataFrame:
    if not keep_set:
        return piv
    tr_norm = piv["Track"].map(_norm_track_str)
    mask = tr_norm.isin(keep_set)
    kept = piv[mask].copy()
    print(f"[filter] tracks before={piv['Track'].nunique()} after={kept['Track'].nunique()} (rows kept={len(kept)})")
    if kept.empty:
        print("[filter] WARNING: no tracks matched keep-set. Check JSON keys vs Track values.")
    return kept

# ---------- Core data transforms ----------
def load_pivot(csv_path: str, time_range=time_range) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.rename(columns=lambda c: str(c).strip())
    # enforce numeric types
    df["Mean"]  = pd.to_numeric(df.get("Mean"),  errors="coerce")
    df["Frame"] = pd.to_numeric(df.get("Frame"), errors="coerce")
    if "Area" in df.columns:
        df["Area"] = pd.to_numeric(df.get("Area"), errors="coerce")
    df = df.dropna(subset=["Mean", "Frame", "Track", "Channel"])

    chan_map = {"CFP": "D", "FRET": "A", "YFP": "A"}
    df["CAlias"] = df["Channel"].map(chan_map)
    df = df[df["CAlias"].notna()]

    # Pivot D/A intensities per Track/Frame
    piv = (
        df.pivot_table(index=["Track", "Frame"], columns="CAlias",
                       values="Mean", aggfunc="mean")
          .reset_index()
    )
    piv = piv.dropna(subset=["D", "A"]).copy()

    # Merge per-frame Area (mean across channels, just in case it was duplicated)
    if "Area" in df.columns:
        area_df = df.groupby(["Track","Frame"], as_index=False)["Area"].mean()
        piv = piv.merge(area_df, on=["Track","Frame"], how="left")

    # Derived metrics
    piv["S"] = piv["D"] + piv["A"]
    piv["R"] = piv["A"] / piv["D"]
    piv = piv.replace([np.inf, -np.inf], np.nan).dropna(subset=["R"]).copy()

    # time window
    tmin, tmax = time_range
    piv = piv[(piv["Frame"] >= tmin) & (piv["Frame"] <= tmax)]

    piv = piv.sort_values(["Track", "Frame"]).reset_index(drop=True)
    return piv


def linear_detrend(x,y):
    if len(x)<2: return np.zeros_like(y),0,0
    m,b = np.polyfit(x,y,1)
    return y-(m*x+b),m,b


def safe_corr(a,b):
    if len(a)<2: return np.nan
    if np.allclose(a,a[0]) or np.allclose(b,b[0]): return np.nan
    return np.corrcoef(a,b)[0,1]

# ---------- Per-ROI metrics (now includes area stats/correlation) ----------
def per_track_metrics(piv: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    has_area = "Area" in piv.columns
    for tr,g in piv.groupby("Track"):
        t = g["Frame"].to_numpy(); D=g["D"].to_numpy(); A=g["A"].to_numpy()
        S=g["S"].to_numpy(); R=g["R"].to_numpy()
        residS,_,_ = linear_detrend(t,S)
        residR,mR,_= linear_detrend(t,R)
        meanS,meanR = np.mean(S), np.mean(R)
        S_resid = np.std(residS,ddof=1)/meanS*100 if meanS>0 else np.nan
        R_resid = np.std(residR,ddof=1)/meanR*100 if meanR>0 else np.nan
        slopeR  = (mR/meanR)*100*100 if meanR>0 else np.nan
        dR = np.diff(R)
        madR = np.median(np.abs(dR))/meanR*100 if meanR>0 and len(dR)>0 else np.nan

        area_mean = area_cv = corr_RA = np.nan
        if has_area:
            Area = pd.to_numeric(g["Area"], errors="coerce").to_numpy()
            if np.isfinite(Area).any():
                area_mean = float(np.nanmean(Area))
                area_cv   = float(np.nanstd(Area, ddof=1)/area_mean*100) if area_mean>0 else np.nan
                corr_RA   = safe_corr(R, Area)

        rows.append({
            "Track":tr,
            "S_resid_%":S_resid,
            "R_resid_%":R_resid,
            "ΔR_MAD%":madR,
            "ratio_slope_%_per_100f":slopeR,
            "corr_R_D":safe_corr(R,D),
            # new fields (NaN for fixed ROIs with constant area time series)
            "R_mean": meanR,
            "Area_mean_px": area_mean,
            "Area_cv_%": area_cv,
            "corr_R_Area": corr_RA,
        })
    return pd.DataFrame(rows)

# ---------- Summaries ----------
def summarize_all(metrics_df: pd.DataFrame) -> pd.DataFrame:
    cols_to_exclude = [c for c in metrics_df.columns if str(c).startswith("SNR_")]
    X = metrics_df.drop(columns=cols_to_exclude, errors="ignore").select_dtypes(include=[np.number]).copy()
    def iqr(a):
        return np.nanpercentile(a, 75) - np.nanpercentile(a, 25)
    summary = pd.DataFrame({
        "median": X.median(skipna=True),
        "mean":   X.mean(skipna=True),
        "std":    X.std(ddof=1, skipna=True),
        "IQR":    X.apply(iqr, axis=0),
        "n":      X.apply(lambda s: s.notna().sum(), axis=0),
        "n_nan":  X.apply(lambda s: s.isna().sum(), axis=0),
    })
    return summary[["median","mean","std","IQR","n","n_nan"]]


def _df_summary_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    finite = s[np.isfinite(s)]
    if finite.empty:
        return pd.Series({"median":np.nan,"mean":np.nan,"std":np.nan,"IQR":np.nan,"n":0.0,"n_nan":float(len(s))})
    iqr = np.nanpercentile(finite, 75) - np.nanpercentile(finite, 25)
    return pd.Series({
        "median": float(np.nanmedian(finite)),
        "mean":   float(np.nanmean(finite)),
        "std":    float(np.nanstd(finite, ddof=1)) if len(finite)>1 else np.nan,
        "IQR":    float(iqr),
        "n":      float(len(finite)),
        "n_nan":  float(s.size - finite.size),
    })


def summarize_pertrack_snr_df(pertrack_df: pd.DataFrame, label_prefix="SNR_perTrack"):
    if pertrack_df is None or pertrack_df.empty:
        return pd.DataFrame(columns=["median","mean","std","IQR","n","n_nan"])
    rows = {}
    if "SNR_FRET_dB" in pertrack_df.columns:
        rows[f"{label_prefix}_FRET_dB"] = _df_summary_series(pertrack_df["SNR_FRET_dB"])
    if "SNR_CFP_dB" in pertrack_df.columns:
        rows[f"{label_prefix}_CFP_dB"]  = _df_summary_series(pertrack_df["SNR_CFP_dB"])
    if not rows:
        return pd.DataFrame(columns=["median","mean","std","IQR","n","n_nan"])
    return pd.DataFrame(rows).T[["median","mean","std","IQR","n","n_nan"]]

# Area vs R correlation

def _smooth_series(y: np.ndarray, win: int) -> np.ndarray:
    if win is None or win <= 1:
        return np.asarray(y, dtype=float)
    s = pd.Series(np.asarray(y, dtype=float))
    return s.rolling(int(win), center=True, min_periods=1).median().to_numpy()

def area_vs_R_correlation(met_df: pd.DataFrame) -> pd.DataFrame:
    X = met_df[["Area_mean_px","R_mean"]].dropna()
    out = {"n": len(X)}
    if len(X) >= 3:
        out["pearson_r"] = float(np.corrcoef(X["Area_mean_px"], X["R_mean"])[0,1])
        ranks_area = X["Area_mean_px"].rank()
        ranks_R    = X["R_mean"].rank()
        out["spearman_rho"] = float(np.corrcoef(ranks_area, ranks_R)[0,1])
        m,b = np.polyfit(X["Area_mean_px"], X["R_mean"], 1)
        out["slope_R_per_px"] = float(m)
        out["intercept"] = float(b)
    else:
        out |= {"pearson_r": np.nan, "spearman_rho": np.nan, "slope_R_per_px": np.nan, "intercept": np.nan}
    return pd.DataFrame([out])[ ["n","pearson_r","spearman_rho","slope_R_per_px","intercept"] ]


def plot_area_vs_R_scatter(met_tr, met_fx, exp_id, output_dir):
    plt.figure(figsize=(8,6))
    def _one(met, label, color, ls):
        df = met[["Area_mean_px","R_mean"]].dropna()
        if df.empty:
            return
        plt.scatter(df["Area_mean_px"], df["R_mean"], alpha=0.7, edgecolor="k", linewidth=0.4, label=label, c=color)
        if len(df) >= 3:
            m,b = np.polyfit(df["Area_mean_px"], df["R_mean"], 1)
            xs = np.linspace(df["Area_mean_px"].min(), df["Area_mean_px"].max(), 100)
            plt.plot(xs, m*xs + b, ls=ls, c=color, alpha=0.9, label=f"{label} fit")
    _one(met_tr, "TRACKED", "midnightblue", "--")
    _one(met_fx, "FIXED",   "orangered",     "-")

    plt.xlabel("ROI area (pixels)")
    plt.ylabel("Mean ratio R = A/D")
    plt.title(f"ROI area vs mean R — {exp_id}")
    plt.grid(True, ls=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roi_area_vs_meanR.svg"), format='svg')
    plt.close()


def plot_area_vs_R_timecorr(per_track_df: pd.DataFrame, exp_id: str, outdir: str):
    # Histogram across tracks of corr(R, Area)
    x = per_track_df["corr_R_Area"].dropna().to_numpy()
    if x.size:
        plt.figure(figsize=(7,4))
        plt.hist(x, bins=20, alpha=0.85)
        plt.xlabel("corr(R(t), Area(t)) per ROI"); plt.ylabel("Count")
        plt.title(f"Temporal correlation of ROI size with R — {exp_id}")
        plt.grid(True, ls=":", alpha=0.5); plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"corr_R_vs_Area_hist_{exp_id}.svg"), format='svg')
        plt.close()

# ---------- Quality cloud plot (unchanged) ----------
def plot_quality_cloud_corr_x_snr_size(met_tr, met_fx, snr_tr, snr_fx, exp_id, output_dir,
                                       x_corr="corr_R_D", y_metric="ΔR_MAD%", snr_label="FRET"):
    def _prep(met, snr):
        df = met.copy()
        df["Track"] = df["Track"].map(_norm_track_str)
        if snr is not None:
            df = df.merge(snr, on="Track", how="left")
        else:
            df["SNR_dB"] = np.nan
        snr_vals = pd.to_numeric(df["SNR_dB"], errors="coerce")
        snr_lin = 10.0 ** (snr_vals / 10.0)
        rng = snr_lin.max() - snr_lin.min()
        norm = (snr_lin - snr_lin.min()) / (rng if rng > 0 else 1.0)
        area_min, area_max = 30.0, 500.0
        df["size"] = area_min + norm * (area_max - area_min)
        return df

    tr = _prep(met_tr, snr_tr)
    fx = _prep(met_fx, snr_fx)
    plt.figure(figsize=(8, 6))
    plt.scatter(tr[x_corr], tr[y_metric], s=tr["size"], c="midnightblue", alpha=0.7, edgecolor="k", linewidth=0.4, marker="o", label="TRACKED")
    plt.scatter(fx[x_corr], fx[y_metric], s=fx["size"], c="orangered",     alpha=0.7, edgecolor="k", linewidth=0.4, marker="o", label="FIXED")
    plt.axvline(0, color="gray", ls="--", lw=0.8)
    plt.xlabel(x_corr)
    plt.ylabel(f"{y_metric} (frame-to-frame noise)" if "MAD" in y_metric else y_metric)
    plt.title(f"ROI Quality Cloud — {exp_id}\nX: {x_corr}, Y: {y_metric}, size={snr_label} SNR (dB)")
    plt.grid(True, ls=":", alpha=0.5)
    plt.legend(title="Method")
    plt.tight_layout()
    fname = f"quality_cloud_corrX_{x_corr}_vs_{y_metric.replace('%','pct').replace('Δ','d')}_sizeSNR{snr_label}.svg"
    plt.savefig(os.path.join(output_dir, fname), format="svg")
    plt.close()

# ---------- Batch summary across experiments ----------

def summarize_batch_corr_RArea(analysis_root: str | None = None,
                                save_dir: str | None = None,
                                methods=("TRACKED", "FIXED"),
                                agg: str = "mean",
                                value_col: str = "corr_R_Area",
                                min_valid: int = 1,
                                plot: bool = True) -> pd.DataFrame:
    """
    Collect per-experiment *average* correlation between R and Area (computed per track),
    across many experiments, and draw a boxplot to compare variability between methods.

    Parameters
    ----------
    analysis_root : str or None
        Folder that contains one subfolder per experiment (each with per_track_metrics_*.csv).
        Defaults to  <repo_dir_base>/<experiment_folder_map[experiment_clean]>/Analysis_Output
    save_dir : str or None
        Where to save the aggregated CSV and boxplot. Defaults to analysis_root.
    methods : tuple[str]
        Which method CSVs to look for (e.g. ("TRACKED","FIXED")).
    agg : {"mean", "median"}
        How to aggregate per-experiment correlations across tracks.
    value_col : str
        Column to summarize from per_track_metrics_*.csv. Default: "corr_R_Area".
    min_valid : int
        Minimum number of valid tracks required to compute an aggregate for an experiment.
    plot : bool
        If True, writes a boxplot PNG comparing per-experiment aggregates per method.

    Returns
    -------
    pd.DataFrame with columns: [experiment_id, method, agg, value, n_tracks, n_valid, frac_valid]
    and saves a CSV:  batch_<value_col>_<agg>_per_experiment.csv
    and a plot:       batch_<value_col>_<agg>_boxplot.png
    """
    if analysis_root is None:
        analysis_root = os.path.join(
            repo_dir_base, experiment_folder_map[experiment_clean], "Analysis_Output"
        )
    if save_dir is None:
        save_dir = analysis_root
    os.makedirs(save_dir, exist_ok=True)

    rows = []
    # iterate experiment folders
    for exp_id in sorted(os.listdir(analysis_root)):
        exp_dir = os.path.join(analysis_root, exp_id)
        if not os.path.isdir(exp_dir):
            continue
        for method in methods:
            csv_path = os.path.join(exp_dir, f"per_track_metrics_{method}.csv")
            if not os.path.isfile(csv_path):
                continue
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue
            if value_col not in df.columns:
                continue
            vals = pd.to_numeric(df[value_col], errors="coerce")
            n_tracks = int(len(vals))
            valid = vals.dropna()
            n_valid = int(len(valid))
            if n_valid < min_valid:
                agg_val = np.nan
            else:
                agg_val = float(valid.mean()) if agg == "mean" else float(valid.median())
            rows.append({
                "experiment_id": exp_id,
                "method": method,
                "agg": agg,
                "value": agg_val,
                "n_tracks": n_tracks,
                "n_valid": n_valid,
                "frac_valid": (n_valid / n_tracks) if n_tracks else np.nan,
            })

    out = pd.DataFrame(rows)
    out_csv = os.path.join(save_dir, f"batch_{value_col}_{agg}_per_experiment.csv")
    out.to_csv(out_csv, index=False)

    # Plot: one box per method with per-experiment aggregates
    if plot and not out.empty and out["value"].notna().any():
        data = []
        labels = []
        for m in methods:
            vals = out.loc[(out["method"] == m) & (out["value"].notna()), "value"].to_numpy()
            if vals.size:
                data.append(vals)
                labels.append(m)
        if data:
            plt.figure(figsize=(6,6))
            plt.boxplot(data, tick_labels=labels, showfliers=True)
            # jittered points per experiment for transparency
            for i, vals in enumerate(data, start=1):
                xs = np.random.normal(loc=i, scale=0.04, size=len(vals))
                plt.scatter(xs, vals, alpha=0.7, edgecolor="k", linewidth=0.3)
            plt.ylabel(f"{value_col} {agg} across tracks (per experiment)")
            plt.title("Per-experiment average correlation: R vs Area")
            plt.grid(True, ls=":", alpha=0.4)
            plt.tight_layout()
            fig_path = os.path.join(save_dir, f"batch_{value_col}_{agg}_boxplot.svg")
            plt.savefig(fig_path, format="svg")
            plt.close()

    return out

# ---------- Batch summary for quality clouds ("fogs") ----------
def summarize_batch_quality_fog(analysis_root: str | None = None,
                                save_dir: str | None = None,
                                methods=("TRACKED", "FIXED"),
                                y_metrics=("ΔR_MAD%", "R_resid_%"),
                                x_corr: str = "corr_R_D",
                                snr_col: str = "SNR_FRET_dB",
                                agg: str = "median",
                                min_valid: int = 3,
                                make_boxplots: bool = True,
                                make_scatter: bool = True) -> pd.DataFrame:
    """
    Aggregate per-experiment *quality cloud* stats (e.g., ΔR_MAD%, R_resid_% and corr_R_D)
    and produce summary figures across experiments, similar to the corr(R,Area) batch plot.

    - For each experiment & method, compute an aggregate (median/mean) across tracks for each y_metric and x_corr.
    - Save a long CSV with one row per (experiment, method, metric).
    - Create per-metric boxplots (methods on x-axis).
    - Optionally create a per-metric scatter: agg(x_corr) vs agg(y_metric), sized by agg SNR (if available).

    Added:
    - Paired Wilcoxon signed-rank tests across experiments comparing methods on:
      * each y_metric (from out_long rows),
      * x_corr (using unique per-experiment aggregates),
      * snr_col (using unique per-experiment aggregates, if available).
    - Saves a stats CSV with n, medians/means, delta CI, Wilcoxon statistic, p_raw, and Holm-adjusted p.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon

    if analysis_root is None:
        analysis_root = os.path.join(
            repo_dir_base, experiment_folder_map[experiment_clean], "Analysis_Output"
        )
    if save_dir is None:
        save_dir = analysis_root
    os.makedirs(save_dir, exist_ok=True)

    def _agg_series(s: pd.Series) -> float:
        v = pd.to_numeric(s, errors="coerce").dropna()
        if len(v) < min_valid:
            return np.nan
        return float(v.mean()) if agg == "mean" else float(v.median())

    def _metric_fname(m: str) -> str:
        return _file_safe(m.replace("%", "pct").replace("Δ", "d").replace("/", "_"))

    # -----------------------
    # Build long per-experiment table
    # -----------------------
    rows_long = []
    for exp_id in sorted(os.listdir(analysis_root)):
        exp_dir = os.path.join(analysis_root, exp_id)
        if not os.path.isdir(exp_dir):
            continue
        for method in methods:
            csv_path = os.path.join(exp_dir, f"per_track_metrics_{method}.csv")
            if not os.path.isfile(csv_path):
                continue
            try:
                df = pd.read_csv(csv_path)
            except Exception:
                continue

            # aggregates
            x_val = _agg_series(df[x_corr]) if x_corr in df.columns else np.nan
            snr_val = _agg_series(df[snr_col]) if snr_col in df.columns else np.nan

            for m in y_metrics:
                if m not in df.columns:
                    continue
                y_val = _agg_series(df[m])
                rows_long.append({
                    "experiment_id": exp_id,
                    "method": method,
                    "metric": m,
                    "agg": agg,
                    "y_value": y_val,
                    "x_corr_value": x_val,
                    "snr_value": snr_val,
                    "n_tracks": int(len(df)),
                })

    out_long = pd.DataFrame(rows_long)
    out_csv = os.path.join(save_dir, f"batch_qualityfog_{agg}_per_experiment.csv")
    out_long.to_csv(out_csv, index=False)

    # -----------------------
    # Paired Wilcoxon across experiments (TRACKED vs FIXED) on aggregates
    # -----------------------
    def _holm_adjust(pvals):
        pvals = np.asarray(pvals, dtype=float)
        m = len(pvals)
        if m == 0:
            return np.array([])
        order = np.argsort(pvals)
        adj = np.empty(m, dtype=float)
        for i, idx in enumerate(order):
            adj[idx] = min(1.0, (m - i) * pvals[idx])
        for i in range(m - 2, -1, -1):
            adj[order[i]] = max(adj[order[i]], adj[order[i + 1]])
        return adj

    def _bootstrap_ci(x, n_iterations=10000, statistic=np.median, ci=95, rs=None):
        rng = np.random.default_rng(rs)
        x = np.asarray(x)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return float("nan"), (float("nan"), float("nan"))
        n = x.size
        stats = np.empty(n_iterations, dtype=float)
        for i in range(n_iterations):
            sample = x[rng.integers(0, n, size=n)]
            stats[i] = statistic(sample)
        lo = np.percentile(stats, (100 - ci) / 2.0)
        hi = np.percentile(stats, 100 - (100 - ci) / 2.0)
        return float(np.mean(stats)), (float(lo), float(hi))

    stats_rows = []
    # collect targets: each y_metric, plus x_corr and snr_col (if present anywhere)
    metrics_for_tests = list(y_metrics)

    # For x_corr & snr_col, we will pull unique per (experiment, method) values from out_long
    # (since every row for an experiment/method repeats the same x_corr_value/snr_value).
    has_xcorr = out_long["x_corr_value"].notna().any() if not out_long.empty else False
    has_snr = out_long["snr_value"].notna().any() if not out_long.empty else False

    if has_xcorr:
        metrics_for_tests.append(x_corr)
    if has_snr and snr_col not in metrics_for_tests:
        metrics_for_tests.append(snr_col)

    # Build a helper accessor to get per-experiment aggregates for a requested metric name
    def _get_per_experiment_series(metric_name: str) -> pd.DataFrame:
        # Returns a DataFrame with columns: experiment_id, method, value
        if metric_name in y_metrics:
            sub = out_long[out_long["metric"] == metric_name][["experiment_id", "method", "y_value"]].dropna()
            return sub.rename(columns={"y_value": "value"})
        elif metric_name == x_corr and has_xcorr:
            sub = out_long[["experiment_id", "method", "x_corr_value"]].dropna().drop_duplicates(
                subset=["experiment_id", "method"]
            )
            return sub.rename(columns={"x_corr_value": "value"})
        elif metric_name == snr_col and has_snr:
            sub = out_long[["experiment_id", "method", "snr_value"]].dropna().drop_duplicates(
                subset=["experiment_id", "method"]
            )
            return sub.rename(columns={"snr_value": "value"})
        else:
            return pd.DataFrame(columns=["experiment_id", "method", "value"])

    # Run tests per metric
    raw_pvals = []
    per_metric_records = []
    for m in metrics_for_tests:
        dat = _get_per_experiment_series(m)
        if dat.empty:
            per_metric_records.append({
                "metric": m,
                "method_A": methods[0],
                "method_B": methods[1],
                "n_pairs": 0,
                "n_effective": 0,
                "median_A": np.nan,
                "median_B": np.nan,
                "mean_A": np.nan,
                "mean_B": np.nan,
                "median_delta_A_minus_B": np.nan,
                "CI95_low": np.nan,
                "CI95_high": np.nan,
                "wilcoxon_statistic": np.nan,
                "p_raw": np.nan,
            })
            raw_pvals.append(1.0)
            continue

        wide = dat.pivot(index="experiment_id", columns="method", values="value")
        # keep only experiments with both methods
        keep_cols = [c for c in methods if c in wide.columns]
        if len(keep_cols) < 2:
            per_metric_records.append({
                "metric": m,
                "method_A": methods[0],
                "method_B": methods[1],
                "n_pairs": 0,
                "n_effective": 0,
                "median_A": np.nan,
                "median_B": np.nan,
                "mean_A": np.nan,
                "mean_B": np.nan,
                "median_delta_A_minus_B": np.nan,
                "CI95_low": np.nan,
                "CI95_high": np.nan,
                "wilcoxon_statistic": np.nan,
                "p_raw": np.nan,
            })
            raw_pvals.append(1.0)
            continue

        wide = wide.loc[:, methods].dropna(how="any")
        n_pairs = len(wide)
        if n_pairs == 0:
            per_metric_records.append({
                "metric": m,
                "method_A": methods[0],
                "method_B": methods[1],
                "n_pairs": 0,
                "n_effective": 0,
                "median_A": np.nan,
                "median_B": np.nan,
                "mean_A": np.nan,
                "mean_B": np.nan,
                "median_delta_A_minus_B": np.nan,
                "CI95_low": np.nan,
                "CI95_high": np.nan,
                "wilcoxon_statistic": np.nan,
                "p_raw": np.nan,
            })
            raw_pvals.append(1.0)
            continue

        A = wide[methods[0]].to_numpy()
        B = wide[methods[1]].to_numpy()
        delta = A - B
        d_nz = delta[delta != 0]
        n_eff = int(d_nz.size)

        # Wilcoxon paired test
        try:
            res = wilcoxon(A, B, zero_method="wilcox", alternative="two-sided", method="auto")
            p_raw = float(res.pvalue)
            w_stat = float(res.statistic) if hasattr(res, "statistic") else np.nan
        except ValueError:
            p_raw = 1.0
            w_stat = np.nan

        # Bootstrap CI on median delta
        _, (ci_lo, ci_hi) = _bootstrap_ci(delta, n_iterations=10000, statistic=np.median, ci=95, rs=None)

        per_metric_records.append({
            "metric": m,
            "method_A": methods[0],
            "method_B": methods[1],
            "n_pairs": int(n_pairs),
            "n_effective": n_eff,
            "median_A": float(np.nanmedian(A)),
            "median_B": float(np.nanmedian(B)),
            "mean_A": float(np.nanmean(A)),
            "mean_B": float(np.nanmean(B)),
            "median_delta_A_minus_B": float(np.nanmedian(delta)),
            "CI95_low": float(ci_lo),
            "CI95_high": float(ci_hi),
            "wilcoxon_statistic": w_stat,
            "p_raw": p_raw,
        })
        raw_pvals.append(p_raw if np.isfinite(p_raw) else 1.0)

    # Holm adjustment across all tested metrics
    p_adj = _holm_adjust(raw_pvals)
    for rec, pa in zip(per_metric_records, p_adj):
        rec["p_holm"] = float(pa)

    stats_df = pd.DataFrame(per_metric_records)
    stats_csv = os.path.join(save_dir, f"batch_qualityfog_stats_{agg}.csv")
    stats_df.to_csv(stats_csv, index=False)

    # -----------------------
    # Plot
    # -----------------------
    if make_boxplots and not out_long.empty and out_long["y_value"].notna().any():
        for m in y_metrics:
            sub = out_long[(out_long["metric"] == m) &
                           out_long[["y_value", "x_corr_value"]].notna().all(axis=1)]
            if sub.empty:
                continue

            data, labels = [], []
            for meth in methods:
                vals = sub.loc[sub["method"] == meth, "y_value"].dropna().to_numpy()
                if vals.size:
                    data.append(vals)
                    labels.append(meth)
            if not data:
                continue

            plt.figure(figsize=(6, 6))
            plt.boxplot(data, tick_labels=labels, showfliers=True)

            # jitter each experiment’s aggregate
            for i, meth in enumerate(methods, start=1):
                vals = sub.loc[(sub["method"] == meth) & sub["y_value"].notna(), "y_value"]
                if vals.empty:
                    continue
                xs = np.random.normal(loc=i, scale=0.04, size=len(vals))
                plt.scatter(xs, vals, alpha=0.6, edgecolor="k", linewidth=0.3, zorder=3)

            plt.ylabel(f"{m} {agg} across tracks (per experiment)")
            plt.title("Per-experiment quality (aggregates)")
            plt.grid(True, ls=":", alpha=0.4)
            plt.tight_layout()
            fig_path = os.path.join(save_dir, f"batch_qualityfog_box_{_metric_fname(m)}_{agg}.svg")
            plt.savefig(fig_path, format="svg")
            plt.close()

    if make_scatter and not out_long.empty and out_long[["y_value", "x_corr_value"]].notna().any().any():
        colors = {"TRACKED": "midnightblue", "FIXED": "orangered"}
        for m in y_metrics:
            sub = out_long[(out_long["metric"] == m) &
                           out_long[["y_value", "x_corr_value"]].notna().all(axis=1)]
            if sub.empty:
                continue

            # bubble sizes from SNR
            snr = pd.to_numeric(sub["snr_value"], errors="coerce")
            if snr.notna().any():
                snr_lin = 10.0 ** (snr / 10.0)
                lo, hi = snr_lin.min(), snr_lin.max()
                rng = hi - lo
                sizes = 30.0 + (snr_lin - lo) / (rng if rng > 0 else 1.0) * (500.0 - 30.0)
            else:
                sizes = pd.Series(120.0, index=sub.index)

            plt.figure(figsize=(7, 6))

            # connect TRACKED and FIXED for each experiment (draw first, under points)
            for exp_id, grp in sub.groupby("experiment_id"):
                meths = set(grp["method"])
                if {"TRACKED", "FIXED"}.issubset(meths):
                    t = grp[grp["method"] == "TRACKED"].iloc[0]
                    f = grp[grp["method"] == "FIXED"].iloc[0]
                    plt.plot([t["x_corr_value"], f["x_corr_value"]],
                             [t["y_value"], f["y_value"]],
                             color="0.5", alpha=0.9, lw=1.0, zorder=1)

            # points per method (on top)
            for meth in methods:
                ss = sub[sub["method"] == meth]
                if ss.empty:
                    continue
                plt.scatter(ss["x_corr_value"], ss["y_value"],
                            s=sizes.loc[ss.index],
                            alpha=0.9, edgecolor="k", linewidth=0.3,
                            label=meth, c=colors.get(meth, "gray"), zorder=3)

            plt.axvline(0, color="gray", ls="--", lw=0.8)
            plt.xlabel(f"{x_corr} {agg} across tracks (per experiment)")
            plt.ylabel(f"{m} {agg} across tracks (per experiment)")
            plt.title("Quality cloud summary per experiment (bubble size ~ SNR)")
            plt.grid(True, ls=":", alpha=0.5)
            plt.legend()
            plt.tight_layout()
            fig_path = os.path.join(save_dir, f"batch_qualityfog_scatter_{_metric_fname(m)}_{agg}.svg")
            plt.savefig(fig_path, format="svg")
            plt.close()

    # Return
    return out_long


def summarize_alltracks_metrics(analysis_root: str,
                                methods=("TRACKED","FIXED"),
                                metrics=("corr_R_Area","ΔR_MAD%","R_resid_%","corr_R_D","Area_cv_%"),
                                snr_col="SNR_FRET_dB",
                                dropna=True,
                                make_boxplots=True) -> pd.DataFrame:
    """
    Pool all per-track metrics across experiments, and plot boxplots per method.

    Saves:
      - alltracks_metrics_long.csv
      - alltracks_box_<metric>.png
    """
    rows = []
    for exp_id in sorted(os.listdir(analysis_root)):
        exp_dir = os.path.join(analysis_root, exp_id)
        if not os.path.isdir(exp_dir):
            continue
        for method in methods:
            csv_path = os.path.join(exp_dir, f"per_track_metrics_{method}.csv")
            if not os.path.isfile(csv_path):
                continue
            df = pd.read_csv(csv_path)
            if df.empty:
                continue
            for _, row in df.iterrows():
                for m in metrics:
                    if m in row:
                        v = pd.to_numeric(row[m], errors="coerce")
                        if dropna and pd.isna(v):
                            continue
                        rows.append({
                            "experiment_id": exp_id,
                            "method": method,
                            "track": row.get("Track"),
                            "metric": m,
                            "value": v,
                            "snr_db": pd.to_numeric(row.get(snr_col, np.nan), errors="coerce"),
                        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out_csv = os.path.join(analysis_root, "alltracks_metrics_long.csv")
    out.to_csv(out_csv, index=False)

    if make_boxplots:
        for m in metrics:
            data, labels = [], []
            for meth in methods:
                vals = out.loc[(out["method"] == meth) & (out["metric"] == m), "value"].dropna()
                if not vals.empty:
                    data.append(vals.to_numpy())
                    labels.append(meth)
            if data:
                plt.figure(figsize=(6,6))
                plt.boxplot(data, tick_labels=labels, showfliers=True)
                for i, vals in enumerate(data, start=1):
                    xs = np.random.normal(loc=i, scale=0.04, size=len(vals))
                    plt.scatter(xs, vals, alpha=0.5, edgecolor="k", linewidth=0.3)
                plt.ylabel(m)
                plt.title(f"Distribution of {m} across all tracks")
                plt.grid(True, ls=":", alpha=0.4)
                plt.tight_layout()
                plt.savefig(os.path.join(analysis_root, f"alltracks_box_{m}.svg"), format='svg')
                plt.close()

    return out


def summarize_alltracks_quality_fog(analysis_root: str,
                                    methods=("TRACKED","FIXED"),
                                    y_metrics=("ΔR_MAD%","R_resid_%"),
                                    x_corr="corr_R_D",
                                    snr_col="SNR_FRET_dB",
                                    max_points_scatter=5000,
                                    make_scatter=True,
                                    make_boxplots=True) -> None:
    # Build the pooled long DF correctly (no Ellipsis)
    all_df = summarize_alltracks_metrics(
        analysis_root=analysis_root,
        methods=methods,
        metrics=(x_corr,) + tuple(y_metrics),  # ensure we have the x metric and all y metrics
        snr_col=snr_col,
        dropna=True,
        make_boxplots=False
    )
    if all_df.empty:
        return
    # Boxplots
    if make_boxplots:
        for ym in y_metrics:
            sub = all_df[(all_df["metric"] == ym)].dropna(subset=["value"])
            if sub.empty:
                continue
            data, labels = [], []
            for meth in methods:
                vals = sub.loc[sub["method"] == meth, "value"].to_numpy()
                if vals.size:
                    data.append(vals); labels.append(meth)
            if data:
                plt.figure(figsize=(6,6))
                plt.boxplot(data, tick_labels=labels, showfliers=True)
                for i, vals in enumerate(data, start=1):
                    xs = np.random.normal(loc=i, scale=0.04, size=len(vals))
                    plt.scatter(xs, vals, alpha=0.5, edgecolor="k", linewidth=0.3)
                plt.ylabel(ym); plt.title(f"Distribution of {ym} across all tracks")
                plt.grid(True, ls=":", alpha=0.4); plt.tight_layout()
                plt.savefig(os.path.join(analysis_root, f"alltracks_qualityfog_box_{_file_safe(ym)}.svg"), format="svg")
                plt.close()

    # Scatter: corr_R_D vs each y_metric
    if make_scatter:
        xname = x_corr
        xs = all_df[(all_df["metric"] == xname)][["experiment_id","method","track","value","snr_db"]].rename(columns={"value": "x"})
        for ym in y_metrics:
            ys = all_df[(all_df["metric"] == ym)][["experiment_id","method","track","value"]].rename(columns={"value": "y"})
            sub = xs.merge(ys, on=["experiment_id","method","track"], how="inner").dropna(subset=["x","y"])
            if sub.empty:
                continue
            if len(sub) > max_points_scatter:
                sub = sub.sample(max_points_scatter, random_state=0)
            plt.figure(figsize=(7,6))
            for meth, grp in sub.groupby("method"):
                s = grp["snr_db"]
                finite = np.isfinite(s)
                if finite.any():
                    s_norm = 30.0 + (s[finite] - s[finite].min()) / max(1e-9, (s[finite].max()-s[finite].min())) * 120.0
                    sizes = pd.Series(60.0, index=grp.index); sizes.loc[finite.index[finite]] = s_norm.values
                else:
                    sizes = pd.Series(60.0, index=grp.index)
                plt.scatter(grp["x"], grp["y"], s=sizes, alpha=0.6, edgecolor="k", linewidth=0.3, label=meth)
            plt.xlabel(xname); plt.ylabel(ym); plt.axvline(0, color="gray", ls="--", lw=0.8)
            plt.title(f"Quality fog scatter: {ym} vs {xname} (all tracks)")
            plt.grid(True, ls=":", alpha=0.4); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(analysis_root, f"alltracks_qualityfog_scatter_{_file_safe(ym)}.svg"), format="svg")
            plt.close()


# ---------- JSON keep lists ----------
def find_filter_jsons(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id) -> list[str]:
    root = os.path.join(
        repo_dir_base,
        experiment_folder_map[experiment_clean],
        "Plots_And_NormalizedData"
    )
    candidates = [
        os.path.join(root, f"plots_fixed_Results_ {experiment_id}.czi"),
        os.path.join(root, f"plots_tracked_Results_ {experiment_id}.czi"),
        os.path.join(root, f"plots_Results_ {experiment_id}.czi"),
    ]
    jsons = []
    for d in candidates:
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith("_track_rejection_status.json"):
                    jsons.append(os.path.join(d, fn))
    return jsons

# ---------- Main comparison ----------
def compare(tracked_csv, fixed_csv, output_dir, experiment_id, keep_set,
            snr_path_fixed=None, snr_path_tracked=None):
    os.makedirs(output_dir, exist_ok=True)

    # load + filter intensity data (includes Area directly from CSV if present)
    piv_tr = load_pivot(tracked_csv, time_range=time_range)
    piv_tr = apply_track_filter(piv_tr, keep_set)
    met_tr = per_track_metrics(piv_tr)
    met_tr["Track"] = met_tr["Track"].map(_norm_track_str)

    piv_fx = load_pivot(fixed_csv, time_range=time_range)
    piv_fx = apply_track_filter(piv_fx, keep_set)
    met_fx = per_track_metrics(piv_fx)
    met_fx["Track"] = met_fx["Track"].map(_norm_track_str)

    # attach per-Track SNR columns (FRET & CFP) into per-track metrics
    snr_path_fx_tracks = find_pertrack_snr_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "fixed")
    snr_path_tr_tracks = find_pertrack_snr_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "tracked")
    snr_fx_tracks = load_pertrack_snr_both(snr_path_fx_tracks)
    snr_tr_tracks = load_pertrack_snr_both(snr_path_tr_tracks)
    if snr_tr_tracks is not None:
        met_tr = met_tr.merge(snr_tr_tracks, on="Track", how="left")
    else:
        met_tr["SNR_FRET_dB"] = np.nan
        met_tr["SNR_CFP_dB"]  = np.nan
    if snr_fx_tracks is not None:
        met_fx = met_fx.merge(snr_fx_tracks, on="Track", how="left")
    else:
        met_fx["SNR_FRET_dB"] = np.nan
        met_fx["SNR_CFP_dB"]  = np.nan

    # core metric summaries
    sum_tr = summarize_all(met_tr)
    sum_fx = summarize_all(met_fx)

    # per-FRAME SNR medians
    if snr_path_fixed is None:
        snr_path_fixed = find_snr_median_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "fixed")
    if snr_path_tracked is None:
        snr_path_tracked = find_snr_median_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "tracked")
    fx_snr = load_snr_median_csv(snr_path_fixed)
    tr_snr = load_snr_median_csv(snr_path_tracked)
    fx_snr_summary = snr_summary_from_perframe(fx_snr)
    tr_snr_summary = snr_summary_from_perframe(tr_snr)
    if not tr_snr_summary.empty:
        sum_tr = pd.concat([sum_tr, tr_snr_summary], axis=0)
    if not fx_snr_summary.empty:
        sum_fx = pd.concat([sum_fx, fx_snr_summary], axis=0)

    # per-TRACK SNR summaries (median across ROIs of per-track SNR medians)
    tr_pertrack_snr_summary = summarize_pertrack_snr_df(snr_tr_tracks, label_prefix="SNR_perTrack")
    fx_pertrack_snr_summary = summarize_pertrack_snr_df(snr_fx_tracks, label_prefix="SNR_perTrack")
    if not tr_pertrack_snr_summary.empty:
        sum_tr = pd.concat([sum_tr, tr_pertrack_snr_summary], axis=0)
    if not fx_pertrack_snr_summary.empty:
        sum_fx = pd.concat([sum_fx, fx_pertrack_snr_summary], axis=0)

    # combine and save summary
    summary = pd.concat({"TRACKED": sum_tr, "FIXED": sum_fx}, axis=1)
    flat = summary.copy()
    flat.columns = [f"{m}|{s}" for m, s in flat.columns]
    flat.to_csv(os.path.join(output_dir, "method_comparison_summary.csv"))

    # save per-track metrics (now include Area_* and corr_R_Area)
    met_tr.to_csv(os.path.join(output_dir, "per_track_metrics_TRACKED.csv"), index=False)
    met_fx.to_csv(os.path.join(output_dir, "per_track_metrics_FIXED.csv"), index=False)

    # save per-frame tables including Area directly
    piv_tr.to_csv(os.path.join(output_dir, "tracked_per_frame_with_area.csv"), index=False)
    piv_fx.to_csv(os.path.join(output_dir, "fixed_per_frame_with_area.csv"), index=False)

    # quality-cloud plots (unchanged)
    try:
        snr_path_fx = find_pertrack_snr_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "fixed")
        snr_path_tr = find_pertrack_snr_file(repo_dir_base, experiment_folder_map, experiment_clean, experiment_id, "tracked")
        snr_fx = load_pertrack_snr_csv(snr_path_fx, prefer="FRET")
        snr_tr = load_pertrack_snr_csv(snr_path_tr, prefer="FRET")
        plot_quality_cloud_corr_x_snr_size(met_tr, met_fx, snr_tr, snr_fx, experiment_id, output_dir,
                                           y_metric="ΔR_MAD%", snr_label="FRET")
        plot_quality_cloud_corr_x_snr_size(met_tr, met_fx, snr_tr, snr_fx, experiment_id, output_dir,
                                           y_metric="R_resid_%", snr_label="FRET")
    except Exception as e:
        print(f"[{experiment_id}] quality cloud skipped: {e}")

    # Area vs R correlations/plots
    try:
        corr_tr = area_vs_R_correlation(met_tr)
        corr_fx = area_vs_R_correlation(met_fx)
        corr_tr.to_csv(os.path.join(output_dir, "area_vs_R_correlation_TRACKED.csv"), index=False)
        corr_fx.to_csv(os.path.join(output_dir, "area_vs_R_correlation_FIXED.csv"),   index=False)
        plot_area_vs_R_scatter(met_tr, met_fx, experiment_id, output_dir)
        plot_area_vs_R_timecorr(met_tr, experiment_id, output_dir)   # fixed is usually NaN (constant area)
    except Exception as e:
        print(f"[{experiment_id}] area-vs-R analysis skipped: {e}")

    return summary

# ---------- Main ----------
if __name__ == "__main__":
    tracked, fixed = {}, {}
    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(".csv"):
            continue
        path = os.path.join(input_dir, filename)
        stem = os.path.splitext(filename)[0]
        exp_id = stem.replace(".czi","").replace("fixed_","").replace("tracked_","").replace("Results_ ","").replace("Results_","").strip()
        low = filename.lower()
        if "tracked" in low: tracked[exp_id] = path
        if "fixed"   in low: fixed[exp_id]   = path

    pairs = sorted(set(tracked) & set(fixed))
    if not pairs:
        raise SystemExit("No matched tracked/fixed CSV pairs found.")

    for exp_id in pairs:
        output_dir = os.path.join(
            repo_dir_base, experiment_folder_map[experiment_clean], "Analysis_Output", exp_id
        )
        os.makedirs(output_dir, exist_ok=True)

        json_paths = find_filter_jsons(repo_dir_base, experiment_folder_map, experiment_clean, exp_id)
        keep_set = set()
        for jp in json_paths:
            keep_set |= load_keep_set(jp)
        if not keep_set:
            keep_set = None

        snr_fx = find_snr_median_file(repo_dir_base, experiment_folder_map, experiment_clean, exp_id, "fixed")
        snr_tr = find_snr_median_file(repo_dir_base, experiment_folder_map, experiment_clean, exp_id, "tracked")

        compare(tracked[exp_id], fixed[exp_id], output_dir, exp_id, keep_set,
                snr_path_fixed=snr_fx, snr_path_tracked=snr_tr)

    root = os.path.join(repo_dir_base, experiment_folder_map[experiment_clean], "Analysis_Output")

    # The following functions are dedicated to summarize the batched data

    summarize_batch_quality_fog(
        analysis_root=root,
        methods=("TRACKED","FIXED"),
        y_metrics=("ΔR_MAD%","R_resid_%"),
        x_corr="corr_R_D",
        snr_col="SNR_FRET_dB",
        agg="median",
        min_valid=3,
        make_boxplots=True,
        make_scatter=True
    )



    # Pooled distributions across all tracks
    summarize_alltracks_metrics(
        analysis_root=root,
        methods=("TRACKED","FIXED"),
        metrics=("corr_R_Area","ΔR_MAD%","R_resid_%","corr_R_D","Area_cv_%"),
        snr_col="SNR_FRET_dB",
        dropna=True,
        make_boxplots=True
    )

    # Pooled “quality fogs”: boxplots + all-points scatter
    summarize_alltracks_quality_fog(
        analysis_root=root,
        methods=("TRACKED","FIXED"),
        y_metrics=("ΔR_MAD%","R_resid_%"),
        x_corr="corr_R_D",
        snr_col="SNR_FRET_dB",
        max_points_scatter=8000,
        make_scatter=True,
        make_boxplots=True
    )

    summarize_batch_corr_RArea(
        analysis_root=root,
        methods=("TRACKED",),
        agg="median",
        plot=True
    )
