"""
This analysis includes data obtained by Gerardo Gonzales. Here, the imaging rate was 1/15 s !
"""
# ----------------------------------------------------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------------------------------------------------

# Imports
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as fm
from scipy.stats import linregress, mannwhitneyu, rankdata, kruskal
from settings_and_conditions import (datLab, saveImg, analysis_level_exp, mean_or_median, imaging_rate as sec_per_frame)



matplotlib.use('Qt5Agg')


# Folder structure
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
base_dir = os.path.abspath(os.path.join(script_dir, ".."))
repo_dir = os.path.abspath(os.path.join(base_dir, "Data Repository"))
save_dir = os.path.abspath(os.path.join(base_dir, f"ConditionAnalysis\\G_G_Vs_G_LP_Vs_G_Oligo"))
os.makedirs(save_dir, exist_ok=True)  # This creates the folder if needed (does nothing if present)
target_dir_G_G = repo_dir + "\\Oligo_Azide_Glc_Mock_Ctrl_Boutons" + "\\Plots_And_NormalizedData"
target_dir_G_LP = repo_dir + "\\GLP_vs_LP_Boutons" + "\\Plots_And_NormalizedData"

# Time frame of the analysis
window = (15, 31)

# Treatment labels
cond_lab = {
    "G_G": "G_to_G",
    "G_LP": "G_to_LP",
    "G_Oligo": "G_to_Oligo",
}



avg = "Mean" if mean_or_median != "median" else "Median"

# Custom font
font_path = os.path.join(base_dir, "assets", "IBMPlexSans.ttf")
ibm_font = fm.FontProperties(fname=font_path)
fm.fontManager.addfont(font_path)
plt.rcParams['font.family'] = ibm_font.get_name()

# Global plot parameters
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.labelcolor': 'midnightblue',
    'axes.edgecolor': 'midnightblue',
    'axes.titlesize': 10,
    'axes.titlecolor': 'midnightblue',
    'xtick.color': 'midnightblue',
    'ytick.color': 'midnightblue',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'legend.frameon': False,
    'text.color': 'midnightblue',
    'figure.titlesize': 10
})

# ----------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------

def datapoint_extraction(condition, which_analysis, t_window_borders=window, experiment_level=analysis_level_exp, avg_type=mean_or_median):
    all_traces = []
    if condition == "G_G":
        target_dir = target_dir_G_G
    elif condition == "G_LP":
        target_dir = target_dir_G_LP

    for folder_name in os.listdir(target_dir):
        directory = os.path.join(target_dir, folder_name)
        if not os.path.isdir(directory):
            continue

        treat_dat = exp_dat = None

        # Load data
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if not os.path.isfile(file_path):
                continue
            if "Treatments" in filename:
                treat_dat = pd.read_csv(file_path)
            elif "czi_NormalizedRatio.csv" in filename:
                exp_dat = pd.read_csv(file_path)
                if "Time [sec]" in exp_dat.columns:
                    exp_dat.drop("Time [sec]", axis=1, inplace=True)

        if treat_dat is None or exp_dat is None:
            continue

        # Slope baseline vs treatment: Time window around the transition from one to the other condition (ctrl-treatment)
        elif which_analysis == "slope_pre_post_treatment":

            # 2G Baseline
            series_1 = treat_dat.iloc[:, 1].values
            # Following condition
            series_2 = treat_dat.iloc[:, 2].values

            expected_length = t_window_borders[0] + t_window_borders[1]

            for i in range(len(series_1) - 1):
                if series_1[i] == 1 and series_2[i + 1] == 1 and series_2[i] == 0:
                    t0 = i + 1
                    start = max(t0 - t_window_borders[0], 0)
                    end = min(t0 + t_window_borders[1], len(exp_dat))

            if experiment_level:
                avg_trace = (exp_dat.iloc[start:end].mean(axis=1).values if avg_type == "mean"
                             else exp_dat.iloc[start:end].median(axis=1).values)

                # Normalize (all against baseline, right before transition)
                avg_trace /= np.mean(avg_trace[t_window_borders[0] - 2:
                                               t_window_borders[0] ])

                # quality checkpoint
                if len(avg_trace) != expected_length:
                    print(f"Trace length mismatch in {folder_name} ({avg_type} trace): expected {expected_length}.")
                elif np.all(np.isnan(avg_trace)):
                            print(f"Trace contains only NaNs in {folder_name} ({avg_type} trace), skipping.")
                else:
                    all_traces.append({"experiment": folder_name, "track_id": f"{avg}",
                                       f"{cond_lab[condition]}": avg_trace})
            else:
                print("this script is currently only suited for analyses on the experiment level.")

    return pd.DataFrame(all_traces)

# ----------------------------------------------------------------------------------------------------------------------
# Oxphos Vs Glycolysis: Relative contribution can be assessed based on steady state levels and slopes.

# Slopes
def bootstrap_slope_contribution(data, n_iterations=10000, statistic=np.mean, ci=95, show_progress=True):
    g1 = np.array(data[0])
    g2 = np.array(data[1])
    g3 = np.array(data[2])

    rel_con_glyc = []
    rel_con_oxphos = []
    iterator = tqdm(range(n_iterations), disable=not show_progress, desc="Bootstrapping slope differences...")

    for _ in iterator:
        boot_g1 = np.random.choice(g1, size=len(g1), replace=True) # g
        boot_g2 = np.random.choice(g2, size=len(g2), replace=True) # lp
        boot_g3 = np.random.choice(g3, size=len(g3), replace=True) # oligo

        rel_con_glyc.append( ( (boot_g2 - boot_g1) / boot_g3)*100 ) #f_oxphos; f_glycolysis
        rel_con_oxphos.append( (1 - boot_g2 / boot_g3)*100 )

    lower_glyc = np.percentile(rel_con_glyc, (100 - ci) / 2)
    if lower_glyc < 0: lower_glyc = 0

    upper_glyc = np.percentile(rel_con_glyc, 100 - (100 - ci) / 2)
    if upper_glyc > 100: upper_glyc = 100

    lower_oxphos = np.percentile(rel_con_oxphos, (100 - ci) / 2)
    if lower_oxphos < 0: lower_oxphos = 0

    upper_oxphos = np.percentile(rel_con_oxphos, 100 - (100 - ci) / 2)
    if upper_oxphos > 100: upper_oxphos = 100

    return  (statistic(rel_con_glyc), (lower_glyc, upper_glyc)) , (statistic(rel_con_oxphos), (lower_oxphos, upper_oxphos)) #f_glycolysis; f_oxphos

# level (assuming steady states)
def bootstrap_level_contribution(data, n_iterations=10000, statistic=np.mean, ci=95, show_progress=True):

    g1 = np.array(data[0])
    g2 = np.array(data[1])
    g3 = np.array(data[2])

    rel_con_glyc = []
    rel_con_oxphos = []
    iterator = tqdm(range(n_iterations), disable=not show_progress, desc="Bootstrapping slope differences...")

    for _ in iterator:
        boot_g1 = np.random.choice(g1, size=len(g1), replace=True) # g
        boot_g2 = np.random.choice(g2, size=len(g2), replace=True) # lp
        boot_g3 = np.random.choice(g3, size=len(g3), replace=True) # oligo

        delta_max = boot_g1 - boot_g3

        rel_con_glyc.append( ( (boot_g1 - boot_g2) / delta_max) * 100 ) # % f_glycolysis
        rel_con_oxphos.append( ( (boot_g2 - boot_g3) / delta_max) * 100 ) # % f_oxphos

    lower_glyc = np.percentile(rel_con_glyc, (100 - ci) / 2)
    if lower_glyc < 0: lower_glyc = 0

    upper_glyc = np.percentile(rel_con_glyc, 100 - (100 - ci) / 2)
    if upper_glyc > 100: upper_glyc = 100

    lower_oxphos = np.percentile(rel_con_oxphos, (100 - ci) / 2)
    if lower_oxphos < 0: lower_oxphos = 0

    upper_oxphos = np.percentile(rel_con_oxphos, 100 - (100 - ci) / 2)
    if upper_oxphos > 100: upper_oxphos = 100

    return  (statistic(rel_con_glyc), (lower_glyc, upper_glyc)) , (statistic(rel_con_oxphos), (lower_oxphos, upper_oxphos)) #f_glycolysis; f_oxphos

# ----------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------
# Bootstrap CI for Linear Regression Model (Prediction Interval)
# ----------------------------------------------------------------------------------------------------------------------

# Bootstrap for paired statistis (drops,...)
def bootstrap_ci(data, n_iterations=10000, statistic=np.mean, ci=95, show_progress=True):
    data = np.array(data)
    data = data[~np.isnan(data)]
    if len(data) < 2:
        return np.nan, (np.nan, np.nan)

    boot_stats = []
    iterator = tqdm(range(n_iterations), disable=not show_progress, desc="Bootstrapping")

    for _ in iterator:
        resample = np.random.choice(data, size=len(data), replace=True)
        boot_stats.append(statistic(resample))

    lower = np.percentile(boot_stats, (100 - ci) / 2)
    upper = np.percentile(boot_stats, 100 - (100 - ci) / 2)
    return np.mean(boot_stats), (lower, upper)



def bootstrap_linear_regression(
    baseline_data,
    n_iterations=10_000,
    ci=95,
    future_timepoints=None,
    error_model="wild",
    random_state=666,
    m_future_avg = 1,
    progress=True
):
    """
    error_model : {"residual","wild","none"}
        residual: resample residuals with replacement (iid errors).
        wild: wild bootstrap with Rademacher multipliers (heteroskedastic-robust).
        none: no predictive noise; interval reflects parameter (and run-to-run) uncertainty only.

    m_future_avg:
        If predicting the mean of m future observations at each timepoint,
        set this to m (e.g., m=R to match your current replicate count).
        Predictive noise is scaled by 1/sqrt(m).
    """
    rng = np.random.default_rng(random_state)

    y = np.asarray(baseline_data, dtype=float)
    if future_timepoints is None:
        raise ValueError("future_timepoints must be provided for prediction.")
    future_timepoints = np.asarray(future_timepoints, dtype=float)

    if y.ndim != 2:
        raise ValueError("baseline_data must be 2D with shape (R, T).")

    R, T = y.shape

    # pooled design for cluster (row) bootstrap
    x = np.tile(np.arange(T, dtype=float), R)
    x_mean = x.mean()
    xc = x - x_mean

    preds = np.empty((n_iterations, future_timepoints.size), dtype=float)

    it = range(n_iterations)
    if progress:
        from tqdm import trange
        it = trange(n_iterations, desc="Bootstrapping", leave=False)

    noise_scale = 0.0 if error_model == "none" else (1.0 / np.sqrt(max(1, m_future_avg)))

    for b in it:
        # cluster bootstrap over runs
        ridx = rng.integers(0, R, size=R, endpoint=False)
        yb = y[ridx].ravel()

        ybar = yb.mean()
        slope = np.dot(xc, yb - ybar) / np.dot(xc, xc)
        intercept = ybar  # because mean(xc)=0 for the pooled design

        # fitted future means
        mu_future = intercept + slope * (future_timepoints - x_mean)

        # residuals from this bootstrap fit
        resid = yb - (intercept + slope * xc)

        # predictive noise
        if error_model == "residual":
            eps = rng.choice(resid, size=mu_future.size, replace=True)
        elif error_model == "wild":
            idx = rng.integers(0, resid.size, size=mu_future.size)
            signs = rng.choice([-1.0, 1.0], size=mu_future.size)
            eps = resid[idx] * signs
        elif error_model == "none":
            eps = 0.0
        else:
            raise ValueError("error_model must be 'residual', 'wild', or 'none'.")

        preds[b, :] = mu_future + noise_scale * eps

    alpha = 1.0 - ci / 100.0
    lower = np.quantile(preds, alpha / 2, axis=0)
    upper = np.quantile(preds, 1 - alpha / 2, axis=0)
    return lower, upper


# Holm step-down adjustment
def _holm_adjust(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)

    for i, idx in enumerate(order):
        adj[idx] = min(1.0, (m - i) * pvals[idx])

    for i in range(m - 2, -1, -1):
        adj[order[i]] = max(adj[order[i]], adj[order[i + 1]])

    return adj


# Effect size for Kruskal–Wallis (epsilon-squared)
def _epsilon_squared_kw(H, Ns, k):
    N = np.sum(Ns)
    if N - k <= 0:
        return np.nan
    return float((H - k + 1.0) / (N - k))

# --- Omnibus p via Monte Carlo label-permutation for Kruskal–Wallis
def _kruskal_p_permutation(groups, n_perm=10000, random_state=None):
    rng = np.random.default_rng(random_state)
    clean_groups = [np.asarray(g)[np.isfinite(g)] for g in groups]
    Ns = [len(g) for g in clean_groups]
    k = len(clean_groups)

    # Observed H
    H_obs = float(kruskal(*clean_groups, nan_policy="omit").statistic)

    # Pool data and make an index vector with group-size blocks
    pooled = np.concatenate(clean_groups)
    N = pooled.size
    idx = np.arange(N)
    cuts = np.cumsum([0] + Ns)

    count = 0
    for _ in tqdm(range(n_perm), desc="Monte Carlo: Kruskal–Wallis"):
        rng.shuffle(idx)
        parts = [pooled[idx[cuts[i]:cuts[i+1]]] for i in range(k)]
        H_sim = float(kruskal(*parts, nan_policy="omit").statistic)
        if H_sim >= H_obs:
            count += 1

    p_perm = (count + 1) / (n_perm + 1)  # add-one correction
    return H_obs, float(p_perm), Ns

# --- Monte Carlo p for pairwise MW-U via label permutations ---
def _mannwhitney_perm_p(a, b, n_perm=10000, random_state=None):
    rng = np.random.default_rng(random_state)
    a = np.asarray(a)[np.isfinite(a)]
    b = np.asarray(b)[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 1.0
    U_obs = mannwhitneyu(a, b, alternative="two-sided").statistic
    pooled = np.concatenate([a, b])
    n_a = a.size
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        a_sim = perm[:n_a]
        b_sim = perm[n_a:]
        U_sim = mannwhitneyu(a_sim, b_sim, alternative="two-sided").statistic
        if U_sim >= U_obs:
            count += 1
    return float((count + 1) / (n_perm + 1))  # add-one correction

# --- Independent bootstrap for median difference (B - A) ---
def _bootstrap_indep_median_diff(a, b, n_boot=10000, ci=95, random_state=None, show_progress=True):
    rng = np.random.default_rng(random_state)
    a = np.asarray(a)[np.isfinite(a)]
    b = np.asarray(b)[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return np.nan, (np.nan, np.nan)

    stats = np.empty(n_boot, dtype=float)
    iterator = range(n_boot)
    if show_progress:
        iterator = tqdm(iterator, desc="Bootstrap: Δ median")

    for i in iterator:
        a_s = a[rng.integers(0, a.size, a.size)]
        b_s = b[rng.integers(0, b.size, b.size)]
        stats[i] = np.median(b_s) - np.median(a_s)

    stats.sort()
    lo_q = (100 - ci) / 2.0
    hi_q = 100 - lo_q

    # NumPy >= 1.22 prefers method="linear"; older versions use interpolation="linear".
    try:
        lo = float(np.percentile(stats, lo_q, method="linear"))
        hi = float(np.percentile(stats, hi_q, method="linear"))
    except TypeError:
        # Fallback for older NumPy
        lo = float(np.percentile(stats, lo_q, interpolation="linear"))
        hi = float(np.percentile(stats, hi_q, interpolation="linear"))

    return float(np.mean(stats)), (lo, hi)

def kruskal_posthoc_bootstrap(G_G, G_LP, G_Oligo, ci=0.95, n_boot=10000, use_perm_omnibus=True,
    use_perm_posthoc=False, n_perm=10000, random_state=None):

    labels = ["G_G", "G_LP", "G_Oligo"]
    groups = [np.asarray(G_G), np.asarray(G_LP), np.asarray(G_Oligo)]
    # Clean NaNs per group (independent design => no listwise deletion)
    groups = [g[np.isfinite(g)] for g in groups]
    Ns = [len(g) for g in groups]
    k = len(groups)
    N_total = int(np.sum(Ns))

    # Omnibus (Kruskal–Wallis)
    if use_perm_omnibus:
        H, p_perm, Ns = _kruskal_p_permutation(groups, n_perm=n_perm, random_state=random_state)
        H_kw, p_kw = kruskal(*groups, nan_policy="omit")
        eps2 = _epsilon_squared_kw(H, Ns, k)
        omnibus = {
            "H": float(H), "df": k - 1,
            "p_perm": float(p_perm), "p_kw": float(p_kw),
            "epsilon_sq": float(eps2)
        }
    else:
        H_kw, p_kw = kruskal(*groups, nan_policy="omit")
        eps2 = _epsilon_squared_kw(float(H_kw), Ns, k)
        omnibus = {
            "H": float(H_kw), "df": k - 1,
            "p": float(p_kw), "epsilon_sq": float(eps2)
        }

    # Post-hoc p-values (Dunn if large sample size, else MW-U with optional permutation), Holm-adjusted
    try:
        import scikit_posthocs as sp
        if not use_perm_posthoc:
            # Long form for scikit-posthocs
            df_long = pd.DataFrame({
                "group": np.concatenate([[lab]*Ns[i] for i, lab in enumerate(labels)]),
                "value": np.concatenate(groups),
            })
            posthoc_p = sp.posthoc_dunn(df_long, val_col="value", group_col="group", p_adjust="holm")
            # Make sure it’s square with our label order
            posthoc_p = posthoc_p.reindex(index=labels, columns=labels)

        else:
            raise ImportError
    except Exception:
        posthoc_p = pd.DataFrame(np.ones((k, k)), index=labels, columns=labels)
        pairs, raw = [], []
        for i in range(k):
            for j in range(i+1, k):
                if use_perm_posthoc:
                    p = _mannwhitney_perm_p(groups[i], groups[j], n_perm=n_perm, random_state=random_state)
                else:
                    stat = mannwhitneyu(groups[i], groups[j], alternative="two-sided")
                    p = float(stat.pvalue)
                pairs.append((i, j))
                raw.append(p)
        adj = _holm_adjust(raw)
        for (i, j), ap in zip(pairs, adj):
            posthoc_p.loc[labels[i], labels[j]] = ap
            posthoc_p.loc[labels[j], labels[i]] = ap

    # Pairwise effects: median(B) - median(A) + independent bootstrap CI
    rows = []
    ci_pct = int(ci * 100)
    for i in range(k):
        for j in range(i+1, k):
            med_i = float(np.median(groups[i])) if Ns[i] > 0 else np.nan
            med_j = float(np.median(groups[j])) if Ns[j] > 0 else np.nan
            median_delta = med_j - med_i
            boot_mean, (lo, hi) = _bootstrap_indep_median_diff(
                groups[i], groups[j],
                n_boot=n_boot, ci=ci_pct,
                random_state=random_state, show_progress=False
            )
            rows.append({
                "A": labels[i],
                "B": labels[j],
                "median_delta_B_minus_A": float(median_delta),
                f"{ci_pct}%_CI_low": float(lo),
                f"{ci_pct}%_CI_high": float(hi),
                "p_adj": float(posthoc_p.loc[labels[i], labels[j]])
            })
    pairwise = pd.DataFrame(rows).sort_values("p_adj")

    # Mirror your behavior: always expose a unified "p" in the omnibus dict
    if "p" not in omnibus:
        omnibus["p"] = omnibus.get("p_perm", omnibus.get("p_kw"))

    return {
        "n": N_total,
        "kruskal": omnibus,
        "posthoc_p": posthoc_p,
        "pairwise": pairwise
    }


# analysis of the slopes (treatment vs control)
def level_slope_analysis(dat1, dat2, label):

    # windows
    delay = 3
    slope_window_size = window[1] - 1 - delay  # post window minus 1 min & delay
    t0_frame = window[0]
    status = 1
    slope_results = [] # %/min
    level_results = []
    for dat in (dat1, dat2):

        for trace in dat:
            if trace is None:
                continue

            n_frames = trace.size
            t = np.arange(n_frames) * sec_per_frame

            pre_start, pre_end = 0, t0_frame
            post_start, post_end = t0_frame + delay, t0_frame + delay + slope_window_size +1

            # bounds
            if pre_end - pre_start < 2 or post_end - post_start < 2:
                continue
            if post_end > n_frames:
                continue

            t_pre, y_pre  = t[pre_start:pre_end], trace[pre_start:pre_end]
            t_post, y_post = t[post_start:post_end], trace[post_start:post_end]

            # slopes
            slope_pre, _, r_pre, _, _ = linregress(t_pre,  y_pre)
            slope_post, _, r_post, _, _ = linregress(t_post, y_post)

            # baseline level right before changing the medium
            baseline_level = np.nanmean(y_pre[-2:])

            # Correct the slope by the initial drift & divide by baseline level
            slope_post_corrected = (slope_post - slope_pre) / baseline_level
            slope_pct_per_min = slope_post_corrected * 100  * 60

            # 10 min level, norm. agains baseline
            level_corrected = np.nanmean(y_post[-2:]) / baseline_level

            if status == 1:
                lab = label[0]
            else: lab = label[1]

            slope_results.append({
                "dataset": lab,
                "normalized_post_slope": slope_pct_per_min,
                "slope_pre": slope_pre,
                "slope_post": slope_post,
                "r_pre": r_pre,
                "r_post": r_post,
                "baseline": baseline_level
            })

            level_results.append({
                "dataset": lab,
                "norm_post_level": level_corrected,
                "baseline level": baseline_level,
            })

        status +=1

    slope_results = pd.DataFrame(slope_results)
    slope_results.to_csv(os.path.join(save_dir, "extracted_slopes.csv"), index=False)

    level_results = pd.DataFrame(level_results)
    level_results.to_csv(os.path.join(save_dir, "extracted_levels.csv"), index=False)

    # Split results by dataset label
    g_g_slopes_df = slope_results[slope_results["dataset"] == "G_G"].copy()
    g_lp_slopes_df = slope_results[slope_results["dataset"] == "G_LP"].copy()

    g_g_levels_df = level_results[level_results["dataset"] == "G_G"].copy()
    g_lp_levels_df = level_results[level_results["dataset"] == "G_LP"].copy()

    # Extract slopes
    g_g_slopes = g_g_slopes_df["normalized_post_slope"].to_numpy()
    g_lp_slopes = g_lp_slopes_df["normalized_post_slope"].to_numpy()

    # Extract levles
    g_g_levels = g_g_levels_df["norm_post_level"].to_numpy()
    g_lp_levels = g_lp_levels_df["norm_post_level"].to_numpy()


    #######################################################
    # === Include Oligomycin slopes from Gerardo's data ===
    g_oligo_slopes = np.array([-8.86, -8.62, -8.32, -13.31, -11.33, -7.59, -11.13, -7.49, -9.91]) #%/min
    g_oligo_levels = np.array([0.6450, 0.5628, 0.4526, 0.5395, 0.5107, 0.4351, 0.5499, 0.6002, 0.7231]) # Norm. against baseline
    #######################################################

    # Bootstrap: Rel. fluxes based on slopes
    (rel_con_glyc_slopes, (lower_glyc_slopes, upper_glyc_slopes)) , (rel_con_oxphos_slopes, (lower_oxphos_slopes, upper_oxphos_slopes)) = bootstrap_slope_contribution((g_g_slopes, g_lp_slopes, g_oligo_slopes))
    print("\n_____ SLOPES _____")
    print(f"Bootstrapped glycolytic contribution [%]: {rel_con_glyc_slopes:.4f}, CI = [{lower_glyc_slopes:.4f}, {upper_glyc_slopes:.4f}]")
    print(f"Bootstrapped oxidative contribution [%]: {rel_con_oxphos_slopes:.4f}, CI = [{lower_oxphos_slopes:.4f}, {upper_oxphos_slopes:.4f}]")

    # Bootstrap: Rel. fluxes based on steady states (levels)
    (rel_con_glyc_levels, (lower_glyc_levels, upper_glyc_levels)) , (rel_con_oxphos_levels, (lower_oxphos_levels, upper_oxphos_levels)) = bootstrap_level_contribution((g_g_levels, g_lp_levels, g_oligo_levels))
    print("\n_____ LEVELS _____")
    print(f"Bootstrapped glycolytic contribution [%]: {rel_con_glyc_levels:.4f}, CI = [{lower_glyc_levels:.4f}, {upper_glyc_levels:.4f}]")
    print(f"Bootstrapped oxidative contribution [%]: {rel_con_oxphos_levels:.4f}, CI = [{lower_oxphos_levels:.4f}, {upper_oxphos_levels:.4f}]")


    # === Statistic Analyes ===

    #######################
    # Kruskal-Wallis test: Slopes
    results_slope_analysis = kruskal_posthoc_bootstrap(
        g_g_slopes, g_lp_slopes, g_oligo_slopes,
        ci=0.95, n_boot=10000
    )
    print("\n_____ SLOPES _____")
    print(f"Kruskal-Wallis:", results_slope_analysis["kruskal"])
    print("\nPost-hoc (Holm-adjusted p):\n", results_slope_analysis["posthoc_p"])
    print("\nPairwise effects:\n", results_slope_analysis["pairwise"])

    # Save stats and values of slope analysis
    pd.DataFrame({
        "Metric": [
            "Kruskal-Wallis",
            "Post-hoc (Holm-adjusted p)",
            "Pairwise effects",
            "mean g_g_slope",
            "median g_g_slope",
            "SD g_g_slope",
            "n_g_g",
            "mean g_lp_slope",
            "median g_lp_slope",
            "SD g_lp_slope",
            "n_g_lp",
            "n_g_oligo",
            "Bootstrap glycolytic contribution [%]",
            "Glyc. contr. 95% CI low",
            "Glyc. contr. 95% CI high",
            "Bootstrap oxidative contribution [%]",
            "Oxidat. contr. 95% CI low",
            "Oxidat. contr. 95% CI high",
        ],
        "Value": [
            results_slope_analysis["kruskal"],
            results_slope_analysis["posthoc_p"],
            results_slope_analysis["pairwise"],
            np.mean(g_g_slopes),
            np.median(g_g_slopes),
            np.std(g_g_slopes),
            len(g_g_slopes),
            np.mean(g_lp_slopes),
            np.median(g_lp_slopes),
            np.std(g_lp_slopes),
            len(g_lp_slopes),
            9,
            rel_con_glyc_slopes,
            lower_glyc_slopes,
            upper_glyc_slopes,
            rel_con_oxphos_slopes,
            lower_oxphos_slopes,
            upper_oxphos_slopes,
        ]
    }).to_csv(os.path.join(save_dir, f"slope_analysis_stats_G_G_Vs_G_LP_Vs_G_Oligo_.csv"), index=False)

    #######################
    # Kruskal-Wallis test: Levels
    results_level_analysis = kruskal_posthoc_bootstrap(
        g_g_levels, g_lp_levels, g_oligo_levels,
        ci=0.95, n_boot=10000
    )
    print("\n_____ LEVELS _____")
    print(f"Kruskal-Wallis:", results_level_analysis["kruskal"])
    print("\nPost-hoc (Holm-adjusted p):\n", results_level_analysis["posthoc_p"])
    print("\nPairwise effects:\n", results_level_analysis["pairwise"])

    # Save stats and values of slope analysis
    pd.DataFrame({
        "Metric": [
            "Kruskal-Wallis",
            "Post-hoc (Holm-adjusted p)",
            "Pairwise effects",
            "mean g_g_levels",
            "median g_g_levels",
            "SD g_g_levels",
            "n_g_g",
            "mean g_lp_levels",
            "median g_lp_levels",
            "SD g_lp_levels",
            "n_g_lp",
            "n_g_oligo",
            "Bootstrap glycolytic contribution [%]",
            "Glyc. contr. 95% CI low",
            "Glyc. contr. 95% CI high",
            "Bootstrap oxidative contribution [%]",
            "Oxidat. contr. 95% CI low",
            "Oxidat. contr. 95% CI high",
        ],
        "Value": [
            results_level_analysis["kruskal"],
            results_level_analysis["posthoc_p"],
            results_level_analysis["pairwise"],
            np.mean(g_g_levels),
            np.median(g_g_levels),
            np.std(g_g_levels),
            len(g_g_levels),
            np.mean(g_lp_levels),
            np.median(g_lp_levels),
            np.std(g_lp_levels),
            len(g_lp_levels),
            9,
            rel_con_glyc_levels,
            lower_glyc_levels,
            upper_glyc_levels,
            rel_con_oxphos_levels,
            lower_oxphos_levels,
            upper_oxphos_levels,
        ]
    }).to_csv(os.path.join(save_dir, f"level_analysis_stats_G_G_Vs_G_LP_Vs_G_Oligo_.csv"), index=False)



    # Plot: Slopes
    fig, ax = plt.subplots(figsize=(2, 2.7))
    x1, x2, x3 = 0.8, 0.9, 1
    #offset = 0.05

    bp = ax.boxplot([g_g_slopes, g_lp_slopes, g_oligo_slopes],
                    positions=[x1, x2, x3],
                    widths=0.05,
                    patch_artist=True,
                    boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                    medianprops=dict(color='orangered'),
                    whiskerprops=dict(color='midnightblue', linewidth=1),
                    capprops=dict(color='midnightblue', linewidth=1),
                    flierprops=dict(marker='.', markerfacecolor='midnightblue', markeredgecolor='midnightblue', alpha=0.3))

    for patch in bp['boxes']:
        patch.set_facecolor((0.690, 0.768, 0.870, 0.4))
        patch.set_edgecolor('midnightblue')
        patch.set_linewidth(1)

    y_min = min(g_g_slopes.min(), g_lp_slopes.min(), g_oligo_slopes.min())
    y_offset = 0.05 * abs(y_min) if y_min != 0 else 0.05
    y_baseline = y_min - y_offset


    ax.set_xlim(0.7, 1.2)
    ax.set_xticks([x1, x2, x3])
    ax.set_xticklabels([])
    ax.tick_params(axis='x', length=0, bottom=False)
    ax.set_ylabel("Slope (%/min)", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)

    fr = results_slope_analysis["kruskal"]
    title_txt = f"Kruskal-Wallis H({fr['df']})={fr['H']:.2f}, p={fr['p']:.3g},  ε²={fr['epsilon_sq']:.2f}"
    ax.set_title(title_txt,
                 fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_alpha(1)
    ax.spines['left'].set_bounds(min(g_g_slopes.min(), g_lp_slopes.min(), g_oligo_slopes.min()),
                                 max(g_g_slopes.max(), g_lp_slopes.max(), g_oligo_slopes.max()))
    ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(1)
        tick.tick2line.set_alpha(1)
    for label in ax.get_yticklabels():
        label.set_alpha(1)

    # x group labels
    label_y = y_baseline - 0.01
    ax.text(x1, label_y, "G→G", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)
    ax.text(x2, label_y, "G→L/P", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)
    ax.text(x3, label_y, "G→Oligo", ha='center', va='top', fontproperties=ibm_font, fontsize=10,color='midnightblue', rotation = 45)

    plt.tight_layout(pad=0.1)
    plt.show()

    if saveImg:
        fig.savefig(os.path.join(save_dir, f"slope_G_G_Vs_G_LP_Vs_G_Oligo.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"slope_G_G_Vs_G_LP_Vs_G_Oligo.svg"), format="svg", bbox_inches='tight')


    #####################################

    # Plot: Levels
    fig, ax = plt.subplots(figsize=(2, 2.7))
    x1, x2, x3 = 0.8, 0.9, 1
    # offset = 0.05
    bp = ax.boxplot([g_g_levels, g_lp_levels, g_oligo_levels],
                    positions=[x1, x2, x3],
                    widths=0.05,
                    patch_artist=True,
                    boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                    medianprops=dict(color='orangered'),
                    whiskerprops=dict(color='midnightblue', linewidth=1),
                    capprops=dict(color='midnightblue', linewidth=1),
                    flierprops=dict(marker='.', markerfacecolor='midnightblue', markeredgecolor='midnightblue',
                                    alpha=0.3))

    for patch in bp['boxes']:
        patch.set_facecolor((0.690, 0.768, 0.870, 0.4))
        patch.set_edgecolor('midnightblue')
        patch.set_linewidth(1)

    y_min = min(g_g_levels.min(), g_lp_levels.min(), g_oligo_levels.min())
    y_offset = 0.05 * abs(y_min) if y_min != 0 else 0.05
    y_baseline = y_min - y_offset

    ax.set_xlim(0.7, 1.2)
    ax.set_xticks([x1, x2, x3])
    ax.set_xticklabels([])
    ax.tick_params(axis='x', length=0, bottom=False)
    ax.set_ylabel(datLab + " Level", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)

    fr = results_level_analysis["kruskal"]
    title_txt = f"Kruskal-Wallis H({fr['df']})={fr['H']:.2f}, p={fr['p']:.3g}, ε²={fr['epsilon_sq']:.2f}"
    ax.set_title(title_txt,
                    fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_alpha(1)
    ax.spines['left'].set_bounds(min(g_g_levels.min(), g_lp_levels.min(), g_oligo_levels.min()),
                                 max(g_g_levels.max(), g_lp_levels.max(), g_oligo_levels.max()))
    ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(1)
        tick.tick2line.set_alpha(1)
    for label in ax.get_yticklabels():
        label.set_alpha(1)

    # x group labels
    label_y = y_baseline - 0.01
    ax.text(x1, label_y, "G→G", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)
    ax.text(x2, label_y, "G→L/P", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)
    ax.text(x3, label_y, "G→Oligo", ha='center', va='top', fontproperties=ibm_font, fontsize=10,color='midnightblue', rotation = 45)

    fig.subplots_adjust(left=0.22, right=0.95, top=0.82, bottom=0.25)
    plt.tight_layout(pad=0.1)
    plt.show()

    if saveImg:
        fig.savefig(os.path.join(save_dir, f"level_G_G_Vs_G_LP_Vs_G_Oligo.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"level_G_G_Vs_G_LP_Vs_G_Oligo.svg"), format="svg", bbox_inches='tight')

    ###----------------------------------
 # Plot preparation: Bootstrap results
    for i in ("slopes", "levels"):
        if i == "slopes":
            rel_con_glyc = rel_con_glyc_slopes
            rel_con_ox = rel_con_oxphos_slopes

            low_glyc = rel_con_glyc - lower_glyc_slopes
            high_glyc = upper_glyc_slopes - rel_con_glyc
            low_ox = rel_con_ox - lower_oxphos_slopes
            high_ox = upper_oxphos_slopes - rel_con_ox
        else:
            rel_con_glyc = rel_con_glyc_levels
            rel_con_ox = rel_con_oxphos_levels

            low_glyc = rel_con_glyc - lower_glyc_levels
            high_glyc = upper_glyc_levels - rel_con_glyc
            low_ox = rel_con_ox - lower_oxphos_levels
            high_ox = upper_oxphos_levels - rel_con_ox

        fig, ax = plt.subplots(figsize=(1.5, 2.7))

        # Rel. glyc.
        ax.errorbar(2.5, rel_con_glyc, yerr=[[low_glyc], [high_glyc]],
                    fmt='o', capsize=5, color='midnightblue')
        ax.axhline(y=50, color='orangered', linewidth=1, linestyle=':')

        # Rel. ox.
        ax.errorbar(5, rel_con_ox, yerr=[[low_ox], [high_ox]],
                    fmt='o', capsize=5, color='midnightblue')

        label_y = y_baseline - 0.01
        ax.text(2.5, label_y, "Glycolysis", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation= 45)
        ax.text(5, label_y, "OXPHOS", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)
        # Clean spine layout and limits
        ax.set_xlim(2, 8)
        ax.set_ylim(-5, 105)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        for spine in ax.spines.values():
            spine.set_alpha(1)
        #ax.spines['left'].set_bounds(ci_low, ci_high)
        ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)

        # Tick label styling (y-axis only; x will be replaced)
        for tick in ax.yaxis.get_major_ticks():
            tick.tick1line.set_alpha(1)
            tick.tick2line.set_alpha(1)
        for label in ax.get_yticklabels():
            label.set_alpha(1)

        # Remove x ticks and labels
        ax.set_xticks([x1, x2])
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)

        # Y-axis label and title
        ax.set_ylabel("(Mean ATP Contribution [%] \n95 % CI", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
        plt.tight_layout(pad=0.1)
        plt.show()

        # save the plot as png as well as svg (vectorized)
        if saveImg:
            fig.savefig(os.path.join(save_dir, f"{i}_relContr_G_G_Vs_G_LP_Vs_G_Oligo.png"), dpi=300, bbox_inches='tight')
            fig.savefig(os.path.join(save_dir, f"{i}_relContr_G_G_Vs_G_LP_Vs_G_Oligo.svg"), format="svg", bbox_inches='tight')


# ----------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------
# MAIN Function
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Load data
    df_G_G = datapoint_extraction(condition="G_G", which_analysis="slope_pre_post_treatment")
    df_G_LP = datapoint_extraction(condition="G_LP", which_analysis="slope_pre_post_treatment")

    # n of traces per dataset
    n_G_G = np.sum(~np.isnan(df_G_G[f"{cond_lab['G_G']}"].tolist()), axis=0)
    n_G_LP = np.sum(~np.isnan(df_G_LP[f"{cond_lab['G_LP']}"].tolist()), axis=0)


    n_G_Oligo = 9

    n_per_exp = int( round( np.mean( [len(df_G_LP), len(df_G_G), n_G_Oligo]) ) )   # mean n per dataset

    G_G_mean = np.nanmean(df_G_G[f"{cond_lab['G_G']}"].tolist(), axis=0)
    G_LP_mean = np.nanmean(df_G_LP[f"{cond_lab['G_LP']}"].tolist(), axis=0)
    G_Oligo_mean = np.array([1.047103733, 1.045826006, 1.042361964, 1.038418033, 1.035071267, 1.030978239, 1.028004175,
                             1.02593897, 1.024514504, 1.02162491, 1.017945339, 1.014121491, 1.009363157, 1.003633997,
                             0.99889506, 0.998729387, 1.000510009, 1.00110494, 0.99965157, 0.99921198, 0.99741447,
                             0.99071598, 0.979978046, 0.966703631, 0.95074256, 0.930856649, 0.908120283, 0.883587879,
                             0.856721287, 0.828512743, 0.801288209, 0.776910534, 0.755541801, 0.735782311, 0.717441738,
                             0.701083264, 0.686996467, 0.674742935, 0.663012464, 0.652123343, 0.642006443, 0.633468086,
                             0.62605909, 0.619039829, 0.61215421, 0.605376254, 0.598487421, 0.59150497, 0.585878658,
                             0.58098391, 0.577489893, 0.574432392, 0.572141401, 0.570375552, 0.567798942, 0.56577694,
                             0.564193416, 0.5628334, 0.561701068, 0.559988747])

    # sd per dataset
    G_G_sd = np.nanstd(df_G_G[f"{cond_lab['G_G']}"].tolist(), axis=0)
    G_LP_sd = np.nanstd(df_G_LP[f"{cond_lab['G_LP']}"].tolist(), axis=0)
    G_Oligo_sd = np.array([0.027131686, 0.023648167, 0.020756029, 0.021472349, 0.022689638, 0.02064433, 0.019404152,
                        0.018756036, 0.018439713, 0.017111882, 0.018896968, 0.020009059, 0.016680769, 0.014505468,
                        0.00607537, 0.009937233, 0.005705736, 0.006945279, 0.012126367, 0.012288476, 0.018874024,
                        0.022130168, 0.020337758, 0.027220446, 0.041582252, 0.051427088, 0.059843458, 0.066852161,
                        0.076542535, 0.082854376, 0.082121666, 0.078770864, 0.077639457, 0.074769835, 0.073744725,
                        0.069761185, 0.063003665, 0.063252314, 0.062810254, 0.063226829, 0.063733052, 0.061143768,
                        0.062287239, 0.064862976, 0.065851522, 0.068663786, 0.07301382, 0.073534144, 0.073302132,
                        0.076276858, 0.079864434, 0.084189008, 0.086488291, 0.087057939, 0.0885063, 0.088732849,
                        0.087907346, 0.087861573, 0.089171224, 0.091886061])

    # sem per dataset
    G_G_sem = G_G_sd / np.sqrt(n_G_G)
    G_LP_sem = G_LP_sd / np.sqrt(n_G_LP)
    G_Oligo_sem = G_Oligo_sd / np.sqrt(9)

    t_Oligo = np.array([-4.75, -4.5, -4.25, -4, -3.75, -3.5, -3.25, -3, -2.75, -2.5, -2.25, -2, -1.75, -1.5, -1.25,
                        -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25,
                        3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6, 6.25, 6.5, 6.75, 7, 7.25, 7.5, 7.75, 8,
                        8.25, 8.5, 8.75, 9, 9.25, 9.5, 9.75, 10])

    combined_dat = []
    # Combine data from both conditions
    for i in df_G_G[f"{cond_lab['G_G']}"]:
        combined_dat.append(i[:window[0]])  # Use the first part for baseline data
    for j in df_G_LP[f"{cond_lab['G_LP']}"]:
        combined_dat.append(j[:window[0]])  # Use the first part for baseline data

    # Include the initial timepoints for the prediction interval (so it's visible during the initial phase)
    all_timepoints = (np.arange(0, window[1] + window[0]) - window[0]) * (sec_per_frame / 60) #Relative to t0

    # Bootstrap the combined data and estimate the 95% prediction intervals
    ci_lower, ci_upper = bootstrap_linear_regression(combined_dat, n_iterations=10000, ci=95, future_timepoints=all_timepoints, m_future_avg=n_per_exp)

    # Real data points of the baseline condition
    pre_times_one_trace = (
                (np.arange(window[0]) - window[0]) * (sec_per_frame / 60))  # same as all_timepoints[:window[0]]
    pre_timepoints = np.tile(pre_times_one_trace, len(combined_dat))
    y_points = np.concatenate(combined_dat)

    # Visualizing the 95% Prediction Interval with Real Data

    fig, ax = plt.subplots(figsize=(2.95, 2.7))


    # Plot the prediction bounds (lower and upper bounds of the prediction intervals)
    plt.plot(all_timepoints, ci_lower, color='midnightblue', alpha=0.2)
    plt.plot(all_timepoints, ci_upper, color='midnightblue', alpha=0.2)

    # Fill the area between the prediction bounds for the 95% prediction interval
    plt.fill_between(all_timepoints, ci_lower, ci_upper, color="midnightblue", alpha=0.15, label="95% Prediction Interval")

    # plot real baseline datapoints
    #plt.scatter(x=pre_timepoints, y=y_points, color='grey', alpha=0.2)

    # Plot the real data
    plt.plot(all_timepoints, G_G_mean, label="G→G ± SEM", color='midnightblue', alpha=1)
    plt.fill_between(all_timepoints, G_G_mean - G_G_sem, G_G_mean + G_G_sem, color='midnightblue', alpha=0.3)

    plt.plot(all_timepoints, G_LP_mean, label="G→LP ± SEM", color='lightsteelblue', alpha=1)
    plt.fill_between(all_timepoints, G_LP_mean - G_LP_sem, G_LP_mean + G_LP_sem, color='lightsteelblue', alpha=0.3)

    plt.plot(t_Oligo, G_Oligo_mean, label="G→Oligomycin ± SEM", color='orangered', alpha=1)
    plt.fill_between(t_Oligo, G_Oligo_mean - G_Oligo_sem, G_Oligo_mean + G_Oligo_sem, color='orangered', alpha=0.3)

    # Indicate timepoint of condition change
    ax.axvline(0, linestyle=':', color='midnightblue', alpha=0.1)

    # Styling
    plt.xlabel('Time rel. to medium change', fontproperties=ibm_font, fontsize=10, alpha=1)
    plt.ylabel(datLab, fontproperties=ibm_font, fontsize=10, alpha=1)
    plt.title('95% Prediction Interval & Real Data')
    plt.xlim(all_timepoints.min(), all_timepoints.max())
    plt.ylim(min((min(G_LP_mean - G_LP_sem), min(G_LP_mean - G_G_sem), min(G_Oligo_mean - G_Oligo_sem) )) - 0.05,
             max(( max(G_LP_mean + G_LP_sem), max(G_G_mean + G_G_sem), max(G_Oligo_mean + G_Oligo_sem) )) + 0.05)

    # Some spine manipulations for better layout
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.legend()
    plt.show()

    plt.tight_layout(pad=0.2)
    if saveImg:
        fig.savefig(os.path.join(save_dir, "G_G_Vs_G_LP_Vs_G_Oligo_95PI_.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "G_G_Vs_G_LP_Vs_Oligo_95PI_.svg"), format='svg', bbox_inches='tight')


    # Slope Analysis
    level_slope_analysis(df_G_G[f"{cond_lab['G_G']}"].tolist(), df_G_LP[f"{cond_lab['G_LP']}"].tolist(),
                        label=["G_G", "G_LP"])



if __name__ == "__main__":
    main()
