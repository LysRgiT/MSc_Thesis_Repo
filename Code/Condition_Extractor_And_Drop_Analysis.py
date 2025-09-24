"""
This script serves for the visual and statistical analysis of potential effects of different metabolic conditions.
- The acute effect of 100 AP stimulation (10 Hz for 10 s).
- The comparison of slopes in baseline vs control conditions.
- The overall change within a specified time window of a certain condition.
- The effect as well as its CIs are estimated using a bootstrap approach.
"""

# ----------------------------------------------------------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------------------------------------------------------

# Some relevant global variables
show_points = False
apply_baseline_correction = True
baseline_fit_window = 12 #Baseline correction
slope_fit_window_size = 12 #Slope analysis
slope_delay_post_stim = 3 #Slope analysis
slope_min_r2_threshold = 0.0
normalize_slope_by_baseline = False

# Packages
import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle
matplotlib.use('Qt5Agg')
from scipy.stats import linregress, wilcoxon

# Imports from settings_and_conditions.py
from settings_and_conditions import (experiment, datLab, saveImg, t_window_borders, analysis_level_exp, mean_or_median,
                                     show_sd, experiment_folder_map, experiment_clean, imaging_rate as sec_per_frame)

avg = "Mean" if mean_or_median != "median" else "Median"

# Folder structure
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
base_dir = os.path.abspath(os.path.join(script_dir, ".."))
repo_dir = os.path.abspath(os.path.join(base_dir, "Data Repository"))
save_dir = os.path.abspath(os.path.join(base_dir, f"ConditionAnalysis\\{experiment}"))
os.makedirs(save_dir, exist_ok=True)  # This creates the folder if needed (does nothing if present)
target_dir = repo_dir + f"\\{experiment}" + "\\Plots_And_NormalizedData"

# Treatment labels
treat_lab = {
    "aoa_boutons": "2 mM Glc + AOA",
    "uk_boutons": "2 mM Glc + UK",
    "arc_glp_boutons": "2G / 1L / 0.1P + AR-C"
}

if experiment_clean == "arc_glp_boutons":
    cond_label = treat_lab[experiment_clean].replace("2G / 1L / 0.1P + ", "")
    control_label = treat_lab[experiment_clean].replace(" + AR-C", "")
else:
    cond_label = treat_lab[experiment_clean].replace("2 mM Glc + ", "")
    control_label = "2 mM Glc"


# Ensure that the script can be used for the experiment of interest
run_main = experiment_clean in experiment_folder_map
if not run_main:
    print(f"Unknown experiment: {experiment}. Please add it to experiment_folder_map.")

# Custom font
font_path = os.path.join(base_dir, "assets", "IBMPlexSans.ttf")
ibm_font = fm.FontProperties(fname=font_path)
fm.fontManager.addfont(font_path)
plt.rcParams['font.family'] = ibm_font.get_name()

# Plot params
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
#-----------------------------------------------------------------------------------------------------------------------

# Depending on the analysis of interest,
# this function can be used for extracting data within the corresponding time windows.
def datapoint_extraction(condition, which_analysis, t_window_borders=t_window_borders, experiment_level=analysis_level_exp, avg_type=mean_or_median):
    all_traces = []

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

        # Extract data from the specified window around the stimulation in a certain condition
        if which_analysis == "acute_stimulation":
            series_1 = None
            stim = None

            if condition in treat_dat.columns:
                series_1 = treat_dat[condition].values
            else:
                fallback_cols = [col for col in treat_dat.columns if cond_label in col]
                if len(fallback_cols) == 1:
                    print(f"Using fallback column '{fallback_cols[0]}' instead of '{condition}'")
                    series_1 = treat_dat[fallback_cols[0]].values
                elif len(fallback_cols) > 1:
                    print(f"Multiple possible fallback columns found for '{cond_label}': {fallback_cols}. Using first one.")
                    print("!!!!!\nEnsure using the correct column. It might be necessary to change the column names.")
                    series_1 = treat_dat[fallback_cols[0]].values
                else:
                    print(f"Column '{condition}' not found and no fallback available in {folder_name}.")
                    continue

            # Extract the time of simulation
            stim_col = [col for col in treat_dat.columns if "10 s" in col and "10 Hz" in col]
            if stim_col:
                stim = treat_dat[stim_col[0]].values
            else:
                print(f"Stimulation column not found in {folder_name}.")
                continue

            for i in range(len(series_1)):
                if series_1[i] == 1 and stim[i] == 1:
                    t0 = i
                    start = max(t0 - t_window_borders["acute_stimulation"][0], 0)
                    end = min(t0 + t_window_borders["acute_stimulation"][1], len(exp_dat))
                    expected_length = t_window_borders["acute_stimulation"][0] + t_window_borders["acute_stimulation"][1]

            if experiment_level:
                avg_trace = (exp_dat.iloc[start:end].mean(axis=1).values if avg_type == "mean"
                             else exp_dat.iloc[start:end].median(axis=1).values)
                # Normalize
                avg_trace /= np.mean(avg_trace[t_window_borders["acute_stimulation"][0]-1 : t_window_borders["acute_stimulation"][0]+1])

                if len(avg_trace) == expected_length and not np.all(np.isnan(avg_trace)):
                    all_traces.append({"experiment": folder_name, "track_id": f"{avg}", "trace": avg_trace})
            else:
                for track in exp_dat.columns:
                    trace = exp_dat[track].iloc[start:end].values
                    # Normalize
                    trace /= np.mean(trace[t_window_borders["acute_stimulation"][0] - 1:
                                                   t_window_borders["acute_stimulation"][0] + 1])
                    if len(trace) == expected_length:
                        all_traces.append({"experiment": folder_name, "track_id": track, "trace": trace})
                    else:
                        print(f"Trace length mismatch in {folder_name}/{track}: expected {expected_length}, got {len(trace)}")

        # Slope baseline vs treatment: Time window around the transition from one to the other condition (ctrl-treatment)
        elif which_analysis == "slope_pre_post_treatment":

            # control
            if "2G / 1L / 0.1P" in treat_dat.columns:
                print("Using 2G / 1L / 0.1P")
                series_1 = treat_dat["2G / 1L / 0.1P"].values
            elif "2 mM Glc" in treat_dat.columns:
                series_1 = treat_dat["2 mM Glc"].values
            else:
                fallback_ctrl = [col for col in treat_dat.columns if "Glc" in col]
                if len(fallback_ctrl) == 1:
                    print(f"Using fallback Glc column '{fallback_ctrl[0]}' instead of '2 mM Glc'")
                    series_1 = treat_dat[fallback_ctrl[0]].values
                else:
                    print(f"Control column '2 mM Glc' not found and no fallback available in {folder_name}.")
                    continue

            # treatment
            treatment_col = treat_lab.get(experiment_clean, None)
            if treatment_col not in treat_dat.columns:
                # partial matching
                fallback_key = treatment_col.split("+")[-1].strip() if treatment_col and "+" in treatment_col else treatment_col
                fallback_cols = [col for col in treat_dat.columns if fallback_key and fallback_key in col]
                if len(fallback_cols) == 1:
                    print(f"Using fallback treatment column '{fallback_cols[0]}' instead of '{treatment_col}'")
                    treatment_col = fallback_cols[0]
                elif len(fallback_cols) > 1:
                    print(f"Multiple fallback treatment columns found for '{fallback_key}': {fallback_cols}. Using first one.")
                    print("!!!!!\nEnsure using the correct column. It might be necessary to change the column names.")
                    treatment_col = fallback_cols[0]
                else:
                    print(f"Treatment column '{treatment_col}' not found and no fallback available in {folder_name}. Skipping.")
                    continue

            series_2 = treat_dat[treatment_col].values

            stim_col = [col for col in treat_dat.columns if "10 s" in col and "10 Hz" in col]
            if stim_col:
                stim = treat_dat[stim_col[0]].values
            else:
                print(f"Stimulation data not found in {folder_name}")
                continue

            for i in range(len(series_1) - 1):
                if series_1[i] == 1 and series_2[i + 1] == 1 and series_2[i] == 0:
                    t0 = i + 1
                    start = max(t0 - t_window_borders["slope_baseline_treatment"][0], 0)
                    end = min(t0 + t_window_borders["slope_baseline_treatment"][1], len(exp_dat))
                    expected_length = t_window_borders["slope_baseline_treatment"][0] + t_window_borders["slope_baseline_treatment"][1]

            if experiment_level:
                avg_trace = (exp_dat.iloc[start:end].mean(axis=1).values if avg_type == "mean"
                             else exp_dat.iloc[start:end].median(axis=1).values)
                # Normalize
                avg_trace /= np.mean(avg_trace[t_window_borders["slope_baseline_treatment"][0] - 2:
                                               t_window_borders["slope_baseline_treatment"][0] ])

                if len(avg_trace) != expected_length:
                    print(f"Trace length mismatch in {folder_name} ({avg_type} trace): expected {expected_length}, got {len(avg_trace)}")
                elif np.all(np.isnan(avg_trace)):
                            print(f"Trace contains only NaNs in {folder_name} ({avg_type} trace), skipping.")
                else:
                    all_traces.append({"experiment": folder_name, "track_id": f"{avg}", "trace": avg_trace})
            else:
                for track in exp_dat.columns:
                    trace = exp_dat[track].iloc[start:end].values

                    # Normalize
                    trace /= np.mean(trace[t_window_borders["slope_baseline_treatment"][0] - 3:
                                                   t_window_borders["slope_baseline_treatment"][0] + 1])

                    if len(trace) == expected_length:
                        all_traces.append({"experiment": folder_name, "track_id": track, "trace": trace})
                    else:
                        print(f"Trace length mismatch in {folder_name}/{track}: expected {expected_length}, got {len(trace)}")

    return pd.DataFrame(all_traces)

#-----------------------------------------------------------------------------------------------------------------------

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

# ----------------------------------------------------------------------------------------------------------------------
# Prediction Interval
# ----------------------------------------------------------------------------------------------------------------------

def bootstrap_linear_regression(
    baseline_data,
    n_iterations=10_000,
    ci=95,
    future_timepoints=None,
    error_model="wild",
    random_state=666,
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
        Predictive noise scaled by 1/sqrt(m).
    """
    rng = np.random.default_rng(random_state)

    y = np.asarray(baseline_data, dtype=float)
    if future_timepoints is None:
        raise ValueError("future_timepoints must be provided for prediction.")
    future_timepoints = np.asarray(future_timepoints, dtype=float)

    if y.ndim != 2:
        raise ValueError("baseline_data must be 2D withh shape (R, T).")

    R, T = y.shape
    m_future_avg = R # how many traces are contributing to the post mean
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
    # ----------------------------------------------------------------------------------------------------------------------#-----------------------------------------------------------------------------------------------------------------------

# Linear baseline fit on pre-stim window and subtraction.
def baseline_correction(trace, stim_idx, fit_window=baseline_fit_window):

    #length of the fit kernel
    fit_start = max(0, stim_idx - fit_window)
    fit_end = stim_idx

    #  Time axis
    t = np.arange(len(trace))

    # Data and time within the kernel
    x_pre = t[fit_start:fit_end]
    y_pre = trace[fit_start:fit_end]

    # Linear regression
    if len(x_pre) < 2 or np.any(np.isnan(y_pre)):
        return
    slope, intercept, *_ = linregress(x_pre, y_pre)
    baseline = slope * t + intercept

    return trace - baseline


# Return slope & intercept of the very same fit used for baseline correction.
# Mostly redundant... Could be merged with baseline_correction()
def get_baseline_fit_params(trace, stim_idx, fit_window=baseline_fit_window):
    fit_start = max(0, stim_idx - fit_window)
    fit_end = stim_idx
    frames = np.arange(len(trace))
    x_pre = frames[fit_start:fit_end]
    y_pre = trace[fit_start:fit_end]
    if len(x_pre) < 2 or np.any(np.isnan(y_pre)):
        return None
    return linregress(x_pre, y_pre)  # slope, intercept, r, p, stderr

#-----------------------------------------------------------------------------------------------------------------------

# These boxes indicate the conditions at the top of each plot.
def add_condition_boxes(ax, conditions, t_range, font, base_y_offset=0.05, height=0.002, spacing=0.0875, color='midnightblue'):
    for i, condition in enumerate(conditions):
        y0 = 1.0 + base_y_offset + i * (height + spacing)
        x0, x1 = t_range
        ax.add_patch(Rectangle(
            (x0, y0), x1 - x0, height,
            transform=ax.get_xaxis_transform(),
            facecolor=color,
            edgecolor=color,
            alpha=1,
            linewidth=1,
            zorder=1,
            clip_on=False
        ))
        ax.text((x0 + x1) / 2, y0 + height / 2, condition,
                ha='center', va='center',
                transform=ax.get_xaxis_transform(),
                fontproperties=font, fontsize=9.5, alpha=1,
                color=color, weight='heavy',
                zorder=2,
                clip_on=False,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5, boxstyle='round,pad=0.2'))

#-----------------------------------------------------------------------------------------------------------------------

# Seperate function for plotting the different coditions next to each other
def plot_split_conditions(df, dat_lab=datLab, save_img=saveImg, save_directory=save_dir,
                          file_stem="summary_plot", avg_type=mean_or_median, show_sd=show_sd,
                          apply_correction=True, show_slope_lines=False, suffix="", show_plot=True):

    # Data prep
    traces_ctrl = np.stack(df["2G_CTRL"].values)
    traces_treatment = np.stack(df["2G_TREATMENT"].values)

    avg_ctrl_raw = np.nanmean(traces_ctrl, axis=0) if avg_type == "mean" else np.nanmedian(traces_ctrl, axis=0)
    avg_treat_raw = np.nanmean(traces_treatment, axis=0) if avg_type == "mean" else np.nanmedian(traces_treatment, axis=0)

    stim_idx = t_window_borders["acute_stimulation"][0]

    # baseline fits (on raw)
    fit_ctrl = get_baseline_fit_params(avg_ctrl_raw, stim_idx)
    fit_treat = get_baseline_fit_params(avg_treat_raw, stim_idx)

    # apply correction if requested (baseline)
    if apply_correction:
        avg_ctrl = baseline_correction(avg_ctrl_raw.copy(), stim_idx)
        avg_treatment = baseline_correction(avg_treat_raw.copy(), stim_idx)
    else:
        avg_ctrl = avg_ctrl_raw
        avg_treatment = avg_treat_raw

    # spread estimates
    sem_ctrl = (np.nanstd(traces_ctrl, axis=0) / np.sqrt(np.sum(~np.isnan(traces_ctrl), axis=0)))
    sd_ctrl = np.nanstd(traces_ctrl, axis=0)
    sem_treatment = (np.nanstd(traces_treatment, axis=0) / np.sqrt(np.sum(~np.isnan(traces_treatment), axis=0)))
    sd_treatment = np.nanstd(traces_treatment, axis=0)

    # time in minutes
    t = np.arange(-t_window_borders["acute_stimulation"][0],
                  t_window_borders["acute_stimulation"][1]) * sec_per_frame / 60

    # figure
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(2.95, 2.7), sharey=True,
                                   gridspec_kw={'wspace': 0}, constrained_layout=True)

    t_range = (t.min(), t.max())
    add_condition_boxes(ax1, ["CNQX + APV", control_label.replace("2 mM ","")], t_range, ibm_font)
    add_condition_boxes(ax2, ["CNQX + APV", control_label.replace("2 mM ",""), cond_label], t_range, ibm_font)

    fig.supxlabel("Time rel. to stimulus [min]",
                  fontsize=10,
                  fontproperties=ibm_font,
                  color='midnightblue',
                  x=0.575,
                  alpha=1)

    # ymin / ymax
    ymin = min(np.nanmin(avg_ctrl), np.nanmin(avg_treatment)) - 0.4
    ymax = max(np.nanmax(avg_ctrl), np.nanmax(avg_treatment)) + 0.4

    # left (ctrl)
    ax1.plot(t, avg_ctrl, color='midnightblue', label=f"{avg}")
    ax1.fill_between(t, avg_ctrl - sem_ctrl, avg_ctrl + sem_ctrl, alpha=0.3, color='midnightblue', label="±1 SEM")
    if show_sd:
        ax1.fill_between(t, avg_ctrl - sd_ctrl, avg_ctrl + sd_ctrl, alpha=0.2, color='lightsteelblue', label="±1 SD")

    ylabel1 = ax1.set_ylabel("ATeam1.03 (normalized)", fontsize=10, fontproperties=ibm_font, labelpad=5)
    ylabel1.set_alpha(1)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xlim(t.min() - 1/6, t.max() + 1/6)
    ax1.grid(ls=':', alpha=0.3, color='lightsteelblue')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # stimulus line
    ax1.plot([0, 0], [ymin, ymax - 0.2], linestyle='--', color='orangered', alpha=0.8)
    ax1.text(0, ymax - 0.175, "10 Hz \n10 s", ha='center', va='bottom', fontsize=10, color='tomato',
             fontweight='bold', fontproperties=ibm_font, zorder=2)

    # right (treat)
    ax2.plot(t, avg_treatment, color='midnightblue', label=f"{avg}")
    ax2.fill_between(t, avg_treatment - sem_treatment, avg_treatment + sem_treatment, alpha=0.3, color='midnightblue', label="±1 SEM")
    if show_sd:
        ax2.fill_between(t, avg_treatment - sd_treatment, avg_treatment + sd_treatment, alpha=0.2, color='lightsteelblue', label="±1 SD")

    ax2.set_ylim(ymin, ymax)
    ax2.set_xlim(t.min() - 1/6, t.max() + 1/6)
    ax2.grid(ls=':', alpha=0.3, color='lightsteelblue')
    ax2.tick_params(left=False, labelleft=False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['left'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    ax2.plot([0, 0], [ymin, ymax - 0.2], linestyle='--', color='orangered', alpha=0.8)
    ax2.text(0, ymax - 0.175, "10 Hz \n10 s", ha='center', va='bottom', fontsize=10, color='tomato',
             fontweight='bold', fontproperties=ibm_font, zorder=2)

    # slope lines (raw mode only)
    if not apply_correction and show_slope_lines:
        frames = np.arange(len(avg_ctrl_raw))

        # control
        if fit_ctrl is not None:
            slope_c, intercept_c, r_c, *_ = fit_ctrl
            y_fit_c = slope_c * frames + intercept_c
            ax1.plot(t, y_fit_c, linestyle=':', color='midnightblue', alpha=0.7,
                     label=f"Linear fit (pre-stimulation)\nSlope={slope_c:.2g}, R²={r_c**2:.2f}")

        # Treatment
        if fit_treat is not None:
            slope_t, intercept_t, r_t, *_ = fit_treat
            y_fit_t = slope_t * frames + intercept_t
            ax2.plot(t, y_fit_t, linestyle=':', color='midnightblue', alpha=0.7,
                     label=f"Linear fit (pre-stimulation)\nSlope={slope_t:.2g}, R²={r_t**2:.2f}")

    # Legends
    #for ax in [ax1, ax2]:
        #handles, labels = ax.get_legend_handles_labels()
        #if handles:
            #leg = ax.legend(handles, labels, loc='lower left', prop=ibm_font)
            #for text in leg.get_texts():
                #text.set_color('midnightblue')

    # save
    if save_img:
        fig.savefig(os.path.join(save_directory, f"{file_stem}{suffix}_side_by_side_stim.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_directory, f"{file_stem}{suffix}_side_by_side_stim.svg"), format='svg')

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

#-----------------------------------------------------------------------------------------------------------------------

def plot_split_conditions_per_experiment(
        df_merged,
        dat_lab=datLab,
        save_img=saveImg,
        base_save_directory=save_dir,
        avg_type=mean_or_median,
        show_sd=show_sd,
        do_corrected=True,
        do_raw_with_baselinefit=True):

    # Create output subfolder
    sep_dir = os.path.join(base_save_directory, "separate_experiments")
    os.makedirs(sep_dir, exist_ok=True)

    # Helper to sanitize experiment names for filenames
    def _safe_name(s):
        return "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in str(s)).strip().replace(" ", "_")

    # Group by experiment and plot each one
    for exp_name, g in df_merged.groupby("experiment", sort=False):
        if g.empty:
            continue

        # Build the same input format expected by plot_split_conditions()
        df_exp = pd.DataFrame({
            "2G_CTRL": g["trace_CTRL"].values,
            "2G_TREATMENT": g["trace_TREATMENT"].values
        })

        # File stem per experiment
        stem = f"{_safe_name(exp_name)}"

        # Produce plots
        if do_corrected:
            plot_split_conditions(
                df_exp,
                dat_lab=dat_lab,
                save_img=save_img,
                save_directory=sep_dir,
                file_stem=stem,
                avg_type=avg_type,
                show_sd=show_sd,
                apply_correction=True,
                show_slope_lines=False,
                suffix="_corrected",
                show_plot=False
            )

        if do_raw_with_baselinefit:
            plot_split_conditions(
                df_exp,
                dat_lab=dat_lab,
                save_img=save_img,
                save_directory=sep_dir,
                file_stem=stem,
                avg_type=avg_type,
                show_sd=show_sd,
                apply_correction=False,
                show_slope_lines=True,
                suffix="_raw_baselinefit",
                show_plot=False
            )

#-----------------------------------------------------------------------------------------------------------------------

def drop_analysis_acute_stimulation(df):
    stim_t_idx = t_window_borders["acute_stimulation"][0]

    # For each expreiment
    drops_ctrl, drops_treatment = [], []
    for _, row in df.iterrows():
        trace_ctrl = row["2G_CTRL"]
        trace_treatment = row["2G_TREATMENT"]
        if apply_baseline_correction:
            trace_ctrl = baseline_correction(trace_ctrl, stim_idx=stim_t_idx)
            trace_treatment = baseline_correction(trace_treatment, stim_idx=stim_t_idx)
        if len(trace_ctrl) <= stim_t_idx + 4 or len(trace_treatment) <= stim_t_idx + 4:
            continue

        # calculate the drop for ctrl
        pre_ctrl = np.mean(trace_ctrl[stim_t_idx - 2:stim_t_idx])
        post_ctrl = np.mean(trace_ctrl[stim_t_idx + 3:stim_t_idx + 5])
        drop_ctrl =post_ctrl - pre_ctrl
        drop_ctrl *= 100

        # calculate the drop for treatment
        pre_treatment = np.mean(trace_treatment[stim_t_idx - 2:stim_t_idx])
        post_treatment = np.mean(trace_treatment[stim_t_idx + 3:stim_t_idx + 5])
        drop_treatment = post_treatment - pre_treatment
        drop_treatment *= 100

        # Fill up the results data
        drops_ctrl.append(drop_ctrl)
        drops_treatment.append(drop_treatment)

    drops_ctrl = np.array(drops_ctrl)
    drops_treatment = np.array(drops_treatment)
    n = len(drops_ctrl)

    # Bootstrap
    delta = np.array(drops_ctrl) - np.array(drops_treatment)
    boot_mean, (ci_low, ci_high) = bootstrap_ci(delta)
    print(f"Bootstrapped drop Δ: {boot_mean:.4f}, CI = [{ci_low:.4f}, {ci_high:.4f}]")

    # Prepare and run Wilcoxon test
    mask = ~np.isnan(drops_ctrl) & ~np.isnan(drops_treatment) & (drops_ctrl != drops_treatment)
    filtered_ctrl = drops_ctrl[mask]
    filtered_treatment = drops_treatment[mask]
    print(f"Wilcoxon test with {len(filtered_ctrl)} non-zero pairs.")
    if len(filtered_ctrl) > 0:
        stat, p = wilcoxon(filtered_ctrl, filtered_treatment)
    else:
        stat, p = np.nan, np.nan
    print(f"Wilcoxon signed-rank test:\nStatistic = {stat:.4f}, p-value = {p:.4e}")

    # Summarize test results
    pd.DataFrame([{
        "Wilcoxon W": stat,
        "Wilcoxon p": p,
        "n": n,
        "Bootstrap mean": boot_mean,
        "95% CI low": ci_low,
        "95% CI high": ci_high
    }]).to_csv(os.path.join(save_dir, f"AcuteDrop_stats_ctrl_vs_{cond_label}.csv"))


    # Plot preparation: Summary plot
    fig, ax = plt.subplots(figsize=(1.5, 2.7))
    x1, x2 = 0.85, 1.125  # x-positions for the two conditions
    offset = 0.05
    n = len(drops_ctrl)

    # Paired data lines and points
    for i in range(n):
        ax.plot([x1+offset, x2-offset], [drops_ctrl[i], drops_treatment[i]],
                color='midnightblue', alpha=0.6, lw=0.8, zorder=1)
    ax.scatter([x1+offset] * n, drops_ctrl, color='midnightblue', alpha=0.8, s=32, zorder=2)
    ax.scatter([x2-offset] * n, drops_treatment, color='midnightblue', alpha=0.8, s=32, zorder=2)

    bp = ax.boxplot([drops_ctrl, drops_treatment],
                    positions=[x1 - offset, x2 + offset],
                    widths=0.05,
                    patch_artist=True,
                    boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                    medianprops=dict(color='orangered'),
                    whiskerprops=dict(color='midnightblue', linewidth=1),
                    capprops=dict(color='midnightblue', linewidth=1),
                    flierprops=dict(marker='o', markerfacecolor='midnightblue', markeredgecolor='midnightblue',
                                    alpha=0.3))

    # Override alpha only on facecolor
    for patch in bp['boxes']:
        patch.set_facecolor('lightsteelblue')
        patch.set_edgecolor('midnightblue')
        patch.set_linewidth(1)
        patch.set_alpha(None)
        patch.set_facecolor((0.690, 0.768, 0.870, 0.4))

    # Clean spine layout and limits
    ax.set_xlim(0.75, 1.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_alpha(1)
    ax.spines['left'].set_bounds(min(drops_ctrl.min(), drops_treatment.min()),
                                 max(drops_ctrl.max(), drops_treatment.max()))
    ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)

    # Tick label styling
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(1)
        tick.tick2line.set_alpha(1)
    for label in ax.get_yticklabels():
        label.set_alpha(1)

    # Custom horizontal lines under groups
    y_min = min(drops_ctrl.min(), drops_treatment.min())
    y_offset = 0.05 * abs(y_min) if y_min != 0 else 0.05
    y_baseline = y_min - y_offset
    ax.hlines(y=y_baseline, xmin=x1 - 1.5*offset, xmax=x1 + 1.5*offset, color='midnightblue', linewidth=1.0)
    ax.hlines(y=y_baseline, xmin=x2 - 1.5*offset, xmax=x2 + 1.5*offset, color='midnightblue', linewidth=1.0)

    # Remove x ticks and labels
    ax.set_xticks([x1, x2])
    ax.set_xticklabels([])
    ax.tick_params(axis='x', length=0)

    # Add custom group labels
    label_y = y_baseline - 0.01
    ax.text(x1, label_y, "Glc", ha='center', va='top',
            fontproperties=ibm_font, fontsize=10, color='midnightblue')
    ax.text(x2, label_y, f"Glc + \n{cond_label}", ha='center', va='top',
            fontproperties=ibm_font, fontsize=10, color='midnightblue')

    # Y-axis label and title
    ax.set_ylabel("ATeam1.03 Change \n[% of Pre-Stimulus]", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
    ax.set_title(f"W = {stat:.0f}, p = {p:.3g}, n = {n}",
                 fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)

    fig.subplots_adjust(left=0.22, right=0.95, top=0.82, bottom=0.25)
    plt.tight_layout(pad=0.1)
    plt.show()

    # save drops as csv
    pd.DataFrame({
        "drop_2G": drops_ctrl,
        f"drop_{cond_label}": drops_treatment,
        "delta": drops_ctrl - drops_treatment
    }).to_csv(os.path.join(save_dir, f"paired_drops_ctrl_vs_{cond_label}.csv"), index=False)

    # save the plot as png as well as svg (vectorized)
    if saveImg:
        fig.savefig(os.path.join(save_dir, f"paired_drops_2G_vs_{cond_label}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"paired_drops_2G_vs_{cond_label}.svg"), format="svg", bbox_inches='tight')



 ###----------------------------------
 # Plot preparation: Bootstrap results
    lowY = boot_mean - ci_low
    highY = ci_high - boot_mean
    fig, ax = plt.subplots(figsize=(1, 2.7))
    # Paired data lines and points
    ax.errorbar(5, boot_mean, yerr=[[lowY], [highY]],
                 fmt='o', capsize=5, color='midnightblue')
    ax.axhline(y=0, color='orangered', linewidth=1, linestyle=':')


    # Clean spine layout and limits
    ax.set_xlim(2, 8)
    ax.set_ylim(0 - max(abs(ci_low), abs(ci_high))*2, 0 + max(abs(ci_low), abs(ci_high))*2)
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
    ax.set_ylabel("Mean Difference & 95 % CI", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
    plt.tight_layout(pad=0.1)
    plt.show()

    # save the plot as png as well as svg (vectorized)
    if saveImg:
        fig.savefig(os.path.join(save_dir, f"bootstr_paired_drops_2G_vs_{cond_label}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"bootstr_paired_drops_2G_vs_{cond_label}.svg"), format="svg", bbox_inches='tight')


# ----------------------------------------------------------------------------------------------------------------------

def drop_analysis_first_vs_last_frames(df):

    # Extract data (ctrl and treatment)
    drops_ctrl, drops_treatment = [], []
    for _, row in df.iterrows():
        trace_ctrl = row["2G_CTRL"]
        trace_treatment = row["2G_TREATMENT"]
        if len(trace_ctrl) < 4 or len(trace_treatment) < 4:
            continue

        # Calculate drops for each condition
        first_ctrl = np.mean(trace_ctrl[:2]); last_ctrl = np.mean(trace_ctrl[-2:])
        first_treat = np.mean(trace_treatment[:2]); last_treat = np.mean(trace_treatment[-2:])

        drops_ctrl.append(last_ctrl - first_ctrl)
        drops_treatment.append(last_treat - first_treat)

    drops_ctrl = np.array(drops_ctrl)
    drops_treatment = np.array(drops_treatment)
    n = len(drops_ctrl)

    # Bootstrap
    delta = np.array(drops_ctrl) - np.array(drops_treatment)
    boot_mean, (ci_low, ci_high) = bootstrap_ci(delta)
    print(f"Bootstrapped Δ (last - first): {boot_mean:.4f}, CI = [{ci_low:.4f}, {ci_high:.4f}]")

    mask = ~np.isnan(drops_ctrl) & ~np.isnan(drops_treatment) & (drops_ctrl != drops_treatment)
    filtered_ctrl = drops_ctrl[mask]; filtered_treatment = drops_treatment[mask]
    print(f"Wilcoxon test with {len(filtered_ctrl)} non-zero pairs.")

    # Prepare and run Wilcoxon test
    if len(filtered_ctrl) > 0:
        stat, p = wilcoxon(filtered_ctrl, filtered_treatment)
    else:
        stat, p = np.nan, np.nan
    print(f"Wilcoxon signed-rank test:\nStatistic = {stat:.4f}, p-value = {p:.4e}")

    # Summarize test results
    pd.DataFrame([{
        "Wilcoxon W": stat,
        "Wilcoxon p": p,
        "n": n,
        "Bootstrap mean": boot_mean,
        "95% CI low": ci_low,
        "95% CI high": ci_high
    }]).to_csv(os.path.join(save_dir, f"firstVSlast_Drop_stats_ctrl_vs_{cond_label}.csv"))

    # Plot
    fig, ax = plt.subplots(figsize=(3, 6))
    x_positions = [0.15, 0.255]
    for i in range(n):
        ax.plot(x_positions, [drops_ctrl[i], drops_treatment[i]], color='midnightblue', alpha=0.2, lw=0.8, zorder=1)
    ax.scatter([x_positions[0]] * n, drops_ctrl, color='midnightblue', alpha=0.25, s=32, zorder=2, label="Single Presynapse")
    ax.scatter([x_positions[1]] * n, drops_treatment, color='midnightblue', alpha=0.25, s=32, zorder=2)

    avg_ctrl = np.mean(drops_ctrl); sem_ctrl = np.std(drops_ctrl, ddof=1) / np.sqrt(n)
    avg_treatment = np.mean(drops_treatment); sem_treatment = np.std(drops_treatment, ddof=1) / np.sqrt(n)

    ax.set_xlim(0.1, 0.31)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(["2G", f"2G + {cond_label}"], fontproperties=ibm_font, fontsize=12, alpha=1)
    ax.set_ylabel("ATeam Change", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
    ax.spines['left'].set_bounds(min(drops_ctrl.min(), drops_treatment.min()), max(drops_ctrl.max(), drops_treatment.max()))
    ax.spines['bottom'].set_bounds(min(x_positions), max(x_positions))
    ax.set_title(f"Wilcoxon Signed-Rank\n(W = {stat:.0f}, p = {p:.3g}, n = {n})", fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)

    ax.grid(ls=':', alpha=0.25, color='midnightblue')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for spine in ax.spines.values():
        spine.set_alpha(0.4)
    ax.tick_params(axis='both', which='major', labelsize=16, length=3, width=0.8)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(0.4); tick.tick2line.set_alpha(0.4)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_alpha(0.5)

    fig.subplots_adjust(left=0.22, right=0.95, top=0.82, bottom=0.25)
    plt.tight_layout(pad=0.1)
    plt.show()

    # save drops as csv
    pd.DataFrame({
        "drop_2G": drops_ctrl,
        f"drop_{cond_label}": drops_treatment,
        "delta": drops_ctrl - drops_treatment
    }).to_csv(os.path.join(save_dir, f"paired_drops_ctrl_vs_{cond_label}_first_vs_last.csv"), index=False)

    # Save plots as png and svg
    if saveImg:
        fig.savefig(os.path.join(save_dir, f"paired_drops_2G_vs_{cond_label}_first_vs_last.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"paired_drops_2G_vs_{cond_label}_first_vs_last.svg"), format="svg", bbox_inches='tight')

# ----------------------------------------------------------------------------------------------------------------------

# Slope analysis plot (separate experiments)
def plot_slope_traces(df, title=f"Fixed-window slopes before and after {cond_label}"):
    window_size = slope_fit_window_size
    delay_post = slope_delay_post_stim
    min_r2 = 0.0
    fig, ax = plt.subplots(figsize=(12, 6))

    for idx, row in df.iterrows():
        trace = row["trace"]
        n_frames = len(trace)
        t = np.arange(n_frames) * sec_per_frame
        t0_frame = t_window_borders["slope_baseline_treatment"][0]
        t0_sec = t[t0_frame]

        ax.plot(t, trace, alpha=0.4, color='midnightblue', lw=1)
        ax.axvline(t0_sec, color='tomato', linestyle='--', lw=2, alpha=0.6)
        if idx == 0:
            ax.text(t0_sec + 2, np.nanmax(trace), f"+{cond_label}", color='tomato', fontsize=10, fontproperties=ibm_font, va='top', alpha=0.7)

        # pre
        pre_start = t0_frame - window_size; pre_end = t0_frame
        if pre_start >= 0:
            t_pre = t[pre_start:pre_end]; y_pre = trace[pre_start:pre_end]
            if not np.any(np.isnan(y_pre)):
                slope, intercept, r_value, _, _ = linregress(t_pre, y_pre)
                if r_value**2 >= min_r2:
                    y_fit = slope * t_pre + intercept
                    ax.plot(t_pre, y_fit, color='blue', lw=2, alpha=0.8)
                    ax.text(t_pre[-1], y_fit[-1], f"{slope:.2g} | R²={r_value**2:.2f}", color='blue', fontsize=10, ha='left', va='bottom', fontproperties=ibm_font)
        # post
        post_start = t0_frame + delay_post; post_end = post_start + window_size
        if post_end <= len(trace):
            t_post = t[post_start:post_end]; y_post = trace[post_start:post_end]
            if not np.any(np.isnan(y_post)):
                slope, intercept, r_value, _, _ = linregress(t_post, y_post)
                if r_value**2 >= min_r2:
                    y_fit = slope * t_post + intercept
                    ax.plot(t_post, y_fit, color='darkorange', lw=2, alpha=0.8)
                    ax.text(t_post[-1], y_fit[-1], f"{slope:.2g} | R²={r_value**2:.2f}", color='darkorange', fontsize=10, ha='left', va='top', fontproperties=ibm_font)

    ax.set_title(title, fontsize=16, fontproperties=ibm_font, color="midnightblue", alpha=0.7)
    ax.set_xlabel("Time [s]", fontproperties=ibm_font, fontsize=14, alpha=0.5)
    ax.set_ylabel(datLab, fontproperties=ibm_font, fontsize=14, alpha=0.5)
    ax.grid(ls=':', alpha=0.3, color='lightsteelblue')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for spine in ax.spines.values(): spine.set_alpha(0.4)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(0.4); tick.tick2line.set_alpha(0.4)
    plt.tight_layout()
    if saveImg:
        fig.savefig(os.path.join(save_dir, "slope_trace_fixed_windows.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "slope_trace_fixed_windows.svg"), format="svg", bbox_inches='tight')
    plt.show()

# ----------------------------------------------------------------------------------------------------------------------

#Statistical analysis (treatment vs control)
def slope_drop_analysis_baseline_vs_treatment(dat, avg_type=mean_or_median):
    window_size = slope_fit_window_size
    min_r2 = slope_min_r2_threshold
    delay_post = slope_delay_post_stim


    pre_post_levels = []
    slopes = []

    for _, row in dat.iterrows():
        trace = row["trace"]
        n_frames = len(trace)
        t = np.arange(n_frames) * sec_per_frame
        t0_frame = t_window_borders["slope_baseline_treatment"][0]

        # Drop
        trace_base_corrected = baseline_correction(trace, t0_frame)
        trace_base_corrected += 1 # Bring baseline back to 1
        pre_level = np.nanmean(trace_base_corrected[t0_frame - 2: t0_frame])
        post_5_level = np.nanmean(trace_base_corrected[t0_frame + 14: t0_frame + 16])

        # Slope
        pre_start, pre_end = t0_frame - window_size, t0_frame
        post_start, post_end = t0_frame + delay_post, t0_frame + delay_post + window_size
        if pre_start < 0 or post_end > len(trace):
            continue
        t_pre, y_pre = t[pre_start:pre_end], trace[pre_start:pre_end]
        t_post, y_post = t[post_start:post_end], trace[post_start:post_end]
        if np.any(np.isnan(y_pre)) or np.any(np.isnan(y_post)):
            continue
        slope_pre, _, r_pre, _, _ = linregress(t_pre, y_pre)
        slope_post, _, r_post, _, _ = linregress(t_post, y_post)
        if r_pre**2 < min_r2 or r_post**2 < min_r2:
            continue

        baseline = np.nanmean(trace[:t0_frame])
        if baseline != 0:
            slope_pre = slope_pre / baseline * 100 * 60
            slope_post = slope_post / baseline * 100 * 60

        pre_post_levels.append((pre_level, post_5_level))
        slopes.append((slope_pre, slope_post))

    pre_post_levels = np.array(pre_post_levels)
    slopes = np.array(slopes)

    if len(slopes) == len(pre_post_levels):
        n = len(slopes)
    else:
        print("Script not ready for different slope and drop n")
        return
    if n == 0:
        print("No valid traces for analysis.")
        return

    for ls in ("level", "slope"):
        print("\n__________")
        print(f"=== {ls} ===")
        if ls == "level":
            pre_dat, post_dat = pre_post_levels[:, 0], pre_post_levels[:, 1]
        else:
            pre_dat, post_dat = slopes[:, 0], slopes[:, 1]

        # Bootstrap delta
        if ls == "level":
            delta = (post_dat - pre_dat) / pre_dat
            delta *= 100
        else:
            delta = post_dat - pre_dat
        boot_mean, (ci_low, ci_high) = bootstrap_ci(delta)
        print(f"Bootstrapped {ls} Δ: {boot_mean:.4f}, CI = [{ci_low:.4f}, {ci_high:.4f}]")


        #   Bootstrap pre and post
        boot_mean_pre, (ci_low_pre, ci_high_pre) = bootstrap_ci(pre_dat)
        print(f"Bootstrapped {ls}: {boot_mean_pre:.4f}, CI = [{ci_low_pre:.4f}, {ci_high_pre:.4f}]")
        boot_mean_post, (ci_low_post, ci_high_post) = bootstrap_ci(post_dat)
        print(f"Bootstrapped {ls}: {boot_mean_post:.4f}, CI = [{ci_low_post:.4f}, {ci_high_post:.4f}]")


        # Wilcoxon test
        stats = wilcoxon(pre_dat, post_dat, alternative='two-sided')
        print(f"Wilcoxon signed-rank test:\nStatistic = {stats.statistic:.4f}, p-value = {stats.pvalue:.4e}")

        # Save stats and values
        pd.DataFrame([{
            "Wilcoxon W": stats.statistic,
            "Wilcoxon p": stats.pvalue,
            "n": n,
            "Bootstrap Δ mean": boot_mean,
            "Δ 95% CI low": ci_low,
            "Δ 95% CI high": ci_high,
            "Bootstrap pre mean": boot_mean_pre,
            "Pre 95% CI low": ci_low_pre,
            "Pre 95% CI high": ci_high_pre,
            "Bootstrap post mean": boot_mean_post,
            "Post 95% CI low": ci_low_post,
            "Post 95% CI high": ci_high_post,
        }]).to_csv(os.path.join(save_dir, f"{ls}_analysis_stats_ctrl_vs_{cond_label}.csv"), index=False)
        pd.DataFrame({
            f"pre_{cond_label}_{ls}": pre_dat,
            f"post_{cond_label}_{ls}": post_dat
        }).to_csv(os.path.join(save_dir, f"{ls}_analysis_pre_vs_post_{cond_label}.csv"), index=False)

        # Plot
        fig, ax = plt.subplots(figsize=(1.5, 2.7))
        x1, x2 = 0.875, 1.125
        offset = 0.05

        for i in range(n):
            ax.plot([x1+offset, x2-offset], [pre_dat[i], post_dat[i]],
                    color='midnightblue', alpha=0.6, lw=0.8, zorder=1)
        ax.scatter([x1+offset] * n, pre_dat, color='midnightblue', alpha=0.8, s=32, zorder=2)
        ax.scatter([x2-offset] * n, post_dat, color='midnightblue', alpha=0.8, s=32, zorder=2)

        bp = ax.boxplot([pre_dat, post_dat],
                        positions=[x1 - offset, x2 + offset],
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

        y_min = min(pre_dat.min(), post_dat.min())
        y_offset = 0.05 * abs(y_min) if y_min != 0 else 0.05
        y_bas = y_min - y_offset
        ax.hlines(y=y_bas, xmin=x1 - 1.5 * offset, xmax=x1 + 1.5 * offset, color='midnightblue', linewidth=1.0)
        ax.hlines(y=y_bas, xmin=x2 - 1.5 * offset, xmax=x2 + 1.5 * offset, color='midnightblue', linewidth=1.0)

        ax.set_xlim(0.75, 1.25)
        ax.set_xticks([x1, x2])
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0, bottom=False)
        if ls == "level":
            lab = datLab
        elif ls == "slope":
            lab = "Slope [%/min]"
        ax.set_ylabel(lab, fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
        ax.set_title(f"W = {stats.statistic:.0f}, p = {stats.pvalue:.3g}, n = {n}",
                     fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        for spine in ax.spines.values():
            spine.set_alpha(1)
        ax.spines['left'].set_bounds(min(pre_dat.min(), post_dat.min()),
                                     max(pre_dat.max(), post_dat.max()))
        ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)
        for tick in ax.yaxis.get_major_ticks():
            tick.tick1line.set_alpha(1)
            tick.tick2line.set_alpha(1)
        for label in ax.get_yticklabels():
            label.set_alpha(1)

        # x group labels
        lab_y = y_bas - 0.01
        ax.text(x1, lab_y, "Pre", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue')
        ax.text(x2, lab_y, "Post", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue')

        fig.subplots_adjust(left=0.22, right=0.95, top=0.82, bottom=0.25)
        plt.tight_layout(pad=0.1)
        plt.show()

        if saveImg:
            fig.savefig(os.path.join(save_dir, f"{ls}_pre_vs_post_{cond_label}.png"), dpi=300, bbox_inches='tight')
            fig.savefig(os.path.join(save_dir, f"{ls}_pre_vs_post_{cond_label}.svg"), format="svg", bbox_inches='tight')

        ###----------------------------------
        # Plot preparation: Bootstrap results
        lowY_pre = boot_mean_pre - ci_low_pre
        highY_pre = ci_high_pre - boot_mean_pre

        lowY_post = boot_mean_post - ci_low_post
        highY_post = ci_high_post - boot_mean_post


        fig, ax = plt.subplots(figsize=(1, 2.7))
        # Paired data lines and points
        ax.errorbar(2.5, boot_mean_pre, yerr=[[lowY_pre], [highY_pre]],
                    fmt='o', capsize=5, color='midnightblue')
        ax.errorbar(5, boot_mean_post, yerr=[[lowY_post], [highY_post]],
                    fmt='o', capsize=5, color='midnightblue')
        if ls == "level":
            ax.axhline(y=1, color='orangered', linewidth=1, linestyle=':')
        else:
            ax.axhline(y=0, color='orangered', linewidth=1, linestyle=':')


        # Clean spine layout and limits
        ax.set_xlim(2, 8)
        if experiment_clean == "aoa_boutons":
            if ls == "level":
                ax.set_ylim(0.8, 1.2)
            else:
                ax.set_ylim(0 - max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*2,
                            0 + max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*2)
        else:
            if ls == "level":
                ax.set_ylim(1 - max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*1.25,
                            1 + max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*1.25)
            else:
                ax.set_ylim(0 - max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*2,
                            0 + max(abs(ci_low_pre), abs(ci_high_pre), abs(ci_low_post), abs(ci_high_post))*2)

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

        # Remove x ticks
        ax.set_xticks([x1, x2])
        ax.set_xticklabels([])
        ax.tick_params(axis='x', length=0)

        y_min = min(lowY_pre, lowY_post)
        y_off = 0.05 * abs(y_min) if y_min != 0 else 0.05
        y_bas = y_min - y_offset
        lab_y = y_bas - 0.01

        ax.text(2.5, lab_y, "Control", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation= 45)
        ax.text(5, lab_y, "Treatment", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue', rotation = 45)


        # Y-axis label and title
        if ls == "level":
            ax.set_ylabel(f"Mean norm. ATeam1.03 & 95 % CI", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
        else:
            ax.set_ylabel("Mean Slope & 95 % CI", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)

        plt.tight_layout(pad=0.1)
        plt.show()

        # save the plot as png as well as svg (vectorized)
        if saveImg:
            fig.savefig(os.path.join(save_dir, f"{ls}_bootstr_2G_vs_{cond_label}.png"), dpi=300, bbox_inches='tight')
            fig.savefig(os.path.join(save_dir, f"{ls}_bootstr_2G_vs_{cond_label}.svg"), format="svg", bbox_inches='tight')


# ----------------------------------------------------------------------------------------------------------------------

# Plot the mean slopes + sd + sem (centered anchor)
def plot_slope_timecourse_summary(
        dat,
        file_stem="slope_timecourse_summary",
        color_trace="midnightblue",
        color_pre="orangered",
        color_post="orangered"):


    window_size = slope_fit_window_size
    delay_post  = slope_delay_post_stim
    min_r2      = slope_min_r2_threshold

    # # Mean traces of the specified time window
    traces = np.stack(dat["trace"].values)  # n_rois x n_frames
    mean_trace = np.nanmean(traces, axis=0)
    sem_trace  = np.nanstd(traces, axis=0) / np.sqrt(np.sum(~np.isnan(traces), axis=0))
    sd_trace   = np.nanstd(traces, axis=0)

    n_frames = traces.shape[1]
    t = np.arange(n_frames) * sec_per_frame
    t0_frame = t_window_borders["slope_baseline_treatment"][0]
    t_rel = t - t[t0_frame]

    # Predict 95% of future data with the assumption of baseline-like behavior.
    pre_traces = traces[:, :t0_frame]
    future_frames = np.arange(n_frames, dtype=float)
    lower_PI, upper_PI = bootstrap_linear_regression(pre_traces, ci=95, future_timepoints=future_frames)

    pre_start,  pre_end  = t0_frame - window_size, t0_frame
    post_start, post_end = t0_frame + delay_post, t0_frame + delay_post + window_size
    if pre_start < 0 or post_end > n_frames:
        print("Window indices out of bounds.")
        return

    x_pre_win  = t_rel[pre_start:pre_end]
    x_post_win = t_rel[post_start:post_end]

    # Centralize time anchor
    x_pre_c  = x_pre_win  - x_pre_win.mean()
    x_post_c = x_post_win - x_post_win.mean()
    pre_ctr_idx  = int(np.argmin(np.abs(x_pre_c)))
    post_ctr_idx = int(np.argmin(np.abs(x_post_c)))

    pre_lines_raw, post_lines_raw = [], []
    pre_slopes, post_slopes = [], []

    for trace in traces:
        if (np.any(np.isnan(trace[pre_start:pre_end])) or
            np.any(np.isnan(trace[post_start:post_end]))):
            continue

        # run linear fit and align the position with the mean data
        s_pre,  b_pre,  r_pre,  _, _ = linregress(x_pre_win,  trace[pre_start:pre_end])
        s_post, b_post, r_post, _, _ = linregress(x_post_win, trace[post_start:post_end])

        if r_pre**2 < min_r2 or r_post**2 < min_r2:
            continue

        if normalize_slope_by_baseline:
            baseline = np.nanmean(trace[:t0_frame])
            if baseline != 0:
                s_pre  /= baseline
                s_post /= baseline

        pre_slopes.append(s_pre)
        post_slopes.append(s_post)

        y_pre_center  = b_pre  + s_pre  * x_pre_win.mean()
        y_post_center = b_post + s_post * x_post_win.mean()

        pre_lines_raw.append(y_pre_center  + s_pre  * x_pre_c)
        post_lines_raw.append(y_post_center + s_post * x_post_c)

    if len(pre_slopes) == 0:
        print("No valid slopes for timecourse summary.")
        return

    pre_lines_raw  = np.vstack(pre_lines_raw)
    post_lines_raw = np.vstack(post_lines_raw)

    common_pre_center  = np.nanmean(pre_lines_raw[:, pre_ctr_idx])
    common_post_center = np.nanmean(post_lines_raw[:, post_ctr_idx])

    pre_lines = pre_lines_raw  - (pre_lines_raw[:, [pre_ctr_idx]] - common_pre_center)
    post_lines = post_lines_raw - (post_lines_raw[:, [post_ctr_idx]] - common_post_center)

    # mean / SD / SEM
    pre_mean = np.nanmean(pre_lines, axis=0)
    pre_sd   = np.nanstd(pre_lines,  axis=0, ddof=1)
    pre_sem  = pre_sd / np.sqrt(pre_lines.shape[0])

    post_mean = np.nanmean(post_lines, axis=0)
    post_sd   = np.nanstd(post_lines,  axis=0, ddof=1)
    post_sem  = post_sd / np.sqrt(post_lines.shape[0])

    #  === Plot (traces + slopes) ===
    fig, ax = plt.subplots(figsize=(2.95, 2.7))

    # Plot baseline prediction intervals (95 %)
    ax.plot(t_rel/60, lower_PI, color='midnightblue', alpha=0.2)
    ax.plot(t_rel/60, upper_PI, color='midnightblue', alpha=0.2)
    ax.fill_between(t_rel/60, lower_PI, upper_PI, color="midnightblue", alpha=0.15, label="95% Prediction Interval")

    # Mean trace
    ax.plot(t_rel/60, mean_trace, color=color_trace, lw=2, label="Mean trace")
    ax.fill_between(t_rel/60, mean_trace - sem_trace, mean_trace + sem_trace,
                    alpha=0.25, color=color_trace, label="± SEM (trace)")
    if show_sd:
        ax.fill_between(t_rel/60, mean_trace - sd_trace, mean_trace + sd_trace,
                        alpha=0.15, color=color_trace, label="± SD (trace)")

    # PRE
    #ax.fill_between(x_pre_win/60, pre_mean - pre_sd,  pre_mean + pre_sd,
    #                color=color_pre,  alpha=0.12, label="Pre slope ± SD")
    #ax.fill_between(x_pre_win/60, pre_mean - pre_sem, pre_mean + pre_sem,
    #                color=color_pre,  alpha=0.22, label="Pre slope ± SEM")
    ax.plot(x_pre_win/60, pre_mean, color=color_pre, #linestyle=':',
            lw=2.5, label=f"Pre mean slope = {np.mean(pre_slopes):.3g}")

    # POST
    #ax.fill_between(x_post_win/60, post_mean - post_sd,  post_mean + post_sd,
    #                color=color_post, alpha=0.12, label="Post slope ± SD")
    #ax.fill_between(x_post_win/60, post_mean - post_sem, post_mean + post_sem,
    #                color=color_post, alpha=0.22, label="Post slope ± SEM")
    ax.plot(x_post_win/60, post_mean, color=color_post, #linestyle=':',
            lw=2.5, label=f"Post mean slope = {np.mean(post_slopes):.3g}")

    # Treatment indicator line
    ax.axvline(0, linestyle='--', color='tomato', alpha=0.8)

    ax.set_xlabel("Time [min]", fontproperties=ibm_font, fontsize=10, alpha=1)
    ax.set_ylabel(datLab, fontproperties=ibm_font, fontsize=10, alpha=1, labelpad=5)
    ax.grid(ls=':', alpha=0.3, color='lightsteelblue')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for spine in ax.spines.values(): spine.set_alpha(1)
    ax.set_ylim(mean_trace.min()-0.4,mean_trace.max()+0.4)

    # Legend
    #handles, labels = ax.get_legend_handles_labels()
    #by_label = dict(zip(labels, handles))
    #leg = ax.legend(by_label.values(), by_label.keys(), frameon=False, prop=ibm_font, loc='best')
    #for text in leg.get_texts():
        #text.set_color('midnightblue')


    # save plot as png and svg
    plt.tight_layout(pad=0.2)
    if saveImg:
        fig.savefig(os.path.join(save_dir, f"{file_stem}_{cond_label}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"{file_stem}_{cond_label}.svg"), format='svg', bbox_inches='tight')

    plt.show()

    # save data as csv
    pd.DataFrame({'pre_slopes': pre_slopes,
                  'post_slopes': post_slopes}).to_csv(
        os.path.join(save_dir, f"slope_values_pre_post_{cond_label}.csv"), index=False)

# --------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------------------------

def main():
    if not run_main:
        print(f"This script is only designed for the analysis the following expriments: {experiment_folder_map[:]}.")
        sys.exit(1)

    print("Extracting aligned ROI traces...")
    df_ctrl_around_stim = datapoint_extraction(condition=control_label, which_analysis="acute_stimulation")
    df_treatment_around_stim = datapoint_extraction(condition=f"{control_label} + {cond_label}", which_analysis="acute_stimulation")
    df_pre_post_treatment = datapoint_extraction(condition=None, which_analysis="slope_pre_post_treatment")

    print(f"Extracted {len(df_ctrl_around_stim)} 2G traces and {len(df_treatment_around_stim)} {cond_label} traces.")
    df_merged = pd.merge(df_ctrl_around_stim, df_treatment_around_stim, on=["experiment", "track_id"], suffixes=("_CTRL", "_TREATMENT"))
    print(f"Matched {len(df_merged)} paired ROIs across conditions.")

    df_out = pd.DataFrame({"2G_CTRL": df_merged["trace_CTRL"], "2G_TREATMENT": df_merged["trace_TREATMENT"]})
    output_csv_path = os.path.join(save_dir, f'2G_vs_{cond_label}_Aligned_Along_Experiments.pkl')
    df_out.to_pickle(output_csv_path)

    #  plots
    plot_split_conditions(df_out, apply_correction=True, show_slope_lines=False, suffix="_corrected")
    plot_split_conditions(df_out, apply_correction=False, show_slope_lines=True, suffix="_raw_baselinefit")

    plot_split_conditions_per_experiment(df_merged)

    drop_analysis_acute_stimulation(df_out)
    drop_analysis_first_vs_last_frames(df_out)
    slope_drop_analysis_baseline_vs_treatment(df_pre_post_treatment)
    #plot_slope_traces(df_pre_post_treatment)
    plot_slope_timecourse_summary(df_pre_post_treatment)

if __name__ == "__main__":
    main()
