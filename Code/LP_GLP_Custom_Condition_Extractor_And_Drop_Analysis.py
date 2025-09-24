"""
This script serves for the visual and statistical analysis of potential effects of certain metabolic conditions.
- The acute effect of 100 AP stimulation (10 Hz for 10 s).
- The comparison of slopes in multiple conditions.
- The overall change within a specified time window of a certain condition.
- The effect as well as its CIs are estimated using a bootstrap approach
"""

# ----------------------------------------------------------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------------------------------------------------------

# Some relevant global variables
show_points = False
apply_baseline_correction = True
baseline_fit_window = 9 # Baseline correction
slope_fit_window_size_pre = 18
slope_fit_window_size_post = {"G_LP": 12, "LP_GLP": 12}
slope_delay_post =  0
delay_shift = {"G_LP":3, "LP_GLP":3}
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
from scipy.stats import linregress, wilcoxon, friedmanchisquare, rankdata
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score, mean_squared_error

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
cond_lab = {
    "G": "2 mM Glc",
    "LP": "1L / 0.1P",
    "GLP": "2G / 1L / 0.1P",
    "G_LP": "G_to_LP",
    "LP_GLP": "LP_to_GLP"
}

# Ensure that the script can be used for the experiment of interest
run_main = experiment_clean in experiment_folder_map
if not run_main:
    print(f"Unknown experiment: {experiment}. Please add it to experiment_folder_map.")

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

            if cond_lab[condition] in treat_dat.columns:
                series_1 = treat_dat[cond_lab[condition]].values

            # Extract the time of simulation
            stim_col = [col for col in treat_dat.columns if "10 s" in col and "10 Hz" in col]
            if stim_col:
                stim = treat_dat[stim_col[0]].values
            else:
                print(f"Stimulation column not found in {folder_name}.")
                continue

            for i in range(len(series_1)):
                if series_1[i] == 1 and stim[i] == 1:
                    t0_G_LP = i
                    start_G_LP = max(t0_G_LP - t_window_borders["acute_stimulation"][0], 0)
                    end_G_LP = min(t0_G_LP + t_window_borders["acute_stimulation"][1], len(exp_dat))
                    expected_length = t_window_borders["acute_stimulation"][0] + t_window_borders["acute_stimulation"][1]

            if experiment_level:
                avg_trace_G_LP = (exp_dat.iloc[start_G_LP:end_G_LP].mean(axis=1).values if avg_type == "mean"
                             else exp_dat.iloc[start_G_LP:end_G_LP].median(axis=1).values)
                # Normalize
                avg_trace_G_LP /= np.mean(avg_trace_G_LP[t_window_borders["acute_stimulation"][0] - 1: t_window_borders["acute_stimulation"][0] + 1])

                if len(avg_trace_G_LP) == expected_length and not np.all(np.isnan(avg_trace_G_LP)):
                    all_traces.append({"experiment": folder_name, "track_id": f"{avg}", "trace": avg_trace_G_LP})
            else:
                for track in exp_dat.columns:
                    trace = exp_dat[track].iloc[start_G_LP:end_G_LP].values
                    # Normalize
                    trace /= np.mean(trace[t_window_borders["acute_stimulation"][0] - 1:
                                                   t_window_borders["acute_stimulation"][0] + 1])
                    if len(trace) == expected_length:
                        all_traces.append({"experiment": folder_name, "track_id": track, "trace": trace})
                    else:
                        print(f"Trace length mismatch in {folder_name}/{track}: expected {expected_length}, got {len(trace)}")

        # Slope baseline vs treatment: Time window around the transition from one to the other condition (ctrl-treatment)
        elif which_analysis == "slope_pre_post_treatment":

            # 2G
            if cond_lab["G"] in treat_dat.columns:
                series_1 = treat_dat[cond_lab["G"]].values
            else:
                print(f"Control column {cond_lab["G"]} not found and no fallback available in {folder_name}.")
                continue

            # LP
            if cond_lab["LP"] in treat_dat.columns:
               series_2 = treat_dat[cond_lab["LP"]].values
            else:
                print(f"Treatment column '{cond_lab["LP"]}' not found and no fallback available in {folder_name}. Skipping.")
                continue

            # GLP
            if cond_lab["GLP"] in treat_dat.columns:
               series_3 = treat_dat[cond_lab["GLP"]].values
            else:
                print(f"Treatment column '{cond_lab["GLP"]}' not found and no fallback available in {folder_name}. Skipping.")
                continue

            expected_length = t_window_borders["slope_baseline_treatment"][0] + \
                              t_window_borders["slope_baseline_treatment"][1]

            for i in range(len(series_1) - 1):
                if series_1[i] == 1 and series_2[i + 1] == 1 and series_2[i] == 0:
                    t0_G_LP = i + 1
                    start_G_LP = max(t0_G_LP - t_window_borders["slope_baseline_treatment"][0], 0)
                    end_G_LP = min(t0_G_LP + t_window_borders["slope_baseline_treatment"][1], len(exp_dat))

            for j in range(len(series_2) - 1):
                if series_2[j] == 1 and series_3[j + 1] == 1 and series_3[j] == 0:
                    t0_LP_GLP = j + 1
                    start_LP_GLP = max(t0_LP_GLP - t_window_borders["slope_baseline_treatment"][0], 0)
                    end_LP_GLP = min(t0_LP_GLP + t_window_borders["slope_baseline_treatment"][1], len(exp_dat))


            if experiment_level:
                avg_trace_G_LP = (exp_dat.iloc[start_G_LP:end_G_LP].mean(axis=1).values if avg_type == "mean"
                             else exp_dat.iloc[start_G_LP:end_G_LP].median(axis=1).values)
                avg_trace_LP_GLP = (exp_dat.iloc[start_LP_GLP:end_LP_GLP].mean(axis=1).values if avg_type == "mean"
                                  else exp_dat.iloc[start_LP_GLP:end_LP_GLP].median(axis=1).values)

                # Normalize (all against 2 mM Glc, right before changing to LP)
                avg_trace_G_LP /= np.mean(avg_trace_G_LP[t_window_borders["slope_baseline_treatment"][0] - 3:
                                               t_window_borders["slope_baseline_treatment"][0] + 1])
                avg_trace_LP_GLP /= np.mean(avg_trace_G_LP[t_window_borders["slope_baseline_treatment"][0] - 3:
                                               t_window_borders["slope_baseline_treatment"][0] + 1])

                if len(avg_trace_G_LP) != expected_length or len(avg_trace_LP_GLP) != expected_length:
                    print(f"Trace length mismatch in {folder_name} ({avg_type} trace): expected {expected_length}.")
                elif np.all(np.isnan(avg_trace_G_LP)) or np.all(np.isnan(avg_trace_LP_GLP)):
                            print(f"Trace contains only NaNs in {folder_name} ({avg_type} trace), skipping.")
                else:
                    all_traces.append({"experiment": folder_name, "track_id": f"{avg}",
                                       f"{cond_lab["G_LP"]}": avg_trace_G_LP,
                                       f"{cond_lab["LP_GLP"]}": avg_trace_LP_GLP})
            else:
                print("this script is currently only suited for analyses on the experiment level.")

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

#-----------------------------------------------------------------------------------------------------------------------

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

#-----------------------------------------------------------------------------------------------------------------------

# Return slope & intercept of the same fit used for baseline correction.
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

        # "Box", will appear as a line indicating the time window of the treatment.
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

        # Treatment annotation
        ax.text((x0 + x1) / 2, y0 + height / 2, condition,
                ha='center', va='center',
                transform=ax.get_xaxis_transform(),
                fontproperties=font, fontsize=9.5, alpha=1,
                color=color, weight='heavy',
                zorder=2,
                clip_on=False,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5, boxstyle='round,pad=0.2'))

#-----------------------------------------------------------------------------------------------------------------------

# Separate function for plotting the different coditions next to each other
def plot_split_conditions(df, dat_lab=datLab, save_img=saveImg, save_directory=save_dir,
                          file_stem="summary_plot", avg_type=mean_or_median, show_sd=show_sd,
                          apply_correction=True, show_slope_lines=False, suffix="", show_plot=True):

    # Data prep
    traces_LP = np.stack(df["LP"].values)
    traces_GLP = np.stack(df["GLP"].values)

    avg_LP_raw = np.nanmean(traces_LP, axis=0) if avg_type == "mean" else np.nanmedian(traces_LP, axis=0)
    avg_GLP_raw = np.nanmean(traces_GLP, axis=0) if avg_type == "mean" else np.nanmedian(traces_GLP, axis=0)

    stim_idx = t_window_borders["acute_stimulation"][0]

    # baseline fits (on raw)
    fit_LP = get_baseline_fit_params(avg_LP_raw, stim_idx)
    fit_GLP = get_baseline_fit_params(avg_GLP_raw, stim_idx)

    # apply correction if requested (baseline)
    if apply_correction:
        avg_LP = baseline_correction(avg_LP_raw.copy(), stim_idx)
        avg_GLP = baseline_correction(avg_GLP_raw.copy(), stim_idx)
    else:
        avg_LP = avg_LP_raw
        avg_GLP = avg_GLP_raw

    # SD & SEM
    sem_LP = (np.nanstd(traces_LP, axis=0) / np.sqrt(np.sum(~np.isnan(traces_LP), axis=0)))
    sd_LP = np.nanstd(traces_LP, axis=0)
    sem_GLP = (np.nanstd(traces_GLP, axis=0) / np.sqrt(np.sum(~np.isnan(traces_GLP), axis=0)))
    sd_GLP = np.nanstd(traces_GLP, axis=0)

    # time in minutes
    t = np.arange(-t_window_borders["acute_stimulation"][0],
                  t_window_borders["acute_stimulation"][1]) * sec_per_frame / 60

    # figure
    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(2.95, 2.7), sharey=True,
                                   gridspec_kw={'wspace': 0}, constrained_layout=True)

    t_range = (t.min(), t.max())
    add_condition_boxes(ax1, ["CNQX + APV", cond_lab["LP"]], t_range, ibm_font)
    add_condition_boxes(ax2, ["CNQX + APV", cond_lab["GLP"]], t_range, ibm_font)

    fig.supxlabel("Time rel. to stimulus [min]",
                  fontsize=10,
                  fontproperties=ibm_font,
                  color='midnightblue',
                  x=0.575,
                  alpha=1)

    # ymin & ymax
    ymin = min(np.nanmin(avg_LP), np.nanmin(avg_GLP)) - 0.4
    ymax = max(np.nanmax(avg_LP), np.nanmax(avg_GLP)) + 0.4

    # left (ctrl)
    ax1.plot(t, avg_LP, color='midnightblue', label=f"{avg}")
    ax1.fill_between(t, avg_LP - sem_LP, avg_LP + sem_LP, alpha=0.3, color='midnightblue', label="±1 SEM")
    if show_sd:
        ax1.fill_between(t, avg_LP - sd_LP, avg_LP + sd_LP, alpha=0.2, color='lightsteelblue', label="±1 SD")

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
    ax2.plot(t, avg_GLP, color='midnightblue', label=f"{avg}")
    ax2.fill_between(t, avg_GLP - sem_GLP, avg_GLP + sem_GLP, alpha=0.3, color='midnightblue', label="±1 SEM")
    if show_sd:
        ax2.fill_between(t, avg_GLP - sd_GLP, avg_GLP + sd_GLP, alpha=0.2, color='lightsteelblue', label="±1 SD")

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
        frames = np.arange(len(avg_LP_raw))

        # control
        if fit_LP is not None:
            slope_c, intercept_c, r_c, *_ = fit_LP
            y_fit_c = slope_c * frames + intercept_c
            ax1.plot(t, y_fit_c, linestyle=':', color='midnightblue', alpha=0.7,
                     label=f"Linear fit (pre-stimulation)\nSlope={slope_c:.2g}, R²={r_c**2:.2f}")

        # Treatment
        if fit_GLP is not None:
            slope_t, intercept_t, r_t, *_ = fit_GLP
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

# These single plots can be merged with the summarizer.py script. It's essentially the same kind of plot as for the entire dataset.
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

    # function for assigning experiment_ID based filenames
    def _safe_name(s):
        return "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in str(s)).strip().replace(" ", "_")

    # Group by experiment and plot each one
    for exp_name, group in df_merged.groupby("experiment", sort=False):
        if group.empty:
            continue
        df_exp = pd.DataFrame({
            "LP": group["trace_LP"].values,
            "GLP": group["trace_GLP"].values
        })

        # File stem per experiment
        stem = f"{_safe_name(exp_name)}"

        # Plot baseline corrected traces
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

        # Plot raw traces + baseline fit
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
# Analysis of acute stimulation effects. For isolating the stimulation effect, this analysis is performed with baseline corrected data.
def drop_analysis_acute_stimulation(df):
    stim_t_idx = t_window_borders["acute_stimulation"][0]

    # For each expreiment
    drops_LP, drops_GLP = [], []
    for _, row in df.iterrows():
        trace_LP = row["LP"]
        trace_GLP = row["GLP"]

        if apply_baseline_correction:
            trace_LP = baseline_correction(trace_LP, stim_idx=stim_t_idx)
            trace_GLP = baseline_correction(trace_GLP, stim_idx=stim_t_idx)

        if len(trace_LP) <= stim_t_idx + 4 or len(trace_GLP) <= stim_t_idx + 4:
            continue

        # calculate the drop for ctrl
        pre_LP = np.mean(trace_LP[stim_t_idx - 2:stim_t_idx])
        post_LP = np.mean(trace_LP[stim_t_idx + 3:stim_t_idx + 5])
        drop_LP = post_LP - pre_LP
        drop_LP *= 100

        # calculate the drop for treatment
        pre_GLP = np.mean(trace_GLP[stim_t_idx - 2:stim_t_idx])
        post_GLP = np.mean(trace_GLP[stim_t_idx + 3:stim_t_idx + 5])
        drop_GLP = post_GLP - pre_GLP
        drop_GLP *= 100

        # Store data
        drops_LP.append(drop_LP)
        drops_GLP.append(drop_GLP)

    drops_LP = np.array(drops_LP)
    drops_GLP = np.array(drops_GLP)
    n = len(drops_LP)

    # Bootstrap the drop differences
    delta = np.array(drops_LP) - np.array(drops_GLP)
    boot_mean, (ci_low, ci_high) = bootstrap_ci(delta)
    print(f"Bootstrapped drop Δ: {boot_mean:.4f}, CI = [{ci_low:.4f}, {ci_high:.4f}]")

    #Bootstrap drop CIs for each condition
    boot_mean_LP, (ci_low_LP, ci_high_LP) = bootstrap_ci(drops_LP)
    boot_mean_GLP, (ci_low_GLP, ci_high_GLP) = bootstrap_ci(drops_GLP)

    # Prepare and run Wilcoxon test
    mask = ~np.isnan(drops_LP) & ~np.isnan(drops_GLP) & (drops_LP != drops_GLP)
    filtered_ctrl = drops_LP[mask]
    filtered_treatment = drops_GLP[mask]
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
        "Bootstrap mean delta": boot_mean,
        "95% CI low delta": ci_low,
        "95% CI high delta": ci_high,
        "drop mean LP": boot_mean_LP,
        "95% CI low LP": ci_low_LP,
        "95% CI high LP": ci_high_LP,
        "drop mean GLP": boot_mean_GLP,
        "95% CI low GLP": ci_low_GLP,
        "95% CI high GLP": ci_high_GLP,
    }]).to_csv(os.path.join(save_dir, "AcuteDrop_stats_LP_vs_GLP.csv"))

    # Plot preparation: Summary plot
    fig, ax = plt.subplots(figsize=(1.5, 2.7))
    x1, x2 = 0.85, 1.125  # x-positions for the two conditions
    offset = 0.05
    n = len(drops_LP)

    # Paired data lines and points
    for i in range(n):
        ax.plot([x1+offset, x2-offset], [drops_LP[i], drops_GLP[i]],
                color='midnightblue', alpha=0.6, lw=0.8, zorder=1)
    ax.scatter([x1+offset] * n, drops_LP, color='midnightblue', alpha=0.8, s=32, zorder=2)
    ax.scatter([x2-offset] * n, drops_GLP, color='midnightblue', alpha=0.8, s=32, zorder=2)

    bp = ax.boxplot([drops_LP, drops_GLP],
                    positions=[x1 - offset, x2 + offset],
                    widths=0.05,
                    patch_artist=True,
                    boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                    medianprops=dict(color='orangered'),
                    whiskerprops=dict(color='midnightblue', linewidth=1),
                    capprops=dict(color='midnightblue', linewidth=1),
                    flierprops=dict(marker='o', markerfacecolor='midnightblue', markeredgecolor='midnightblue',
                                    alpha=0.3))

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
    ax.spines['left'].set_bounds(min(drops_LP.min(), drops_GLP.min()),
                                 max(drops_LP.max(), drops_GLP.max()))
    ax.tick_params(axis='both', which='major', labelsize=10, length=3, width=0.8)

    # Tick label styling
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(1)
        tick.tick2line.set_alpha(1)
    for label in ax.get_yticklabels():
        label.set_alpha(1)

    # Custom horizontal lines under groups
    y_min = min(drops_LP.min(), drops_GLP.min())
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
    ax.text(x1, label_y, "L/P", ha='center', va='top',
            fontproperties=ibm_font, fontsize=10, color='midnightblue')
    ax.text(x2, label_y, f"G/L/P", ha='center', va='top',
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
        "drop_LP": drops_LP,
        f"drop_GLP": drops_GLP,
        "delta": drops_LP - drops_GLP
    }).to_csv(os.path.join(save_dir, f"paired_drops_LP_Vs_GLP_raw.csv"), index=False)

    # save the plot as png as well as svg (vectorized)
    if saveImg:
        fig.savefig(os.path.join(save_dir, "paired_drops_LP_Vs_GLP.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "paired_drops_LP_Vs_GLP.svg"), format="svg", bbox_inches='tight')

 ###----------------------------------
 # Plot bootstrap results

    # delta
    lowY_delta = boot_mean - ci_low
    highY_delta = ci_high - boot_mean

    # LP
    lowY_LP = boot_mean_LP - ci_low_LP
    highY_LP = ci_high_LP - boot_mean_LP

    # GLP
    lowY_GLP = boot_mean_GLP - ci_low_GLP
    highY_GLP = ci_high_GLP - boot_mean_GLP

    fig, ax = plt.subplots(figsize=(1.5, 2.7))
    # Paired data lines and points
    ax.errorbar(3, boot_mean_LP, yerr=[[lowY_LP], [highY_LP]],
                fmt='o', capsize=5, color='midnightblue')
    ax.errorbar(5, boot_mean_GLP, yerr=[[lowY_GLP], [highY_GLP]],
                fmt='o', capsize=5, color='midnightblue')
    ax.errorbar(7, boot_mean, yerr=[[lowY_delta], [highY_delta]],
                fmt='o', capsize=5, color='midnightblue')

    ax.axhline(y=0, color='orangered', linewidth=1, linestyle=':')

    y_min = 0 - max(abs(ci_low), abs(ci_high))*2
    y_offset = 0.05 * abs(y_min) if y_min != 0 else 0.05
    y_baseline = y_min - y_offset

    label_y = y_baseline - 0.01
    ax.text(3, label_y, "L/P", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue',
            rotation=45)
    ax.text(5, label_y, "G/L/P", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue',
            rotation=45)
    ax.text(7, label_y, "Δ", ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue',
            rotation=45)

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

    # Tick label styling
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
    ax.set_ylabel("Mean ATeam1.03 Difference [%] & 95 % CI", fontsize=10, fontproperties=ibm_font, labelpad=6, alpha=1)
    plt.tight_layout(pad=0.1)
    plt.show()

    # save the plot as png as well as svg (vectorized)
    if saveImg:
        fig.savefig(os.path.join(save_dir, f"bootstr_paired_drops_LP_Vs_GLP.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"bootstr_paired_drops_LP_Vs_GLP.svg"), format="svg", bbox_inches='tight')

# ----------------------------------------------------------------------------------------------------------------------

# Slope analysis plot (separate experiments)
def plot_slope_traces(df, which_trace):
    delay_post = slope_delay_post + delay_shift["G_LP"] if which_trace == cond_lab["G_LP"] else slope_delay_post + delay_shift["LP_GLP"]
    window_post = slope_fit_window_size_post["G_LP"] if which_trace == cond_lab["G_LP"] else slope_fit_window_size_post["LP_GLP"]
    min_r2 = 0.0
    fig, ax = plt.subplots(figsize=(12, 6))
    title = f"Fixed-window slopes before and after {which_trace}."
    for idx, row in df.iterrows():
        trace = row[which_trace]
        n_frames = len(trace)
        t = np.arange(n_frames) * sec_per_frame
        t0_frame = t_window_borders["slope_baseline_treatment"][0]
        t0_sec = t[t0_frame]

        ax.plot(t, trace, alpha=0.4, color='midnightblue', lw=1)
        ax.axvline(t0_sec, color='tomato', linestyle='--', lw=2, alpha=0.6)
        if idx == 0:
            ax.text(t0_sec + 2, np.nanmax(trace), f"+{which_trace}", color='tomato', fontsize=10, fontproperties=ibm_font, va='top', alpha=0.7)

        # pre
        pre_start = t0_frame - window_post; pre_end = t0_frame
        if pre_start >= 0:
            t_pre = t[pre_start:pre_end]; y_pre = trace[pre_start:pre_end]
            if not np.any(np.isnan(y_pre)):
                slope, intercept, r_value, _, _ = linregress(t_pre, y_pre)
                if r_value**2 >= min_r2:
                    y_fit = slope * t_pre + intercept
                    ax.plot(t_pre, y_fit, color='blue', lw=2, alpha=0.8)
                    ax.text(t_pre[-1], y_fit[-1], f"{slope:.2g} | R²={r_value**2:.2f}", color='blue', fontsize=10, ha='left', va='bottom', fontproperties=ibm_font)
        # post
        post_start = t0_frame + delay_post; post_end = post_start + window_post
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
    ax.set_ylabel("Signal (Ateam)", fontproperties=ibm_font, fontsize=14, alpha=0.5)

    ax.grid(ls=':', alpha=0.3, color='lightsteelblue')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    for spine in ax.spines.values(): spine.set_alpha(0.4)
    for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
        tick.tick1line.set_alpha(0.4); tick.tick2line.set_alpha(0.4)

    plt.tight_layout()

    if saveImg:
        fig.savefig(os.path.join(save_dir, f"slope_{which_trace}_fixed_windows.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"slope_{which_trace}_fixed_windows.svg"), format="svg", bbox_inches='tight')

    plt.show()

# ----------------------------------------------------------------------------------------------------------------------
### G_LP vs LP_GLP transition tests
#-----------------------------------------------------------------------------------------------------------------------

# Effect size: Kendall's W from Friedman chi-square
def _kendalls_w(chi2, n, k):
    return chi2 / (n * (k - 1))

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

# Monte Carlo permutation p-value for the Friedman omnibus, since n>=10 is usually to small for proper chi squared method.
def _friedman_p_permutation(X, n_perm=10000, random_state=None):
    # Permute condition order within each subject under H0
    rng = np.random.default_rng(random_state)
    n, k = X.shape
    Q_obs, _ = friedmanchisquare(*[X[:, j] for j in range(k)])
    count = 0
    Xp = X.copy()

    for _ in tqdm(range(n_perm),desc="Monte Carlo: Friedman"):
        for i in range(n):
            Xp[i] = Xp[i, rng.permutation(k)]
        Q_sim, _ = friedmanchisquare(*[Xp[:, j] for j in range(k)])
        if Q_sim >= Q_obs:
            count += 1
    # Add-one correction to avoid zero p-values
    p_perm = (count + 1) / (n_perm + 1)
    return float(Q_obs), float(p_perm)

# Monte Carlo p-value for paired comparisons via sign-flip (Wilcoxon-style)
def wilcoxon_signed_rank_perm_p(delta, n_perm=10000, random_state=None):
    # Remove zero differences
    rng = np.random.default_rng(random_state)
    d = np.asarray(delta)
    d = d[d != 0]
    if d.size == 0:
        return 1.0
    # Rank absolute differences (average for ties)
    ranks = rankdata(np.abs(d), method="average")
    T = ranks.sum()
    W_obs = ranks[d > 0].sum()
    center = abs(W_obs - T / 2.0)
    m = d.size
    count = 0
    for _ in tqdm(range(n_perm), desc="Monte Carlo: Post-Hoc Wilcoxon."):
        # Random sign flips under H0
        signs = rng.integers(0, 2, size=m) * 2 - 1  # -1 or +1
        W_sim = ranks[signs > 0].sum()
        if abs(W_sim - T / 2.0) >= center:
            count += 1
    # Add-one correction
    return float((count + 1) / (n_perm + 1))

def friedman_posthoc_bootstrap(
    pre_G_LP, post_G_LP, pre_LP_GLP, post_LP_GLP,
    ci=0.95, n_boot=10000,
    use_perm_omnibus=True,
    use_perm_posthoc=False,
    n_perm=10000, random_state=None
):
    # Stack data and drop incomplete subjects
    X = np.column_stack([pre_G_LP, post_G_LP, pre_LP_GLP, post_LP_GLP])
    labels = ["pre_G_LP", "post_G_LP", "pre_LP_GLP", "post_LP_GLP"]
    mask = np.all(np.isfinite(X), axis=1)
    X = X[mask]
    n, k = X.shape

    # Omnibus (Friedman)
    if use_perm_omnibus:
        chi2, p_perm = _friedman_p_permutation(X, n_perm=n_perm, random_state=random_state)
        p_chi2 = friedmanchisquare(*[X[:, j] for j in range(k)])[1]
        W = _kendalls_w(chi2, n, k)
        omnibus = {"chi2": float(chi2), "df": k-1, "p_perm": float(p_perm), "p_chi2": float(p_chi2), "kendalls_W": float(W)}
    else:
        chi2, p_chi2 = friedmanchisquare(*[X[:, j] for j in range(k)])
        W = _kendalls_w(chi2, n, k)
        omnibus = {"chi2": float(chi2), "df": k-1, "p": float(p_chi2), "kendalls_W": float(W)}

    # Post-hoc p-values
    try:
        import scikit_posthocs as sp
        if not use_perm_posthoc:
            df_long = pd.DataFrame({
                "subject": np.repeat(np.arange(n), k),
                "condition": np.tile(labels, n),
                "value": X.reshape(-1),
            })
            posthoc_p = sp.posthoc_conover_friedman(
                df_long, y_col="value", block_col="subject",
                group_col="condition", p_adjust="holm"
            )
        else:
            raise ImportError
    except Exception:
        posthoc_p = pd.DataFrame(np.ones((k, k)), index=labels, columns=labels)
        pairs, raw = [], []
        for i in range(k):
            for j in range(i+1, k):
                if use_perm_posthoc:
                    delta = X[:, j] - X[:, i]
                    p = wilcoxon_signed_rank_perm_p(delta, n_perm=n_perm, random_state=random_state)
                else:
                    stat = wilcoxon(X[:, i], X[:, j], zero_method="wilcox",
                                    alternative="two-sided", method="auto")
                    p = stat.pvalue
                pairs.append((i, j))
                raw.append(p)
        adj = _holm_adjust(raw)
        for (i, j), ap in zip(pairs, adj):
            posthoc_p.loc[labels[i], labels[j]] = ap
            posthoc_p.loc[labels[j], labels[i]] = ap

    # Pairwise effects: median delta + bootstrap CI (paired resampling of deltas)
    rows = []
    for i in range(k):
        for j in range(i+1, k):
            delta = X[:, j] - X[:, i]
            median_delta = np.median(delta)
            # Assumes you have bootstrap_ci(delta, n_iterations, statistic, ci, show_progress)
            boot_mean, (lo, hi) = bootstrap_ci(
                delta, n_iterations=n_boot,
                statistic=np.median, ci=int(ci*100),
                show_progress=False
            )
            rows.append({
                "A": labels[i],
                "B": labels[j],
                "median_delta_B_minus_A": float(median_delta),
                f"{int(ci*100)}%_CI_low": float(lo),
                f"{int(ci*100)}%_CI_high": float(hi),
                "p_adj": float(posthoc_p.loc[labels[i], labels[j]])
            })
    pairwise = pd.DataFrame(rows).sort_values("p_adj")
    if "p" not in omnibus:
        omnibus["p"] = omnibus.get("p_perm", omnibus.get("p_chi2"))

    return {"n": n, "friedman": omnibus, "posthoc_p": posthoc_p, "pairwise": pairwise}

def slope_analysis_baseline_vs_treatment(dat, avg_type=mean_or_median):
    min_r2 = slope_min_r2_threshold
    delay = slope_delay_post
    delay_G_LP = delay_shift["G_LP"]
    delay_LP_GLP = delay_shift["LP_GLP"]

    window_post_G_LP = slope_fit_window_size_post["G_LP"]
    window_post_LP_GLP = slope_fit_window_size_post["LP_GLP"]
    slopes = []

    for _, row in dat.iterrows():
        trace_G_LP = row[cond_lab["G_LP"]]
        trace_LP_GLP = row[cond_lab["LP_GLP"]]
        if len(trace_G_LP) == len(trace_LP_GLP):
            n_frames = len(trace_G_LP)

        else:
            print(f"Error: G_LP trace length = {len(trace_LP_GLP)} & G_LP trace length = {len(trace_G_LP)}.")
            return

        t = np.arange(n_frames) * sec_per_frame
        t0_frame = t_window_borders["slope_baseline_treatment"][0]
        pre_start, pre_end = t0_frame - slope_fit_window_size_pre, t0_frame
        post_start_G_LP, post_end_G_LP = t0_frame + delay, t0_frame + delay + window_post_G_LP
        post_start_LP_GLP, post_end_LP_GLP = t0_frame + delay, t0_frame + delay + window_post_LP_GLP

        if pre_start < 0 or post_end_G_LP > n_frames or post_end_LP_GLP > n_frames:
            continue

        ### The faction below is quite monolithic... I will probably use a custom function soon.
        #G_LP
        t_pre_G_LP, y_pre_G_LP = t[pre_start:pre_end], trace_G_LP[pre_start:pre_end]
        t_post_G_LP, y_post_G_LP = (t[post_start_G_LP + delay_G_LP:post_end_G_LP + delay_G_LP],
                                    trace_G_LP[post_start_G_LP + delay_G_LP:post_end_G_LP + delay_G_LP])
        if np.any(np.isnan(y_pre_G_LP)) or np.any(np.isnan(y_post_G_LP)):
            continue
        slope_pre_G_LP, _, r_pre_G_LP, _, _ = linregress(t_pre_G_LP, y_pre_G_LP)
        slope_post_G_LP, _, r_post_G_LP, _, _ = linregress(t_post_G_LP, y_post_G_LP)
        if r_pre_G_LP**2 < min_r2 or r_post_G_LP**2 < min_r2:
            continue

        baseline = np.nanmean(trace_G_LP[:t0_frame])
        if baseline != 0:
            slope_pre_G_LP = slope_pre_G_LP / baseline * 100 * 60
            slope_post_G_LP = slope_post_G_LP / baseline * 100 * 60

        # LP_GLP
        t_pre_LP_GLP, y_pre_LP_GLP = t[pre_start:pre_end], trace_LP_GLP[pre_start:pre_end]
        t_post_LP_GLP, y_post_LP_GLP = (t[post_start_LP_GLP + delay_LP_GLP:post_end_LP_GLP + delay_LP_GLP],
                                        trace_LP_GLP[post_start_LP_GLP + delay_LP_GLP:post_end_LP_GLP + delay_LP_GLP])
        if np.any(np.isnan(y_pre_LP_GLP)) or np.any(np.isnan(y_post_LP_GLP)):
            continue
        slope_pre_LP_GLP, _, r_pre_LP_GLP, _, _ = linregress(t_pre_LP_GLP, y_pre_LP_GLP)
        slope_post_LP_GLP, _, r_post_LP_GLP, _, _ = linregress(t_post_LP_GLP, y_post_LP_GLP)
        if r_pre_LP_GLP**2 < min_r2 or r_post_LP_GLP**2 < min_r2:
            continue

        baseline = np.nanmean(trace_LP_GLP[:t0_frame])
        if baseline != 0:
            slope_pre_LP_GLP = slope_pre_LP_GLP / baseline * 100 * 60
            slope_post_LP_GLP = slope_post_LP_GLP / baseline * 100 * 60
        slopes.append((slope_pre_G_LP, slope_post_G_LP, slope_pre_LP_GLP,slope_post_LP_GLP))

    slopes = np.array(slopes)
    n = len(slopes)
    if n == 0:
        print("No valid slopes for analysis.")
        return

    pre_slopes_G_LP, post_slopes_G_LP = slopes[:, 0], slopes[:, 1]
    pre_slopes_LP_GLP, post_slopes_LP_GLP = slopes[:, 2], slopes[:,3]

    results = friedman_posthoc_bootstrap(
        pre_slopes_G_LP, post_slopes_G_LP,
        pre_slopes_LP_GLP, post_slopes_LP_GLP,
        ci=0.95, n_boot=10000
    )
    print("Friedman:", results["friedman"])
    print("\nPost-hoc (Holm-adjusted p):\n", results["posthoc_p"])
    print("\nPairwise effects:\n", results["pairwise"])

    results["posthoc_p"].to_csv(os.path.join(save_dir, "friedman_posthoc_pvals.csv"), index=True)
    results["pairwise"].to_csv(os.path.join(save_dir, "friedman_pairwise_effects.csv"), index=False)



    # Plot of all conditions:
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    cond_labels = ["pre_G_LP", "post_G_LP", "pre_LP_GLP", "post_LP_GLP"]
    X = np.column_stack([pre_slopes_G_LP, post_slopes_G_LP, pre_slopes_LP_GLP, post_slopes_LP_GLP])
    n = X.shape[0]

    xpos = np.arange(1, 5, 1)  # 1..4
    # lines
    for i in range(n):
        ax.plot(xpos, X[i, :], alpha=0.35, lw=0.8, color='midnightblue', zorder=1)

    # Scatter
    for j in range(4):
        ax.scatter(np.full(n, xpos[j]), X[:, j], s=18, alpha=0.8, color='midnightblue', zorder=2)

    # Boxplots
    bp = ax.boxplot([X[:, j] for j in range(4)],
                    positions=xpos,
                    widths=0.25,
                    patch_artist=True,
                    boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                    medianprops=dict(color='orangered'),
                    whiskerprops=dict(color='midnightblue', linewidth=1),
                    capprops=dict(color='midnightblue', linewidth=1),
                    flierprops=dict(marker='.', markerfacecolor='midnightblue',
                                    markeredgecolor='midnightblue', alpha=0.3))

    for patch in bp['boxes']:
        patch.set_facecolor((0.690, 0.768, 0.870, 0.4))
        patch.set_edgecolor('midnightblue')
        patch.set_linewidth(1)
    fr = results["friedman"]
    title_txt = f"Friedman χ²({fr['df']})={fr['chi2']:.2f}, p={fr['p']:.3g}, W={fr['kendalls_W']:.2f}, n={n}"
    ax.set_title(title_txt, fontproperties=ibm_font, color="midnightblue", pad=10)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["Pre G→LP", "Post G→LP", "Pre LP→GLP", "Post LP→GLP"], rotation=0,
                       fontproperties=ibm_font, fontsize=9, color='midnightblue')
    ax.set_ylabel("Slope (%/min)", fontsize=10, fontproperties=ibm_font, labelpad=6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.tick_params(axis='x', length=0)
    ax.tick_params(axis='y', labelsize=9, length=3, width=0.8)

    fig.subplots_adjust(left=0.22, right=0.97, top=0.80, bottom=0.22)
    plt.tight_layout(pad=0.2)
    plt.show()

    if saveImg:
        fig.savefig(os.path.join(save_dir, "slopes_four_conditions.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "slopes_four_conditions.svg"), format="svg", bbox_inches='tight')


    ###----------------------------------
    # ==== Pairwise median delta and CIs
    pair_df = results["pairwise"].copy()
    pair_df["contrast"] = pair_df["B"] + " – " + pair_df["A"]
    pair_df = pair_df.sort_values("p_adj").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(3.0, 2.8))
    ypos = np.arange(len(pair_df))
    ax.axvline(0.0, color='orangered', linestyle=':', linewidth=1)

    # Error bars
    err_low = pair_df["median_delta_B_minus_A"] - pair_df["95%_CI_low"]
    err_high = pair_df["95%_CI_high"] - pair_df["median_delta_B_minus_A"]
    ax.errorbar(pair_df["median_delta_B_minus_A"], ypos,
                xerr=[err_low, err_high],
                fmt='o', capsize=4, elinewidth=1, lw=0.8, color='midnightblue')

    #labels = contrasts + p_adj
    y_labels = [f"{c}  (pHolm={p:.3g})" for c, p in zip(pair_df["contrast"], pair_df["p_adj"])]
    ax.set_yticks(ypos)
    ax.set_yticklabels(y_labels, fontproperties=ibm_font, fontsize=8, color='midnightblue')

    ax.set_xlabel("Median Δ (B − A)  [%/min]", fontsize=10, fontproperties=ibm_font)
    ax.set_ylim(-0.5, len(pair_df) - 0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout(pad=0.2)
    plt.show()

    if saveImg:
        fig.savefig(os.path.join(save_dir, "pairwise_median_deltas.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "pairwise_median_deltas.svg"), format="svg", bbox_inches='tight')

# ----------------------------------------------------------------------------------------------------------------------
# Sigmoid and paired analysis of transition amplitude and slope (G→LP vs LP→GLP) with Holm correction and fit quality
#-----------------------------------------------------------------------------------------------------------------------
def sigmoid_analysis(dat):

    def sigmoid(t, start_level, end_level, transition_time, transition_rate):
        exp_arg = np.clip((t - transition_time) / transition_rate, -1, 6)
        return start_level + (end_level - start_level) / (1 + np.exp(exp_arg))

    # time
    t0_frame = t_window_borders["slope_baseline_treatment"][0]
    n_frames = len(dat[cond_lab["G_LP"]].values[0])
    t = (np.arange(n_frames) - t0_frame) * sec_per_frame /60

    # steepest slope and difference of initial vs end level initialization
    slopes_G_LP, drops_G_LP = [], []
    slopes_LP_GLP, drops_LP_GLP = [], []

    # fit quality initialization
    r2_G_LP, r2_LP_GLP = [], []
    mse_G_LP, mse_LP_GLP = [], []

    # fit each trace
    for _, row in dat.iterrows():
        for cond, slopes, drops, r2s, mses in [
            (cond_lab["G_LP"], slopes_G_LP, drops_G_LP, r2_G_LP, mse_G_LP),
            (cond_lab["LP_GLP"], slopes_LP_GLP, drops_LP_GLP, r2_LP_GLP, mse_LP_GLP)
        ]:
            y = row[cond]

            if np.any(np.isnan(y)):
                r2s.append(np.nan)
                mses.append(np.nan)
                continue
            try:
                # Set initial parameters for the first try
                start_level0, end_level0 = np.min(y), np.max(y) #Here, min and max values are used as a first guess.
                transition_time0 = t[t0_frame] # This value is most likely to early, but still a good start.
                transition_rate0 = 1.0 # default should be 1 as well.

                bounds = ([np.min(y)-1, np.max(y)-1, t[0], 1e-4],
                          [np.min(y)+1, np.max(y)+1, t[-1], 1e4])

                # extract the optimal parameters (popt)
                popt, _ = curve_fit(sigmoid, t, y,
                                    p0=[start_level0, end_level0, transition_time0, transition_rate0],
                                    bounds=bounds,
                                    maxfev=10000)

                # Use popt for generating the actual sigmoid.
                start_level, end_level, transition_time, transition_rate = popt
                fitted = sigmoid(t, *popt)

                # Determine the overall drops
                drop_pure = end_level - start_level
                drop = drop_pure / start_level
                drop*=100 # % of start

                # Determine the overall drops
                slope = drop_pure / (4 * transition_rate)
                slope /= start_level
                slope *= 100  # %/min

                slopes.append(slope)
                drops.append(drop)

                r2s.append(r2_score(y, fitted))
                mses.append(mean_squared_error(y, fitted))

            except Exception as e:
                print(f"Sigmoid fit failed for {cond}: {e}")
                r2s.append(np.nan)
                mses.append(np.nan)
                continue

    slopes_G_LP = np.array(slopes_G_LP)
    slopes_LP_GLP = np.array(slopes_LP_GLP)

    drops_G_LP = np.array(drops_G_LP)
    drops_LP_GLP = np.array(drops_LP_GLP)

    r2_G_LP = np.array(r2_G_LP)
    r2_LP_GLP = np.array(r2_LP_GLP)
    mse_G_LP = np.array(mse_G_LP)
    mse_LP_GLP = np.array(mse_LP_GLP)

    n = len(slopes_G_LP)

    print(f"Fitted sigmoid to {n} paired subjects.")

    slope_diffs = slopes_G_LP - slopes_LP_GLP
    drop_diffs = drops_G_LP - drops_LP_GLP

    slope_diff_mean, (slope_diffs_ci_low, slope_diffs_ci_high) = bootstrap_ci(slope_diffs)
    drop_diff_mean, (drop_diffs_ci_low, drop_diffs_ci_high) = bootstrap_ci(drop_diffs)

    stat_slope, p_slope = wilcoxon(slopes_G_LP, slopes_LP_GLP)
    stat_drop, p_drop = wilcoxon(drops_G_LP, drops_LP_GLP)

    p_slope_corr, p_drop_corr = _holm_adjust([p_slope, p_drop])

    print(f"Slope Δ mean = {slope_diff_mean:.3g}, CI = [{slope_diffs_ci_low:.3g}, {slope_diffs_ci_high:.3g}]")
    print(f"Drop  Δ mean = {drop_diff_mean:.3g}, CI = [{drop_diffs_ci_low:.3g}, {drop_diffs_ci_high:.3g}]")
    print(f"Wilcoxon slope: W = {stat_slope:.3f}, p = {p_slope_corr:.4g} (Holm)")
    print(f"Wilcoxon drop:  W = {stat_drop:.3f}, p = {p_drop_corr:.4g} (Holm)")

    print("\nFit Quality (R²):")
    print(f"  G→LP  : mean = {np.nanmean(r2_G_LP):.3f}, min = {np.nanmin(r2_G_LP):.3f}")
    print(f"  LP→GLP: mean = {np.nanmean(r2_LP_GLP):.3f}, min = {np.nanmin(r2_LP_GLP):.3f}")

    # save results
    results_df = pd.DataFrame({
        "slope_G_LP": slopes_G_LP,
        "slope_LP_GLP": slopes_LP_GLP,
        "drop_G_LP": drops_G_LP,
        "drop_LP_GLP": drops_LP_GLP,
        "slope_diff": slope_diffs,
        "drop_diff": drop_diffs,
        "r2_G_LP": r2_G_LP,
        "r2_LP_GLP": r2_LP_GLP,
        "mse_G_LP": mse_G_LP,
        "mse_LP_GLP": mse_LP_GLP
    })
    results_df.to_csv(os.path.join(save_dir, "sigmoid_fit_params.csv"), index=False)

    pd.DataFrame([{
        "Wilcoxon W slope": stat_slope,
        "Corrected p slope": p_slope_corr,
        "Wilcoxon W drop": stat_drop,
        "Corrected p drop": p_drop_corr,
        "Slope Δ mean": slope_diff_mean,
        "Slope Δ CI low": slope_diffs_ci_low,
        "Slope Δ CI high": slope_diffs_ci_high,
        "Drop Δ mean": drop_diff_mean,
        "Drop Δ CI low": drop_diffs_ci_low,
        "Drop Δ CI high": drop_diffs_ci_high,
        "n": n
    }]).to_csv(os.path.join(save_dir, "sigmoid_fit_stats.csv"), index=False)

    # plot
    def _plot_paired(vals1, vals2, label1, label2, ylabel, title, fname,
                     mean_diff=None, ci_low=None, ci_high=None):
        fig, ax = plt.subplots(figsize=(1.5, 2.7))
        x1, x2 = 0.85, 1.125
        offset = 0.05
        for i in range(len(vals1)):
            ax.plot([x1+offset, x2-offset], [vals1[i], vals2[i]], color='midnightblue', alpha=0.6, lw=0.8)
        ax.scatter([x1+offset]*len(vals1), vals1, color='midnightblue', alpha=0.8, s=32)
        ax.scatter([x2-offset]*len(vals2), vals2, color='midnightblue', alpha=0.8, s=32)
        ax.boxplot([vals1, vals2],
                   positions=[x1 - offset, x2 + offset],
                   widths=0.05,
                   patch_artist=True,
                   boxprops=dict(facecolor='lightsteelblue', color='midnightblue', linewidth=1),
                   medianprops=dict(color='orangered'),
                   whiskerprops=dict(color='midnightblue', linewidth=1),
                   capprops=dict(color='midnightblue', linewidth=1),
                   flierprops=dict(marker='o', markerfacecolor='midnightblue', markeredgecolor='midnightblue', alpha=0.3))
        ax.set_xticks([x1, x2])
        ax.set_xlim(0.75, 1.25)
        ax.set_xticklabels([])
        ax.set_ylabel(ylabel, fontsize=10, fontproperties=ibm_font, labelpad=6)
        ax.set_title(title, fontproperties=ibm_font, color="midnightblue", pad=15, x=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x', length=0)
        label_y = ax.get_ylim()[0] - 0.05 * abs(ax.get_ylim()[0])
        ax.text(x1, label_y, label1, ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue')
        ax.text(x2, label_y, label2, ha='center', va='top', fontproperties=ibm_font, fontsize=10, color='midnightblue')
        plt.tight_layout(pad=0.1)
        if saveImg:
            fig.savefig(os.path.join(save_dir, f"{fname}.png"), dpi=300, bbox_inches='tight')
            fig.savefig(os.path.join(save_dir, f"{fname}.svg"), format='svg', bbox_inches='tight')
        plt.show()

    _plot_paired(slopes_G_LP, slopes_LP_GLP,
                 "G→L/P", "L/P→G/L/P", "Max Slope [%/min]",
                 f"W={stat_slope:.0f}, pHolm={p_slope_corr:.3g}, n={n}",
                 "sigmoid_slope_comparison")

    _plot_paired(drops_G_LP, drops_LP_GLP,
                 "G→L/P", "L/P→G/L/P", "Overall Change [%]",
                 f"W={stat_drop:.0f}, pHolm={p_drop_corr:.3g}, n={n}",
                 "sigmoid_drop_comparison")


# ----------------------------------------------------------------------------------------------------------------------

# Plot the mean slopes + sd + sem (centered anchor)
def plot_slope_timecourse_summary(
        dat,
        which_trace,
        file_stem="slope_timecourse_summary",
        color_trace="midnightblue",
        color_pre="orangered",
        color_post="orangered"):


    delay_post  = slope_delay_post + delay_shift["G_LP"] if which_trace == cond_lab["G_LP"] else slope_delay_post +delay_shift["LP_GLP"]
    window_post = slope_fit_window_size_post["G_LP"] if which_trace == cond_lab["G_LP"] else slope_fit_window_size_post["LP_GLP"]
    min_r2 = slope_min_r2_threshold

    #traces of the specified time window
    traces = np.stack(dat[which_trace].values)
    mean_trace = np.nanmean(traces, axis=0)
    sem_trace  = np.nanstd(traces, axis=0) / np.sqrt(np.sum(~np.isnan(traces), axis=0))
    sd_trace   = np.nanstd(traces, axis=0)

    n_frames = traces.shape[1]
    t = np.arange(n_frames) * sec_per_frame
    t0_frame = t_window_borders["slope_baseline_treatment"][0]
    t_rel = t - t[t0_frame]

    pre_start,  pre_end  = t0_frame - slope_fit_window_size_pre, t0_frame
    post_start, post_end = t0_frame + delay_post, t0_frame + delay_post + window_post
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

    #  Plot (traces + slopes)
    fig, ax = plt.subplots(figsize=(2.95, 2.7))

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
        fig.savefig(os.path.join(save_dir, f"{file_stem}_{which_trace}.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, f"{file_stem}_{which_trace}.svg"), format='svg', bbox_inches='tight')

    plt.show()

    # save data as csv
    pd.DataFrame({'pre_slopes': pre_slopes,
                  'post_slopes': post_slopes}).to_csv(
        os.path.join(save_dir, f"slope_values_pre_post_{which_trace}.csv"), index=False)

# ----------------------------------------------------------------------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------
# Plot mean traces and sigmoid fits per condition, with optional individual curves
def plot_sigmoid_fits_timecourse_summary(dat, show_single_exp=True):
    from scipy.optimize import curve_fit

    def sigmoid(t, start_level, end_level, transition_time, transition_rate):
        exp_arg = np.clip(-(t - transition_time) / transition_rate, -1, 6)
        return start_level + (end_level - start_level) / (1 + np.exp(exp_arg))

    t0_frame, _ = t_window_borders["slope_baseline_treatment"]
    n_frames = len(dat[cond_lab["G_LP"]].values[0])
    t = (np.arange(n_frames) - t0_frame) * sec_per_frame /60

    traces = {"G→LP": [], "LP→GLP": []}
    fits = {"G→LP": [], "LP→GLP": []}

    for _, row in dat.iterrows():
        for cond_label, cond_key in zip(["G→LP", "LP→GLP"], [cond_lab["G_LP"], cond_lab["LP_GLP"]]):
            y = row[cond_key]
            if np.any(np.isnan(y)):
                continue
            traces[cond_label].append(y)

            try:
                start_level0, end_level0 = np.min(y), np.max(y)
                transition_time0 = t[t0_frame]
                transition_rate0 = 1.0
                bounds = ([np.min(y)-1, np.max(y)-1, t[0], 1e-4],
                          [np.min(y)+1, np.max(y)+1, t[-1], 1e4])
                popt, _ = curve_fit(sigmoid, t, y,
                                    p0=[start_level0, end_level0, transition_time0, transition_rate0],
                                    bounds=bounds,
                                    maxfev=10000)
                fitted = sigmoid(t, *popt)
                fits[cond_label].append(fitted)
            except Exception as e:
                print(f"Fit failed ({cond_label}): {e}")
                continue

    fig, ax = plt.subplots(figsize=(4.5, 2.6))

    for cond_label, color in zip(["G→LP", "LP→GLP"], ['midnightblue', 'darkorange']):
        traces_arr = np.array(traces[cond_label])
        fits_arr = np.array(fits[cond_label])

        trace_mean = np.nanmean(traces_arr, axis=0)
        trace_sem = np.nanstd(traces_arr, axis=0) / np.sqrt(len(traces_arr))

        fit_mean = np.nanmean(fits_arr, axis=0)
        fit_sem = np.nanstd(fits_arr, axis=0) / np.sqrt(len(fits_arr))

        if show_single_exp:
            for single_trace, single_fit in zip(traces_arr, fits_arr):
                ax.plot(t, single_trace, color=color, lw=0.6, alpha=0.25, linestyle='--')
                ax.plot(t, single_fit, color=color, lw=0.6, alpha=0.25)

        ax.plot(t, trace_mean, color=color, lw=1.2, alpha=0.5, linestyle='--', label=f"{cond_label} raw")
        ax.fill_between(t, trace_mean - trace_sem, trace_mean + trace_sem, color=color, alpha=0.15)

        ax.plot(t, fit_mean, color=color, lw=2, label=f"{cond_label} sigmoid")
        ax.fill_between(t, fit_mean - fit_sem, fit_mean + fit_sem, color=color, alpha=0.25)

    ax.set_xlabel("Time relative to transition (min)", fontproperties=ibm_font, fontsize=10, labelpad=6)
    ax.set_ylabel("Signal", fontproperties=ibm_font, fontsize=10, labelpad=6)
    ax.set_title("Mean Trace and Sigmoid Fit per Condition", fontproperties=ibm_font, color="midnightblue", pad=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.legend(frameon=False, prop=ibm_font, fontsize=9)

    plt.tight_layout(pad=0.3)
    if saveImg:
        fig.savefig(os.path.join(save_dir, "sigmoid_fit_trace_summary.png"), dpi=300, bbox_inches='tight')
        fig.savefig(os.path.join(save_dir, "sigmoid_fit_trace_summary.svg"), format='svg', bbox_inches='tight')
    plt.show()

# --------------------------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------------------------------------------------------

def main():
    if not run_main:
        print(f"This script is only designed for the analysis the following expriments: {experiment_folder_map[:]}.")
        sys.exit(1)

    print("Extracting aligned ROI traces...")
    df_LP_around_stim = datapoint_extraction(condition="LP", which_analysis="acute_stimulation")
    df_GLP_around_stim = datapoint_extraction(condition=f"GLP", which_analysis="acute_stimulation")
    df_pre_post_treatment = datapoint_extraction(condition=None, which_analysis="slope_pre_post_treatment")

    print(f"Extracted {len(df_LP_around_stim)} LP traces and {len(df_GLP_around_stim)} GLP traces.")
    df_merged = pd.merge(df_LP_around_stim, df_GLP_around_stim, on=["experiment", "track_id"], suffixes=("_LP", "_GLP"))
    print(f"Matched {len(df_merged)} paired ROIs across conditions.")

    df_out = pd.DataFrame({"LP": df_merged["trace_LP"], "GLP": df_merged["trace_GLP"]})
    output_csv_path = os.path.join(save_dir, f'LP_Vs_GLP_Aligned_Along_Experiments.pkl')
    df_out.to_pickle(output_csv_path)

    # Acute drop analysis
    plot_split_conditions(df_out, apply_correction=True, show_slope_lines=False, suffix="_corrected")
    plot_split_conditions(df_out, apply_correction=False, show_slope_lines=True, suffix="_raw_baselinefit")
    plot_split_conditions_per_experiment(df_merged)
    drop_analysis_acute_stimulation(df_out)

    #----
    # === OLD, replaced by sigmoidal approach below. ===

    #plot_slope_traces(df_pre_post_treatment, cond_lab["G_LP"])
    plot_slope_timecourse_summary(df_pre_post_treatment, cond_lab["G_LP"])
    #plot_slope_traces(df_pre_post_treatment, cond_lab["LP_GLP"])
    #plot_slope_timecourse_summary(df_pre_post_treatment, cond_lab["LP_GLP"])
    #slope_analysis_baseline_vs_treatment(df_pre_post_treatment)
    #----

    # Analysis of G -> LP vs LP->GLP
    sigmoid_analysis(df_pre_post_treatment)
    plot_sigmoid_fits_timecourse_summary(df_pre_post_treatment)

if __name__ == "__main__":
    main()
