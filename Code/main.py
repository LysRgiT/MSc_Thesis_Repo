# === Setup ===
import os
import pandas as pd
import numpy as np
import matplotlib
from pandas import DataFrame

#matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib.colors as mcolors
from tqdm import tqdm
import datetime
import subprocess
import json

from settings_and_conditions import imaging_rate as secs
from settings_and_conditions import saveImg, datLab, initial_baseline, rollingBall_BS, run_avg_apply,author
from settings_and_conditions import y_level, experiment_folder_map, author, experiment_clean, rejection, min_calibration
from settings_and_conditions import generate_treatment_table, reverse_treatment_table_to_dicts, experiment


# extraction of condition means based on the type of experiment
if experiment == "ATP_threshold": from ATP_Threshold_ConditionAnalysis import condition_mean
if experiment == "AOA": from AOA_ConditionAnalysis import condition_mean

# === Set Working Directory to Script Location ===
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# === Define Folder Structure ===
base_dir = os.path.abspath(os.path.join(script_dir, ".."))  # Parent folder
input_dir = os.path.join(base_dir, "CSV_Input")
output_root_dir = os.path.join(base_dir, "Plots_And_NormalizedData")

condition_dir = os.path.join(base_dir, "ConditionAnalysis")
repo_dir_base = os.path.join(base_dir, "Data Repository")

repo_dir_specific = os.path.join(repo_dir_base, experiment_folder_map[experiment_clean], "Plots_And_NormalizedData")
# Create 'Plots' folder if not exists
os.makedirs(output_root_dir, exist_ok=True)

# Set minimum depending on min calibration or not
if min_calibration:
    minimum = 0
else: minimum = 0.4

########################################################################################################################

# === Functions ===
# Heatmap displaying the SNR of each track
def plot_SNR_heatmap(CFP_SNR_table, FRET_SNR_table, cmap, norm, time_in_minutes, output_dir, file_stem):
    fig = plt.figure(figsize=(30, 30))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.2, 1, 1], hspace=0.2)

    # Title
    ax_title = fig.add_subplot(gs[0])
    ax_title.axis("off")
    ax_title.set_title("CFP and FRET Signal-to-Noise Ratio (amplitude units)", fontsize=24, color="midnightblue",
                       pad=20)

    # CFP Heatmap
    ax_cfp = fig.add_subplot(gs[1])
    cax1 = ax_cfp.imshow(
        CFP_SNR_table.T, aspect='auto', cmap=cmap, norm=norm, origin='lower', interpolation='none',
        extent=(time_in_minutes[0], time_in_minutes[-1], -0.5, len(CFP_SNR_table.columns) - 0.5)
    )
    ax_cfp.set_ylabel("CFP - Track", fontsize=16)
    ax_cfp.set_xticks([])
    ax_cfp.set_yticks(range(len(CFP_SNR_table.columns)))
    ax_cfp.set_yticklabels(CFP_SNR_table.columns)

    # FRET Heatmap
    ax_fret = fig.add_subplot(gs[2], sharex=ax_cfp)
    cax2 = ax_fret.imshow(
        FRET_SNR_table.T, aspect='auto', cmap=cmap, norm=norm, origin='lower', interpolation='none',
        extent=(time_in_minutes[0], time_in_minutes[-1], -0.5, len(FRET_SNR_table.columns) - 0.5)
    )
    ax_fret.set_xlabel("Time [min]", fontsize=16)
    ax_fret.set_ylabel("FRET - Track", fontsize=16)
    ax_fret.set_yticks(range(len(FRET_SNR_table.columns)))
    ax_fret.set_yticklabels(FRET_SNR_table.columns)

    # Shared colorbar with custom ticks and labels
    cbar = fig.colorbar(cax1, ax=[ax_cfp, ax_fret], orientation="vertical", shrink=0.6,
                        ticks=[1.5, 4.5, 7.25, 9.25, 11.5, 16.75])
    cbar.ax.set_yticklabels(
        ['Very Bad (<3 dB)', 'Bad (3-6 dB)', 'Moderate (6-8.5 dB)', 'Good (8.5-10 dB)', 'Very Good (10-13 dB)',
         'Excellent (>13 dB)'])
    cbar.set_label("SNR Quality (dB)", fontsize=14)

    plt.tight_layout()
    if saveImg:
        fig.savefig(os.path.join(output_dir, f"{file_stem}_SNR_per_track_heatmap.png"), dpi=300, bbox_inches='tight')
    plt.show()


def plot_overall_SNR(time_in_minutes, CFP_SNR_means, FRET_SNR_means, snr_thresholds, colors, output_dir, file_stem):
    fig, ax = plt.subplots(figsize=(15, 5))

    # Plot mean SNR lines
    ax.plot(time_in_minutes, CFP_SNR_means, label='CFP Mean SNR', color='darkblue', linewidth=2, marker='o')
    ax.plot(time_in_minutes, FRET_SNR_means, label='FRET Mean SNR', color='darkgreen', linewidth=2, marker='o')

    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Mean SNR (dB)')
    ax.set_title('Mean CFP and FRET Signal-to-Noise Ratio (amplitude units)')
    ax.legend()

    # Create a colored background bar for SNR quality along the y-axis
    for i in range(len(snr_thresholds) - 1):
        ax.axhspan(
            snr_thresholds[i], snr_thresholds[i + 1],  # vertical band between thresholds
            xmin=0, xmax=1,  # full width of x-axis
            color=colors[i],
            alpha=0.3
        )

    # Set y-axis limits to cover the whole quality range nicely
    ax.set_ylim(snr_thresholds[0], snr_thresholds[-1])
    if saveImg:
        fig.savefig(os.path.join(output_dir, f"{file_stem}_mean_SNR_plot.png"), dpi=300, bbox_inches='tight')
    plt.show()

# Rejection criteria
def reject_tracks(normrattab, rej=rejection["status"],
                       minimal_signal_threshold=rejection["minimal"]["value"],
                       saturation_threshold=rejection["saturation"]["value"],
                       run_threshold=rejection["run"]["value"],
                       noise_threshold=rejection["ff_noise"]["value"]):
    if not rej:
        print("Rejection disabled — keeping all tracks.")
        all_rejected = False
        return normrattab, [], list(normrattab.columns), all_rejected

    tracks_to_keep = []
    tracks_to_really_keep = []
    tracks_rejected = []
    counter = 0

    top_n_primary = min(12, normrattab.shape[0] // 10)

    for track in normrattab.columns:
        series = normrattab[track].dropna()

        # minimal level filter:
        if not min_calibration:
            series = series.divide(series[-8:-3].mean()) - 1
        peak_median = series.sort_values(ascending=False).head(top_n_primary).median()
        if peak_median < minimal_signal_threshold or series.head(15).median() < minimal_signal_threshold:
            tracks_rejected.append(track)
            counter += 1
            continue

        # Run filter: slope of first 15 frames
        if len(series) >= 15:
            first_15 = series.iloc[:15]
            slope = ( np.polyfit(np.arange(len(first_15)), first_15, 1)[0] / 60 ) #slope in respect to seconds
            if abs(slope) >= run_threshold:
                tracks_rejected.append(track)
                counter += 1
                continue
        else:
            tracks_rejected.append(track)
            counter += 1
            continue

        # Noise filter: frame-to-frame std dev
        if len(series) >= 15:
            diff_std = np.diff(first_15).std()
            except_init_3_matrix = normrattab.iloc[3:19, :]
            median_dat = np.median(except_init_3_matrix.values.flatten())

        if (diff_std / median_dat) > noise_threshold:
            tracks_rejected.append(track)
            counter += 1
            continue

        tracks_to_keep.append(track)

    # saturation (high-end median) filter
    top_n_secondary = min(12, normrattab.shape[0] // 10)
    for track in tracks_to_keep:
        series = normrattab[track].dropna()
        peak_median = series.sort_values(ascending=False).head(top_n_secondary).median()
        if peak_median < saturation_threshold:
            tracks_to_really_keep.append(track)
        else:
            tracks_rejected.append(track)
            counter += 1

    print(f"Rejected: {counter} | Rejected tracks: {tracks_rejected}")
    print(f"Kept: {len(tracks_to_really_keep)} tracks: {tracks_to_really_keep}")
    if len(tracks_to_really_keep) == 0:
        all_rejected = True
    elif len(tracks_to_really_keep) >= 1:
        all_rejected = False

    return normrattab[tracks_to_really_keep], tracks_rejected, tracks_to_really_keep, all_rejected

def run_avg(data, apply=run_avg_apply, window=2):
    if apply:
        return data.copy().rolling(window=window).mean()
    else:
        return data.copy()

# Save normalized data in a csv and xlsx sheet
def save_normalized(data, output_dir, file_stem, img_rate):
    time = np.arange(len(data)) * img_rate * 60
    norm_and_times = data.copy()
    norm_and_times.insert(0, "Time [sec]", time)
    csv_path = output_dir + f"\\_NormalizedRatio.csv"
    norm_and_times.to_csv(csv_path, index=False)

    norm_and_times.to_excel(
        os.path.join(output_dir, "NormalizedRatio.xlsx"),
        engine='xlsxwriter',
        index=False
    )

def save_normalized_running_avg_csv(running_avg, output_dir, file_stem):
    output_csv_path = os.path.join(output_dir, f'{file_stem}NormRunAvg_mean.csv')
    running_avg.to_csv(output_csv_path, index=False)

def save_treatments(data, file_stem, output_dir):
    output_csv_path = os.path.join(output_dir, f'{file_stem}_Treatments.csv')
    data.to_csv(output_csv_path, index=False)
    return data

def plot_summary(data, means, sems, sds, img_rate, conditions, stimulation, rgba_color, output_dir, file_stem,
                 y_lev = y_level):
    fig1, ax1 = plt.subplots(figsize=(20, 10))
    ax1.plot(data.index * img_rate, data.values, label='Running Average', marker='o',
             color="midnightblue")

    ax1.fill_between(
        means.index * img_rate,
        means - sems,
        means + sems,
        color='darkblue', alpha=0.3, label='±1 SEM'
    )
    ax1.fill_between(
        means.index * img_rate,
        means - sds,
        means + sds,
        color='lightsteelblue', alpha=0.3, label='±1 SD'
    )

    occupied_levels = []
    for condition_dict in conditions:
        for lbl, (stim_start, stim_end) in condition_dict.items():

            overlap = True
            while overlap:
                overlap = False
                for prev_start, prev_end, prev_y in occupied_levels:
                    if not (stim_end < prev_start or stim_start > prev_end) and prev_y == y_lev:
                        y_lev += 0.1
                        overlap = True
                        break
            ax1.barh(y=y_lev, width=stim_end - stim_start, left=stim_start, height=0.00025,
                     color='midnightblue', edgecolor='midnightblue', alpha=1)
            ax1.text(x=stim_start, y=y_lev + 0.006, s=lbl,
                     ha='left', va='bottom', fontsize=14, alpha=0.75, color="midnightblue", weight="ultralight")
            occupied_levels.append((stim_start, stim_end, y_lev))

    max_condition_y = max([y for (_, _, y) in occupied_levels], default=1.3)
    data_max = data.max()
    final_y_lim = max(max_condition_y + 0.09, data_max + 0.05 * data_max)

    for stim_dict in stimulation:
        for lbl, t in stim_dict.items():
            if len(t) == 1:
                stim_time = t[0]
                ax1.axvline(x=stim_time, ymin=0, ymax=(y_lev - 0.4) / ax1.get_ylim()[1],
                            color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax1.text(x=stim_time, y=y_lev - 0.42, s=lbl, color='orangered', fontsize=11, ha='center',
                         va='bottom', fontstyle='italic')
            elif len(t) == 2:
                stim_start, stim_end = t
                ax1.axvline(x=stim_start, ymin=0, ymax=(y_lev - 0.4) / ax1.get_ylim()[1],
                            color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax1.axvline(x=stim_end, ymin=0, ymax=(y_lev - 0.4) / ax1.get_ylim()[1],
                            color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax1.axvspan(stim_start, stim_end, ymin=0, ymax=(y_lev - 0.4) / ax1.get_ylim()[1],
                            color='orangered', alpha=0.075)
                ax1.text(x=(stim_start + stim_end) / 2, y=(y_lev - 0.42), s=lbl,
                         color='orangered', fontsize=11, ha='center', va='bottom', fontstyle='italic')

    ax1.set_xlabel('Time [min]', fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
    ax1.set_ylabel(datLab, fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
    ax1.legend(fontsize=14, edgecolor="white", framealpha=1, labelcolor="midnightblue")
    ax1.grid(True, ls=":", color="midnightblue", alpha=0.4)
    ax1.set_ylim(top=final_y_lim, bottom=minimum-0.1)

    for spine in ax1.spines.values():
        spine.set_color(rgba_color)
    ax1.tick_params(axis='both', colors=rgba_color, labelsize=14)
    plt.tight_layout()
    if saveImg:
        fig1.savefig(os.path.join(output_dir, f"{file_stem}_general_mean_sd_sem.png"), dpi=300, bbox_inches='tight')
    plt.show()

def track_slider(data):
    # === Individual tracks: TRACK SLIDER ===
    track_running_averages = data.apply(lambda row: (row.shift(1) + row) / 2, axis=1)
    track_ids = list(track_running_averages.columns)
    n_tracks = len(track_ids)
    initial_track = 0
    return track_running_averages, track_ids, n_tracks, initial_track

def plot_individual_tracks(data, means, sems, sds, ids, init, n_track, img_rate, conditions, stimulation, rgba_color,
                           y_lev = y_level):
    fig, ax = plt.subplots(figsize=(16, 10))
    plt.subplots_adjust(bottom=0.25)

    [line] = ax.plot(data.index * img_rate, data[ids[init]], marker='o', color='midnightblue')

    ax.fill_between(means.index * img_rate, means - sems, means + sems,
                    color='darkblue', alpha=0.3, label='±1 SEM')

    ax.fill_between(means.index * img_rate, means - sds, means + sds,
                    color='lightsteelblue', alpha=0.5, label='±1 SD')

    occupied_levels = []
    for condition_dict in conditions:
        for lbl, (condition_start, condition_end) in condition_dict.items():

            while any(not (condition_end < s or condition_start > e) and l == y_lev for s, e, l in occupied_levels):
                y_lev += 0.1
            ax.barh(y=y_lev, width=condition_end - condition_start, left=condition_start, height=0.005, color='midnightblue', alpha=1)
            ax.text(x=condition_start, y=y_lev + 0.01, s=lbl, ha='left', va='bottom', fontsize=12, weight='ultralight', color='midnightblue', alpha=0.75)
            occupied_levels.append((condition_start, condition_end, y_lev))

    max_condition_y = max([y for (_, _, y) in occupied_levels], default=1.3)
    track_data_max = data.max().max()
    final_y_lim = max(max_condition_y + 0.075, track_data_max + 0.05 * track_data_max)

    for stim_dict in stimulation:
        for lbl, t in stim_dict.items():
            if len(t) == 1:
                ax.axvline(x=t[0], ymin=0, ymax=(y_lev - 0.4) / ax.get_ylim()[1], color='orangered', linestyle='--', linewidth=1.0, alpha=0.7)
                ax.text(x=t[0], y=(y_lev - 0.42), s=lbl, color='orangered', fontsize=10, ha='center', va='bottom', fontstyle='italic')
            elif len(t) == 2:
                condition_start, condition_end = t
                ax.axvline(x=condition_start, ymin=0, ymax=(y_lev - 0.4) / ax.get_ylim()[1], color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax.axvline(x=condition_end, ymin=0, ymax=(y_lev - 0.4) / ax.get_ylim()[1], color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax.axvspan(condition_start, condition_end, ymin=0, ymax=(y_lev - 0.4) / ax.get_ylim()[1], color='orangered', alpha=0.075)
                ax.text(x=(condition_start + condition_end) / 2, y=(y_lev - 0.42), s=lbl, color='orangered', fontsize=10, ha='center', va='bottom', fontstyle='italic')

    ax.set_xlabel('Time [min]', fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
    ax.set_ylabel(datLab, fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
    ax.tick_params(axis='both', colors=rgba_color, labelsize=14)
    ax.legend(fontsize=14, edgecolor="white", framealpha=1, labelcolor="midnightblue")
    ax.grid(True, ls=":", color="midnightblue", alpha=0.4)
    for spine in ax.spines.values():
        spine.set_color(rgba_color)

    ax.set_xlim((min(data.index * img_rate), max(data.index * img_rate)))
    ax.set_ylim(top=final_y_lim)
    title = ax.set_title(f'Track {ids[init]}', fontsize=20, color="midnightblue", alpha=0.4, verticalalignment = "bottom")

    ax.set_xlabel('Time [min]', fontsize=20, color="midnightblue", alpha=0.4)
    ax.set_ylabel(datLab, fontsize=20, color="midnightblue", alpha=0.4)


    ax_slider = plt.axes((0.2, 0.1, 0.6, 0.03))
    slider = Slider(ax_slider, 'Track Index', valmin=0, valmax=n_track - 1, valinit=init, valstep=1)

    def update_slider(val):
        idx = int(slider.val)
        line.set_ydata(data[ids[idx]])
        title.set_text(f'Track {ids[idx]}')
        fig.canvas.draw_idle()

    slider.on_changed(update_slider)
    plt.show()

# === HEATMAP ===
def plot_track_heatmap(data, img_rate, conditions, stimulation, output_dir, file_stem):
    fig = plt.figure(figsize=(30, 30))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.25, 1], hspace=0.05)  # Reduced hspace for less vertical space
    ax_annot = fig.add_subplot(gs[0])
    ax_heatmap = fig.add_subplot(gs[1], sharex=ax_annot)

    # === Time axis in minutes ===
    time_in_min = data.index * img_rate

    v_max = (1.75 if min_calibration else 1.2)
    # Plot Heatmap
    cax = ax_heatmap.imshow(
        data.T, aspect='auto', cmap="inferno", origin='lower', interpolation='none',
        extent=(time_in_min[0], time_in_min[-1], -0.5, len(data.columns) - 0.5),
        vmin=minimum, vmax= v_max
    )

    # Format heatmap axis
    ax_heatmap.set_xlabel('Time [min]', fontsize=20, color="midnightblue", alpha=0.4)
    ax_heatmap.set_ylabel('Track', fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
    ax_heatmap.set_yticks(np.arange(len(data.columns)))
    ax_heatmap.set_yticklabels(data.columns)
    ax_heatmap.grid(False)

    # === Format ticks ===
    xticks = np.linspace(time_in_min[0], time_in_min[-1], 6)
    ax_heatmap.set_xticks(xticks)
    ax_heatmap.set_xticklabels([f"{t:.1f}" for t in xticks])
    for lbl in ax_heatmap.get_xticklabels():
        lbl.set_color("midnightblue")
        lbl.set_alpha(0.5)

    for lbl in ax_heatmap.get_yticklabels():
        lbl.set_color("midnightblue")
        lbl.set_alpha(0.5)

    # === Annotate Top Axis with Conditions ===
    ax_annot.set_xlim(time_in_min[0], time_in_min[-1])
    ax_annot.set_ylim(0, 1)
    ax_annot.axis('off')

    # === Flatten condition data for plotting ===
    flat_conditions = []
    for condition in conditions:
        for lbl, span in condition.items():
            flat_conditions.append((lbl, span[0], span[1]))

    # Plot condition bars stacked vertically
    occupied_levels = []
    bar_height = 0.175  # Adjusted to prevent overlapping
    #text_offset = 0.00  # Positioning labels inside the bars

    for lbl, condition_start, condition_end in flat_conditions:
        # Make sure the condition bars stay within the heatmap time range
        span_start = max(condition_start, time_in_min[0])
        span_end = min(condition_end, time_in_min[-1])

        if span_start >= span_end:
            continue  # Skip invalid spans

        # Assign vertical level for each condition bar
        y_lev = bar_height
        while any(not (span_end < s or span_start > e) and abs(l - y_lev) < 1e-5
                  for s, e, l in occupied_levels):
            y_lev += bar_height + 0.01  # Adjust vertical stacking to avoid overlap

        # Draw condition bar
        ax_annot.axvspan(span_start, span_end, ymin=y_lev, ymax=y_lev + bar_height,
                         color="midnightblue", alpha=0.15)

        # Add label inside the bar (centered)
        label_x_pos = (span_start + span_end) / 2  # Position label at the center of the bar
        ax_annot.text(label_x_pos, y_lev + bar_height / 2, lbl,
                      ha='center', va='center', fontsize=14, color='white', weight="black")

        occupied_levels.append((span_start, span_end, y_lev))

    # === Add stimulation markers ===
    for stim_dict in stimulation:
        for lbl, times in stim_dict.items():
            if len(times) == 1:
                stim_time = times[0]
                ax_annot.axvline(x=stim_time, color='orangered', linestyle='--', linewidth=1.0, alpha=0.7)
                ax_annot.text(stim_time, 1.02, lbl, color='orangered', fontsize=10, ha='center', va='bottom',
                              fontstyle='italic')
            elif len(times) == 2:
                start_time, end_time = times
                ax_annot.axvline(x=start_time, color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax_annot.axvline(x=end_time, color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                ax_annot.axvspan(start_time, end_time, color='orangered', alpha=0.1)
                ax_annot.text((start_time + end_time) / 2, 1.02, lbl, color='orangered', fontsize=10,
                              ha='center', va='bottom', fontstyle='italic')

    # Add color bar
    colorbar = fig.colorbar(cax, ax=ax_heatmap, location="bottom", label='Relative ATP level', shrink=0.20)
    colorbar.set_label(datLab, color='midnightblue', fontsize=14)  # set color
    colorbar.ax.xaxis.label.set_alpha(0.4)

    # Finalize layout
    plt.tight_layout()
    if saveImg:
        fig.savefig(os.path.join(output_dir, f"{file_stem}_heatmap_separateBoutons.png"), dpi=300, bbox_inches='tight')
    plt.show()

def log_run_parameters(log_dir, name, params_dict):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{name}_runlog.txt")

    # Get timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Try to get Git info
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()
    except subprocess.CalledProcessError:
        branch = "N/A"
        commit = "N/A"

    # Write log
    with open(log_path, 'w') as log_file:
        log_file.write(f"Author: {author}\n")
        log_file.write(f"Run Timestamp: {timestamp}\n")
        log_file.write(f"Git Branch: {branch}\n")
        log_file.write(f"Git Commit: {commit}\n\n")
        log_file.write("Run Parameters:\n")
        log_file.write(json.dumps(params_dict, indent=4))

def plot_raw_signals_per_track(CFP_data, FRET_data, norm_ratio_data, all_ids, kept_ids, rejected_ids, output_dir,
                               experiment_id, img_rate, rgba_color, conditions, stimulation):
    raw_trace_dir = os.path.join(output_dir, "single_track_channels_and_ratio")
    os.makedirs(raw_trace_dir, exist_ok=True)
    time_in_min = CFP_data.index * img_rate

    for track_id in tqdm(all_ids, desc="Plotting tracks", unit="track"):
        fig = plt.figure(figsize=(20, 20))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=0.35)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)

        # === Determine rejection status ===
        if track_id in kept_ids:
            status = "ACCEPTED"
            title_color = 'green'
        elif track_id in rejected_ids:
            status = "REJECTED"
            title_color = 'crimson'
        else:
            status = "UNKNOWN"
            title_color = 'gray'

        # === Top subplot: Raw CFP and FRET ===
        ax1.plot(time_in_min, CFP_data[track_id], label='CFP', color='deepskyblue', linewidth=2)
        ax1.plot(time_in_min, FRET_data[track_id], label='FRET', color='darkorange', linewidth=2)

        ax1.set_title(f"Track {track_id} – Raw CFP & FRET [{status}]", fontsize=20, color=title_color, alpha=0.9)
        ax1.set_ylabel('Intensity (a.u.)', fontsize=16, color="midnightblue", alpha=0.4, labelpad=20)
        ax1.tick_params(axis='both', colors=rgba_color, labelsize=14)
        ax1.legend(fontsize=14, edgecolor="white", framealpha=1, labelcolor="midnightblue")
        ax1.grid(True, ls=":", color="midnightblue", alpha=0.4)
        for spine in ax1.spines.values():
            spine.set_color(rgba_color)

        # Annotate conditions in top plot
        occupied_levels = []
        y_lev_top = y_level
        for condition_dict in conditions:
            for lbl, (stim_start, stim_end) in condition_dict.items():
                overlap = True
                while overlap:
                    overlap = False
                    for s, e, y in occupied_levels:
                        if not (stim_end < s or stim_start > e) and y == y_lev_top:
                            y_lev_top += 0.1
                            overlap = True
                            break
                ax1.barh(y=y_lev_top, width=stim_end - stim_start, left=stim_start, height=0.00025,
                         color='midnightblue', edgecolor='midnightblue', alpha=1)
                ax1.text(x=stim_start, y=y_lev_top + 0.006, s=lbl,
                         ha='left', va='bottom', fontsize=14, alpha=0.75, color="midnightblue", weight="ultralight")
                occupied_levels.append((stim_start, stim_end, y_lev_top))

        # Stimulations (top)
        for stim_dict in stimulation:
            for lbl, t in stim_dict.items():
                if len(t) == 1:
                    ax1.axvline(t[0], ymin=0, ymax=(y_lev_top - 0.3) / ax1.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax1.text(t[0], y_lev_top - 0.33, lbl, color='orangered', fontsize=11,
                             ha='center', va='bottom', fontstyle='italic')
                elif len(t) == 2:
                    start, end = t
                    ax1.axvline(start, ymin=0, ymax=(y_lev_top - 0.3) / ax1.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax1.axvline(end, ymin=0, ymax=(y_lev_top - 0.3) / ax1.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax1.axvspan(start, end, ymin=0, ymax=(y_lev_top - 0.3) / ax1.get_ylim()[1],
                                color='orangered', alpha=0.075)
                    ax1.text((start + end) / 2, y_lev_top - 0.33, lbl,
                             color='orangered', fontsize=11, ha='center', va='bottom', fontstyle='italic')

        # Adjust ylim for clean layout
        data_max = max(CFP_data[track_id].max(), FRET_data[track_id].max())
        ax1.set_ylim(top=max(y_lev_top + 0.09, data_max + 0.05 * data_max), bottom=-0.1)

        # === Bottom subplot: Normalized Ratio ===
        norm_trace = norm_ratio_data[track_id].copy()
        norm_trace_smoothed = norm_trace.rolling(window=2).mean() if run_avg_apply else norm_trace

        ax2.plot(time_in_min, norm_trace_smoothed, label='Normalized Ratio', marker='o',
                 color='midnightblue', linewidth=2)

        y_lev_bot = y_level
        occupied_levels = []
        for condition_dict in conditions:
            for lbl, (stim_start, stim_end) in condition_dict.items():
                overlap = True
                while overlap:
                    overlap = False
                    for s, e, y in occupied_levels:
                        if not (stim_end < s or stim_start > e) and y == y_lev_bot:
                            y_lev_bot += 0.1
                            overlap = True
                            break
                ax2.barh(y=y_lev_bot, width=stim_end - stim_start, left=stim_start, height=0.00025,
                         color='midnightblue', edgecolor='midnightblue', alpha=1)
                ax2.text(x=stim_start, y=y_lev_bot + 0.006, s=lbl,
                         ha='left', va='bottom', fontsize=14, alpha=0.75, color="midnightblue", weight="ultralight")
                occupied_levels.append((stim_start, stim_end, y_lev_bot))

        # Stimulations (bottom)
        for stim_dict in stimulation:
            for lbl, t in stim_dict.items():
                if len(t) == 1:
                    ax2.axvline(t[0], ymin=0, ymax=(y_lev_bot - 0.3) / ax2.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax2.text(t[0], y_lev_bot - 0.33, lbl, color='orangered', fontsize=11,
                             ha='center', va='bottom', fontstyle='italic')
                elif len(t) == 2:
                    start, end = t
                    ax2.axvline(start, ymin=0, ymax=(y_lev_bot - 0.3) / ax2.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax2.axvline(end, ymin=0, ymax=(y_lev_bot - 0.3) / ax2.get_ylim()[1],
                                color='orangered', linestyle='--', linewidth=1.0, alpha=0.5)
                    ax2.axvspan(start, end, ymin=0, ymax=(y_lev_bot - 0.3) / ax2.get_ylim()[1],
                                color='orangered', alpha=0.075)
                    ax2.text((start + end) / 2, y_lev_bot - 0.33, lbl,
                             color='orangered', fontsize=11, ha='center', va='bottom', fontstyle='italic')

        ax2.set_xlabel('Time [min]', fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
        ax2.set_ylabel(datLab, fontsize=20, color="midnightblue", alpha=0.4, labelpad=20)
        ax2.tick_params(axis='both', colors=rgba_color, labelsize=14)
        ax2.grid(True, ls=":", color="midnightblue", alpha=0.4)
        ax2.legend(fontsize=14, edgecolor="white", framealpha=1, labelcolor="midnightblue")
        for spine in ax2.spines.values():
            spine.set_color(rgba_color)

        ax2.set_xlim((min(time_in_min), max(time_in_min)))
        ax2.set_ylim(bottom=-0.1)

        plt.tight_layout()
        if saveImg:
            filename = f"{experiment_id}_raw_plus_ratio_track_{track_id}.png"
            fig.savefig(raw_trace_dir + "\\" +filename, dpi=300, bbox_inches='tight')
        plt.close()



########################################################################################################################

def main():
    for filename in os.listdir(input_dir):
        if filename.endswith(".csv"):
            os.makedirs(repo_dir_specific, exist_ok=True)
            filepath = os.path.join(input_dir, filename)
            file_stem = os.path.splitext(filename)[0].strip()
            experiment_id = file_stem.replace(".czi",
                                              "").replace("fixed_",
                                                          "").replace("tracked_",
                                                                      "").replace("Results_ ",
                                                                                  "").replace("Results_", "").strip()

            if "fixed" in file_stem:
                out_id = f"plots_fixed_Results_ {experiment_id}.czi"
            elif "tracked" in file_stem:
                out_id = f"plots_tracked_Results_ {experiment_id}.czi"
            else:
                out_id = f"plots_Results_ {experiment_id}.czi"

            output_dir = os.path.join(repo_dir_base, experiment_folder_map[experiment_clean], "Plots_And_NormalizedData", out_id)

            os.makedirs(output_dir, exist_ok=True)
            background_dir = os.path.join(repo_dir_base, experiment_folder_map[experiment_clean], "Extracted_Data",
                                          f"out_{experiment_id}.czi")
            treatment_table_exist = False
            # Check if this experiment was already analyzed before. If yes, the treatment table will be used from the data repository instead of creating a new table.
            for folder in os.listdir(repo_dir_specific):
                treatment_table_path = os.path.join(repo_dir_specific, folder)
                if os.path.isdir(treatment_table_path) and experiment_id in folder:

                    for filename_2 in os.listdir(treatment_table_path):
                        if filename_2.endswith("Treatments.csv"):
                            treatment_table_exist = True
                            treatment_table_file = os.path.join(treatment_table_path, filename_2)
                            treatment_table = pd.read_csv(treatment_table_file)
                            print(
                                f"experiment {experiment_id} has already been analyzed. Using the pre-generated treatment table.")
      


            os.makedirs(output_dir, exist_ok=True)
            # === Load and process the CSV file ===
            df = pd.read_csv(filepath)

            pivot = df.pivot_table(index=['Track', 'Frame'], columns='Channel', values='Mean').reset_index()
            background_means = pd.read_csv(os.path.join(background_dir, "Background_Means.csv"))

            # BG Means
            bg = background_means[["Frame", "Channel", "Mean"]].copy()
            bg["Frame"] -= 1
            bg_wide = bg.pivot(index="Frame", columns="Channel", values="Mean").reset_index()
            bg_structured = bg_wide[["Frame", "CFP", "FRET"]]
            bg_structured_renamed = bg_structured.rename(columns={
                "CFP": "CFP_bg",
                "FRET": "FRET_bg"
            })

            # BG StdDev
            bgSD = background_means[["Frame", "Channel", "StdDev"]].copy()
            bgSD["Frame"] -= 1
            bgSD_wide = bgSD.pivot(index="Frame", columns="Channel", values="StdDev").reset_index()
            bgSD_structured = bgSD_wide[["Frame", "CFP", "FRET"]]

            bgSD_structured_renamed = bgSD_structured.rename(columns={
                "CFP": "CFP_bgSD",
                "FRET": "FRET_bgSD"
            })

            # Generate one DF including all relevant data
            pivot_merged1 = pivot.merge(bg_structured_renamed[["Frame", "CFP_bg", "FRET_bg"]], on="Frame", how="left")
            pivot_merged = pivot_merged1.merge(bgSD_structured_renamed[["Frame", "CFP_bgSD", "FRET_bgSD"]], on="Frame",
                                               how="left")

            # Subtraction of background means, if specified.
            if rollingBall_BS == False:
                pivot_merged["CFP"] = pivot_merged["CFP"] - pivot_merged["CFP_bg"]
                pivot_merged["FRET"] = pivot_merged["FRET"] - pivot_merged["FRET_bg"]

                # Calculate and add SNR
                pivot_merged["CFP_SNR"] = pivot_merged["CFP"] / pivot_merged["CFP_bgSD"]
                pivot_merged["FRET_SNR"] = pivot_merged["FRET"] / pivot_merged["FRET_bgSD"]

                CFP_SNR_table = pivot_merged.pivot(index='Frame', columns='Track', values='CFP_SNR')
                FRET_SNR_table = pivot_merged.pivot(index='Frame', columns='Track', values='FRET_SNR')

            else:
                pivot_merged["CFP_SNR"] = pivot_merged["CFP"] / pivot_merged["CFP_bgSD"]
                pivot_merged["FRET_SNR"] = pivot_merged["FRET"] / pivot_merged["FRET_bgSD"]

                CFP_SNR_table = pivot_merged.pivot(index='Frame', columns='Track', values='CFP_SNR')
                FRET_SNR_table = pivot_merged.pivot(index='Frame', columns='Track', values='FRET_SNR')

            # Convert SNR to dB scale (contrast-to-noise ratio in amplitude units)
            CFP_SNR_table = 10 * np.log10(CFP_SNR_table)
            FRET_SNR_table = 10 * np.log10(FRET_SNR_table)

            # Exptract CFP and FRET data for tracks
            CFP_table = pivot_merged.pivot(index='Frame', columns='Track', values='CFP')
            FRET_table = pivot_merged.pivot(index='Frame', columns='Track', values='FRET')

            # Normalize CFP data
            if initial_baseline:
                CFP_table = CFP_table.divide(CFP_table[0:15].mean())
            else:
                CFP_table = CFP_table.divide(CFP_table[-8:-3].mean() - 1)

            # Normalize FRET data
            if initial_baseline:
                FRET_table = FRET_table.divide(FRET_table[0:15].mean())
            else:
                FRET_table = FRET_table.divide(FRET_table[-8:-3].mean() - 1)

            CFP_path = os.path.join(output_dir, f"{experiment_id}_CFP_normalized.csv")
            CFP_table[1:].to_csv(CFP_path, index=False)

            FRET_path = os.path.join(output_dir, f"{experiment_id}_FRET_normalized.csv")
            FRET_table[1:].to_csv(FRET_path, index=False)

            # Compute normalized ratio table
            normrattab = FRET_table / CFP_table

        if min_calibration:
            normrattab = normrattab.divide(normrattab[-8:-3].mean()) - 1

            # Some parameters for plotting
        img_rate = secs / 60
        times = np.arange(len(normrattab)) * img_rate * 60  # In sec for Felipe.
        rgba_color = mcolors.to_rgba("midnightblue", alpha=0.4)

        # SNR Heatmap for separate tracks ##########################################################################################################
        # Define bins and corresponding colors for quality levels in dB
        bounds = [0, 3, 6, 8.5, 10, 13, 20]
        colors = ['darkred', 'orangered', 'yellow', 'lightgreen', 'green', 'darkgreen']
        cmap = mcolors.ListedColormap(colors)
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        time_in_minutes = CFP_SNR_table.index * img_rate

        plot_SNR_heatmap(CFP_SNR_table, FRET_SNR_table, cmap, norm, time_in_minutes, output_dir, file_stem)
        # SNR for all tracks of a channels and frame:
        CFP_SNR_median = CFP_SNR_table.median(axis=1, skipna=True)
        FRET_SNR_median = FRET_SNR_table.median(axis=1, skipna=True)

        CFP_SNR_q25 = CFP_SNR_table.quantile(0.25, axis=1)
        CFP_SNR_q75 = CFP_SNR_table.quantile(0.75, axis=1)
        FRET_SNR_q25 = FRET_SNR_table.quantile(0.25, axis=1)
        FRET_SNR_q75 = FRET_SNR_table.quantile(0.75, axis=1)

        # For later comparison
        snr_median_df = pd.DataFrame({
            "Time_min": time_in_minutes,
            "CFP_SNR_median_dB": CFP_SNR_median.values,
            "FRET_SNR_median_dB": FRET_SNR_median.values,
            "CFP_SNR_q25_dB": CFP_SNR_q25.values,
            "CFP_SNR_q75_dB": CFP_SNR_q75.values,
            "FRET_SNR_q25_dB": FRET_SNR_q25.values,
            "FRET_SNR_q75_dB": FRET_SNR_q75.values,
        })
        snr_median_df.to_csv(os.path.join(output_dir, f"{file_stem}_ImageSNR.csv"), index=False)

        CFP_SNR_means = CFP_SNR_table.mean(axis=1)
        FRET_SNR_means = FRET_SNR_table.mean(axis=1)

        # === Per-Track SNR medians across time (for downstream comparison) ===
        def _norm_track_str(x):
            s = str(x).strip()
            try:
                f = float(s)
                if f.is_integer():
                    return str(int(f))
            except Exception:
                pass
            return s[:-2] if s.endswith(".0") else s

        # Per-track (i.e., per column) summaries across frames (rows) in dB
        FRET_pt_median = FRET_SNR_table.median(axis=0, skipna=True)
        FRET_pt_q25    = FRET_SNR_table.quantile(0.25, axis=0, numeric_only=True)
        FRET_pt_q75    = FRET_SNR_table.quantile(0.75, axis=0, numeric_only=True)
        FRET_pt_n      = FRET_SNR_table.notna().sum(axis=0)

        CFP_pt_median  = CFP_SNR_table.median(axis=0, skipna=True)
        CFP_pt_q25     = CFP_SNR_table.quantile(0.25, axis=0, numeric_only=True)
        CFP_pt_q75     = CFP_SNR_table.quantile(0.75, axis=0, numeric_only=True)
        CFP_pt_n       = CFP_SNR_table.notna().sum(axis=0)

        # Assemble a single table keyed by Track
        pertrack_snr = pd.DataFrame({
            "Track": [ _norm_track_str(t) for t in FRET_pt_median.index ],
            "FRET_SNR_median_dB": FRET_pt_median.values,
            "FRET_SNR_q25_dB":    FRET_pt_q25.values,
            "FRET_SNR_q75_dB":    FRET_pt_q75.values,
            "FRET_n_frames":      FRET_pt_n.values,
            "CFP_SNR_median_dB":  CFP_pt_median.reindex(FRET_pt_median.index).values,
            "CFP_SNR_q25_dB":     CFP_pt_q25.reindex(FRET_pt_median.index).values,
            "CFP_SNR_q75_dB":     CFP_pt_q75.reindex(FRET_pt_median.index).values,
            "CFP_n_frames":       CFP_pt_n.reindex(FRET_pt_median.index).values,
        })

        # Save combined and channel-specific CSVs
        pertrack_combined_path = os.path.join(output_dir, f"{file_stem}_PerTrack_ImageSNR.csv")
        pertrack_snr.to_csv(pertrack_combined_path, index=False)

        pertrack_fret_path = os.path.join(output_dir, "pertrack_snr_fret.csv")
        pertrack_cfp_path  = os.path.join(output_dir, "pertrack_snr_cfp.csv")
        pertrack_snr[["Track","FRET_SNR_median_dB","FRET_SNR_q25_dB","FRET_SNR_q75_dB","FRET_n_frames"]].to_csv(pertrack_fret_path, index=False)
        pertrack_snr[["Track","CFP_SNR_median_dB","CFP_SNR_q25_dB","CFP_SNR_q75_dB","CFP_n_frames"]].to_csv(pertrack_cfp_path, index=False)

        print(f"[SNR] Saved per-Track SNR tables:\n  {pertrack_combined_path}\n  {pertrack_fret_path}\n  {pertrack_cfp_path}")


        # Define the SNR thresholds and corresponding colors (same as before)
        snr_thresholds = [0, 3, 6, 8.5, 10, 13, 20]
        colors = ['darkred', 'orangered', 'yellow', 'lightgreen', 'green', 'darkgreen']  # Very bad to very good

        final_frame = df["Frame"].max()

        plot_overall_SNR(time_in_minutes, CFP_SNR_means, FRET_SNR_means, snr_thresholds, colors, output_dir, file_stem)

        # Detect if table exists

        if treatment_table_exist:
            treatment_table = pd.read_csv(treatment_table_file)
            raw_conditions, raw_stimulation = reverse_treatment_table_to_dicts(treatment_table)
        else:
            from settings_and_conditions import conditions as raw_conditions, stimulation as raw_stimulation
            treatment_table = generate_treatment_table(len(normrattab), raw_conditions, raw_stimulation)
            save_treatments(data=treatment_table, file_stem=file_stem, output_dir=output_dir)

        # Always reprocess the correct raw_ variables:
        conditions = []
        for cond in raw_conditions:
            for label, (start, end) in cond.items():
                if end is None:
                    end = final_frame
                conditions.append({label: [start * img_rate, end * img_rate]})

        stimulation = []
        for stim in raw_stimulation:
            for label, frames in stim.items():
                stimulation.append({label: [frame * img_rate for frame in frames]})

        save_normalized(data=normrattab, output_dir=output_dir, file_stem=file_stem + "_all_tracks", img_rate=img_rate)

        # Apply rejection criteria for single tracks, if specified
        normalized_ratio_table, rejected, kept, all_rejected = reject_tracks(normrattab)

        # Create and save a dictionary mapping track ID to "kept" or "rejected"
        track_status_dict = {track: "kept" for track in kept}
        track_status_dict.update({track: "rejected" for track in rejected})
        rejection_status_path = os.path.join(output_dir, f"{file_stem}_track_rejection_status.json")
        with open(rejection_status_path, "w") as f:
            json.dump(track_status_dict, f, indent=4)

        # Checkpoint for remaining tracks which have passed the rejection filters
        if not all_rejected:
            rejection_rate = len(kept) / (len(kept) + len(rejected)) * 100
            print(f"########\n{round(rejection_rate, 3)} % of all tracks were kept.\n######")
            # Apply 2-frame running average
            normalized_ratio_table= run_avg(normalized_ratio_table)

            # Ratio means
            frame_means = normalized_ratio_table.mean(axis=1)

            # Low-key statistics
            frame_sd = normalized_ratio_table.std(axis=1)
            n_per_frame = normalized_ratio_table.count(axis=1)
            frame_sem = frame_sd / np.sqrt(n_per_frame)
            running_avg = frame_means

            # Save normalized data
            save_normalized(data=normalized_ratio_table, output_dir=output_dir, file_stem=file_stem, img_rate=img_rate)

            # Export boolean treatment table
            n = len(running_avg)

            # Save normalized running average data in a csv file
            save_normalized_running_avg_csv(running_avg=running_avg, output_dir=output_dir, file_stem=file_stem)

            # Plot the summarizing mean, SD, SEM of all tracks
            plot_summary(data=running_avg, means=frame_means, sems=frame_sem, sds=frame_sd, img_rate=img_rate,
                         conditions=conditions, stimulation=stimulation, rgba_color=rgba_color,
                         output_dir=output_dir, file_stem=file_stem)

            # Plot individual tracks interactively (slider)
            track_running_avgs, track_ids, n_tracks, initial_track = track_slider(normalized_ratio_table)
            plot_individual_tracks(data=track_running_avgs, means=frame_means, sems=frame_sem, sds=frame_sd, ids=track_ids,
                                   init=initial_track, n_track=n_tracks, img_rate=img_rate, conditions=conditions,
                                   stimulation=stimulation, rgba_color=rgba_color)

            # Plot Heatmap summarizing all data
            plot_track_heatmap(data=normalized_ratio_table, img_rate=img_rate, conditions=conditions,
                               stimulation=stimulation, output_dir=output_dir, file_stem=file_stem)

        else:
            print("All tracks rejected...")

        # Save single channels and ratio traces for each track separately
        """"
        plot_raw_signals_per_track(CFP_data=CFP_table, FRET_data=FRET_table, norm_ratio_data=normrattab,
                                   all_ids=CFP_table.columns, kept_ids=kept, rejected_ids=rejected,
                                   output_dir=output_dir, experiment_id=experiment_id, img_rate=img_rate,
                                   rgba_color=rgba_color, conditions=conditions, stimulation=stimulation)
         """
        # Log all key run parameters
        log_parameters = {
                "experiment": experiment,
                "rolling ball background subtraction": rollingBall_BS,
                "normalized against first condition, then last": initial_baseline,
                "rejection of tracks": rejection["status"],
                "minimal signal threshold": rejection["minimal"]["value"],
                "saturation threshold:": rejection["saturation"]["value"],
                "absolute rundown/runup slope threshold": rejection["run"]["value"],
                "frame-frame-noise threshold": rejection["ff_noise"]["value"],
                "rejected tracks": rejected,
                "kept tracks": kept,
                "seconds between frames": secs,
                "signal": datLab,
                "input_file": filename,
                "output_dir": output_dir,
                "background_dir": background_dir,
                "condition_path": condition_dir,
                "number_of_frames": len(running_avg) if not all_rejected else "NaN",
                "number_of_tracks_retained": normalized_ratio_table.shape[1]
            }
        log_run_parameters(output_dir, file_stem, log_parameters)

if __name__ == '__main__':
    main()
    print("All datasets analyzed.")