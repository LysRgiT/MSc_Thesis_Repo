"""
Please fill in the timepoints for each condition. Also define the imaging rate in sec.

for each entry, write:

    {"condition" : [Begin, End]} 

If another condition follows, append the block above with a "," :
    
    {"condition" : [Begin, End]}, 
    
    Do not replace "None", which will be a placeholder for the last frame of the stack!
"""


author = "Jakob Arnold"

# Initial input of treatment times
conditions = [
    {"CNQX + APV": [1, None]},
    {"2 mM Glc": [1, 40]},
    #{"2nd 2 mM Glc ": [90, 61]},  # keep the space after Glc
    #{"1L / 0.1P": [62, 80]},
    #{"2G / 1L / 0.1P": [59, 77]},
    #{"1L / 0.1P (2nd)": [134, 162]},
    {"2 mM Glc + AOA": [41, 77]},
    #{"AOA": [39, 93]},
    #{"0.1 mM Pyr": [62, 137]},
    #{"0.4 mM Pyr": [28, 64]},
    #{"0.4 mM Pyr / AOA": [65, 94]},
    #{"0.4 mM Pyr (2nd)": [95, 133]},
    #{"2 mM Glc / 0.4 mM Pyr": [134, 161]},
    #{"UK5099": [103, 137]},
    #{"2 mM Glc + UK":  [42, 78]},
    #{"2G / 1L / 0.1P + AR-C": [39, 75]},
    #{"0.01 mM Glc": [76,109]},
    #{"0.05 mM Glc": [81, 113]},
    #{"0.075 mM Glc": [114, 147]},
    #{"0.1 mM Glc": [148, 180]},
    #{"5 mM Glc": [177, 195]},
    {"2nd 2 mM Glc ": [78, 96]},  # keep the space after Glc
    {"0 mM Glc": [97, None]},
    #{"2nd 0 mM Glc": [181, None]},
    #{"2nd 1L / 0.1P": [81, None]},
    #{"Oligomycin": [81, None]},
    {"Azide": [97, None]}  # 'None' used as placeholder for final_frame
]
stimulation = [
    {"10 s \n10 Hz": [20]},
    {"10 s \n10 Hz": [58]},
    #{"10 s \n10 Hz": [118]},
    #{"60 s \n10 Hz": [237, 239]},
    {"60 s \n10 Hz": [110, 112]}
]

# Specify the kind of experiment
experiment ="Comparizon_ROI_Track" #"Comparizon_ROI_Track" #"GLP_vs_LP_Boutons" #"ARC_GLP_Boutons" #"Oligo_Azide_Glc_Mock_Ctrl_Boutons" #AOA_Pyr_AdductControl_Boutons" #"GLP_vs_LP_Boutons" #"G_AOA_Pyr_UK_Boutons" #"ARC_GLP_Boutons" #"UK_Boutons" AOA_Boutons , ARC_Boutons, ATP_threshold_boutons
experiment_clean = experiment.strip().lower()
experiment_folder_map = {
    "aoa_boutons": "AOA_Boutons",
    "uk_boutons": "UK_Boutons",
    "arc_boutons": "ARC_Boutons",
    "arc_glp_boutons": "ARC_GLP_Boutons",
    "g_aoa_pyr_uk_boutons": "G_AOA_Pyr_UK_Boutons",
    "glp_vs_lp_boutons": "GLP_vs_LP_Boutons",
    "aoa_pyr_adductcontrol_boutons": "AOA_Pyr_AdductControl_Boutons",
    "oligo_azide_glc_mock_ctrl_boutons": "Oligo_Azide_Glc_Mock_Ctrl_Boutons",
    "comparizon_roi_track": "Comparizon_ROI_Track"
}
experiment_clean = experiment.strip().lower()


# Parameters for rejecting tracks in main.py
rejection = {"status" : False,
             "minimal": {"value" : 0.25, # 0.25
                         "description" : "Before azide calibration, the signal should be at least above 0.25. This is a very permissive value."},
             "saturation": {"value": 1.5,
                            "description" : "~1.5-1.7 is the in vitro saturation level (Imamura et al (2009). 1.75 is permissive for some variability."},
             "run": {"value": 1,
                     "description" : "This value (slope[1/s]) is currently specified very loosely, as initial run down is physiologically relevant."},
             "ff_noise": {"value" : 0.15,
                          "description" : "The frame-to-frame noise should not exceed 10 % of the global median within the first 15 frames. This value is fair, as low-signal tracks would otherwise be treated more strict than high-signal-tracks."}
             }

# apply running avg?
run_avg_apply = True

# Calibrate with minimum (normalize against minimum and subtract 1 to obtain min = 0)
min_calibration = False


# Plots
saveImg = True # Would you like to save the plots as images in the plot folder? True for yes, False for no.
datLab = "ATeam1.03" #Δ ATeam1.03" # Label of the y-Axis
y_level = 1.55 # Parameter for defining the height of treatment labels in plots per experiment
show_sd = False # Should sd be shown in plots?

imaging_rate = 20 # 1 image per x sec
rollingBall_BS = True # Was background subtraction already realized by a rolling ball paradigm in ImageJ? True or False.

initial_baseline = True # If True, the first 5 frames were averaged and used for normalization. Then, this will be normalized again the last five frames -1. Else, the last 5 frames will be used, -1.

# General: Should statistical tests be performed experiment wise, or bouton-wise (all experiment pooled)?
analysis_level_exp = True # True = experiment, else synapse pooled

# Statistical tests based on mean or median along experiments/presynapses:
mean_or_median = "mean"

# Condition analysis: Extraction of time windows surrounding stimuli
t_window_borders = {"acute_stimulation" : (15, 19), "slope_baseline_treatment" : (15, 16)}

# Fixed Vs Tracked Window
time_range = (0, 18)

######################################################################
import pandas as pd
def generate_treatment_table(n, conditions, stimulation):
    # Initialize the treatment table with zeros
    df = pd.DataFrame(0, index=range(1, n + 1), columns=[])

    def apply_entries(entries):
        for entry in entries:
            for name, val in entry.items():
                if name not in df.columns:
                    df[name] = 0  # initialize column
                if len(val) == 1:
                    # Single frame
                    if 1 <= val[0] <= n:
                        df.loc[val[0], name] = 1
                elif len(val) == 2:
                    start = val[0] if val[0] is not None else 1
                    end = val[1] if val[1] is not None else n
                    start = max(start, 1)
                    end = min(end, n)
                    df.loc[start:end, name] = 1

    apply_entries(conditions)
    apply_entries(stimulation)

    return df

def reverse_treatment_table_to_dicts(treatment_table):
    n_frames = len(treatment_table)
    conditions = []
    stimulation = []

    for col in treatment_table.columns:
        active = treatment_table[col].values

        is_stimulation = "hz" in col.lower() or "stim" in col.lower()  # catch more naming variants
        current_on = False
        start_frame = None

        if not is_stimulation:
            # === CONDITIONS ===
            for i, val in enumerate(active):
                if val == 1 and not current_on:
                    current_on = True
                    start_frame = i + 1
                elif val == 0 and current_on:
                    end_frame = i
                    if end_frame == n_frames:
                        end_frame = None
                    conditions.append({col: [start_frame, end_frame]})
                    current_on = False
            if current_on:
                conditions.append({col: [start_frame, None]})


        else:

            # === STIMULATIONS ===

            current_on = False

            start_frame = None

            for i, val in enumerate(active):

                if val == 1 and not current_on:

                    current_on = True

                    start_frame = i + 1

                elif val == 0 and current_on:

                    end_frame = i

                    if start_frame == end_frame:

                        stimulation.append({col: [start_frame]})

                    else:

                        stimulation.append({col: [start_frame, end_frame]})

                    current_on = False

            if current_on:

                end_frame = n_frames

                if start_frame == end_frame:

                    stimulation.append({col: [start_frame]})

                else:

                    stimulation.append({col: [start_frame, end_frame]})

    return conditions, stimulation

