##################
data_filter = True # Exclude rejected tracks
##################

import dash
from dash import html, dcc, Input, Output, dash_table
import plotly.graph_objs as go
import pandas as pd
import numpy as np
#from napari.utils.theme import opacity

import os
import matplotlib
import matplotlib.colors as mcolors
import tifffile
import io
import base64
from settings_and_conditions import experiment, datLab
from PIL import ImageSequence, Image
import json
import random

# Inferno colormap
def generate_inferno_styles(data, col='Value', vmin=0, vmax=2):
    cmap = matplotlib.colormaps['inferno']
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    styles = []
    for i, row in enumerate(data):
        val = row.get(col, None)
        if val is not None:
            rgba = cmap(norm(val))
            hex_color = mcolors.to_hex(rgba)

            styles.append({
                'if': {
                    'row_index': i,
                    'column_id': col
                },
                'backgroundColor': hex_color,
                'color': 'white'
            })

            styles.append({
                'if': {
                    'row_index': i,
                    'column_id': "Time"
                },
                'backgroundColor': hex_color,
                'color': 'white'
            })
    return styles


# files, etc
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
csv_dir = os.path.join(base_dir, "CSV_Input")
input_dir = os.path.join(base_dir, "Data Repository", experiment)

for file in os.listdir(csv_dir):
    if file.endswith(".csv"):
        file_stem = file.replace(".czi.csv",
                                 "").replace("Results_ ",
                                             "").replace(".czi_NormalizedRatio.csv",
                                                          "").replace(".cziNormRunAvg_mean.csv",
                                                                      "").replace(".czi_all_tracks_NormalizedRatio.csv","")

# Input folders
main_out_dir = os.path.join(input_dir, f"Plots_And_NormalizedData\\plots_Results_ {file_stem}.czi")
imJ_out_dir = os.path.join(input_dir, "Extracted_Data", f"out_{file_stem}.czi")


# === Fixed Data ===
# Rejection status
for file2 in os.listdir(main_out_dir):
    if file2.endswith("track_rejection_status.json"):
        with open(os.path.join(main_out_dir, file2)) as f:
            track_status_dict = json.load(f)

#Teatments data
condition_path = os.path.join(main_out_dir, f"Results_ {file_stem}.czi_treatments.csv")

# All tracks gif
all_tracks_tif_path = os.path.join(imJ_out_dir, "MasksAndThermalRatio.tif")

# Heatmap
heatmap_image_path = os.path.join(main_out_dir, f"Results_ {file_stem}.czi_heatmap_separateBoutons.png")

### === track specific data ===
norm_rat_dat_path = os.path.join(main_out_dir, f"Results_ {file_stem}.czi_all_tracks_NormalizedRatio.csv")
norm_rat_dat_path_clean = os.path.join(main_out_dir, f"Results_ {file_stem}.czi_NormalizedRatio.csv")
#Single Track gif folder
separate_track_gif_path = os.path.join(imJ_out_dir, "track_gifs")

# Single channel data
CFP_path = os.path.join(main_out_dir, f"{file_stem}_CFP_normalized.csv")
CFP_data = pd.read_csv(CFP_path)

FRET_path = os.path.join(main_out_dir, f"{file_stem}_FRET_normalized.csv")
FRET_data = pd.read_csv(FRET_path)

dashImages_dir = os.path.join(base_dir, "Input_Dashboard", "MasksAndThermalRatio.tif")
assets_dir = os.path.join(base_dir, "assets")


# Populate only needed gifs:
gif_frame_cache = {}
def load_gif_frames(track_suffix):
    if track_suffix in gif_frame_cache:
        return gif_frame_cache[track_suffix]

    gif_path = os.path.join(separate_track_gif_path, f"track_{track_suffix}.0.gif")
    if os.path.exists(gif_path):
        try:
            with Image.open(gif_path) as img:
                frames = [np.array(f.copy()) for f in ImageSequence.Iterator(img)]
            gif_frame_cache[track_suffix] = frames
            return frames
        except Exception as e:
            print(f"[Error loading GIF]: {e}")
    return None

def encode_image_to_base64(path):
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

if heatmap_image_path:
    try:
        encoded_heatmap_image = encode_image_to_base64(heatmap_image_path)
    except Exception as e:
        print(f"[Error: couldn't load PNG heatmap]: {e}")
        encoded_heatmap_image = None
else:
    print("[Warning: No PNG heatmap file found in Input_Dashboard]")
    encoded_heatmap_image = None


#  Data
if data_filter:
    normalized_ratio_table = pd.read_csv(norm_rat_dat_path_clean)
else:
    normalized_ratio_table = pd.read_csv(norm_rat_dat_path)


times = normalized_ratio_table.pop("Time [sec]")
treatment_table = pd.read_csv(condition_path)

# TIFF-Stack
def frame_to_base64(frame_array):
    # Ensure frame is 8-bit RGB or convert it
    if frame_array.ndim == 2:  # grayscale
        frame_array = np.stack([frame_array] * 3, axis=-1)
    elif frame_array.ndim == 3 and frame_array.shape[2] == 1:
        frame_array = np.repeat(frame_array, 3, axis=2)
    elif frame_array.ndim == 3 and frame_array.shape[2] > 3:
        frame_array = frame_array[..., :3]

    # Normalize if needed
    if frame_array.dtype != np.uint8:
        frame_array = ((frame_array - frame_array.min()) / (frame_array.ptp() + 1e-5) * 255).astype(np.uint8)

    image = Image.fromarray(frame_array)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


try:
    tiff_stack = tifffile.imread(all_tracks_tif_path)
    encoded_tiff_frames = [frame_to_base64(f) for f in tiff_stack]
except Exception as e:
    print(f"[Error: couldn't read the tiff file]: {e}")
    encoded_tiff_frames = []

# initialize
app = dash.Dash(__name__, assets_folder=assets_dir, external_stylesheets=[
    "https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&display=swap"
])

app.title = "Interactive dashboard for ATeam1.03 Experiments"

track_ids = list(normalized_ratio_table.columns)
n_tracks = len(track_ids)
time_index = np.arange(len(times))


# Layout
common_font = {'fontFamily': 'IBM Plex Sans', 'fontSize': '20px'}

app.layout = html.Div([
    html.H1(id='dynamic-header'),

    # Combined plot + side panel layout
    html.Div([
        # === Left Column: Both Plots (stacked) ===
        html.Div([
            dcc.Graph(
                id='signal-plot-main',
                style={'height': '600px'},
                config={
                    "toImageButtonOptions": {
                        "format": "svg",  # default is 'png'
                        "filename": "exported_plot",
                        "height": 600,
                        "width": 800,
                        "scale": 1
                    }
                }
            ),
            dcc.Graph(
                id='single-channels-plot',
                style={'height': '225px'},
                config={
                    "toImageButtonOptions": {
                        "format": "svg",
                        "filename": "single_channels_plot"
                    }
                }
            ),
            html.Div([
                html.Label("Track selection:", style= {**common_font, 'color': 'midnightblue', 'fontWeight': 'bold'}),
                dcc.Slider(
                            id='roi-slider',
                            updatemode='mouseup',
                            min=0, max=n_tracks - 1, value=0,
                            marks={i: str(track_ids[i].rpartition('_')[-1]) for i in range(n_tracks)},
                            step=1,
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], style={'marginBottom': '2rem'}),

                    html.Div([
                        html.Label("Timepoint selection:", style= {**common_font, 'color': 'midnightblue', 'fontWeight': 'bold'}),
                        dcc.Slider(
                            id='time-slider',
                            updatemode='mouseup',
                            min=0, max=len(times) - 1, value=0,
                            marks={i: str(int(times[i])) for i in range(0, len(times), max(1, len(times) // 10))},
                            step=1,
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ])
        ], style={
            'width': '75%',
            'display': 'flex',
            'flexDirection': 'column',
            'gap': '2rem',
            'paddingRight': '1rem'
        }),

        # === Right Column: Table + GIF ===
        html.Div([
            dash_table.DataTable(
                id='roi-table',
                columns=[
                    {"name": "Time [sec]", "id": "Time"},
                    {"name": "Value", "id": "Value"}
                ],
                row_selectable="multi",
                style_table={'overflowY': 'auto', 'height': '400px'},
                style_cell={**common_font, 'textAlign': 'center', 'padding': '6px', 'border': '1px solid white'},
                style_header={**common_font, 'backgroundColor': 'midnightblue', 'color': 'white', 'fontWeight': 'bold',
                              'border': '1px solid white'},
                style_data={**common_font, 'backgroundColor': 'white', 'color': '#333'}
            ),
            html.Img(id='track-frame', style={'width': '100%', 'marginTop': '2rem'})
        ], style={
            'width': '25%',
            'display': 'flex',
            'flexDirection': 'column',
            'padding': '0.5rem',
        })
    ], style={
        'width': '100%',
        'display': 'flex',
        'marginBottom': '2rem'
    }),

    # Sliders
    html.Div([

    ], style={'width': '100%', 'padding': '1rem 0'}),

    # Statistics
    html.Div([
        html.Div([
            html.Label("Selected Track:", style= {**common_font, 'color': 'midnightblue', 'fontWeight': 'bold'}),
            dash_table.DataTable(id='roi-stats',
                                 style_cell={**common_font, 'color': 'midnightblue','textAlign': 'center', 'padding': '6px'},
                                 style_header={**common_font, 'backgroundColor': 'midnightblue', 'color': 'white', 'fontWeight': 'bold'},
                                 style_data={**common_font, 'color': 'midnightblue','backgroundColor': 'white'})
        ], style={'width': '50%', 'padding': '0.5rem'}),

        html.Div([
            html.Label("All Tracks:", style= {**common_font, 'color': 'midnightblue', 'fontWeight': 'bold'}),
            dash_table.DataTable(id='global-stats',
                                 style_cell={**common_font, 'textAlign': 'center', 'padding': '6px'},
                                 style_header={**common_font, 'backgroundColor': 'midnightblue', 'color': 'white', 'fontWeight': 'bold'},
                                 style_data={**common_font, 'color': 'midnightblue','backgroundColor': 'white', })
        ], style={'width': '50%', 'padding': '0.5rem'})
    ], style={'display': 'flex', 'width': '100%'}),

    # TIFF + Heatmap
    html.Div([
        html.Div([
            html.Img(id='image-frame', style={
                "width": "100%", "height": "auto",
                "borderRadius": "8px"})
        ], style={"width": "45%", "padding": "0.5rem"}),
        html.Div([
            html.Img(
                src=f"data:image/png;base64,{encoded_heatmap_image}" if encoded_heatmap_image else "https://via.placeholder.com/400x300?text=Heatmap+Not+Found",
                style={"width": "100%", "height": "auto"}
            )
        ], style={"width": "50%", "padding": "0.5rem"})
    ], style={"display": "flex", "justifyContent": "center", "alignItems": "center", "width": "100%", "padding": "1rem 0"}),
])

LOVED_UP = [
    "(｡♥‿♥｡)",
    "(づ｡◕‿‿◕｡)づ",
    "(ﾉ◕ヮ◕)ﾉ*:･ﾟ✧",
    "(ღ✪v✪)ღ",
    "(〃＾▽＾〃)",
    "(✿´‿`)",
    "(＾▽＾)"

]
CRUSHED_SOULS = [
    "(×_×;）",
    "（；へ：）",
    "(ಥ﹏ಥ)",
    "(╥﹏╥)",
    "(︶︹︺)",
    "(っ- ‸ – ς)"
]


@app.callback(
    Output('dynamic-header', 'children'),
    Output('dynamic-header', 'style'),
    Input('roi-slider', 'value')
)
def update_header(roi_index):
    track_id = track_ids[roi_index]
    status = track_status_dict.get(track_id, "rejected")

    if status == "kept":
        face = random.choice(LOVED_UP)
        return face, {
            **common_font,
            'fontSize': '64px',
            'color': 'red',
            'fontWeight': 'bold'
        }
    else:
        face = random.choice(CRUSHED_SOULS)
        return face, {
            **common_font,
            'fontSize': '64px',
            'color': 'midnightblue',
            'fontWeight': 'bold'
        }


# Callbacks
@app.callback(
    Output('signal-plot-main', 'figure'),
    Output('roi-table', 'data'),
    Output('roi-table', 'selected_rows'),
    Output('roi-table', 'style_data_conditional'),
    Input('roi-slider', 'value'),
    Input('time-slider', 'value')
)

def update_plot(roi_index, time_idx):
    track = track_ids[roi_index]
    y = normalized_ratio_table[track]
    frame_means = normalized_ratio_table.mean(axis=1)
    frame_sd = normalized_ratio_table.std(axis=1)
    frame_sem = frame_sd / np.sqrt(normalized_ratio_table.count(axis=1))
    x_range = [times.min()-20, times.max()+20]
    fig = go.Figure()

    cmap = matplotlib.colormaps['inferno']
    norm = mcolors.Normalize(vmin=0, vmax=2)
    colors = [mcolors.to_hex(cmap(norm(val))) for val in y]

    fig.add_trace(go.Scatter(
        x=times, y=y, mode='lines+markers',
        name=f"Track {track}",
        line=dict(color='rgba(136,34,85,0.8)', width=2),
        marker=dict(color=colors, size=10)
    ))
    # ±1 SEM
    fig.add_trace(go.Scatter(
        x=np.concatenate([times, times[::-1]]),
        y=np.concatenate([frame_means + frame_sem, (frame_means - frame_sem)[::-1]]),
        fill='toself',
        fillcolor='rgba(25,25,112,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        name='±1 SEM'
    ))

    # ±1 SD
    fig.add_trace(go.Scatter(
        x=np.concatenate([times, times[::-1]]),
        y=np.concatenate([frame_means + frame_sd, (frame_means - frame_sd)[::-1]]),
        fill='toself',
        fillcolor='rgba(176,196,222,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        name='±1 SD'
    ))

    # conditions
    #condition_shapes = []
    #condition_annotations = []
    condition_bars = []

    for col in treatment_table.columns:
        if not "hz" in col.lower() and treatment_table[col].any():
            start = None
            for i, val in enumerate(treatment_table[col]):
                if val and start is None:
                    start = times[i]
                if not val and start is not None:
                    end = times[i]
                    condition_bars.append((start, end, col))
                    start = None
            if start is not None:
                condition_bars.append((start, times.iloc[-1], col))

    bar_height = 0.017
    spacing = 0.055
    level_step = bar_height + spacing
    base_y = 1.2

    # Track intervals on each discrete vertical level (0, 1, 2, ...)
    occupied_intervals_per_level = {}

    def intervals_overlap(a_start, a_end, b_start, b_end):
        # True if intervals overlap
        return not (a_end < b_start or a_start > b_end)

    condition_shapes = []
    condition_annotations = []

    for start, end, label in condition_bars:
        level_idx = 0
        # Try levels from 0 upwards until find one without overlap
        while True:
            intervals = occupied_intervals_per_level.get(level_idx, [])
            # Check overlap with any interval on this level
            if any(intervals_overlap(start, end, s, e) for s, e in intervals):
                level_idx += 1  # try next level
            else:
                # No overlap, assign bar here
                y_level = base_y + level_idx * level_step

                condition_shapes.append(dict(
                    type='rect',
                    xref='x', yref='paper',
                    x0=start, x1=end,
                    y0=y_level, y1=y_level + bar_height,
                    fillcolor='midnightblue',
                    opacity=1.0,
                    line_width=0,
                    layer='above'
                ))

                # Shorten label if needed
                txt = label if label != '2nd time 2 mM Glc ' else '2 mM Glc'

                condition_annotations.append(dict(
                    x=(start + end) / 2, y=y_level + bar_height / 2,
                    xref='x', yref='paper',
                    text=txt,
                    bordercolor='white',
                    bgcolor='white',
                    showarrow=False,
                    font=dict(family='IBM Plex Sans', size=22, color='midnightblue', weight='bold'),
                    xanchor='center', yanchor='middle'
                ))

                # Record this interval at this level
                occupied_intervals_per_level.setdefault(level_idx, []).append((start, end))
                break  # done with this bar

    # Stimulations
    stim_shapes = []
    stim_annotations = []

    for col in treatment_table.columns:
        if "hz" in col.lower() and treatment_table[col].any():
            active = treatment_table[col].values
            segments = []
            start = None

            for i, val in enumerate(active):
                if val == 1 and start is None:
                    start = i
                elif val == 0 and start is not None:
                    end = i - 1
                    segments.append((start, end))
                    start = None
            if start is not None:
                segments.append((start, len(active) - 1))

            for seg_start, seg_end in segments:
                t0 = times.iloc[seg_start]
                t1 = times.iloc[seg_end]

                if seg_end == seg_start:
                    stim_shapes.append(dict(
                        type='line',
                        x0=t0, x1=t0,
                        yref='paper', y0=0, y1=1,
                        line=dict(color='rgba(255, 69, 0, 0.4)', dash='dash'),
                        layer='below'
                    ))
                    stim_annotations.append(dict(
                        x=t0, y=1.00,
                        text=col,
                        xref='x', yref='paper',
                        showarrow=False,
                        font=dict(family='IBM Plex Sans', size=16, color='rgba(255, 69, 0, 0.4)', weight='bold'),
                        yanchor='bottom'
                    ))
                else:
                    stim_shapes.append(dict(
                        type='rect',
                        xref='x', yref='paper',
                        x0=t0, x1=t1,
                        y0=0, y1=1,
                        fillcolor='orangered',
                        opacity=0.1,
                        line_width=0,
                        layer='below'
                    ))
                    stim_annotations.append(dict(
                        x=(t0 + t1) / 2, y=1.0,
                        text=col,
                        xref='x', yref='paper',
                        showarrow=False,
                        font=dict(family='IBM Plex Sans', size=16, color='rgba(255, 69, 0, 0.4)', weight='bold'),
                        yanchor='bottom'
                    ))

    # --- Dummy Shape to circumvent rendering issues---
    dummy_shape = dict(
        type='rect',
        xref='x', yref='paper',
        x0=times.iloc[0], x1=times.iloc[0],
        y0=0, y1=0,
        fillcolor='rgba(0,0,0,0)',
        line=dict(width=0),
        layer='below'
    )

    all_shapes = [dummy_shape] + stim_shapes + condition_shapes

    # selected timepoint indicated with a line
    fig.add_vline(x=times[time_idx], line_dash="solid", line_color="midnightblue")

    fig.update_layout(
        plot_bgcolor='white',
        xaxis_title="Time [sec]",
        xaxis_title_font=dict(
            family='IBM Plex Sans',
            size=24,
            color='rgba(25, 25, 112, 0.4)'
        ),
        xaxis=dict(
            range=x_range,
            title_standoff=30,
            showgrid=True,
            gridcolor='rgba(25, 25, 112, 0.06)',
            tickfont=dict(
                family='IBM Plex Sans',
                size=16,
                color='rgba(25, 25, 112, 0.4)'
            )
        ),

        yaxis_title=datLab,
        yaxis_title_font=dict(
            family='IBM Plex Sans',
            size=24,
            color='rgba(25, 25, 112, 0.4)'
        ),
        yaxis=dict(
            title_standoff=30,
            showgrid=True,
            gridcolor='rgba(25, 25, 112, 0.06)',
            tickfont=dict(
                family='IBM Plex Sans',
                size=16,
                color='rgba(25, 25, 112, 0.4)'
            )
        ),

        shapes=all_shapes,
        annotations=condition_annotations + stim_annotations,
        showlegend=False,
        margin=dict(t=175, b=100, l=50, r=10)
    )

    table_data = pd.DataFrame({"Time": round(times, 3), "Value": round(y, 3)}).to_dict("records")
    styles = generate_inferno_styles(table_data, col='Value', vmin=0, vmax=2)

    return fig, table_data, [time_idx], styles

@app.callback(
    Output('single-channels-plot', 'figure'),
    Input('roi-slider', 'value'),
    Input('time-slider', 'value')
)
def update_single_channels_plot(roi_index, time_idx):
    track = track_ids[roi_index]
    x_range = [times.min()-20, times.max()+20]
    cfp_y = CFP_data[track]
    fret_y = FRET_data[track]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=times, y=cfp_y,
        mode='lines',
        name='CFP',
        line=dict(color='midnightblue', width=2),
        marker=dict(size=6)
    ))

    fig.add_trace(go.Scatter(
        x=times, y=fret_y,
        mode='lines',
        name='FRET',
        line=dict(color='orangered', width=2),
        marker=dict(size=6)
    ))
    fig.add_vline(x=times[time_idx], line_dash="solid", line_color="midnightblue")
    fig.update_layout(
        plot_bgcolor='white',
        xaxis_title="Time [sec]",
        xaxis_title_font=dict(
            family='IBM Plex Sans',
            size=24,
            color='rgba(25, 25, 112, 0.4)'
        ),
        xaxis=dict(
            range=x_range,
            title_standoff=30,
            showgrid=True,
            gridcolor='rgba(25, 25, 112, 0.06)',
            tickfont=dict(
                family='IBM Plex Sans',
                size=16,
                color='rgba(25, 25, 112, 0.4)'
            )
        ),
        yaxis_title="Norm. Int.",
        yaxis_title_font=dict(
            family='IBM Plex Sans',
            size=24,
            color='rgba(25, 25, 112, 0.4)'
        ),
        legend=dict(
            x=0,
            y=0,
            xanchor='right',
            yanchor='top',
            orientation='v',
            bgcolor='rgba(0,0,0,0)',  # fully transparent
            itemclick='toggleothers',
            itemdoubleclick='toggle',
            font=dict(
                family='IBM Plex Sans',
                size=12,
                color='rgba(25, 25, 112, 0.4)'
            )
        ),
        margin=dict(t=10, b=80, l=50, r=10),

        yaxis=dict(
            title_standoff=30,
            showgrid=True,
            gridcolor='rgba(25, 25, 112, 0.06)',
            tickfont=dict(
                family='IBM Plex Sans',
                size=16,
                color='rgba(25, 25, 112, 0.4)'
            )
        )
    )

    return fig


@app.callback(
    Output('track-frame', 'src'),
    Input('roi-slider', 'value'),
    Input('time-slider', 'value')
)
def update_track_frame(roi_index, time_idx):
    track = track_ids[roi_index]
    track_suffix = track.rpartition('_')[-1]
    frames = load_gif_frames(track_suffix)

    if frames and 0 <= time_idx < len(frames):
        encoded_frame = frame_to_base64(frames[time_idx])
        return f"data:image/png;base64,{encoded_frame}"

    return "https://via.placeholder.com/400x300?text=No+Frame+Found"

@app.callback(
    Output('image-frame', 'src'),
    Input('time-slider', 'value')
)
def update_image(time_idx):
    if 0 <= time_idx < len(encoded_tiff_frames):
        return f"data:image/png;base64,{encoded_tiff_frames[time_idx]}"
    else:
        return "https://via.placeholder.com/400x300?text=Kein+Bild"

@app.callback(
    Output('roi-stats', 'data'),
    Output('roi-stats', 'columns'),
    Output('global-stats', 'data'),
    Output('global-stats', 'columns'),
    Input('roi-table', 'data'),
    Input('roi-table', 'selected_rows'),
    Input('roi-slider', 'value')
)
def update_stats(table_data, selected_rows, roi_index):
    if not selected_rows:
        return [], [], [], []

    track = track_ids[roi_index]
    selected_df = pd.DataFrame(table_data).iloc[selected_rows]

    x = selected_df['Time'].astype(float).to_numpy()
    y = selected_df['Value'].astype(float).to_numpy()

    # Remove NaN or infinite values
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 2:
        slope, intercept = np.nan, np.nan
    else:
        try:
            slope, intercept = np.polyfit(x, y, 1)
        except Exception:
            slope, intercept = np.nan, np.nan

    roi_stats_df = pd.DataFrame({
        'Statistic': ['Slope [%/min]', 'Intercept', 'Mean', 'Std Dev'],
        'Value': [slope*60*100, intercept, y.mean(), y.std()]
    })

    # Global stats over entire selected track
    full_x = times.astype(float).to_numpy()
    full_y = normalized_ratio_table[track].astype(float).to_numpy()

    # Remove NaN or infinite values
    valid = np.isfinite(full_x) & np.isfinite(full_y)
    full_x = full_x[valid]
    full_y = full_y[valid]

    if len(x) < 2:
        global_slope, global_intercept = np.nan, np.nan
    else:
        try:
            global_slope, global_intercept = np.polyfit(full_x, full_y, 1)
        except Exception:
            global_slope, global_intercept = np.nan, np.nan

    global_stats_df = pd.DataFrame({
        'Statistic': ['Slope [%/min]', 'Intercept', 'Mean', 'Std Dev'],
        'Value': [global_slope*60*100, global_intercept, full_y.mean(), full_y.std()]
    })

    roi_columns = [{'name': col, 'id': col} for col in roi_stats_df.columns]
    global_columns = [{'name': col, 'id': col} for col in global_stats_df.columns]

    return roi_stats_df.to_dict('records'), roi_columns, global_stats_df.to_dict('records'), global_columns


if __name__ == '__main__':
    app.run_server(debug=False)