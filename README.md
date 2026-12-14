# <img src="https://raw.githubusercontent.com/claudiiolima/toucan-plot/master/src/toucan_plot/assets/ico/toucan-plot.png" alt="TouCAN-Plot Icon" width="32" height="32"> TouCAN-Plot

An interactive PySide6 + Matplotlib plotting tool for CSV, SMV, HDF5 oscilloscope waveforms, and CAN bus log files.

![Python](https://img.shields.io/badge/python-3.13+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

### Supported File Formats

| Format           | Description                                                  |
|------------------|--------------------------------------------------------------|
| `.csv` / `.smv`  | Comma or semicolon delimited data (auto-detected)            |
| `.mf4` / `.mf4z` | ASAM MDF v4 measurements or raw CAN logs (DBC decoding)     |
| `.h5` / `.hdf5` | Automatic discovery of numeric oscilloscope waveforms      |
| `.blf`           | CAN bus binary log                                           |
| `.trc`           | CAN bus trace log                                            |
| `.asc`           | CAN bus ASCII log                                            |
| `.dbc`           | CAN database for BLF/TRC/ASC and raw CAN MF4 recordings       |

- Auto-detects `Time` / `timestamp` columns as the default X axis
- Opening or merging a CAN log without DBC files prompts you to select one or more DBC files, or reuse those from the previous CAN log in the current session
- CAN signals are named as `Message.Signal` and plotted at their own receive timestamps; markers represent decoded samples
- When a message appears on more than one CAN channel, each channel gets its own signals, named `CH<channel>.Message.Signal`
- CAN expressions use a shared, forward-filled timeline to align signals for calculations
- MF4 measurement channels retain their own timestamps; opening ordinary measurements does not require DBC files
- Mixed MF4 recordings keep ordinary measurement channels alongside decoded CAN signals
- HDF5 files open automatically through Open, Merge, drag-and-drop, or the command line; no brand selection or mapping dialog is required
- Loading or merging a CAN log opens a statistics window with duration, frame counts, decoding results, and errors

### HDF5 oscilloscope files

The importer discovers real numeric vectors in flat or nested channel groups. It also reads structured records with time/value fields and two-dimensional arrays whose `columns` or `column_names` attribute identifies a time column. Full dataset paths distinguish channels with the same name.

Timing comes from an unambiguous `Time`, `timestamp`, `t`, or `x` dataset in the channel group or an ancestor, an attached time dimension scale, or sampling metadata such as `XInc`/`XOrg`, `sample_interval`, or `sample_rate`/`start_time`. Recognized time units are converted to seconds. Channels retain their own sample timestamps and sample rates.

Raw integer samples are calibrated when `YInc`/`YOrg`/`YReference` or `YMULT`/`YOFF`/`YZERO` metadata is present. Floating-point samples are preserved unless their `encoding` explicitly declares `raw`, `adc`, or `integer` data. These conventions include the [documented Keysight HDF5 waveform schema](https://helpfiles.keysight.com/csg/d9300a/Help/Infiniium-UG/Content/Topics/Files/HDF5_Schema.htm).

When timing is unavailable, the X axis is labeled **Sample index**. A status-bar notice and tooltip explain fallback or skipped data. If a file contains both timed and untimed channels, untimed channels are skipped to avoid mixing incompatible axes. Merging sample-index HDF5 waveforms with other axis types is rejected; open those files separately.

HDF5 is a container rather than a universal oscilloscope format. Discovery is independent of brand, but proprietary encodings, ambiguous unlabeled matrices, and unsupported multidimensional captures may not import. Empty or unreadable files report an error without replacing the current session.

### Plot Interaction

- **Shared X axis** across all subplots with linked panning and zooming
- Loading files fits X and every Y axis to the plotted data, including when saved plot settings are restored
- **Secondary Y axis** support per series
- **Double-click** a subplot to edit its series, or **right-click** for a context menu
- **Measure cursors** — two draggable vertical cursors with signal differences (Δ), time differences (Δt), and their reciprocal (1/Δt); non-time X axes show Δx and 1/Δx
- **Expression evaluator** — create computed series from math expressions (e.g. `sin("series_A") + "series_B" * 2`)
- **Multi-file merge** — overlay series from different files, each in its own tab
- **X axis switching** — reassign the X column without losing subplot configuration
- **Per-series properties** (label, color, linewidth, linestyle, marker) persisted across all redraws
- Live mouse coordinates in the status bar

### Toolbar

| Button         | Action                                  |
|----------------|-----------------------------------------|
| Home           | Auto-fit all axes                       |
| Back / Forward | Navigate view history                   |
| Pan            | Pan mode                                |
| Zoom           | Zoom rectangle mode                     |
| Customize      | Matplotlib per-curve property editor    |
| Save           | Export figure to file                   |
| Add subplot    | Open the series selector                |
| Fit Y          | Auto-fit Y axis keeping current X range |
| Measure        | Toggle measure cursors                  |
| X axis         | Select X axis column                    |
| Theme          | Toggle dark/light theme (top right)      |

### Menus

- **File → Open** (`Ctrl+O`) — open one or more files (multi-select)
- **File → Merge** (`Ctrl+M`) — append files to the current session
- **Style → Customize plot style** — preset, line mode, marker, text size, grid, legend
- **Style → Edit figure title** — add, change, or clear the title above the whole figure; also available in Customize
- **Style → Theme** — Dark / Light (canvas, axes, legends, palettes, and icons follow the theme)
- **Options → Print step…** — draw every Nth sample in all subplots: 1 draws all samples; 100 draws sample indices 0, 100, 200, etc. Measurements and expressions retain the full data. The interval is included in saved plot settings and image exports use the displayed samples.

### Right-Click Context Menu

- Add subplot above / below
- Delete subplot
- Legend: show/hide, position (14 options), orientation, text size
- Line style: plot / step
- Y axis control → Y1 / Y2 / … → Edit Y-axis title (also available in Customize)

Figure and Y-axis titles persist across redraws, follow the plot theme, and appear in exported images. **Options → Save plot settings** stores them with the current file's settings. Leave a title empty to remove it.

### Style Presets

Changing a preset or theme reapplies its color palette to all plotted series in every subplot. Dark mode uses brighter palettes, including when restoring saved plot settings.

Four built-in presets: **Default**, **Style 1**, **IEEE**, **Other**.

## Installation

### From PyPI (recommended)

Install the released package from PyPI:

```shell
pip install toucan-plot
```

## Usage

```shell
# Open a CSV file
toucan-plot data.csv

# Open an MF4 measurement file
toucan-plot recording.mf4

# Decode a raw CAN MF4 recording with one or more DBC files
toucan-plot recording.mf4 standard.dbc debug.dbc

# Open a CAN log with DBC decoding
toucan-plot recording.blf signals.dbc

# Open multiple files (merge mode)
toucan-plot file1.csv file2.csv

# Launch without files
toucan-plot
```

## Requirements

- Python ≥ 3.13
- PySide6
- Matplotlib
- NumPy
- pyqtdarktheme
- SciencePlots
- python-can (for CAN log files)
- cantools (for DBC decoding)
- asammdf (for MF4 files)

## License

MIT
