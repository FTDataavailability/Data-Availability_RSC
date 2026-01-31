# -*- coding: latin-1 -*-
"""
Energy density maps from MuMax3 table.txt files

Plots:
- 50 <= D <= 130
- 70 <= L <= 200

Style:
- imshow with centered ticks (Excel-like)
- dashed lines BETWEEN cells
- inverted y-axis (Excel-like: L increases downward)

Extra:
- manually force chosen (D,L) pairs to be white (set to NaN)

UPDATE:
- table.txt already contains energy densities explicitly.
- Columns 6,7,8,9 (1-indexed) contain:
    col 6 -> anisotropy energy density
    col 7 -> magnetostatic energy density
    col 8 -> exchange energy density
    col 9 -> total energy density
- Uses second data row if available, else fallback to first data row.

NEW:
- Heatmap/colorbar shown in kJ/m^3 (values divided by 1000) ONLY for plotting.
- Draw a black dashed outline that wraps the region with non-NaN values.
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from collections import defaultdict

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = "/home/user/Toron_enero_2026/Toron_campo_cero_5nm_RELAX/Diagrama_fase_densidad_energia"
OUTPUT_DIR = os.path.join(BASE_DIR, "Energy_Density_Maps_kJ_Regions")
os.makedirs(OUTPUT_DIR, exist_ok=True)

D_MIN, D_MAX = 50, 130
L_MIN, L_MAX = 70, 200

# ============================================================
# FONT SIZE CONFIGURATION
# ============================================================
FONT_TICKS   = 18   # numbers on D and L axes
FONT_LABELS  = 22   # axis labels ("D", "L")
FONT_TITLE   = 16   # title
FONT_CBAR    = 16   # numbers on colorbar
FONT_CBAR_L  = 14   # colorbar label

# ============================================================
# UNIT CONVERSION (OPTION A): J/m^3 -> kJ/m^3 FOR PLOTTING ONLY
# ============================================================
ENERGY_SCALE = 1e-3      # divide by 1000
CBAR_UNITS   = "kJ/m^3"

# ============================================================
# WHITE MASK (MANUAL): (D, L) pairs to paint white
# ============================================================
APPLY_WHITE_MASK = True
MASK_COLOR = "white"

WHITE_POINTS = [
    # L=70
    (50, 70), (60, 70), (70, 70), (80, 70), (90, 70), (100, 70), (110, 70), (120, 70), (130, 70),
    # L=80
    (50, 80), (60, 80), (70, 80), (80, 80), (90, 80), (100, 80), (110, 80), (120, 80), (130, 80),
    # L=90
    (50, 90), (70, 90), (80, 90), (90, 90), (100, 90), (110, 90), (120, 90), (130, 90),
    # L=100
    (50, 100), (80, 100), (90, 100), (100, 100), (110, 100), (120, 100), (130, 100),
    # L=110
    (50, 110), (80, 110), (90, 110), (100, 110), (110, 110), (120, 110), (130, 110),
    # L=120
    (50, 120), (90, 120), (100, 120), (110, 120), (120, 120), (130, 120),
    # L=130
    (50, 130), (90, 130), (100, 130), (110, 130), (120, 130), (130, 130),
    # L=140
    (50, 140), (100, 140), (110, 140), (120, 140), (130, 140),
    # L=150
    (50, 150), (100, 150), (110, 150), (120, 150), (130, 150),
    # L=160
    (50, 160), (110, 160), (120, 160), (130, 160),
    # L=170
    (50, 170), (110, 170), (120, 170), (130, 170),
    # L=180
    (50, 180), (120, 180), (130, 180),
    # L=190
    (50, 190), (130, 190),
    # L=200
    (50, 200), (130, 200),
]

# ============================================================
# OUTLINE AROUND VALID (NON-NaN) REGION (NEW)
# ============================================================
DRAW_VALID_OUTLINE = True
OUTLINE_COLOR = "black"
OUTLINE_LINESTYLE = "--"   # línea segmentada
OUTLINE_LINEWIDTH = 2.2
OUTLINE_ZORDER = 20        # arriba de todo

# ============================================================
# TABLE COLUMN INDICES (0-indexed)
# ============================================================
COL_ANIS  = 5
COL_DEMAG = 6
COL_EXCH  = 7
COL_TOTAL = 8

PREFERRED_ROW_IDX = 1
FALLBACK_ROW_IDX  = 0

# ============================================================
# STORAGE
# ============================================================
records = []
pattern = re.compile(r"Hopf_D(\d+)_L(\d+)\.out")

# ============================================================
# READ DATA
# ============================================================
for folder in sorted(os.listdir(BASE_DIR)):
    m = pattern.fullmatch(folder)
    if not m:
        continue

    D = int(m.group(1))
    L = int(m.group(2))

    table_path = os.path.join(BASE_DIR, folder, "table.txt")
    if not os.path.isfile(table_path):
        print("[WARNING] table.txt not found in", folder)
        continue

    df = pd.read_csv(
        table_path,
        sep=r"\s+",
        comment="#",
        header=None,
        engine="python"
    )

    if df.empty or df.shape[1] <= COL_TOTAL:
        print("[WARNING] Unexpected table format (missing cols) in", folder)
        continue

    row_idx = PREFERRED_ROW_IDX if len(df) > PREFERRED_ROW_IDX else FALLBACK_ROW_IDX
    row = df.iloc[row_idx]

    # Stored in J/m^3
    u_anis  = float(row.iloc[COL_ANIS])
    u_demag = float(row.iloc[COL_DEMAG])
    u_exch  = float(row.iloc[COL_EXCH])
    u_total = float(row.iloc[COL_TOTAL])

    records.append([D, L, u_total, u_demag, u_exch, u_anis])

# ============================================================
# DATAFRAME (STAYS IN J/m^3)
# ============================================================
df_energy = pd.DataFrame(
    records,
    columns=["D", "L", "u_total_J_m3", "u_demag_J_m3", "u_exch_J_m3", "u_anis_J_m3"]
)

df_energy.to_csv(
    os.path.join(OUTPUT_DIR, "energy_density_maps_full.csv"),
    index=False
)

# ============================================================
# FILTER RANGES FOR PLOTTING
# ============================================================
df_energy_filt = df_energy[
    (df_energy["D"] >= D_MIN) & (df_energy["D"] <= D_MAX) &
    (df_energy["L"] >= L_MIN) & (df_energy["L"] <= L_MAX)
]

# ============================================================
# OUTLINE HELPER (NEW)
# ============================================================
def add_valid_region_outline(ax, valid_mask,
                             color="black",
                             linestyle="--",
                             linewidth=2.0,
                             zorder=20):
    """
    Dibuja una línea (segmentada) sobre las aristas de la grilla que separan
    celdas válidas (True) de inválidas/NaN (False).

    El truco es trabajar en coordenadas de píxel de imshow:
    - centros en enteros (0..N-1)
    - bordes en semienteros (-0.5..N-0.5)
    """
    nrows, ncols = valid_mask.shape
    if nrows == 0 or ncols == 0:
        return

    # Unidades de borde (para luego fusionarlas en segmentos largos)
    vert_units = []   # (x_edge, y_center)
    horiz_units = []  # (y_edge, x_center)

    # --- Fronteras verticales internas (entre columnas)
    diff_v = valid_mask[:, :-1] != valid_mask[:, 1:]   # (nrows, ncols-1)
    ys, xs = np.where(diff_v)
    for y, x in zip(ys, xs):
        vert_units.append((x + 0.5, y))

    # --- Bordes verticales externos (izquierda y derecha)
    for y in np.where(valid_mask[:, 0])[0]:
        vert_units.append((-0.5, y))
    for y in np.where(valid_mask[:, -1])[0]:
        vert_units.append((ncols - 0.5, y))

    # --- Fronteras horizontales internas (entre filas)
    diff_h = valid_mask[:-1, :] != valid_mask[1:, :]   # (nrows-1, ncols)
    ys, xs = np.where(diff_h)
    for y, x in zip(ys, xs):
        horiz_units.append((y + 0.5, x))

    # --- Bordes horizontales externos (abajo y arriba)
    for x in np.where(valid_mask[0, :])[0]:
        horiz_units.append((-0.5, x))
    for x in np.where(valid_mask[-1, :])[0]:
        horiz_units.append((nrows - 0.5, x))

    segments = []

    # Fusiona segmentos verticales contiguos (para que la línea se vea "continua")
    by_x = defaultdict(list)
    for x_edge, y in vert_units:
        by_x[x_edge].append(y)

    for x_edge, y_list in by_x.items():
        y_list = sorted(set(y_list))
        if not y_list:
            continue
        start = prev = y_list[0]
        for y in y_list[1:]:
            if y == prev + 1:
                prev = y
            else:
                segments.append([(x_edge, start - 0.5), (x_edge, prev + 0.5)])
                start = prev = y
        segments.append([(x_edge, start - 0.5), (x_edge, prev + 0.5)])

    # Fusiona segmentos horizontales contiguos
    by_y = defaultdict(list)
    for y_edge, x in horiz_units:
        by_y[y_edge].append(x)

    for y_edge, x_list in by_y.items():
        x_list = sorted(set(x_list))
        if not x_list:
            continue
        start = prev = x_list[0]
        for x in x_list[1:]:
            if x == prev + 1:
                prev = x
            else:
                segments.append([(start - 0.5, y_edge), (prev + 0.5, y_edge)])
                start = prev = x
        segments.append([(start - 0.5, y_edge), (prev + 0.5, y_edge)])

    if not segments:
        return

    lc = LineCollection(
        segments,
        colors=color,
        linewidths=linewidth,
        linestyles=linestyle,
        zorder=zorder
    )
    ax.add_collection(lc)

# ============================================================
# HEATMAP FUNCTION
# ============================================================
def plot_heatmap(df, value_col, title, filename):
    pivot = df.pivot(index="L", columns="D", values=value_col).copy()

    # Sort L and D
    pivot = pivot.sort_index(axis=0)
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    # Convert ONLY what is plotted to kJ/m^3
    pivot = pivot * ENERGY_SCALE

    D_vals = pivot.columns.values
    L_vals = pivot.index.values

    # Apply manual white mask (set NaN)
    if APPLY_WHITE_MASK:
        for (D_w, L_w) in WHITE_POINTS:
            if (D_w in pivot.columns) and (L_w in pivot.index):
                pivot.loc[L_w, D_w] = np.nan

    # Mask of valid cells for the outline (True = colored cell, False = white)
    valid_mask = np.isfinite(pivot.values)

    # Mask invalid for colormap "bad" color
    Z = np.ma.masked_invalid(pivot.values)
    cmap = plt.cm.inferno.copy()
    cmap.set_bad(color=MASK_COLOR)

    fig, ax = plt.subplots(figsize=(8, 6))

    # interpolation="none" -> celdas nítidas, bordes exactos
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, interpolation="none")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(CBAR_UNITS, fontsize=FONT_CBAR_L)
    cbar.ax.tick_params(labelsize=FONT_CBAR)

    ax.set_xticks(np.arange(len(D_vals)))
    ax.set_xticklabels(D_vals, fontsize=FONT_TICKS)

    ax.set_yticks(np.arange(len(L_vals)))
    ax.set_yticklabels(L_vals, fontsize=FONT_TICKS)

    ax.set_xlabel("D (nm)", fontsize=FONT_LABELS)
    ax.set_ylabel("L (nm)", fontsize=FONT_LABELS)
    ax.set_title(title, fontsize=FONT_TITLE)

    # Excel-like: L increases downward
    ax.invert_yaxis()

    # dashed lines between cells (grid)
    x_edges = np.arange(-0.5, len(D_vals), 1.0)
    y_edges = np.arange(-0.5, len(L_vals), 1.0)

    ax.vlines(x_edges, ymin=-0.5, ymax=len(L_vals) - 0.5,
              colors="lightgray", linestyles="--", linewidth=0.6, zorder=5)
    ax.hlines(y_edges, xmin=-0.5, xmax=len(D_vals) - 0.5,
              colors="lightgray", linestyles="--", linewidth=0.6, zorder=5)

    # NEW: dashed black outline around the non-NaN region
    if DRAW_VALID_OUTLINE:
        add_valid_region_outline(
            ax,
            valid_mask,
            color=OUTLINE_COLOR,
            linestyle=OUTLINE_LINESTYLE,
            linewidth=OUTLINE_LINEWIDTH,
            zorder=OUTLINE_ZORDER
        )

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()

# ============================================================
# PLOTS
# ============================================================
plot_heatmap(df_energy_filt, "u_total_J_m3", "Total energy density",
             "heatmap_total_D50_130_L70_200.png")

plot_heatmap(df_energy_filt, "u_demag_J_m3", "Magnetostatic energy density",
             "heatmap_demag_D50_130_L70_200.png")

plot_heatmap(df_energy_filt, "u_exch_J_m3", "Exchange energy density",
             "heatmap_exch_D50_130_L70_200.png")

plot_heatmap(df_energy_filt, "u_anis_J_m3", "Anisotropy energy density",
             "heatmap_anis_D50_130_L70_200.png")

print("==============================================")
print("Energy density maps generated successfully")
print("Heatmap/colorbar shown in:", CBAR_UNITS, "(values = J/m^3 / 1000)")
print("Dashed outline around non-NaN region:", DRAW_VALID_OUTLINE)
print("Results saved in:", OUTPUT_DIR)
print("==============================================")
