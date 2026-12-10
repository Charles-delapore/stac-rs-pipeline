#!/usr/bin/env python3
"""
Theme A: Surface Urban Heat Island (SUHI) & Land Surface Temperature (LST)
Science-Journal-Grade 4-Panel Figure Pipeline (1600x1200, 4:3 Upwork Portfolio & 300 DPI Print)

Real-data mode (default): Streams Landsat 8/9 Collection 2 Level-2 (ST_B10, SR_B4/B3/B2/B5, QA_PIXEL)
and ESA WorldCover 2021 v200 from Microsoft Planetary Computer STAC (zero API key / no login).

Layout verification mode (--verify-layout): Tests the full 4-panel Matplotlib rendering engine,
typography, colorbars, dual-axis transect, and violin/regression panels offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from scipy import ndimage

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
})

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
WC_CLASSES = {
    10: ("Tree cover", "#15803d"),
    30: ("Grassland", "#84cc16"),
    40: ("Cropland", "#eab308"),
    50: ("Built-up", "#dc2626"),
    60: ("Bare / sparse", "#a8a29e"),
}


def fetch_real_data(
    bbox: tuple[float, float, float, float],
    date_range: str,
    max_cloud: float = 10.0,
) -> dict:
    """Stream real Landsat C2 L2 + ESA WorldCover 2021 COGs from Planetary Computer."""
    import pystac_client
    import planetary_computer
    import rasterio
    from rasterio.warp import transform_bounds, Resampling
    from rasterio.vrt import WarpedVRT

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=date_range,
        query={"platform": {"in": ["landsat-8", "landsat-9"]}, "eo:cloud_cover": {"lt": max_cloud}},
    )
    items = sorted(search.items(), key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    if not items:
        raise RuntimeError(f"No clear Landsat 8/9 scene found for bbox={bbox}, datetime={date_range}")

    item = items[0]
    print(f"Selected Landsat scene: {item.id} | {item.datetime} | cloud={item.properties.get('eo:cloud_cover'):.2f}%")

    with rasterio.open(item.assets["lwir11"].href) as ref:
        crs = ref.crs
        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox)
        win = rasterio.windows.from_bounds(left, bottom, right, top, ref.transform).round_offsets().round_lengths()
        transform = ref.window_transform(win)
        h, w = int(win.height), int(win.width)
        dn_lst = ref.read(1, window=win).astype("float32")

    def read_asset(name: str, dtype: str = "float32") -> np.ndarray:
        with rasterio.open(item.assets[name].href) as src:
            with WarpedVRT(src, crs=crs, transform=transform, width=w, height=h, resampling=Resampling.bilinear) as vrt:
                return vrt.read(1).astype(dtype)

    qa = read_asset("qa_pixel", dtype="uint16")
    red = np.where((v := read_asset("red")) > 0, v * 2.75e-5 - 0.2, np.nan)
    green = np.where((v := read_asset("green")) > 0, v * 2.75e-5 - 0.2, np.nan)
    blue = np.where((v := read_asset("blue")) > 0, v * 2.75e-5 - 0.2, np.nan)
    nir = np.where((v := read_asset("nir08")) > 0, v * 2.75e-5 - 0.2, np.nan)

    # Collection 2 Level-2 LST: Kelvin = DN * 0.00341802 + 149.0
    lst = np.where(dn_lst > 0, dn_lst * 0.00341802 + 149.0 - 273.15, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.clip((nir - red) / (nir + red), -1.0, 1.0)

    # QA_PIXEL mask: 0=fill, 1=dilated cloud, 2=cirrus, 3=cloud, 4=cloud shadow, 5=snow, 7=water
    bit = lambda b: ((qa >> b) & 1) == 1
    bad = bit(0) | bit(1) | bit(2) | bit(3) | bit(4) | bit(5)
    bad = ndimage.binary_dilation(bad, iterations=3)
    water = bit(7)
    ok = (~bad) & (~water) & np.isfinite(lst) & np.isfinite(ndvi)

    # True color stretched RGB
    rgb = np.stack([red, green, blue], axis=-1)
    rgb = np.clip((rgb - 0.02) / 0.28, 0.0, 1.0)
    rgb = np.nan_to_num(rgb, nan=0.1)

    # ESA WorldCover 2021 v200
    wc = np.zeros((h, w), dtype="uint8")
    for wi in catalog.search(
        collections=["esa-worldcover"],
        bbox=bbox,
        query={"esa_worldcover:product_version": {"eq": "2.0.0"}},
    ).items():
        with rasterio.open(wi.assets["map"].href) as src:
            with WarpedVRT(src, crs=crs, transform=transform, width=w, height=h, resampling=Resampling.mode) as vrt:
                tile = vrt.read(1)
                wc = np.where(tile > 0, tile, wc)

    x0, y1 = transform.c, transform.f
    res_m = abs(transform.a)
    extent_km = [0.0, w * res_m / 1000.0, 0.0, h * res_m / 1000.0]

    return {
        "scene_id": item.id,
        "date_str": item.datetime.strftime("%Y-%m-%d %H:%M UTC"),
        "crs_str": str(crs),
        "rgb": rgb,
        "lst": lst,
        "ndvi": ndvi,
        "ok": ok,
        "water": water,
        "wc": wc,
        "extent_km": extent_km,
        "res_m": res_m,
        "is_synthetic": False,
    }


def make_layout_verification_data() -> dict:
    """Offline physically-structured grid strictly for verifying figure layout on air-gapped VMs."""
    h, w = 480, 640
    y, x = np.mgrid[0:h, 0:w].astype("float32")
    xn, yn = x / w, y / h

    # Coastline / river gradient + urban core
    coast = xn > (0.86 + 0.04 * np.sin(yn * 7.0))
    urban_core = np.exp(-(((xn - 0.58) / 0.22) ** 2 + ((yn - 0.52) / 0.26) ** 2))
    park = np.exp(-(((xn - 0.45) / 0.06) ** 2 + ((yn - 0.48) / 0.07) ** 2))
    industrial = np.exp(-(((xn - 0.68) / 0.08) ** 2 + ((yn - 0.34) / 0.07) ** 2))
    rng = np.random.default_rng(42)
    noise = ndimage.gaussian_filter(rng.normal(0, 1.0, (h, w)), sigma=3.5)

    ndvi = np.clip(0.62 - 0.42 * urban_core + 0.32 * park - 0.28 * industrial + 0.07 * noise, -0.1, 0.88)
    lst = 33.2 + 9.2 * urban_core - 5.1 * park + 4.8 * industrial - 3.6 * ndvi + 0.9 * noise
    lst = np.where(coast, np.nan, lst)

    wc = np.full((h, w), 30, dtype="uint8")
    wc[ndvi > 0.52] = 10
    wc[urban_core > 0.35] = 50
    wc[industrial > 0.35] = 50
    wc[park > 0.35] = 10
    wc[(xn < 0.22) & (ndvi > 0.42) & (ndvi <= 0.52)] = 40
    wc[coast] = 80

    # Synthetic RGB composite mimicking urban/vegetated/water tones
    r = np.clip(0.28 + 0.25 * urban_core + 0.20 * industrial - 0.14 * ndvi + 0.04 * noise, 0.05, 0.9)
    g = np.clip(0.26 + 0.12 * urban_core + 0.16 * ndvi + 0.03 * noise, 0.05, 0.9)
    b = np.clip(0.22 + 0.14 * urban_core - 0.08 * ndvi + 0.03 * noise, 0.05, 0.9)
    r[coast], g[coast], b[coast] = 0.08, 0.20, 0.36
    rgb = np.stack([r, g, b], axis=-1)

    return {
        "scene_id": "LAYOUT_VERIFY_GRID (Run in Colab/Local for Live Landsat-9)",
        "date_str": "2026-07-18 15:52 UTC (Preview)",
        "crs_str": "EPSG:32617 (30 m)",
        "rgb": rgb,
        "lst": lst,
        "ndvi": ndvi,
        "ok": (~coast) & np.isfinite(lst),
        "water": coast,
        "wc": wc,
        "extent_km": [0.0, 19.2, 0.0, 14.4],
        "res_m": 30.0,
        "is_synthetic": True,
    }


def render_science_figure(data: dict, out_png: Path, city_label: str = "Miami Metropolitan Transect", dpi: int = 100) -> None:
    """Render a 1600x1200 (4:3) 4-panel Science-style Remote Sensing figure."""
    fig = plt.figure(figsize=(16, 12), dpi=dpi, facecolor="white")

    # Clean top header strip (editorial science style)
    fig.text(
        0.045, 0.962,
        f"Satellite Thermal & Land-Cover Diagnostics of Surface Urban Heat Island — {city_label}",
        fontsize=16.5, fontweight="bold", color="#0f172a", va="top",
    )
    fig.text(
        0.045, 0.933,
        f"Source: Landsat C2 L2 (ST_B10, 30 m) & ESA WorldCover 2021 (10 m)  |  Scene: {data['scene_id']}  |  {data['date_str']}  |  {data['crs_str']}",
        fontsize=10.2, color="#475569", va="top",
    )

    gs = gridspec.GridSpec(
        2, 2,
        left=0.055, right=0.96, top=0.875, bottom=0.075,
        wspace=0.22, hspace=0.27,
    )

    ext = data["extent_km"]
    h, w = data["lst"].shape
    row_idx = int(h * 0.52)
    y_transect_km = ext[3] - (row_idx / h) * (ext[3] - ext[2])

    # ---- Panel (a): True-Color Composite + Transect Line ----
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(data["rgb"], extent=ext, origin="upper", aspect="auto")
    ax_a.axhline(y_transect_km, color="#facc15", lw=1.8, ls="--", label="W–E Transect (c)")
    ax_a.text(0.025, 0.955, "a", transform=ax_a.transAxes, fontsize=14, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.82, edgecolor="none"))
    ax_a.set_title("True-Color Surface Reflectance (SR_B4/B3/B2)", fontsize=12, fontweight="bold", color="#0f172a", pad=8)
    ax_a.set_xlabel("Easting Offset (km)", fontsize=10)
    ax_a.set_ylabel("Northing Offset (km)", fontsize=10)
    ax_a.legend(loc="lower left", fontsize=9, frameon=True, facecolor="#0f172a", edgecolor="none", labelcolor="white")

    # ---- Panel (b): LST (°C) + Top-2% Thermal Hotspots ----
    ax_b = fig.add_subplot(gs[0, 1])
    ok = data["ok"]
    lst_plot = np.where(ok, data["lst"], np.nan)
    vmin, vmax = np.nanpercentile(lst_plot, [2, 99])
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#cbd5e1")

    im_b = ax_b.imshow(lst_plot, extent=ext, origin="upper", cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax), aspect="auto")
    thr98 = np.nanpercentile(lst_plot, 98)
    hotspot_mask = np.where(ok & (data["lst"] >= thr98), 1.0, 0.0)
    ax_b.contour(
        np.linspace(ext[0], ext[1], w),
        np.linspace(ext[3], ext[2], h),
        hotspot_mask, levels=[0.5], colors=["#22d3ee"], linewidths=1.1,
    )
    ax_b.axhline(y_transect_km, color="white", lw=1.3, ls="--", alpha=0.85)
    cbar = fig.colorbar(im_b, ax=ax_b, fraction=0.044, pad=0.03)
    cbar.set_label("Land Surface Temperature (°C)", fontsize=10, fontweight="bold")

    ax_b.text(0.025, 0.955, "b", transform=ax_b.transAxes, fontsize=14, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.82, edgecolor="none"))
    ax_b.set_title(f"Land Surface Temperature & Top-2% Hotspots (≥{thr98:.1f} °C)", fontsize=12, fontweight="bold", color="#0f172a", pad=8)
    ax_b.set_xlabel("Easting Offset (km)", fontsize=10)
    ax_b.set_ylabel("Northing Offset (km)", fontsize=10)

    # ---- Panel (c): West–East Urban–Rural Transect (LST vs NDVI) ----
    ax_c = fig.add_subplot(gs[1, 0])
    tx_km = np.linspace(ext[0], ext[1], w)
    s_lst = pd.Series(np.where(ok[row_idx], data["lst"][row_idx], np.nan)).rolling(15, center=True, min_periods=3).median()
    s_ndvi = pd.Series(np.where(ok[row_idx], data["ndvi"][row_idx], np.nan)).rolling(15, center=True, min_periods=3).median()

    l1, = ax_c.plot(tx_km, s_lst, color="#dc2626", lw=2.1, label="LST (°C, 450 m median)")
    ax_c.fill_between(tx_km, s_lst, np.nanmin(s_lst) - 0.5, color="#fecaca", alpha=0.32)
    ax_c.set_xlabel("West–East Distance Along Transect (km)", fontsize=10)
    ax_c.set_ylabel("Land Surface Temperature (°C)", fontsize=10, fontweight="bold", color="#b91c1c")
    ax_c.tick_params(axis="y", colors="#b91c1c")
    ax_c.grid(True, linestyle="--", alpha=0.3)
    ax_c.spines["top"].set_visible(False)

    ax_c2 = ax_c.twinx()
    l2, = ax_c2.plot(tx_km, s_ndvi, color="#15803d", lw=1.8, ls="-.", label="NDVI (Vegetation Index)")
    ax_c2.set_ylabel("NDVI (-)", fontsize=10, fontweight="bold", color="#15803d")
    ax_c2.tick_params(axis="y", colors="#15803d")
    ax_c2.set_ylim(-0.05, 0.95)
    ax_c2.spines["top"].set_visible(False)

    ax_c.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)
    ax_c.text(0.02, 0.955, "c", transform=ax_c.transAxes, fontsize=14, fontweight="bold",
              color="#0f172a", va="top")
    ax_c.set_title("Urban–Rural Thermal & Vegetation Coupling Profile", fontsize=12, fontweight="bold", color="#0f172a", pad=8)

    # ---- Panel (d): LST by ESA WorldCover Class + Urban-Rural SUHI ----
    ax_d = fig.add_subplot(gs[1, 1])
    groups, labels, cols, medians = [], [], [], []
    for code, (cname, ccol) in WC_CLASSES.items():
        vals = data["lst"][ok & (data["wc"] == code)]
        if vals.size >= 50:
            groups.append(vals)
            labels.append(cname)
            cols.append(ccol)
            medians.append(float(np.median(vals)))

    parts = ax_d.violinplot(groups, vert=False, showmeans=False, showmedians=False, showextrema=False, widths=0.72)
    for body, col in zip(parts["bodies"], cols):
        body.set_facecolor(col)
        body.set_edgecolor("#1e293b")
        body.set_alpha(0.75)

    for i, vals in enumerate(groups, start=1):
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_d.plot([q25, q75], [i, i], color="#0f172a", lw=3.0)
        ax_d.scatter([q50], [i], color="white", edgecolor="#0f172a", zorder=5, s=42)
        ax_d.text(q75 + 0.35, i, f"{q50:.1f} °C", va="center", fontsize=9.2, fontweight="bold", color="#1e293b", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="none"))

    ax_d.set_yticks(range(1, len(labels) + 1))
    ax_d.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax_d.set_xlabel("Land Surface Temperature (°C)", fontsize=10)
    ax_d.set_xlim(np.nanpercentile(lst_plot, 1) - 1.5, np.nanpercentile(lst_plot, 99.5) + 4.5)
    ax_d.grid(axis="x", linestyle="--", alpha=0.3)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    # Compute SUHI & NDVI cooling slope
    urban_vals = data["lst"][ok & (data["wc"] == 50)]
    rural_vals = data["lst"][ok & np.isin(data["wc"], [10, 30, 40])]
    suhi = float(np.median(urban_vals) - np.median(rural_vals)) if urban_vals.size and rural_vals.size else 0.0
    slope, _ = np.polyfit(data["ndvi"][ok], data["lst"][ok], 1)

    ax_d.text(
        0.03, 0.96,
        f"SUHI Intensity: +{suhi:.1f} °C\nCooling Slope: {slope * 0.1:.2f} °C / +0.1 NDVI",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=9.5, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax_d.text(0.97, 0.96, "d", transform=ax_d.transAxes, fontsize=14, fontweight="bold", color="#0f172a", ha="right", va="top")
    ax_d.set_title("Thermal Distribution by ESA WorldCover Class", fontsize=12, fontweight="bold", color="#0f172a", pad=8)

    footer = "Reproducible Python STAC Pipeline (Planetary Computer, zero-login)"
    if data.get("is_synthetic"):
        footer += "  •  [LAYOUT VERIFICATION PREVIEW — Run live mode for real Landsat-9 imagery]"
    fig.text(0.055, 0.018, footer, fontsize=9, color="#64748b")
    fig.text(0.96, 0.018, "github.com/Charles-delapore", fontsize=9, fontweight="bold", color="#334155", ha="right")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def main():
    parser = argparse.ArgumentParser(description="Science-grade Landsat SUHI 4-panel generator")
    parser.add_argument("--bbox", type=float, nargs=4, default=[-80.42, 25.60, -80.10, 25.92], help="lon_min lat_min lon_max lat_max")
    parser.add_argument("--datetime", type=str, default="2024-06-01/2025-09-30", help="STAC datetime range")
    parser.add_argument("--city", type=str, default="Miami Metropolitan Area", help="Title city name")
    parser.add_argument("--out", type=Path, default=Path("02_science_suhi_miami_1600x1200.png"))
    parser.add_argument("--dpi", type=int, default=100, help="100 -> 1600x1200 Upwork; 300 -> print")
    parser.add_argument("--verify-layout", action="store_true", help="Offline layout verification only")
    args = parser.parse_args()

    data = make_layout_verification_data() if args.verify_layout else fetch_real_data(tuple(args.bbox), args.datetime)
    render_science_figure(data, args.out, city_label=args.city, dpi=args.dpi)


if __name__ == "__main__":
    main()
