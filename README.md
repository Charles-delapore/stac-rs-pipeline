# stac-rs-pipeline

Cloud-native **STAC API + COG** automated remote sensing and LiDAR/DEM analysis pipelines in pure Python, producing publication-grade thematic figures without manual desktop GIS editing.

## Pipelines Included

1. **Urban Heat Island & Land Surface Temperature (`theme_a_suhi_science_v2_polished.py`)**
   - Streams **Landsat 8/9 Collection 2 Level-2** (`ST_B10`, 30 m) thermal bands and **ESA WorldCover 10 m** land cover via Microsoft Planetary Computer STAC API.
   - Computes Land Surface Temperature (LST), NDVI, east-west urban-rural thermal profiles, and land-cover temperature distributions.
2. **High-Resolution Canopy Height & 3D Terrain Fusion (`theme_c_canopy_dem_science.py`)**
   - Fuses high-resolution canopy height rasters with **Copernicus DEM GLO-30** terrain hillshade and elevation bands.
   - Outputs synchronized multi-panel maps with zoomed inset windows, valley cross-sections, and elevation-stratified canopy distributions.

## Layout Previews

![SUHI Thermal Inversion Layout](figures/preview_theme_a_layout.png)

![Canopy Height and DEM Fusion Layout](figures/preview_theme_c_layout.png)

> Run `notebooks/Science_Remote_Sensing_Colab.ipynb` in Google Colab (~2–3 minutes, no login required for public STAC collections) to stream live satellite scenes and export 1600×1200 or 300 DPI figures.

### Real-data run (2026-12-10)

![Miami SUHI from Landsat 8/9 and ESA WorldCover](figures/theme_a_suhi_miami_real.png)

Generated from real Landsat Collection 2 Level-2 scene
`LC08_L2SP_015042_20250321_02_T1` (cloud cover 5.05%) and ESA WorldCover
2021 via Microsoft Planetary Computer STAC — no login or API key.

### Theme C real-data run (Meta/WRI 1 m canopy + Copernicus DEM)

![Yosemite canopy height and terrain](figures/theme_c_canopy_yosemite_real.png)

Meta/WRI 1 m canopy COGs are located by standard Bing QuadKey in the
AWS Open Data bucket `dataforgood-fb-data`, read as windows with Rasterio,
and reprojected from EPSG:3857 to the local UTM zone (EPSG:32611) before
statistics or overlay with the Copernicus DEM GLO-30 hillshade.

## Repository Layout

- `src/stac_rs_pipeline/`: Standalone Python pipeline scripts.
- `notebooks/`: One-click Google Colab notebook (`Science_Remote_Sensing_Colab.ipynb`).
- `figures/`: Multi-panel layout previews (replaceable with live Colab outputs).
- `tests/`: Offline syntax and unit tests for CI.

## Quick Start

```bash
pip install -e .
pytest -q
```

## License

MIT License — see [LICENSE](LICENSE).
