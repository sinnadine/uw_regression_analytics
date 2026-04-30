"""
generate_docs.py
Reads weather_output artefacts and writes a structured HTML report:
    weather_output/report.html

Sections:
    1.  Settings
    2.  Monitoring points
    3.  Map of monitoring points
    4.  Data quality
    5.  Model 1 — Density Gen2
    6.  Model 2 — Damage Gen2
    7.  Model 3 — Density Gen1
    8.  Model 4 — Damage Gen1
    9.  Model 5 — Damage Gen2 ~ Density
    10. Model 6 — Damage Gen1 ~ Density
    11. Model 7 — Lag Effect Density Gen2 (lag-7)
    12. Model 8 — Lag Effect Density Gen2 (lag-14)
    13. Model 9 — Lag Effect Density Gen1 (lag-7)
    14. Model 10 — Lag Effect Density Gen1 (lag-14)
    15. Wilcoxon / Mann-Whitney test
    16. Visualisation (Gen2)
    17. Visualisation (Gen1)
    18. Lag R² comparison
    19. Spearman (robust) & Pearson correlations
"""

import base64
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("weather_output")
REPORT_PATH = OUTPUT_DIR / "report.html"
QUALITY_CSV = OUTPUT_DIR / "run_quality_report.csv"
SUMMARIES_TXT = OUTPUT_DIR / "model_summaries.txt"
PLOT_FILES = {
    "gen2": {
        "density_gdd": (OUTPUT_DIR / "density_vs_gdd_gen2.png", OUTPUT_DIR / "density_vs_gdd_gen2.svg"),
        "damage_density": (OUTPUT_DIR / "damage_vs_density_gen2.png", OUTPUT_DIR / "damage_vs_density_gen2.svg"),
        "density_city": (OUTPUT_DIR / "density_by_city_gen2.png", OUTPUT_DIR / "density_by_city_gen2.svg"),
        "damage_ts": (OUTPUT_DIR / "damage_time_series_gen2.png", OUTPUT_DIR / "damage_time_series_gen2.svg"),
    },
    "gen1": {
        "density_gdd": (OUTPUT_DIR / "density_vs_gdd_gen1.png", OUTPUT_DIR / "density_vs_gdd_gen1.svg"),
        "damage_density": (OUTPUT_DIR / "damage_vs_density_gen1.png", OUTPUT_DIR / "damage_vs_density_gen1.svg"),
        "density_city": (OUTPUT_DIR / "density_by_city_gen1.png", OUTPUT_DIR / "density_by_city_gen1.svg"),
        "damage_ts": (OUTPUT_DIR / "damage_time_series_gen1.png", OUTPUT_DIR / "damage_time_series_gen1.svg"),
    },
}
LAG_COMPARISON_CSV = OUTPUT_DIR / "lag_comparison.csv"
SPEARMAN_CSV = OUTPUT_DIR / "spearman_correlations.csv"
DOMINANT_LAG_CSV = OUTPUT_DIR / "dominant_lag_summary.csv"
MEDIATION_CSV = OUTPUT_DIR / "mediation_analysis.csv"
CITY_MEDIATION_CSV = OUTPUT_DIR / "city_mediation_analysis.csv"
SPECIES_DRIVER_CSV = OUTPUT_DIR / "species_driver_comparison.csv"
SATURATION_CSV = OUTPUT_DIR / "saturation_effect.csv"
TIME_SERIES_ACF_CSV = OUTPUT_DIR / "time_series_acf.csv"
SEASONAL_SUMMARY_CSV = OUTPUT_DIR / "seasonal_decomposition_summary.csv"
PEAK_ANALYSIS_CSV = OUTPUT_DIR / "peak_analysis.csv"
PEAK_OVERLAP_CSV = OUTPUT_DIR / "peak_overlap_summary.csv"
POINT_VARIABILITY_CSV = OUTPUT_DIR / "point_variability.csv"
POINT_CLUSTER_SUMMARY_CSV = OUTPUT_DIR / "point_cluster_summary.csv"
POINT_CLUSTERS_CSV = OUTPUT_DIR / "point_clusters.csv"
MORANS_I_CSV = OUTPUT_DIR / "morans_i.csv"
RF_OLS_CSV = OUTPUT_DIR / "rf_vs_ols_comparison.csv"
RF_OLS_PLOT_FILES = (OUTPUT_DIR / "rf_vs_ols_improvement.png", OUTPUT_DIR / "rf_vs_ols_improvement.svg")
PEAK_PLOT_FILES = {
    "gen2": (OUTPUT_DIR / "peak_timeline_gen2.png", OUTPUT_DIR / "peak_timeline_gen2.svg"),
    "gen1": (OUTPUT_DIR / "peak_timeline_gen1.png", OUTPUT_DIR / "peak_timeline_gen1.svg"),
}
MIN_SPECIES_SAMPLE_SIZE = 5
SCRIPT = Path("weather_dataset.py")
GEO_FILE = Path("geo_trees.xlsx")

# ── helpers ────────────────────────────────────────────────────────────────

def _read_script_value(name: str) -> str:
    """Extract a top-level assignment value from the script as a string."""
    text = SCRIPT.read_text(encoding="utf-8")
    m = re.search(rf"^{name}\s*=\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else "—"


def _parse_model_blocks(text: str) -> dict[str, str]:
    """Split model_summaries.txt into named blocks."""
    blocks: dict[str, str] = {}
    current_name = None
    current_lines: list[str] = []
    for line in text.splitlines():
        if re.match(r"^(Model 1 — Density Gen2|Model 2 — Damage Gen2|Model 3 — Density Gen1|Model 4 — Damage Gen1|Model 5 — Damage Gen2 ~ Density|Model 6 — Damage Gen1 ~ Density|Model 7 — Lag Effect Density Gen2 \(lag-7\)|Model 8 — Lag Effect Density Gen2 \(lag-14\)|Model 9 — Lag Effect Density Gen1 \(lag-7\)|Model 10 — Lag Effect Density Gen1 \(lag-14\)|Model 11 — Interaction Density Gen2 \(GDD × City\)|Model 12 — Interaction Density Gen1 \(GDD × City\)|Model 13 — Threshold Density Gen2 \(Temp Excess\)|Model 14 — Threshold Density Gen1 \(Temp Excess\)|Model 15 — Multi-lag Density Gen2|Model 16 — Multi-lag Density Gen1|Model 17 — Stress Effects Density Gen2|Model 18 — Stress Effects Density Gen1)$", line.strip()):
            if current_name:
                blocks[current_name] = "\n".join(current_lines).strip()
            current_name = line.strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_name:
        blocks[current_name] = "\n".join(current_lines).strip()
    return blocks


def _png_b64(path: Path) -> str | None:
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode()


def _artifact_links(png_path: Path, svg_path: Path) -> str:
    links = []
    if png_path.exists():
        links.append(f'<a href="{png_path.name}">PNG</a>')
    if svg_path.exists():
        links.append(f'<a href="{svg_path.name}">SVG</a>')
    if not links:
        return ""
    return '<p style="font-size:.85rem;margin-top:-.4rem">Files: ' + " · ".join(links) + "</p>\n"


def _infer_species_from_point_name(series: pd.Series) -> pd.Series:
    point_names = series.astype("string").str.strip().str.lower()
    species = pd.Series(pd.NA, index=series.index, dtype="string")
    species = species.mask(species.isna() & point_names.str.startswith("canesc"), "Populus canescens")
    species = species.mask(species.isna() & point_names.str.startswith("ber"), "Populus berolinensis")
    species = species.mask(species.isna() & point_names.str.startswith("can"), "Populus canadensis")
    species = species.mask(species.isna() & point_names.str.startswith("nig"), "Populus nigra")
    return species.fillna("Unknown species")


# ── HTML helpers ───────────────────────────────────────────────────────────

def _h(level: int, text: str, anchor: str = "") -> str:
    id_attr = f' id="{anchor}"' if anchor else ""
    return f"<h{level}{id_attr}>{text}</h{level}>\n"


def _pre(text: str) -> str:
    escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<pre class="model">{escaped}</pre>\n'


def _kv_table(rows: list[tuple[str, str]]) -> str:
    inner = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return f'<table class="kv">{inner}</table>\n'


def _df_table(df: pd.DataFrame) -> str:
    return (
        df.to_html(index=False, border=0, classes="data", na_rep="—")
        .replace('\n', '')
    ) + "\n"


def _img_block(title: str, description: str, image: dict[str, str | Path | None], alt: str) -> str:
    html = f"<h3>{title}</h3>\n<p>{description}</p>\n"
    b64 = image.get("b64")
    if b64:
        html += (
            f'<img src="data:image/png;base64,{b64}" '
            f'alt="{alt}" style="max-width:100%;border:1px solid #ccc;margin-bottom:1rem">\n'
        )
        html += _artifact_links(image["png_path"], image["svg_path"])
    else:
        html += '<p class="warn">Plot file not found.</p>\n'
    return html


# ── section builders ───────────────────────────────────────────────────────

def section_settings() -> str:
    rows = [
        ("Period start", _read_script_value("START")),
        ("Period end", _read_script_value("END")),
        ("Base temperature (°C)", _read_script_value("BASE_TEMP")),
        ("Lag windows (days)", _read_script_value("LAGS")),
        ("Best lag used in models (days)", _read_script_value("best_lag")),
    ]
    return _h(2, "1 · Settings", "settings") + _kv_table(rows)


def section_points() -> str:
    html = _h(2, "2 · Monitoring points", "points")
    if not GEO_FILE.exists():
        return html + '<p class="warn">geo_trees.xlsx not found.</p>\n'
    df = pd.read_excel(GEO_FILE)
    if "species" not in df.columns and "point_name" in df.columns:
        df["species"] = _infer_species_from_point_name(df["point_name"])
    return html + _df_table(df)


def section_map() -> str:
    html = _h(2, "3 · Map of monitoring points", "mapview")
    if not GEO_FILE.exists():
        return html + '<p class="warn">geo_trees.xlsx not found.</p>\n'
    df = pd.read_excel(GEO_FILE)
    if "species" not in df.columns and "point_name" in df.columns:
        df["species"] = _infer_species_from_point_name(df["point_name"])
    markers = []
    for _, row in df.iterrows():
        color = "blue" if str(row["city"]).strip().lower() == "minsk" else "red"
        markers.append({
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "name": str(row["point_name"]),
            "city": str(row["city"]),
            "species": str(row.get("species", "Unknown species")),
            "color": color,
        })
    markers_json = json.dumps(markers)
    html += (
        "<p>Blue = Minsk &nbsp;&nbsp; Red = Vitebsk. "
        "Tiles: &copy; OpenStreetMap contributors.</p>\n"
        '<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>\n'
        '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>\n'
        '<div id="leafletmap" style="height:480px;border:1px solid #ccc;'
        'border-radius:6px;margin:.8rem 0;"></div>\n'
        f'<script>(function(){{\n'
        f'  var map = L.map(\'leafletmap\').setView([53.5, 27.5], 7);\n'
        f'  L.tileLayer(\'https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png\', {{\n'
        f'    attribution: \'&copy; OpenStreetMap contributors\', maxZoom: 18\n'
        f'  }}).addTo(map);\n'
        f'  var pts = {markers_json};\n'
        f'  pts.forEach(function(p) {{\n'
        f'    var color = p.color === \'blue\' ? \'#1a6bb5\' : \'#c0392b\';\n'
        f'    var fill  = p.color === \'blue\' ? \'#4a90d9\' : \'#e74c3c\';\n'
        f'    L.circleMarker([p.lat, p.lon], {{\n'
        f'      radius: 8, color: color, fillColor: fill,\n'
        f'      fillOpacity: 0.85, weight: 2\n'
        f'    }}).bindPopup(\'<strong>\' + p.name + \'</strong><br>\' + p.city + \'<br>\' + p.species).addTo(map);\n'
        f'  }});\n'
        f'}})();\n'
        f'</script>\n'
    )
    return html


def section_quality(q: pd.Series) -> str:
    rows = [
        ("Run timestamp", str(q.get("generated_at", "—"))),
        ("Weather data source", str(q.get("weather_data_source", "—"))),
        ("Daily weather rows fetched", f"{int(q.get('weather_rows', 0)):,}"),
        ("Gen-1 raw / clean rows", f"{int(q.get('gen1_raw_rows',0))} / {int(q.get('gen1_clean_rows',0))}"),
        ("Gen-2 raw / clean rows", f"{int(q.get('gen2_raw_rows',0))} / {int(q.get('gen2_clean_rows',0))}"),
        ("Merged rows (both gens)", f"{int(q.get('merged_rows',0)):,}"),
        ("Rows used in Model 1 — Density Gen2", f"{int(q.get('model1_rows', 0)):,}"),
        ("Rows used in Model 2 — Damage Gen2",  f"{int(q.get('model2_rows', 0)):,}"),
        ("Rows used in Model 3 — Density Gen1", f"{int(q.get('model3_rows', 0)):,}"),
        ("Rows used in Model 4 — Damage Gen1",  f"{int(q.get('model4_rows', 0)):,}"),
        ("Rows used in Model 5 — Damage Gen2 ~ Density",  f"{int(q.get('model5_rows', 0)):,}"),
        ("Rows used in Model 6 — Damage Gen1 ~ Density",  f"{int(q.get('model6_rows', 0)):,}"),
        ("Rows used in Model 7 — Lag Effect Density Gen2 (lag-7)",  f"{int(q.get('model7_rows', 0)):,}"),
        ("Rows used in Model 8 — Lag Effect Density Gen2 (lag-14)",  f"{int(q.get('model8_rows', 0)):,}"),
        ("Rows used in Model 9 — Lag Effect Density Gen1 (lag-7)",  f"{int(q.get('model9_rows', 0)):,}"),
        ("Rows used in Model 10 — Lag Effect Density Gen1 (lag-14)",  f"{int(q.get('model10_rows', 0)):,}"),
        ("Rows used in Model 11 — Interaction Density Gen2",  f"{int(q.get('model11_rows', 0)):,}"),
        ("Rows used in Model 12 — Interaction Density Gen1",  f"{int(q.get('model12_rows', 0)):,}"),
        ("Rows used in Model 13 — Threshold Density Gen2",  f"{int(q.get('model13_rows', 0)):,}"),
        ("Rows used in Model 14 — Threshold Density Gen1",  f"{int(q.get('model14_rows', 0)):,}"),
        ("Rows used in Model 15 — Multi-lag Density Gen2",  f"{int(q.get('model15_rows', 0)):,}"),
        ("Rows used in Model 16 — Multi-lag Density Gen1",  f"{int(q.get('model16_rows', 0)):,}"),
        ("Rows used in Model 17 — Stress Effects Density Gen2",  f"{int(q.get('model17_rows', 0)):,}"),
        ("Rows used in Model 18 — Stress Effects Density Gen1",  f"{int(q.get('model18_rows', 0)):,}"),
        ("Mediation indirect effect (gen2)", f"{float(q.get('mediation_gen2_indirect')):.4f}" if pd.notna(q.get('mediation_gen2_indirect')) else "—"),
        ("Mediation Sobel p-value (gen2)", f"{float(q.get('mediation_gen2_sobel_p')):.4f}" if pd.notna(q.get('mediation_gen2_sobel_p')) else "—"),
        ("Mediation indirect effect (gen1)", f"{float(q.get('mediation_gen1_indirect')):.4f}" if pd.notna(q.get('mediation_gen1_indirect')) else "—"),
        ("Mediation Sobel p-value (gen1)", f"{float(q.get('mediation_gen1_sobel_p')):.4f}" if pd.notna(q.get('mediation_gen1_sobel_p')) else "—"),
        ("Minsk mediation indirect (gen2)", f"{float(q.get('minsk_mediation_gen2_indirect')):.4f}" if pd.notna(q.get('minsk_mediation_gen2_indirect')) else "—"),
        ("Minsk mediation indirect (gen1)", f"{float(q.get('minsk_mediation_gen1_indirect')):.4f}" if pd.notna(q.get('minsk_mediation_gen1_indirect')) else "—"),
        ("Vitebsk mediation indirect (gen2)", f"{float(q.get('vitebsk_mediation_gen2_indirect')):.4f}" if pd.notna(q.get('vitebsk_mediation_gen2_indirect')) else "—"),
        ("Vitebsk mediation indirect (gen1)", f"{float(q.get('vitebsk_mediation_gen1_indirect')):.4f}" if pd.notna(q.get('vitebsk_mediation_gen1_indirect')) else "—"),
        ("Ber rows (gen2 / gen1)", f"{int(q.get('ber_gen2_rows', 0))} / {int(q.get('ber_gen1_rows', 0))}"),
        ("Can rows (gen2 / gen1)", f"{int(q.get('can_gen2_rows', 0))} / {int(q.get('can_gen1_rows', 0))}"),
        ("Nig rows (gen2 / gen1)", f"{int(q.get('nig_gen2_rows', 0))} / {int(q.get('nig_gen1_rows', 0))}"),
        ("Saturation plateau (gen2)", str(q.get("saturation_gen2_plateau", "—"))),
        ("Saturation LRT p-value (gen2)", f"{float(q.get('saturation_gen2_lrt_p')):.4f}" if pd.notna(q.get('saturation_gen2_lrt_p')) else "—"),
        ("Saturation density² coef (gen2)", f"{float(q.get('saturation_gen2_coef_density_sq')):.6f}" if pd.notna(q.get('saturation_gen2_coef_density_sq')) else "—"),
        ("Saturation plateau (gen1)", str(q.get("saturation_gen1_plateau", "—"))),
        ("Saturation LRT p-value (gen1)", f"{float(q.get('saturation_gen1_lrt_p')):.4f}" if pd.notna(q.get('saturation_gen1_lrt_p')) else "—"),
        ("Saturation density² coef (gen1)", f"{float(q.get('saturation_gen1_coef_density_sq')):.6f}" if pd.notna(q.get('saturation_gen1_coef_density_sq')) else "—"),
        ("Peak overlap exact (gen2)", str(q.get("peak_overlap_gen2_exact", "—"))),
        ("Peak overlap within 1 month (gen2)", str(q.get("peak_overlap_gen2_within_1m", "—"))),
        ("Peak minimum gap, months (gen2)", str(q.get("peak_overlap_gen2_min_gap_months", "—"))),
        ("Peak overlap exact (gen1)", str(q.get("peak_overlap_gen1_exact", "—"))),
        ("Peak overlap within 1 month (gen1)", str(q.get("peak_overlap_gen1_within_1m", "—"))),
        ("Peak minimum gap, months (gen1)", str(q.get("peak_overlap_gen1_min_gap_months", "—"))),
        ("Moran's I density (gen2)", f"{float(q.get('moran_gen2_density_i')):.4f}" if pd.notna(q.get('moran_gen2_density_i')) else "—"),
        ("Moran's I density p-value (gen2)", f"{float(q.get('moran_gen2_density_p')):.4f}" if pd.notna(q.get('moran_gen2_density_p')) else "—"),
        ("Moran's I damage (gen2)", f"{float(q.get('moran_gen2_damage_i')):.4f}" if pd.notna(q.get('moran_gen2_damage_i')) else "—"),
        ("Moran's I damage p-value (gen2)", f"{float(q.get('moran_gen2_damage_p')):.4f}" if pd.notna(q.get('moran_gen2_damage_p')) else "—"),
        ("Moran's I density (gen1)", f"{float(q.get('moran_gen1_density_i')):.4f}" if pd.notna(q.get('moran_gen1_density_i')) else "—"),
        ("Moran's I density p-value (gen1)", f"{float(q.get('moran_gen1_density_p')):.4f}" if pd.notna(q.get('moran_gen1_density_p')) else "—"),
        ("Moran's I damage (gen1)", f"{float(q.get('moran_gen1_damage_i')):.4f}" if pd.notna(q.get('moran_gen1_damage_i')) else "—"),
        ("Moran's I damage p-value (gen1)", f"{float(q.get('moran_gen1_damage_p')):.4f}" if pd.notna(q.get('moran_gen1_damage_p')) else "—"),
        ("RF vs OLS winner (Density Gen2)", str(q.get("rf_ols_density_gen2_winner", "—"))),
        ("RF vs OLS ΔR² (Density Gen2)", f"{float(q.get('rf_ols_density_gen2_delta_r2')):.4f}" if pd.notna(q.get('rf_ols_density_gen2_delta_r2')) else "—"),
        ("RF vs OLS ΔRMSE (Density Gen2)", f"{float(q.get('rf_ols_density_gen2_delta_rmse')):.4f}" if pd.notna(q.get('rf_ols_density_gen2_delta_rmse')) else "—"),
        ("RF vs OLS winner (Density Gen1)", str(q.get("rf_ols_density_gen1_winner", "—"))),
        ("RF vs OLS ΔR² (Density Gen1)", f"{float(q.get('rf_ols_density_gen1_delta_r2')):.4f}" if pd.notna(q.get('rf_ols_density_gen1_delta_r2')) else "—"),
        ("RF vs OLS ΔRMSE (Density Gen1)", f"{float(q.get('rf_ols_density_gen1_delta_rmse')):.4f}" if pd.notna(q.get('rf_ols_density_gen1_delta_rmse')) else "—"),
        ("Dominant lag (gen2, min p)", str(q.get("dominant_lag_gen2", "—"))),
        ("Dominant lag (gen1, min p)", str(q.get("dominant_lag_gen1", "—"))),
    ]
    return _h(2, "4 · Data quality", "quality") + _kv_table(rows)


def section_model(number: int, title: str, anchor: str, text: str) -> str:
    return _h(2, f"{number} · {title}", anchor) + _pre(text)


def section_wilcoxon(p_val: float) -> str:
    conclusion = "significant (p < 0.05)" if p_val < 0.05 else "not significant (p ≥ 0.05)"
    rows = [
        ("Test", "Mann-Whitney U (Wilcoxon rank-sum)"),
        ("Groups", "Minsk vs Vitebsk — density_2_gen"),
        ("p-value", f"{p_val:.6f}"),
        ("Conclusion", f"Difference is <strong>{conclusion}</strong>"),
    ]
    return _h(2, "23 · Wilcoxon / Mann-Whitney test", "wilcoxon") + _kv_table(rows)


def section_plot(plot_images: dict[str, dict[str, str | Path | None]]) -> str:
    html = _h(2, "24 · Visualisation", "plot")
    html += "<p>Gen2 figures. City colors are consistent across figures: Minsk in blue and Vitebsk in red. Regression lines are fitted across all plotted observations.</p>\n"
    html += _img_block(
        "Density vs GDD",
        "Scatter of density_2_gen against GDD lag with an overall regression line.",
        plot_images.get("density_gdd"),
        "Density vs GDD scatter",
    )
    html += _img_block(
        "Damage vs Density",
        "Scatter of damage_2_gen_mean against density_2_gen with an overall regression line.",
        plot_images.get("damage_density"),
        "Damage vs Density scatter",
    )
    html += _img_block(
        "Density by City",
        "Boxplot for density_2_gen grouped by city.",
        plot_images.get("density_city"),
        "Density by city boxplot",
    )
    html += _img_block(
        "Damage Time Series",
        "Mean damage_2_gen_mean over time by city.",
        plot_images.get("damage_ts"),
        "Damage time series by city",
    )
    return html


def section_plot_gen1(plot_images: dict[str, dict[str, str | Path | None]]) -> str:
    html = _h(2, "25 · Visualisation (Gen1)", "plotgen1")
    html += "<p>Gen1 figures with the same city color mapping and regression styling as Gen2.</p>\n"
    html += _img_block(
        "Density vs GDD",
        "Scatter of density_1_gen against GDD lag with an overall regression line.",
        plot_images.get("density_gdd"),
        "Gen1 density vs GDD scatter",
    )
    html += _img_block(
        "Damage vs Density",
        "Scatter of damage_1_gen_mean against density_1_gen with an overall regression line.",
        plot_images.get("damage_density"),
        "Gen1 damage vs density scatter",
    )
    html += _img_block(
        "Density by City",
        "Boxplot for density_1_gen grouped by city.",
        plot_images.get("density_city"),
        "Gen1 density by city boxplot",
    )
    html += _img_block(
        "Damage Time Series",
        "Mean damage_1_gen_mean over time by city.",
        plot_images.get("damage_ts"),
        "Gen1 damage time series by city",
    )
    return html


def section_lag_comparison(csv_path: Path) -> str:
    html = _h(2, "26 · Lag R² comparison", "lagcomp")
    html += "<p>R² and Adjusted R² for each model fitted with lag-3, lag-7, and lag-14.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">lag_comparison.csv not found.</p>\n'
    return html


def section_spearman(csv_path: Path) -> str:
    html = _h(2, "27 · Spearman (robust) & Pearson correlations", "spearman")
    html += "<p>Spearman ρ (rank-based, robust to outliers) and Pearson r (linear): density vs GDD and damage vs density.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">spearman_correlations.csv not found.</p>\n'
    return html


def section_dominant_lag(csv_path: Path) -> str:
    html = _h(2, "28 · Dominant Lag Summary", "dominantlag")
    html += "<p>Dominant lag is selected from the multi-lag models (lag3, lag7, lag14) by minimum p-value and by maximum absolute standardized beta.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">dominant_lag_summary.csv not found.</p>\n'
    return html


def section_mediation(csv_path: Path) -> str:
    html = _h(2, "29 · Mediation Analysis", "mediation")
    html += "<p>Causal chain framing: GDD → density → damage. Table shows path coefficients (a, b, c, c′), indirect effect a×b, Sobel test p-value, and bootstrap 95% CI.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">mediation_analysis.csv not found.</p>\n'
    return html


def section_city_mediation(csv_path: Path) -> str:
    html = _h(2, "30 · City-Stratified Mediation", "citymediation")
    html += "<p>The same mediation chain is estimated separately for Minsk and Vitebsk to test whether indirect effects differ by city.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">city_mediation_analysis.csv not found.</p>\n'
    return html


def section_species_drivers(csv_path: Path) -> str:
    html = _h(2, "31 · Species-Specific Drivers", "speciesdrivers")
    html += "<p>Species-specific models compare driver structure for Populus berolinensis, Populus canadensis, and Populus nigra.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _h(3, "Minimum Sample Size Check")
        html += (
            f"<p>Minimum sample size for species-specific model interpretation: "
            f"<strong>n ≥ {MIN_SPECIES_SAMPLE_SIZE}</strong> per species and generation.</p>\n"
        )

        min_sample_df = df[["species", "generation", "n"]].copy()
        min_sample_df["status"] = min_sample_df["n"].apply(
            lambda n: "OK" if pd.notna(n) and int(n) >= MIN_SPECIES_SAMPLE_SIZE else "Below minimum"
        )
        html += _df_table(min_sample_df)

        if (min_sample_df["status"] == "Below minimum").any():
            html += (
                '<p class="warn">Some species-generation models are below the minimum sample size. '
                "Treat coefficients and p-values as exploratory for those rows.</p>\n"
            )

        html += _h(3, "Model Comparison")
        html += _df_table(df)
    else:
        html += '<p class="warn">species_driver_comparison.csv not found.</p>\n'
    return html


def section_saturation(csv_path: Path) -> str:
    html = _h(2, "32 · Saturation Effect (Plateau)", "saturation")
    html += (
        "<p>Plateau test compares linear and quadratic damage~density models with city controls. "
        "Strong saturation evidence is flagged when density² is negative and significant, and the "
        "marginal slope at the maximum observed density is non-positive.</p>\n"
    )
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
        if "plateau_strict" in df.columns and (df["plateau_strict"].astype(str).str.lower() == "true").any():
            html += (
                '<p class="warn">At least one generation shows strong plateau evidence '
                "(damage growth stalls at high density).</p>\n"
            )
    else:
        html += '<p class="warn">saturation_effect.csv not found.</p>\n'
    return html


def section_time_series() -> str:
    html = _h(2, "33 · Time Series Analysis", "timeseries")
    html += "<p>Includes autocorrelation (ACF), seasonal decomposition, and peak timing comparison for density and damage.</p>\n"

    html += _h(3, "ACF")
    if TIME_SERIES_ACF_CSV.exists():
        html += _df_table(pd.read_csv(TIME_SERIES_ACF_CSV))
    else:
        html += '<p class="warn">time_series_acf.csv not found.</p>\n'

    html += _h(3, "Seasonal Decomposition Summary")
    if SEASONAL_SUMMARY_CSV.exists():
        html += _df_table(pd.read_csv(SEASONAL_SUMMARY_CSV))
    else:
        html += '<p class="warn">seasonal_decomposition_summary.csv not found.</p>\n'

    html += _h(3, "Peak Analysis")
    if PEAK_ANALYSIS_CSV.exists():
        peak_df = pd.read_csv(PEAK_ANALYSIS_CSV)
        html += _df_table(peak_df)
    else:
        html += '<p class="warn">peak_analysis.csv not found.</p>\n'

    html += _h(3, "Peak Coincidence (Density vs Damage)")
    if PEAK_OVERLAP_CSV.exists():
        overlap_df = pd.read_csv(PEAK_OVERLAP_CSV)
        html += _df_table(overlap_df)
    else:
        html += '<p class="warn">peak_overlap_summary.csv not found.</p>\n'

    html += _h(3, "Peak Timelines")
    for generation, (png_path, svg_path) in PEAK_PLOT_FILES.items():
        b64 = _png_b64(png_path)
        if b64:
            html += (
                f'<h4 style="margin-top:0.6rem">{generation.upper()}</h4>'
                f'<img src="data:image/png;base64,{b64}" '
                f'alt="Peak timeline {generation}" style="max-width:100%;border:1px solid #ccc;margin-bottom:0.5rem">\n'
            )
            html += _artifact_links(png_path, svg_path)
        else:
            html += f'<p class="warn">Peak timeline plot not found for {generation}.</p>\n'

    return html


def section_spatial() -> str:
    html = _h(2, "34 · Spatial Analysis", "spatial")
    html += "<p><strong>5.1 Variability between points:</strong> point-level variance summaries and clustering.</p>\n"

    html += _h(3, "Point Variability")
    if POINT_VARIABILITY_CSV.exists():
        html += _df_table(pd.read_csv(POINT_VARIABILITY_CSV))
    else:
        html += '<p class="warn">point_variability.csv not found.</p>\n'

    html += _h(3, "Point Clustering Summary")
    if POINT_CLUSTER_SUMMARY_CSV.exists():
        html += _df_table(pd.read_csv(POINT_CLUSTER_SUMMARY_CSV))
    else:
        html += '<p class="warn">point_cluster_summary.csv not found.</p>\n'

    if POINT_CLUSTERS_CSV.exists():
        html += '<p style="font-size:.9rem">Detailed cluster assignments: '
        html += f'<a href="{POINT_CLUSTERS_CSV.name}">{POINT_CLUSTERS_CSV.name}</a></p>\n'

        cluster_df = pd.read_csv(POINT_CLUSTERS_CSV)
        cluster_df = cluster_df.dropna(subset=["lat", "lon", "cluster_id", "generation", "point_name"])
        if not cluster_df.empty:
            palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
            cluster_ids = sorted({int(c) for c in cluster_df["cluster_id"].dropna().unique()})

            marker_rows = []
            for _, row in cluster_df.iterrows():
                marker_rows.append(
                    {
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                        "point_name": str(row["point_name"]),
                        "generation": str(row["generation"]),
                        "cluster_id": int(row["cluster_id"]),
                        "city": str(row.get("city", "")),
                        "species": str(row.get("species", "")),
                        "mean_density": None if pd.isna(row.get("mean_density")) else float(row.get("mean_density")),
                        "mean_damage": None if pd.isna(row.get("mean_damage")) else float(row.get("mean_damage")),
                    }
                )

            markers_json = json.dumps(marker_rows)
            html += _h(3, "Cluster Map")
            html += "<p>Point clusters on map (gen1/gen2 toggle). Colors represent cluster IDs within each generation.</p>\n"
            if cluster_ids:
                legend_items = []
                for cid in cluster_ids:
                    color = palette[(cid - 1) % len(palette)]
                    legend_items.append(
                        f'<span style="display:inline-flex;align-items:center;gap:.35rem;margin-right:.9rem">'
                        f'<span style="width:12px;height:12px;border-radius:50%;background:{color};display:inline-block;border:1px solid #3d4f60"></span>'
                        f'Cluster {cid}</span>'
                    )
                html += '<p style="font-size:.9rem;margin:.2rem 0 .7rem">' + "".join(legend_items) + "</p>\n"
            html += '<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>\n'
            html += '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>\n'
            html += '<div id="cluster-map" style="height:500px;border:1px solid #ccc;border-radius:6px;margin:.8rem 0;"></div>\n'
            html += (
                '<script>(function(){\n'
                '  var map = L.map("cluster-map").setView([53.5, 27.5], 7);\n'
                '  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {\n'
                '    attribution: "&copy; OpenStreetMap contributors", maxZoom: 18\n'
                '  }).addTo(map);\n'
                f'  var pts = {markers_json};\n'
                '  var palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"];\n'
                '  var layers = {};\n'
                '  ["gen1", "gen2"].forEach(function(g){ layers[g] = L.layerGroup(); });\n'
                '  pts.forEach(function(p){\n'
                '    if (!layers[p.generation]) { layers[p.generation] = L.layerGroup(); }\n'
                '    var color = palette[(p.cluster_id - 1) % palette.length];\n'
                '    var marker = L.circleMarker([p.lat, p.lon], {\n'
                '      radius: 8, color: color, fillColor: color, fillOpacity: 0.85, weight: 2\n'
                '    });\n'
                '    var densityTxt = p.mean_density === null ? "—" : p.mean_density.toFixed(2);\n'
                '    var damageTxt = p.mean_damage === null ? "—" : p.mean_damage.toFixed(2);\n'
                '    marker.bindPopup(\n'
                '      "<strong>" + p.point_name + "</strong><br>" +\n'
                '      p.generation + " | Cluster " + p.cluster_id + "<br>" +\n'
                '      p.city + "<br>" + p.species + "<br>" +\n'
                '      "mean density: " + densityTxt + "<br>" +\n'
                '      "mean damage: " + damageTxt\n'
                '    );\n'
                '    marker.addTo(layers[p.generation]);\n'
                '  });\n'
                '  layers["gen2"].addTo(map);\n'
                '  L.control.layers(null, {"Gen2 clusters": layers["gen2"], "Gen1 clusters": layers["gen1"]}, {collapsed:false}).addTo(map);\n'
                '})();</script>\n'
            )

    html += "<p><strong>5.2 Spatial autocorrelation (Moran’s I):</strong> inverse-distance row-standardized weights with permutation p-values.</p>\n"
    if MORANS_I_CSV.exists():
        html += _df_table(pd.read_csv(MORANS_I_CSV))
    else:
        html += '<p class="warn">morans_i.csv not found.</p>\n'

    return html


def section_rf_vs_ols() -> str:
    html = _h(2, "35 · Random Forest vs OLS", "rfvsols")
    html += "<p>Predictive benchmark with identical cross-validation splits: OLS vs Random Forest. Improvements are shown as ΔR² = RF−OLS and ΔRMSE = OLS−RF.</p>\n"

    if RF_OLS_CSV.exists():
        df = pd.read_csv(RF_OLS_CSV)

        valid = df[df.get("status", "").astype(str).str.lower() == "ok"].copy()
        if not valid.empty:
            damage_rows = valid[valid["benchmark"].astype(str).str.contains("Damage", case=False, na=False)]
            density_rows = valid[valid["benchmark"].astype(str).str.contains("Density", case=False, na=False)]

            damage_winners = sorted(set(damage_rows["winner"].dropna().astype(str)))
            density_winners = sorted(set(density_rows["winner"].dropna().astype(str)))

            damage_text = "mixed"
            if len(damage_winners) == 1:
                damage_text = damage_winners[0]

            if len(density_winners) == 1:
                density_text = density_winners[0]
            else:
                density_parts = []
                for _, row in density_rows.iterrows():
                    density_parts.append(f"{row['benchmark']}: {row['winner']}")
                density_text = "mixed (" + "; ".join(density_parts) + ")"

            html += _h(3, "Executive Summary")
            html += (
                "<p><strong>Default recommendation:</strong> "
                f"for <strong>damage</strong> targets use <strong>{damage_text}</strong>; "
                f"for <strong>density</strong> targets use <strong>{density_text}</strong>. "
                "Use benchmark-specific rows below when outcomes are mixed.</p>\n"
            )

        html += _df_table(df)

        if not valid.empty:
            valid["recommended_model"] = valid["winner"].where(
                valid["winner"].isin(["RandomForest", "OLS"]),
                "Review manually",
            )
            valid["why"] = valid.apply(
                lambda r: (
                    f"ΔR²={float(r['delta_r2_rf_minus_ols']):+.3f}, "
                    f"ΔRMSE={float(r['delta_rmse_ols_minus_rf']):+.3f}, "
                    f"ΔMAE={float(r['delta_mae_ols_minus_rf']):+.3f}"
                ),
                axis=1,
            )

            rf_wins = int((valid["winner"] == "RandomForest").sum())
            ols_wins = int((valid["winner"] == "OLS").sum())

            rec_df = valid[["benchmark", "recommended_model", "why"]].rename(
                columns={
                    "benchmark": "target_benchmark",
                }
            )
            html += _h(3, "Model Recommendation")
            html += (
                "<p>Practical model choice by target: use the winner from cross-validated metrics. "
                "Positive deltas mean advantage for Random Forest.</p>\n"
            )
            html += _df_table(rec_df)
            html += (
                f"<p><strong>Summary:</strong> Random Forest wins <strong>{rf_wins}</strong> benchmark(s), "
                f"OLS wins <strong>{ols_wins}</strong> benchmark(s).</p>\n"
            )
    else:
        html += '<p class="warn">rf_vs_ols_comparison.csv not found.</p>\n'

    png_path, svg_path = RF_OLS_PLOT_FILES
    b64 = _png_b64(png_path)
    if b64:
        html += (
            f'<img src="data:image/png;base64,{b64}" '
            'alt="RF vs OLS improvement" style="max-width:100%;border:1px solid #ccc;margin:.6rem 0 .8rem">\n'
        )
        html += _artifact_links(png_path, svg_path)
    else:
        html += '<p class="warn">RF vs OLS improvement plot not found.</p>\n'

    return html


# ── nav / chrome ───────────────────────────────────────────────────────────

NAV_ITEMS = [
    ("settings",  "1 Settings"),
    ("points",    "2 Points"),
    ("mapview",   "3 Map"),
    ("quality",   "4 Data quality"),
    ("model1",    "5 Model 1 — Density Gen2"),
    ("model2",    "6 Model 2 — Damage Gen2"),
    ("model3",    "7 Model 3 — Density Gen1"),
    ("model4",    "8 Model 4 — Damage Gen1"),
    ("model5",    "9 Model 5 — Damage~Density Gen2"),
    ("model6",    "10 Model 6 — Damage~Density Gen1"),
    ("model7",    "11 Lag Effect lag-7"),
    ("model8",    "12 Lag Effect lag-14"),
    ("model9",    "13 Lag Effect Gen1 lag-7"),
    ("model10",   "14 Lag Effect Gen1 lag-14"),
    ("model11",   "15 Interaction Gen2"),
    ("model12",   "16 Interaction Gen1"),
    ("model13",   "17 Threshold Gen2"),
    ("model14",   "18 Threshold Gen1"),
    ("model15",   "19 Multi-lag Gen2"),
    ("model16",   "20 Multi-lag Gen1"),
    ("model17",   "21 Stress Effects Gen2"),
    ("model18",   "22 Stress Effects Gen1"),
    ("wilcoxon",  "23 Wilcoxon"),
    ("plot",      "24 Plot Gen2"),
    ("plotgen1",  "25 Plot Gen1"),
    ("lagcomp",   "26 Lag R² comparison"),
    ("spearman",  "27 Spearman & Pearson"),
    ("dominantlag", "28 Dominant lag"),
    ("mediation", "29 Mediation"),
    ("citymediation", "30 City mediation"),
    ("speciesdrivers", "31 Species drivers"),
    ("saturation", "32 Saturation"),
    ("timeseries", "33 Time series"),
    ("spatial", "34 Spatial"),
    ("rfvsols", "35 RF vs OLS"),
]

CSS = """
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f7f9fc; color: #222; }
nav { position: sticky; top: 0; background: #1a3a5c; padding: 0.5rem 1.5rem;
      display: flex; gap: 1.2rem; flex-wrap: wrap; z-index: 10; }
nav a { color: #a8d0f5; text-decoration: none; font-size: 0.85rem; white-space: nowrap; }
nav a:hover { color: #fff; }
main { max-width: 1000px; margin: 2rem auto; padding: 0 1.5rem 4rem; }
h1 { color: #1a3a5c; border-bottom: 3px solid #1a3a5c; padding-bottom: .4rem; }
h2 { color: #1a3a5c; margin-top: 2.5rem; border-left: 4px solid #4a90d9; padding-left: .6rem; }
table.kv { border-collapse: collapse; margin: .8rem 0; width: 100%; max-width: 680px; }
table.kv th { text-align: left; width: 50%; background: #e9f0fb;
               padding: .45rem .7rem; font-weight: 600; border: 1px solid #c8d8ee; }
table.kv td { padding: .45rem .7rem; border: 1px solid #c8d8ee; background: #fff; }
table.data { border-collapse: collapse; width: 100%; margin: .8rem 0; font-size: .88rem; }
table.data th { background: #1a3a5c; color: #fff; padding: .4rem .6rem; text-align: left; }
table.data td { padding: .38rem .6rem; border-bottom: 1px solid #dde4ef; background: #fff; }
table.data tr:nth-child(even) td { background: #f0f4fb; }
pre.model { background: #19232d; color: #e8eaf0; font-size: .78rem; line-height: 1.45;
            padding: 1.2rem; border-radius: 6px; overflow-x: auto; }
h3 { color: #254d73; margin-top: 1.4rem; }
.warn { background: #fff3cd; border-left: 4px solid #f0ad4e; padding: .5rem .8rem;
        border-radius: 4px; }
footer { text-align: center; color: #888; font-size: .8rem; margin-top: 3rem; }
"""

def _html_page(body: str) -> str:
    nav_html = "".join(f'<a href="#{a}">{label}</a>' for a, label in NAV_ITEMS)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weather × Tree-density report</title>
<style>{CSS}</style>
</head>
<body>
<nav>{nav_html}</nav>
<main>
<h1>Weather × Tree-density analysis</h1>
{body}
<footer>Generated {generated} · weather_dataset.py</footer>
</main>
</body>
</html>
"""


# ── main ───────────────────────────────────────────────────────────────────

def generate() -> None:
    for path in (QUALITY_CSV, SUMMARIES_TXT):
        if not path.exists():
            raise FileNotFoundError(
                f"Required output file not found: {path}\n"
                "Run weather_dataset.py first."
            )

    quality = pd.read_csv(QUALITY_CSV).iloc[0]
    model_blocks = _parse_model_blocks(SUMMARIES_TXT.read_text(encoding="utf-8"))
    plot_images = {
        generation: {
            key: {
                "b64": _png_b64(png_path),
                "png_path": png_path,
                "svg_path": svg_path,
            }
            for key, (png_path, svg_path) in files.items()
        }
        for generation, files in PLOT_FILES.items()
    }

    body = (
        section_settings()
        + section_points()
        + section_map()
        + section_quality(quality)
        + section_model(5, "Model 1 — Density Gen2", "model1", model_blocks.get("Model 1 — Density Gen2", "Not found"))
        + section_model(6, "Model 2 — Damage Gen2",  "model2", model_blocks.get("Model 2 — Damage Gen2",  "Not found"))
        + section_model(7, "Model 3 — Density Gen1", "model3", model_blocks.get("Model 3 — Density Gen1", "Not found"))
        + section_model(8, "Model 4 — Damage Gen1",  "model4", model_blocks.get("Model 4 — Damage Gen1",  "Not found"))
        + section_model(9, "Model 5 — Damage Gen2 ~ Density", "model5", model_blocks.get("Model 5 — Damage Gen2 ~ Density", "Not found"))
        + section_model(10, "Model 6 — Damage Gen1 ~ Density", "model6", model_blocks.get("Model 6 — Damage Gen1 ~ Density", "Not found"))
        + section_model(11, "Model 7 — Lag Effect Density Gen2 (lag-7)", "model7", model_blocks.get("Model 7 — Lag Effect Density Gen2 (lag-7)", "Not found"))
        + section_model(12, "Model 8 — Lag Effect Density Gen2 (lag-14)", "model8", model_blocks.get("Model 8 — Lag Effect Density Gen2 (lag-14)", "Not found"))
        + section_model(13, "Model 9 — Lag Effect Density Gen1 (lag-7)", "model9", model_blocks.get("Model 9 — Lag Effect Density Gen1 (lag-7)", "Not found"))
        + section_model(14, "Model 10 — Lag Effect Density Gen1 (lag-14)", "model10", model_blocks.get("Model 10 — Lag Effect Density Gen1 (lag-14)", "Not found"))
        + section_model(15, "Model 11 — Interaction Density Gen2 (GDD × City)", "model11", model_blocks.get("Model 11 — Interaction Density Gen2 (GDD × City)", "Not found"))
        + section_model(16, "Model 12 — Interaction Density Gen1 (GDD × City)", "model12", model_blocks.get("Model 12 — Interaction Density Gen1 (GDD × City)", "Not found"))
        + section_model(17, "Model 13 — Threshold Density Gen2 (Temp Excess)", "model13", model_blocks.get("Model 13 — Threshold Density Gen2 (Temp Excess)", "Not found"))
        + section_model(18, "Model 14 — Threshold Density Gen1 (Temp Excess)", "model14", model_blocks.get("Model 14 — Threshold Density Gen1 (Temp Excess)", "Not found"))
        + section_model(19, "Model 15 — Multi-lag Density Gen2", "model15", model_blocks.get("Model 15 — Multi-lag Density Gen2", "Not found"))
        + section_model(20, "Model 16 — Multi-lag Density Gen1", "model16", model_blocks.get("Model 16 — Multi-lag Density Gen1", "Not found"))
        + section_model(21, "Model 17 — Stress Effects Density Gen2", "model17", model_blocks.get("Model 17 — Stress Effects Density Gen2", "Not found"))
        + section_model(22, "Model 18 — Stress Effects Density Gen1", "model18", model_blocks.get("Model 18 — Stress Effects Density Gen1", "Not found"))
        + section_wilcoxon(float(quality.get("wilcoxon_p", 1.0)))
        + section_plot(plot_images["gen2"])
        + section_plot_gen1(plot_images["gen1"])
        + section_lag_comparison(LAG_COMPARISON_CSV)
        + section_spearman(SPEARMAN_CSV)
        + section_dominant_lag(DOMINANT_LAG_CSV)
        + section_mediation(MEDIATION_CSV)
        + section_city_mediation(CITY_MEDIATION_CSV)
        + section_species_drivers(SPECIES_DRIVER_CSV)
        + section_saturation(SATURATION_CSV)
        + section_time_series()
        + section_spatial()
        + section_rf_vs_ols()
    )

    REPORT_PATH.write_text(_html_page(body), encoding="utf-8")
    print(f"Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    generate()
