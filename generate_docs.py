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

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from sklearn.ensemble import RandomForestRegressor

# ── paths ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("weather_output")
REPORT_PATH = OUTPUT_DIR / "report.html"
DOCX_REPORT_PATH = OUTPUT_DIR / "report_additional.docx"
PNG_REPORT_PATH = OUTPUT_DIR / "report_additional.png"
POINTS_DAILY_CSV = OUTPUT_DIR / "weather_points_daily_2020_2024.csv"
DISSERTATION_SUMMARY_MD = OUTPUT_DIR / "dissertation_results_summary.md"
DISSERTATION_CAPTIONS_MD = OUTPUT_DIR / "dissertation_figure_captions.md"
DISSERTATION_APPENDIX_XLSX = OUTPUT_DIR / "dissertation_appendix_tables.xlsx"
TOTAL_PDF_REPORT_PATH = OUTPUT_DIR / "dissertation_total_report.pdf"
PDF_MAX_ROWS_PER_TABLE = 120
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
DOCX_CHARTS = [
    ("Density vs GDD (Gen2)", OUTPUT_DIR / "density_vs_gdd_gen2.png"),
    ("Damage vs Density (Gen2)", OUTPUT_DIR / "damage_vs_density_gen2.png"),
    ("Density vs GDD (Gen1)", OUTPUT_DIR / "density_vs_gdd_gen1.png"),
    ("Damage vs Density (Gen1)", OUTPUT_DIR / "damage_vs_density_gen1.png"),
    ("RF vs OLS Improvement", OUTPUT_DIR / "rf_vs_ols_improvement.png"),
    ("Peak Timeline (Gen2)", OUTPUT_DIR / "peak_timeline_gen2.png"),
    ("Peak Timeline (Gen1)", OUTPUT_DIR / "peak_timeline_gen1.png"),
]
PEAK_PLOT_FILES = {
    "gen2": (OUTPUT_DIR / "peak_timeline_gen2.png", OUTPUT_DIR / "peak_timeline_gen2.svg"),
    "gen1": (OUTPUT_DIR / "peak_timeline_gen1.png", OUTPUT_DIR / "peak_timeline_gen1.svg"),
}
MIN_SPECIES_SAMPLE_SIZE = 5
SCRIPT = Path("weather_dataset.py")
GEO_FILE = Path("geo_trees.xlsx")
INPUT_1GEN_XLSX = Path("dataset_trees_relative_damage_1gen.xlsx")
INPUT_2GEN_XLSX = Path("dataset_trees_relative_damage_2gen.xlsx")
ADDITIONAL_PNG_FILES = {
    "chapter1_scheme": OUTPUT_DIR / "chapter1_conceptual_scheme.png",
    "chapter2_map": OUTPUT_DIR / "chapter2_1_monitoring_map.png",
    "chapter3_3_boxplot": OUTPUT_DIR / "chapter3_3_boxplot_minsk_vs_vitebsk.png",
    "chapter3_4_1_lags": OUTPUT_DIR / "chapter3_4_1_gdd_lag_comparison.png",
    "chapter3_5_saturation": OUTPUT_DIR / "chapter3_5_saturation_curve.png",
    "chapter3_6_timeline": OUTPUT_DIR / "chapter3_6_seasonal_timeline_gen1_gen2.png",
    "chapter3_7_4_species": OUTPUT_DIR / "chapter3_7_4_species_comparison.png",
    "chapter3_8_rf_importance": OUTPUT_DIR / "chapter3_8_rf_variable_importance.png",
}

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


def _append_df_to_docx(document: Document, df: pd.DataFrame) -> None:
    if df.empty:
        document.add_paragraph("No rows available.")
        return

    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for idx, col in enumerate(df.columns):
        header_cells[idx].text = str(col)

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = "—" if pd.isna(value) else str(value)


def _set_docx_base_style(document: Document) -> None:
    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)


def _add_docx_title_page(document: Document) -> None:
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Weather x Tree-density Analysis")
    run.bold = True
    run.font.size = Pt(24)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle.add_run("Additional Report")
    sub_run.font.size = Pt(16)

    document.add_paragraph("")
    generated = document.add_paragraph()
    generated.alignment = WD_ALIGN_PARAGRAPH.CENTER
    generated.add_run(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    toc_note = document.add_paragraph()
    toc_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    toc_note.add_run("Table of contents can be added from Word: References > Table of Contents.")

    document.add_page_break()


def _build_executive_summary_df(quality: pd.Series) -> pd.DataFrame:
    rows = [
        {"Metric": "Weather source", "Value": str(quality.get("weather_data_source", "—"))},
        {"Metric": "Daily weather rows", "Value": f"{int(quality.get('weather_rows', 0)):,}"},
        {"Metric": "Gen1 clean rows", "Value": f"{int(quality.get('gen1_clean_rows', 0)):,}"},
        {"Metric": "Gen2 clean rows", "Value": f"{int(quality.get('gen2_clean_rows', 0)):,}"},
        {"Metric": "Merged rows", "Value": f"{int(quality.get('merged_rows', 0)):,}"},
        {"Metric": "Wilcoxon p-value", "Value": f"{float(quality.get('wilcoxon_p', 1.0)):.6f}"},
    ]
    return pd.DataFrame(rows)


def _build_model_choice_df() -> pd.DataFrame:
    if not RF_OLS_CSV.exists():
        return pd.DataFrame([{"Benchmark": "RF vs OLS", "Winner": "Missing rf_vs_ols_comparison.csv", "Delta R2": "—", "Delta RMSE": "—"}])

    df = pd.read_csv(RF_OLS_CSV)
    if df.empty:
        return pd.DataFrame([{"Benchmark": "RF vs OLS", "Winner": "No rows", "Delta R2": "—", "Delta RMSE": "—"}])

    out = pd.DataFrame({
        "Benchmark": df.get("benchmark", pd.Series(["—"] * len(df))).astype(str),
        "Winner": df.get("winner", pd.Series(["—"] * len(df))).astype(str),
        "Delta R2": pd.to_numeric(df.get("delta_r2_rf_minus_ols"), errors="coerce").map(lambda x: "—" if pd.isna(x) else f"{x:+.4f}"),
        "Delta RMSE": pd.to_numeric(df.get("delta_rmse_ols_minus_rf"), errors="coerce").map(lambda x: "—" if pd.isna(x) else f"{x:+.4f}"),
    })
    return out


def _build_dominant_lag_df() -> pd.DataFrame:
    if not DOMINANT_LAG_CSV.exists():
        return pd.DataFrame([{"generation": "—", "best_lag_by_p": "Missing dominant_lag_summary.csv", "best_lag_by_abs_beta": "—"}])
    return pd.read_csv(DOMINANT_LAG_CSV)


def _add_chart_to_docx(document: Document, title: str, png_path: Path) -> None:
    document.add_heading(title, level=3)
    if png_path.exists():
        document.add_picture(str(png_path), width=Inches(6.5))
    else:
        document.add_paragraph(f"Missing chart: {png_path.name}")


def _parse_numeric_mean(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.replace("\t", "", regex=False).str.replace(",", ".", regex=False)
    # Keep the leading numeric value before optional "±" or other trailing text.
    extracted = text.str.extract(r"^\s*([-+]?\d*\.?\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _load_tree_generation(path: Path, sheet: str, generation: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = [str(c).strip() for c in df.columns]

    density_col = next((c for c in df.columns if c.lower().startswith("mine density")), None)
    damage_col = next((c for c in df.columns if c.lower().startswith("damaged leaf area")), None)
    if density_col is None or damage_col is None:
        return pd.DataFrame()

    out = df[["date", "point_name", density_col, damage_col]].copy()
    out = out.rename(columns={density_col: "density", damage_col: "damage"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce", dayfirst=True)
    out["point_name"] = out["point_name"].astype("string").str.strip()
    out["density"] = _parse_numeric_mean(out["density"])
    out["damage"] = _parse_numeric_mean(out["damage"])
    out["generation"] = generation
    return out.dropna(subset=["date", "point_name", "density", "damage"])


def _load_tree_long() -> pd.DataFrame:
    if not INPUT_1GEN_XLSX.exists() or not INPUT_2GEN_XLSX.exists() or not GEO_FILE.exists():
        return pd.DataFrame()

    g1 = _load_tree_generation(INPUT_1GEN_XLSX, "1gen", "gen1")
    g2 = _load_tree_generation(INPUT_2GEN_XLSX, "2gen", "gen2")
    tree = pd.concat([g1, g2], ignore_index=True)
    if tree.empty:
        return tree

    geo = pd.read_excel(GEO_FILE)
    geo.columns = [str(c).strip() for c in geo.columns]
    geo["point_name"] = geo["point_name"].astype("string").str.strip()
    tree = tree.merge(geo[["point_name", "city", "lat", "lon"]], on="point_name", how="left")
    tree["species"] = _infer_species_from_point_name(tree["point_name"])
    return tree.dropna(subset=["city"])


def _save_chapter1_scheme() -> None:
    fig, ax = plt.subplots(figsize=(11, 7), dpi=180)
    ax.axis("off")

    boxes = {
        "Weather\n(GDD, Temp, Precip)": (0.1, 0.62, 0.25, 0.2),
        "Density\n(Gen1, Gen2)": (0.4, 0.62, 0.22, 0.2),
        "Damage\n(Leaf area %)": (0.7, 0.62, 0.22, 0.2),
        "Moderators\n(City, Species)": (0.4, 0.24, 0.22, 0.2),
    }
    for label, (x, y, w, h) in boxes.items():
        rect = plt.Rectangle((x, y), w, h, facecolor="#eaf2fb", edgecolor="#1a3a5c", linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12)

    ax.annotate("", xy=(0.4, 0.72), xytext=(0.35, 0.72), arrowprops=dict(arrowstyle="->", lw=2, color="#1a3a5c"))
    ax.annotate("", xy=(0.7, 0.72), xytext=(0.62, 0.72), arrowprops=dict(arrowstyle="->", lw=2, color="#1a3a5c"))
    ax.annotate("", xy=(0.51, 0.62), xytext=(0.51, 0.44), arrowprops=dict(arrowstyle="->", lw=2, color="#1a3a5c", linestyle="--"))
    ax.annotate("", xy=(0.81, 0.62), xytext=(0.55, 0.44), arrowprops=dict(arrowstyle="->", lw=2, color="#1a3a5c", linestyle="--"))

    ax.set_title("Schemat koncepcyjny badan - Rozdzial I", fontsize=18, fontweight="bold", pad=14)
    fig.savefig(ADDITIONAL_PNG_FILES["chapter1_scheme"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter2_map() -> None:
    if not GEO_FILE.exists():
        return
    geo = pd.read_excel(GEO_FILE)
    geo.columns = [str(c).strip() for c in geo.columns]
    geo = geo.dropna(subset=["lat", "lon", "city"])

    fig, ax = plt.subplots(figsize=(9, 7), dpi=180)
    city_palette = {"Minsk": "#2b6cb0", "Vitebsk": "#c53030"}

    for city, group in geo.groupby("city"):
        color = city_palette.get(str(city), "#6b7280")
        ax.scatter(group["lon"], group["lat"], s=48, alpha=0.85, label=str(city), color=color, edgecolors="white", linewidths=0.7)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Mapa punktow monitoringowych - 2.1", fontsize=15, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.savefig(ADDITIONAL_PNG_FILES["chapter2_map"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_3_boxplot(tree: pd.DataFrame) -> None:
    if tree.empty:
        return
    df = tree[(tree["generation"] == "gen2") & (tree["city"].isin(["Minsk", "Vitebsk"]))].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 6), dpi=180)
    data = [
        pd.to_numeric(df.loc[df["city"] == "Minsk", "density"], errors="coerce").dropna().to_numpy(),
        pd.to_numeric(df.loc[df["city"] == "Vitebsk", "density"], errors="coerce").dropna().to_numpy(),
    ]
    bp = ax.boxplot(data, tick_labels=["Minsk", "Vitebsk"], patch_artist=True)
    colors = ["#2b6cb0", "#c53030"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.45)
    ax.set_ylabel("Mine density (Gen2)")
    ax.set_title("Boxplot Minsk vs Vitebsk - 3.3", fontsize=15, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_3_boxplot"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_4_1_lag_comparison() -> None:
    if not LAG_COMPARISON_CSV.exists():
        return
    lag_df = pd.read_csv(LAG_COMPARISON_CSV)
    lag_df = lag_df[["model", "R2_lag3", "R2_lag7", "R2_lag14"]].copy()
    melted = lag_df.melt(id_vars="model", var_name="lag", value_name="r2")
    melted["lag"] = melted["lag"].str.replace("R2_", "")

    fig, ax = plt.subplots(figsize=(12, 7), dpi=180)
    models = lag_df["model"].tolist()
    x = np.arange(len(models))
    width = 0.22
    order = ["lag3", "lag7", "lag14"]
    colors = {"lag3": "#6b7280", "lag7": "#2b6cb0", "lag14": "#c53030"}
    for i, lag in enumerate(order):
        vals = melted[melted["lag"] == lag]["r2"].to_numpy()
        ax.bar(x + (i - 1) * width, vals, width=width, label=lag.upper(), color=colors[lag])

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("Model ", "M") for m in models], rotation=20, ha="right")
    ax.set_ylabel("R2")
    ax.set_title("Porownanie lagow GDD - 3.4.1", fontsize=15, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_4_1_lags"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_5_saturation(tree: pd.DataFrame) -> None:
    if tree.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180, sharey=True)
    colors = {"gen1": "#2b6cb0", "gen2": "#c53030"}

    for ax, gen in zip(axes, ["gen1", "gen2"]):
        sub = tree[tree["generation"] == gen].dropna(subset=["density", "damage"]).copy()
        if len(sub) < 6:
            ax.text(0.5, 0.5, f"Not enough data for {gen}", ha="center", va="center")
            ax.axis("off")
            continue

        x = sub["density"].astype(float).to_numpy()
        y = sub["damage"].astype(float).to_numpy()
        ax.scatter(x, y, alpha=0.65, s=28, color=colors[gen], edgecolors="white", linewidths=0.5)
        coef = np.polyfit(x, y, 2)
        xs = np.linspace(np.nanmin(x), np.nanmax(x), 200)
        ys = coef[0] * xs**2 + coef[1] * xs + coef[2]
        ax.plot(xs, ys, color="#111827", lw=2)
        ax.set_title(gen.upper())
        ax.set_xlabel("Density")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Damage (%)")
    fig.suptitle("Krzywa efektu nasycenia - 3.5", fontsize=16, fontweight="bold")
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_5_saturation"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_6_timeline(tree: pd.DataFrame) -> None:
    if tree.empty:
        return
    tmp = tree.copy()
    tmp["month"] = tmp["date"].dt.to_period("M").dt.to_timestamp()

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=180, sharex=True)
    for ax, gen, color in zip(axes, ["gen1", "gen2"], ["#2b6cb0", "#c53030"]):
        sub = tmp[tmp["generation"] == gen]
        if sub.empty:
            ax.text(0.5, 0.5, f"No data for {gen}", ha="center", va="center")
            ax.axis("off")
            continue
        monthly = sub.groupby("month", as_index=False).agg(mean_density=("density", "mean"), mean_damage=("damage", "mean"))
        ax.plot(monthly["month"], monthly["mean_density"], color=color, lw=2.2, label="Mean density")
        ax2 = ax.twinx()
        ax2.plot(monthly["month"], monthly["mean_damage"], color="#111827", lw=1.8, linestyle="--", label="Mean damage")
        ax.set_ylabel("Density")
        ax2.set_ylabel("Damage (%)")
        ax.set_title(gen.upper())
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Month")
    fig.suptitle("Seasonal timeline Gen1/Gen2 - 3.6", fontsize=16, fontweight="bold")
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_6_timeline"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_7_4_species() -> None:
    if not SPECIES_DRIVER_CSV.exists():
        return
    df = pd.read_csv(SPECIES_DRIVER_CSV)
    if df.empty:
        return
    df = df.copy()
    df["label"] = df["species"].astype(str).str.replace("Populus ", "", regex=False) + " (" + df["generation"].astype(str).str.upper() + ")"
    df["r2"] = pd.to_numeric(df["r2"], errors="coerce")
    df["n"] = pd.to_numeric(df["n"], errors="coerce")

    fig, ax = plt.subplots(figsize=(11, 6), dpi=180)
    bars = ax.bar(df["label"], df["r2"].fillna(0), color=["#2b6cb0" if "GEN1" in x else "#c53030" for x in df["label"]])
    for rect, nval in zip(bars, df["n"]):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.01, f"n={int(nval) if pd.notna(nval) else 0}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("R2")
    ax.set_title("Species comparison - 3.7.4", fontsize=15, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_7_4_species"], bbox_inches="tight")
    plt.close(fig)


def _save_chapter3_8_rf_importance(tree: pd.DataFrame) -> None:
    if tree.empty or not POINTS_DAILY_CSV.exists():
        return

    weather = pd.read_csv(POINTS_DAILY_CSV)
    weather["date"] = pd.to_datetime(weather["date"], errors="coerce")
    weather = weather.dropna(subset=["city", "date"])
    city_daily = weather.groupby(["city", "date"], as_index=False).agg(
        temp=("temp", "mean"),
        tmax=("tmax", "mean"),
        prcp=("prcp", "mean"),
        wspd=("wspd", "mean"),
        pres=("pres", "mean"),
    )
    city_daily["gdd"] = (city_daily["temp"] - 10).clip(lower=0)
    city_daily = city_daily.sort_values(["city", "date"])
    city_daily["gdd_lag7"] = city_daily.groupby("city")["gdd"].shift(7)

    merged = tree.merge(city_daily, on=["city", "date"], how="left")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=180)
    for ax, gen, title in zip(axes, ["gen1", "gen2"], ["GEN1", "GEN2"]):
        sub = merged[merged["generation"] == gen].copy()
        sub = sub.dropna(subset=["density", "gdd_lag7", "temp", "tmax", "prcp", "wspd", "pres", "city"])

        if len(sub) < 12:
            ax.text(0.5, 0.5, f"Not enough rows for {title}", ha="center", va="center")
            ax.axis("off")
            continue

        X = sub[["gdd_lag7", "temp", "tmax", "prcp", "wspd", "pres", "city"]].copy()
        X = pd.get_dummies(X, columns=["city"], drop_first=False)
        y = np.log1p(sub["density"].astype(float).to_numpy())

        rf = RandomForestRegressor(n_estimators=600, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)

        ax.barh(imp.index[::-1], imp.values[::-1], color="#2b6cb0" if gen == "gen1" else "#c53030")
        ax.set_title(title)
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle("Variable importance RF - 3.8", fontsize=16, fontweight="bold")
    fig.savefig(ADDITIONAL_PNG_FILES["chapter3_8_rf_importance"], bbox_inches="tight")
    plt.close(fig)


def generate_additional_chapter_pngs() -> None:
    tree = _load_tree_long()

    _save_chapter1_scheme()
    _save_chapter2_map()
    _save_chapter3_3_boxplot(tree)
    _save_chapter3_4_1_lag_comparison()
    _save_chapter3_5_saturation(tree)
    _save_chapter3_6_timeline(tree)
    _save_chapter3_7_4_species()
    _save_chapter3_8_rf_importance(tree)

    print("Additional chapter PNGs written:")
    for name, path in ADDITIONAL_PNG_FILES.items():
        status = "OK" if path.exists() else "MISSING"
        print(f" - {name}: {path} [{status}]")


def _load_optional_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _format_float(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def generate_dissertation_bundle(quality: pd.Series) -> None:
    lag_df = _load_optional_csv(LAG_COMPARISON_CSV)
    sat_df = _load_optional_csv(SATURATION_CSV)
    rf_df = _load_optional_csv(RF_OLS_CSV)
    peak_df = _load_optional_csv(PEAK_OVERLAP_CSV)
    species_df = _load_optional_csv(SPECIES_DRIVER_CSV)

    lines = [
        "# Dissertation Results Summary",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Dataset and Quality",
        f"- Weather source: {quality.get('weather_data_source', '—')}",
        f"- Daily weather rows: {int(quality.get('weather_rows', 0)):,}",
        f"- Clean biological rows: gen1={int(quality.get('gen1_clean_rows', 0)):,}, gen2={int(quality.get('gen2_clean_rows', 0)):,}",
        f"- Integrated rows used in modeling: {int(quality.get('merged_rows', 0)):,}",
        "",
        "## Core Inferential Highlights",
        f"- Minsk vs Vitebsk distribution contrast (Mann-Whitney): p={_format_float(quality.get('wilcoxon_p', pd.NA), 6)}.",
        f"- Dominant lag by minimum p-value: gen2={quality.get('dominant_lag_gen2', '—')}, gen1={quality.get('dominant_lag_gen1', '—')}.",
        f"- Mediation indirect effects: gen2={_format_float(quality.get('mediation_gen2_indirect', pd.NA))}, gen1={_format_float(quality.get('mediation_gen1_indirect', pd.NA))}.",
        "",
        "## Model-Comparison Highlights",
    ]

    if not rf_df.empty:
        ok_df = rf_df[rf_df.get("status", "").astype(str).str.lower() == "ok"].copy()
        if not ok_df.empty:
            rf_wins = int((ok_df["winner"] == "RandomForest").sum())
            ols_wins = int((ok_df["winner"] == "OLS").sum())
            best_row = ok_df.sort_values("delta_r2_rf_minus_ols", ascending=False).iloc[0]
            lines.extend([
                f"- Random Forest wins in {rf_wins} benchmark(s); OLS wins in {ols_wins} benchmark(s).",
                f"- Largest RF gain appears for {best_row['benchmark']}: ΔR2={_format_float(best_row['delta_r2_rf_minus_ols'])}, ΔRMSE={_format_float(best_row['delta_rmse_ols_minus_rf'])}.",
            ])
        else:
            lines.append("- RF vs OLS comparison exists, but no rows marked as status=ok.")
    else:
        lines.append("- RF vs OLS comparison file is not available.")

    lines.append("")
    lines.append("## Saturation and Seasonality")
    if not sat_df.empty:
        for _, row in sat_df.iterrows():
            lines.append(
                "- "
                + f"{str(row.get('generation', '—')).upper()}: plateau_strict={row.get('plateau_strict', '—')}, "
                + f"LRT p={_format_float(row.get('lrt_p_linear_vs_quadratic', pd.NA))}, "
                + f"turning_density={_format_float(row.get('turning_density', pd.NA), 3)}"
            )
    else:
        lines.append("- Saturation results file is not available.")

    if not peak_df.empty:
        lines.append("")
        lines.append("## Peak Synchrony")
        for _, row in peak_df.iterrows():
            lines.append(
                "- "
                + f"{str(row.get('generation', '—')).upper()}: "
                + f"exact overlap={row.get('exact_overlap_count', '—')}, "
                + f"within 1 month={row.get('within_1_month_overlap_count', '—')}, "
                + f"min gap months={row.get('min_peak_gap_months', '—')}"
            )

    if not species_df.empty:
        lines.append("")
        lines.append("## Species-Level Contrasts")
        species_df = species_df.copy()
        species_df["r2"] = pd.to_numeric(species_df.get("r2"), errors="coerce")
        top_species = species_df.sort_values("r2", ascending=False).head(3)
        for _, row in top_species.iterrows():
            lines.append(
                "- "
                + f"{row.get('species', '—')} {str(row.get('generation', '—')).upper()}: "
                + f"R2={_format_float(row.get('r2', pd.NA))}, n={row.get('n', '—')}"
            )

    lines.extend([
        "",
        "## Suggested Dissertation Placement",
        "- Methodology chapter: conceptual scheme and monitoring map.",
        "- Results chapter: lag comparison, saturation curve, seasonal timeline.",
        "- Discussion chapter: species-specific differences and RF variable importance.",
    ])
    DISSERTATION_SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")

    captions = [
        "# Dissertation Figure Captions",
        "",
        "## Chapter-Oriented Figures",
        "",
        "1. chapter1_conceptual_scheme.png - Conceptual framework linking weather forcing, density dynamics, and downstream leaf-damage outcomes with city/species moderation.",
        "2. chapter2_1_monitoring_map.png - Spatial distribution of monitoring points across Minsk and Vitebsk.",
        "3. chapter3_3_boxplot_minsk_vs_vitebsk.png - Between-city contrast in Gen2 mine density using boxplot distribution summaries.",
        "4. chapter3_4_1_gdd_lag_comparison.png - Comparative model fit (R2) across lag-3, lag-7, and lag-14 GDD formulations.",
        "5. chapter3_5_saturation_curve.png - Non-linear response curve demonstrating potential saturation in damage at higher density levels.",
        "6. chapter3_6_seasonal_timeline_gen1_gen2.png - Temporal seasonal profiles for density and damage in Gen1 and Gen2.",
        "7. chapter3_7_4_species_comparison.png - Species-level explanatory performance (R2) with sample-size annotations.",
        "8. chapter3_8_rf_variable_importance.png - Random Forest feature-importance ranking for environmental and contextual predictors.",
        "",
        "## Reporting Note",
        "Use consistent figure citation style in text, e.g., Figure 3.4.1 for chapter3_4_1_gdd_lag_comparison.png.",
    ]
    DISSERTATION_CAPTIONS_MD.write_text("\n".join(captions), encoding="utf-8")

    appendix_sources = [
        ("run_quality", QUALITY_CSV),
        ("lag_comparison", LAG_COMPARISON_CSV),
        ("dominant_lag", DOMINANT_LAG_CSV),
        ("mediation", MEDIATION_CSV),
        ("city_mediation", CITY_MEDIATION_CSV),
        ("species_driver", SPECIES_DRIVER_CSV),
        ("saturation", SATURATION_CSV),
        ("acf", TIME_SERIES_ACF_CSV),
        ("seasonal_summary", SEASONAL_SUMMARY_CSV),
        ("peak_overlap", PEAK_OVERLAP_CSV),
        ("morans_i", MORANS_I_CSV),
        ("rf_vs_ols", RF_OLS_CSV),
    ]
    with pd.ExcelWriter(DISSERTATION_APPENDIX_XLSX) as writer:
        for sheet_name, csv_path in appendix_sources:
            if csv_path.exists():
                pd.read_csv(csv_path).to_excel(writer, sheet_name=sheet_name[:31], index=False)

    print(f"Dissertation summary written to: {DISSERTATION_SUMMARY_MD}")
    print(f"Dissertation captions written to: {DISSERTATION_CAPTIONS_MD}")
    print(f"Dissertation appendix workbook written to: {DISSERTATION_APPENDIX_XLSX}")


def _add_pdf_cover_page(pdf: PdfPages, quality: pd.Series, png_count: int, csv_count: int) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=180)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.05, 0.95, "Dissertation Total Report", fontsize=24, fontweight="bold", va="top")
    ax.text(0.05, 0.9, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", fontsize=11, va="top")
    ax.text(0.05, 0.84, "Contents", fontsize=14, fontweight="bold", va="top")
    ax.text(0.07, 0.8, f"- PNG figures included: {png_count}", fontsize=11, va="top")
    ax.text(0.07, 0.77, f"- CSV tables included: {csv_count}", fontsize=11, va="top")
    ax.text(0.07, 0.74, "- Sections: all available figures and all available tabular outputs", fontsize=11, va="top")

    ax.text(0.05, 0.67, "Run Snapshot", fontsize=14, fontweight="bold", va="top")
    snapshot = [
        f"Weather source: {quality.get('weather_data_source', '—')}",
        f"Weather rows: {int(quality.get('weather_rows', 0)):,}",
        f"Gen1 clean rows: {int(quality.get('gen1_clean_rows', 0)):,}",
        f"Gen2 clean rows: {int(quality.get('gen2_clean_rows', 0)):,}",
        f"Merged rows: {int(quality.get('merged_rows', 0)):,}",
    ]
    ax.text(0.07, 0.63, "\n".join(snapshot), fontsize=11, va="top")

    pdf.savefig(fig)
    plt.close(fig)


def _add_pdf_section_page(pdf: PdfPages, title: str, subtitle: str = "") -> None:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=180)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.07, 0.92, title, fontsize=22, fontweight="bold", va="top")
    if subtitle:
        ax.text(0.07, 0.86, subtitle, fontsize=12, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def _add_pdf_image_page(pdf: PdfPages, image_path: Path) -> None:
    fig = plt.figure(figsize=(8.27, 11.69), dpi=180)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_title(image_path.name, fontsize=12, loc="left", pad=10)
    try:
        img = mpimg.imread(image_path)
        ax.imshow(img)
    except Exception as exc:
        ax.text(0.5, 0.5, f"Failed to read {image_path.name}\n{exc}", ha="center", va="center", fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def _normalize_df_for_pdf(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(lambda x: "—" if pd.isna(x) else str(x))
        out[col] = out[col].map(lambda x: x if len(x) <= 60 else (x[:57] + "..."))
    return out


def _add_pdf_table_pages(pdf: PdfPages, table_path: Path) -> None:
    try:
        df = pd.read_csv(table_path)
    except Exception as exc:
        fig = plt.figure(figsize=(11.69, 8.27), dpi=180)
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.01, 0.95, f"{table_path.name}", fontsize=12, fontweight="bold", va="top")
        ax.text(0.01, 0.85, f"Failed to load table: {exc}", fontsize=10, va="top")
        pdf.savefig(fig)
        plt.close(fig)
        return

    if df.empty:
        fig = plt.figure(figsize=(11.69, 8.27), dpi=180)
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.01, 0.95, f"{table_path.name}", fontsize=12, fontweight="bold", va="top")
        ax.text(0.01, 0.85, "Table is empty.", fontsize=10, va="top")
        pdf.savefig(fig)
        plt.close(fig)
        return

    total_rows = len(df)
    preview_df = df.head(PDF_MAX_ROWS_PER_TABLE)
    table_df = _normalize_df_for_pdf(preview_df)
    col_count = max(1, len(table_df.columns))
    rows_per_page = 26 if col_count <= 8 else 18 if col_count <= 14 else 12

    # Add a compact metadata page for the table.
    meta = plt.figure(figsize=(11.69, 8.27), dpi=180)
    axm = meta.add_subplot(111)
    axm.axis("off")
    axm.text(0.01, 0.95, table_path.name, fontsize=12, fontweight="bold", va="top")
    axm.text(0.01, 0.88, f"rows total: {total_rows:,}", fontsize=10, va="top")
    axm.text(0.01, 0.84, f"columns: {len(df.columns):,}", fontsize=10, va="top")
    if total_rows > PDF_MAX_ROWS_PER_TABLE:
        axm.text(0.01, 0.80, f"preview limited to first {PDF_MAX_ROWS_PER_TABLE:,} rows for PDF performance", fontsize=10, va="top")
    pdf.savefig(meta)
    plt.close(meta)

    for start in range(0, len(table_df), rows_per_page):
        chunk = table_df.iloc[start:start + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27), dpi=180)
        ax = fig.add_subplot(111)
        ax.axis("off")
        page_idx = start // rows_per_page + 1
        total_pages = (len(table_df) - 1) // rows_per_page + 1
        ax.set_title(f"{table_path.name}  |  page {page_idx}/{total_pages}", fontsize=11, loc="left")

        table = ax.table(
            cellText=chunk.values,
            colLabels=[str(c) for c in chunk.columns],
            loc="center",
            cellLoc="left",
            colLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.2)
        pdf.savefig(fig)
        plt.close(fig)


def generate_total_pdf_report(quality: pd.Series) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    png_paths = sorted(OUTPUT_DIR.glob("*.png"))
    csv_paths = sorted(OUTPUT_DIR.glob("*.csv"))

    c = canvas.Canvas(str(TOTAL_PDF_REPORT_PATH), pagesize=A4)
    page_w, page_h = A4
    left = 36
    right = 36
    top = 36
    bottom = 36

    # Cover
    y = page_h - top
    c.setFont("Helvetica-Bold", 22)
    c.drawString(left, y, "Dissertation Total Report")
    y -= 28
    c.setFont("Helvetica", 10)
    c.drawString(left, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 18
    c.drawString(left, y, f"PNG figures included: {len(png_paths)}")
    y -= 14
    c.drawString(left, y, f"CSV tables included: {len(csv_paths)}")
    y -= 22
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y, "Run snapshot")
    y -= 18
    c.setFont("Helvetica", 10)
    snapshot = [
        f"Weather source: {quality.get('weather_data_source', '—')}",
        f"Weather rows: {int(quality.get('weather_rows', 0)):,}",
        f"Gen1 clean rows: {int(quality.get('gen1_clean_rows', 0)):,}",
        f"Gen2 clean rows: {int(quality.get('gen2_clean_rows', 0)):,}",
        f"Merged rows: {int(quality.get('merged_rows', 0)):,}",
    ]
    for line in snapshot:
        c.drawString(left, y, line)
        y -= 14
    c.showPage()

    # Figures section
    c.setFont("Helvetica-Bold", 16)
    c.drawString(left, page_h - top, "Figures")
    c.setFont("Helvetica", 10)
    c.drawString(left, page_h - top - 18, "All PNG outputs from weather_output")
    c.showPage()

    for png_path in png_paths:
        c.setFont("Helvetica-Bold", 11)
        c.drawString(left, page_h - top, png_path.name)
        try:
            img = ImageReader(str(png_path))
            iw, ih = img.getSize()
            avail_w = page_w - left - right
            avail_h = page_h - top - bottom - 24
            scale = min(avail_w / iw, avail_h / ih)
            draw_w = iw * scale
            draw_h = ih * scale
            x = left + (avail_w - draw_w) / 2
            y_img = bottom + (avail_h - draw_h) / 2
            c.drawImage(img, x, y_img, width=draw_w, height=draw_h, preserveAspectRatio=True, mask='auto')
        except Exception as exc:
            c.setFont("Helvetica", 10)
            c.drawString(left, page_h - top - 20, f"Failed to draw image: {exc}")
        c.showPage()

    # Tables section
    c.setFont("Helvetica-Bold", 16)
    c.drawString(left, page_h - top, "Tables")
    c.setFont("Helvetica", 10)
    c.drawString(left, page_h - top - 18, "All CSV outputs from weather_output; paginated preview per table")
    c.showPage()

    for csv_path in csv_paths:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(left, page_h - top, csv_path.name)
            c.setFont("Helvetica", 10)
            c.drawString(left, page_h - top - 18, f"Failed to load table: {exc}")
            c.showPage()
            continue

        # Summary page per table file.
        c.setFont("Helvetica-Bold", 12)
        c.drawString(left, page_h - top, csv_path.name)
        c.setFont("Helvetica", 10)
        c.drawString(left, page_h - top - 18, f"Rows total: {len(df):,}")
        c.drawString(left, page_h - top - 32, f"Columns: {len(df.columns):,}")
        if len(df) > PDF_MAX_ROWS_PER_TABLE:
            c.drawString(left, page_h - top - 46, f"Preview rows in PDF: first {PDF_MAX_ROWS_PER_TABLE:,}")
        c.showPage()

        preview = df.head(PDF_MAX_ROWS_PER_TABLE).copy()
        for col in preview.columns:
            preview[col] = preview[col].map(lambda x: "—" if pd.isna(x) else str(x))
            preview[col] = preview[col].map(lambda x: x if len(x) <= 24 else (x[:21] + "..."))

        max_cols = 8
        cols = list(preview.columns[:max_cols])
        omitted_cols = len(preview.columns) - len(cols)
        rows_per_page = 38
        line_h = 13

        for start in range(0, len(preview), rows_per_page):
            chunk = preview.iloc[start:start + rows_per_page]
            y = page_h - top

            c.setFont("Helvetica-Bold", 10)
            page_idx = start // rows_per_page + 1
            total_pages = (len(preview) - 1) // rows_per_page + 1 if len(preview) else 1
            c.drawString(left, y, f"{csv_path.name}  |  page {page_idx}/{total_pages}")
            y -= line_h
            if omitted_cols > 0:
                c.setFont("Helvetica", 8)
                c.drawString(left, y, f"Note: {omitted_cols} column(s) omitted in PDF preview for readability.")
                y -= line_h

            c.setFont("Courier-Bold", 7)
            header = " | ".join([str(cn)[:16].ljust(16) for cn in cols])
            c.drawString(left, y, header)
            y -= line_h

            c.setFont("Courier", 7)
            for _, row in chunk.iterrows():
                line = " | ".join([str(row[cn])[:16].ljust(16) for cn in cols])
                c.drawString(left, y, line)
                y -= line_h
                if y < bottom + line_h:
                    break
            c.showPage()

    c.save()
    print(f"Total PDF report written to: {TOTAL_PDF_REPORT_PATH}")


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


def generate_docx(quality: pd.Series, model_blocks: dict[str, str]) -> None:
    doc = Document()
    _set_docx_base_style(doc)
    _add_docx_title_page(doc)

    doc.add_heading("Table of Contents", level=1)
    doc.add_paragraph("Use Word's automatic table of contents to populate this section after opening the file.")
    doc.add_page_break()

    doc.add_heading("Executive Summary", level=1)
    doc.add_heading("Run snapshot", level=2)
    _append_df_to_docx(doc, _build_executive_summary_df(quality))

    doc.add_heading("Model selection snapshot (RF vs OLS)", level=2)
    _append_df_to_docx(doc, _build_model_choice_df())

    doc.add_heading("Dominant lag snapshot", level=2)
    _append_df_to_docx(doc, _build_dominant_lag_df())

    doc.add_page_break()

    doc.add_heading("Key Charts", level=1)
    for chart_title, chart_path in DOCX_CHARTS:
        _add_chart_to_docx(doc, chart_title, chart_path)

    doc.add_page_break()

    doc.add_heading("Detailed Sections", level=1)

    doc.add_heading("Settings", level=2)
    settings_rows = [
        ("Period start", _read_script_value("START")),
        ("Period end", _read_script_value("END")),
        ("Base temperature (°C)", _read_script_value("BASE_TEMP")),
        ("Lag windows (days)", _read_script_value("LAGS")),
    ]
    for key, value in settings_rows:
        doc.add_paragraph(f"{key}: {value}")

    doc.add_heading("Data quality highlights", level=2)
    quality_keys = [
        "weather_data_source",
        "weather_rows",
        "gen1_clean_rows",
        "gen2_clean_rows",
        "merged_rows",
        "wilcoxon_p",
    ]
    for key in quality_keys:
        val = quality.get(key)
        text = "—" if pd.isna(val) else str(val)
        doc.add_paragraph(f"{key}: {text}")

    doc.add_heading("Model summaries", level=2)
    for model_name in [
        "Model 1 — Density Gen2",
        "Model 2 — Damage Gen2",
        "Model 3 — Density Gen1",
        "Model 4 — Damage Gen1",
        "Model 5 — Damage Gen2 ~ Density",
        "Model 6 — Damage Gen1 ~ Density",
        "Model 7 — Lag Effect Density Gen2 (lag-7)",
        "Model 8 — Lag Effect Density Gen2 (lag-14)",
        "Model 9 — Lag Effect Density Gen1 (lag-7)",
        "Model 10 — Lag Effect Density Gen1 (lag-14)",
        "Model 11 — Interaction Density Gen2 (GDD × City)",
        "Model 12 — Interaction Density Gen1 (GDD × City)",
        "Model 13 — Threshold Density Gen2 (Temp Excess)",
        "Model 14 — Threshold Density Gen1 (Temp Excess)",
        "Model 15 — Multi-lag Density Gen2",
        "Model 16 — Multi-lag Density Gen1",
        "Model 17 — Stress Effects Density Gen2",
        "Model 18 — Stress Effects Density Gen1",
    ]:
        doc.add_heading(model_name, level=3)
        doc.add_paragraph(model_blocks.get(model_name, "Not found"))

    table_sections = [
        ("Lag comparison", LAG_COMPARISON_CSV),
        ("Spearman correlations", SPEARMAN_CSV),
        ("Dominant lag summary", DOMINANT_LAG_CSV),
        ("Mediation analysis", MEDIATION_CSV),
        ("City mediation analysis", CITY_MEDIATION_CSV),
        ("Species driver comparison", SPECIES_DRIVER_CSV),
        ("Saturation effect", SATURATION_CSV),
        ("Time-series ACF", TIME_SERIES_ACF_CSV),
        ("Seasonal decomposition summary", SEASONAL_SUMMARY_CSV),
        ("Peak analysis", PEAK_ANALYSIS_CSV),
        ("Peak overlap summary", PEAK_OVERLAP_CSV),
        ("Point variability", POINT_VARIABILITY_CSV),
        ("Point cluster summary", POINT_CLUSTER_SUMMARY_CSV),
        ("Moran's I", MORANS_I_CSV),
        ("RF vs OLS comparison", RF_OLS_CSV),
    ]

    for title, csv_path in table_sections:
        doc.add_heading(title, level=2)
        if csv_path.exists():
            _append_df_to_docx(doc, pd.read_csv(csv_path))
        else:
            doc.add_paragraph(f"Missing file: {csv_path.name}")

    doc.save(DOCX_REPORT_PATH)
    print(f"DOCX report written to: {DOCX_REPORT_PATH}")


def generate_png_report(quality: pd.Series) -> None:
    fig = plt.figure(figsize=(16, 22), dpi=180)
    gs = fig.add_gridspec(4, 2, height_ratios=[0.6, 1.0, 1.0, 1.0], hspace=0.25, wspace=0.15)

    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")
    title = "Weather x Tree-density Additional Report"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows_txt = (
        f"Weather source: {quality.get('weather_data_source', '—')}\n"
        f"Daily weather rows: {int(quality.get('weather_rows', 0)):,}\n"
        f"Gen1 clean rows: {int(quality.get('gen1_clean_rows', 0)):,} | "
        f"Gen2 clean rows: {int(quality.get('gen2_clean_rows', 0)):,}\n"
        f"Merged rows: {int(quality.get('merged_rows', 0)):,} | "
        f"Wilcoxon p-value: {float(quality.get('wilcoxon_p', 1.0)):.6f}"
    )
    title_ax.text(0.01, 0.85, title, fontsize=22, fontweight="bold", ha="left", va="top")
    title_ax.text(0.01, 0.6, f"Generated: {stamp}", fontsize=11, ha="left", va="top")
    title_ax.text(0.01, 0.42, rows_txt, fontsize=11, ha="left", va="top")

    chart_slots = [
        ("Density vs GDD (Gen2)", OUTPUT_DIR / "density_vs_gdd_gen2.png"),
        ("Damage vs Density (Gen2)", OUTPUT_DIR / "damage_vs_density_gen2.png"),
        ("Density vs GDD (Gen1)", OUTPUT_DIR / "density_vs_gdd_gen1.png"),
        ("Damage vs Density (Gen1)", OUTPUT_DIR / "damage_vs_density_gen1.png"),
        ("RF vs OLS Improvement", OUTPUT_DIR / "rf_vs_ols_improvement.png"),
        ("Peak Timeline (Gen2)", OUTPUT_DIR / "peak_timeline_gen2.png"),
    ]

    for idx, (name, path) in enumerate(chart_slots):
        r = 1 + idx // 2
        c = idx % 2
        ax = fig.add_subplot(gs[r, c])
        ax.set_title(name, fontsize=12)
        ax.axis("off")
        if path.exists():
            ax.imshow(mpimg.imread(path))
        else:
            ax.text(0.5, 0.5, f"Missing: {path.name}", ha="center", va="center", fontsize=11)

    fig.savefig(PNG_REPORT_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"PNG report written to: {PNG_REPORT_PATH}")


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
    generate_docx(quality, model_blocks)
    generate_png_report(quality)
    generate_additional_chapter_pngs()
    generate_dissertation_bundle(quality)
    generate_total_pdf_report(quality)


if __name__ == "__main__":
    generate()
