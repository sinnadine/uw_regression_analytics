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
        if re.match(r"^(Model 1 — Density Gen2|Model 2 — Damage Gen2|Model 3 — Density Gen1|Model 4 — Damage Gen1|Model 5 — Damage Gen2 ~ Density|Model 6 — Damage Gen1 ~ Density|Model 7 — Lag Effect Density Gen2 \(lag-7\)|Model 8 — Lag Effect Density Gen2 \(lag-14\)|Model 9 — Lag Effect Density Gen1 \(lag-7\)|Model 10 — Lag Effect Density Gen1 \(lag-14\))$", line.strip()):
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
    return html + _df_table(df)


def section_map() -> str:
    html = _h(2, "3 · Map of monitoring points", "mapview")
    if not GEO_FILE.exists():
        return html + '<p class="warn">geo_trees.xlsx not found.</p>\n'
    df = pd.read_excel(GEO_FILE)
    markers = []
    for _, row in df.iterrows():
        color = "blue" if str(row["city"]).strip().lower() == "minsk" else "red"
        markers.append({
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "name": str(row["point_name"]),
            "city": str(row["city"]),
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
        f'    }}).bindPopup(\'<strong>\' + p.name + \'</strong><br>\' + p.city).addTo(map);\n'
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
    return _h(2, "15 · Wilcoxon / Mann-Whitney test", "wilcoxon") + _kv_table(rows)


def section_plot(plot_images: dict[str, dict[str, str | Path | None]]) -> str:
    html = _h(2, "16 · Visualisation", "plot")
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
    html = _h(2, "17 · Visualisation (Gen1)", "plotgen1")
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
    html = _h(2, "18 · Lag R² comparison", "lagcomp")
    html += "<p>R² and Adjusted R² for each model fitted with lag-3, lag-7, and lag-14.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">lag_comparison.csv not found.</p>\n'
    return html


def section_spearman(csv_path: Path) -> str:
    html = _h(2, "19 · Spearman (robust) & Pearson correlations", "spearman")
    html += "<p>Spearman ρ (rank-based, robust to outliers) and Pearson r (linear): density vs GDD and damage vs density.</p>\n"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        html += _df_table(df)
    else:
        html += '<p class="warn">spearman_correlations.csv not found.</p>\n'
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
    ("wilcoxon",  "15 Wilcoxon"),
    ("plot",      "16 Plot Gen2"),
    ("plotgen1",  "17 Plot Gen1"),
    ("lagcomp",   "18 Lag R² comparison"),
    ("spearman",  "19 Spearman & Pearson"),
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
        + section_wilcoxon(float(quality.get("wilcoxon_p", 1.0)))
        + section_plot(plot_images["gen2"])
        + section_plot_gen1(plot_images["gen1"])
        + section_lag_comparison(LAG_COMPARISON_CSV)
        + section_spearman(SPEARMAN_CSV)
    )

    REPORT_PATH.write_text(_html_page(body), encoding="utf-8")
    print(f"Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    generate()
