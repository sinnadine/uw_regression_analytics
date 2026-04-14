"""
generate_docs.py
Reads weather_output/ artefacts and writes a structured HTML report:
  weather_output/report.html
Sections:
  1.  Settings
  2.  Monitoring points
  3.  Data quality
  4.  OLS interaction model
  5.  Mixed-effects model
  6.  Seasonal model
  7.  Wilcoxon / Mann-Whitney test
  8.  Visualisation
"""

import base64
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("weather_output")
REPORT_PATH = OUTPUT_DIR / "report.html"
QUALITY_CSV = OUTPUT_DIR / "run_quality_report.csv"
SUMMARIES_TXT = OUTPUT_DIR / "model_summaries.txt"
PLOT_PNG = OUTPUT_DIR / "final_model.png"
SCRIPT = Path("weather_dataset.py")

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
        if re.match(r"^(OLS model|Mixed effects model|Seasonal model)$", line.strip()):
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
    # re-parse POINTS list from script source
    src = SCRIPT.read_text(encoding="utf-8")
    m = re.search(r"POINTS\s*=\s*\[(.*?)\]", src, re.DOTALL)
    rows = []
    if m:
        for entry in re.finditer(
            r'\{[^}]+?"city"\s*:\s*"([^"]+)"[^}]+"point_name"\s*:\s*"([^"]+)"'
            r'[^}]+"lat"\s*:\s*([\d.]+)[^}]+"lon"\s*:\s*([\d.]+)[^}]+"alt"\s*:\s*(\d+)',
            m.group(1),
        ):
            rows.append({
                "city": entry.group(1),
                "point_name": entry.group(2),
                "lat": entry.group(3),
                "lon": entry.group(4),
                "alt (m)": entry.group(5),
            })
    if rows:
        df = pd.DataFrame(rows)
        return _h(2, "2 · Monitoring points", "points") + _df_table(df)
    return _h(2, "2 · Monitoring points", "points") + "<p>Could not parse POINTS.</p>\n"


def section_quality(q: pd.Series) -> str:
    rows = [
        ("Run timestamp", str(q.get("generated_at", "—"))),
        ("Weather data source", str(q.get("weather_data_source", "—"))),
        ("Daily weather rows fetched", f"{int(q.get('weather_rows', 0)):,}"),
        ("Gen-1 raw / clean rows", f"{int(q.get('gen1_raw_rows',0))} / {int(q.get('gen1_clean_rows',0))}"),
        ("Gen-2 raw / clean rows", f"{int(q.get('gen2_raw_rows',0))} / {int(q.get('gen2_clean_rows',0))}"),
        ("Merged rows (both gens)", f"{int(q.get('merged_rows',0)):,}"),
        ("Rows used in models (after lag filter)", f"{int(q.get('model_rows',0)):,}"),
    ]
    return _h(2, "3 · Data quality", "quality") + _kv_table(rows)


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
    return _h(2, "7 · Wilcoxon / Mann-Whitney test", "wilcoxon") + _kv_table(rows)


def section_plot(b64: str | None) -> str:
    html = _h(2, "8 · Visualisation", "plot")
    html += "<p>Scatter plot of <em>density_2_gen</em> vs. <em>GDD lag-7</em> with linear trend.</p>\n"
    if b64:
        html += (
            f'<img src="data:image/png;base64,{b64}" '
            'alt="GDD lag vs density" style="max-width:100%;border:1px solid #ccc">\n'
        )
    else:
        html += '<p class="warn">Plot file not found.</p>\n'
    return html


# ── nav / chrome ───────────────────────────────────────────────────────────

NAV_ITEMS = [
    ("settings",  "1 Settings"),
    ("points",    "2 Points"),
    ("quality",   "3 Data quality"),
    ("ols",       "4 OLS model"),
    ("mixed",     "5 Mixed-effects"),
    ("seasonal",  "6 Seasonal"),
    ("wilcoxon",  "7 Wilcoxon"),
    ("plot",      "8 Plot"),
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
    plot_b64 = _png_b64(PLOT_PNG)

    body = (
        section_settings()
        + section_points()
        + section_quality(quality)
        + section_model(4, "OLS interaction model",  "ols",      model_blocks.get("OLS model", "Not found"))
        + section_model(5, "Mixed-effects model",    "mixed",    model_blocks.get("Mixed effects model", "Not found"))
        + section_model(6, "Seasonal model",         "seasonal", model_blocks.get("Seasonal model", "Not found"))
        + section_wilcoxon(float(quality.get("wilcoxon_p", 1.0)))
        + section_plot(plot_b64)
    )

    REPORT_PATH.write_text(_html_page(body), encoding="utf-8")
    print(f"Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    generate()
