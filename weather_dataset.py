from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import meteostat as ms
from scipy.stats import mannwhitneyu, spearmanr, pearsonr
import statsmodels.formula.api as smf

# =========================
# SETTINGS
# =========================
START = datetime(2020, 1, 1)
END = datetime(2023, 12, 31)
BASE_TEMP = 10
LAGS = [3, 7, 14]
BEST_LAG = 7
VERBOSE = False

OUTPUT_DIR = Path("weather_output")
OUTPUT_DIR.mkdir(exist_ok=True)

POINTS_DAILY_CSV = OUTPUT_DIR / "weather_points_daily_2020_2024.csv"
POINTS_DAILY_XLSX = OUTPUT_DIR / "weather_points_daily_2020_2024.xlsx"
CITY_DAILY_CSV = OUTPUT_DIR / "weather_city_daily_avg_2020_2024.csv"
CITY_DAILY_XLSX = OUTPUT_DIR / "weather_city_daily_avg_2020_2024.xlsx"
QUALITY_SUMMARY_CSV = OUTPUT_DIR / "weather_points_quality_summary.csv"


def log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def load_cached_weather_data(path: Path) -> pd.DataFrame:
    """Load cached weather data from CSV or Excel."""
    if path.suffix.lower() == ".csv":
        weather_df = pd.read_csv(path)
    elif path.suffix.lower() == ".xlsx":
        weather_df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported cached weather file format: {path}")

    weather_df["date"] = pd.to_datetime(weather_df["date"])
    return weather_df


def normalize_tree_sheet(dataframe: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    dataframe = dataframe.copy()
    raw_rows = len(dataframe)
    dataframe.columns = dataframe.columns.str.strip()

    log(f"Columns ({name}):", dataframe.columns.tolist())

    raw_date = dataframe["date"]
    date_as_text = (
        raw_date.astype("string")
        .str.strip()
        .str.replace(",", ".", regex=False)
        .str.replace("/", ".", regex=False)
        .str.replace("-", ".", regex=False)
    )

    parsed_text = pd.to_datetime(date_as_text, format="%d.%m.%Y", errors="coerce")
    parsed_mixed = pd.to_datetime(raw_date, errors="coerce", dayfirst=True)
    dataframe["date"] = parsed_text.fillna(parsed_mixed)

    if "point_name" in dataframe.columns:
        dataframe["point_name"] = dataframe["point_name"].astype(str).str.strip()

    invalid_mask = dataframe["date"].isna() | dataframe["point_name"].isna()
    dropped_rows = int(invalid_mask.sum())
    dataframe = dataframe.loc[~invalid_mask].copy()

    log(f"Dropped rows ({name}):", dropped_rows)
    return dataframe, {
        "sheet": name,
        "raw_rows": raw_rows,
        "clean_rows": len(dataframe),
        "dropped_rows": dropped_rows,
    }


def load_tree_datasets(file_path: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, list[str]]:
    gen1 = pd.read_excel(file_path, sheet_name="1gen")
    gen2 = pd.read_excel(file_path, sheet_name="2gen")

    gen1, gen1_stats = normalize_tree_sheet(gen1, "1gen")
    gen2, gen2_stats = normalize_tree_sheet(gen2, "2gen")

    tree_point_names = sorted(set(gen1["point_name"]).union(gen2["point_name"]))
    return gen1, gen2, gen1_stats, gen2_stats, tree_point_names


def build_weather_outputs(weather_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quality_summary = (
        weather_df.groupby(["city", "point_name"], as_index=False)
        .agg(rows=("date", "size"), start_date=("date", "min"), end_date=("date", "max"))
    )

    city_daily_avg = (
        weather_df.groupby(["city", "date"], as_index=False)
        .agg({"tmin": "mean", "tmax": "mean", "prcp": "mean", "wspd": "mean", "wpgt": "mean", "pres": "mean"})
        .sort_values(["city", "date"])
    )

    return quality_summary, city_daily_avg


def save_weather_outputs(weather_df: pd.DataFrame) -> None:
    quality_summary, city_daily_avg = build_weather_outputs(weather_df)

    weather_df.to_csv(POINTS_DAILY_CSV, index=False)
    quality_summary.to_csv(QUALITY_SUMMARY_CSV, index=False)
    city_daily_avg.to_csv(CITY_DAILY_CSV, index=False)

    weather_df.to_excel(POINTS_DAILY_XLSX, index=False)
    city_daily_avg.to_excel(CITY_DAILY_XLSX, index=False)


def load_weather_data(points: list[dict], point_names: list[str]) -> tuple[pd.DataFrame, str]:
    cache_candidates = [
        (POINTS_DAILY_CSV, "cached_csv"),
        (POINTS_DAILY_XLSX, "cached_xlsx"),
    ]

    for path, source_name in cache_candidates:
        if path.exists():
            log(f"Loading cached weather data from {path}")
            weather_df = load_cached_weather_data(path)
            weather_df = weather_df[weather_df["point_name"].isin(point_names)].copy()
            return weather_df, source_name

    frames = []

    for point in points:
        location = ms.Point(point["lat"], point["lon"], point["alt"])
        stations = ms.stations.nearby(location, limit=4)
        ts = ms.daily(stations, START, END)
        df = ms.interpolate(ts, location).fetch()

        if df is None or df.empty:
            continue

        df = df.reset_index().rename(columns={"time": "date"})
        df["point_name"] = point["point_name"]
        df["city"] = point["city"]
        df["lat"] = point["lat"]
        df["lon"] = point["lon"]
        df["alt"] = point["alt"]
        frames.append(df)

    if not frames:
        raise ValueError("No weather data was fetched for any configured point.")

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df["date"] = pd.to_datetime(weather_df["date"])
    save_weather_outputs(weather_df)
    return weather_df, "fetched_live"

# =========================
# POINTS
# =========================
POINT_METADATA = [
    {"city":"Minsk","point_name":"Ber_1m","lat":53.89548,"lon":27.539962,"alt":280},
    {"city":"Minsk","point_name":"Ber_2m","lat":53.88419,"lon":27.61413,"alt":280},
    {"city":"Minsk","point_name":"Ber_3m","lat":53.888595,"lon":27.585398,"alt":280},
    {"city":"Minsk","point_name":"Ber_4m","lat":53.880296,"lon":27.616582,"alt":280},
    {"city":"Minsk","point_name":"Ber_5m","lat":53.880121,"lon":27.616662,"alt":280},
    {"city":"Minsk","point_name":"Ber_6m","lat":53.893722,"lon":27.551115,"alt":280},
    {"city":"Vitebsk","point_name":"Ber_1v","lat":55.181017,"lon":30.209196,"alt":170},
    {"city":"Vitebsk","point_name":"Ber_2v","lat":55.195832,"lon":30.207772,"alt":170},
    {"city":"Vitebsk","point_name":"Ber_3v","lat":55.195278,"lon":30.194722,"alt":170},
    {"city":"Vitebsk","point_name":"Ber_4v","lat":55.19599,"lon":30.207771,"alt":170},
]

POINT_METADATA_BY_NAME = {point["point_name"]: point for point in POINT_METADATA}

# =========================
# LOAD DATA
# =========================
file = "dataset_trees_relative_damage.xlsx"

gen1, gen2, gen1_stats, gen2_stats, tree_point_names = load_tree_datasets(file)

# Only use points with available weather metadata
available_point_names = set(POINT_METADATA_BY_NAME.keys())
gen1 = gen1[gen1["point_name"].isin(available_point_names)].copy()
gen2 = gen2[gen2["point_name"].isin(available_point_names)].copy()

# Re-extract point names after filtering
tree_point_names = sorted(set(gen1["point_name"]).union(gen2["point_name"]))

POINTS = [POINT_METADATA_BY_NAME[point_name] for point_name in tree_point_names]

# Filter DATA to only keep points with available metadata
available_point_names = set(POINT_METADATA_BY_NAME.keys())
gen1 = gen1[gen1["point_name"].isin(available_point_names)].copy()
gen2 = gen2[gen2["point_name"].isin(available_point_names)].copy()

# =========================
# WEATHER
# =========================
weather_df, weather_data_source = load_weather_data(POINTS, tree_point_names)

# =========================
# FEATURES
# =========================
# Проверяем, какие погодные колонки пришли
log("Weather columns:", weather_df.columns.tolist())

# Гарантируем наличие tavg
if "tavg" not in weather_df.columns:
    if {"tmin", "tmax"}.issubset(weather_df.columns):
        weather_df["tavg"] = (weather_df["tmin"] + weather_df["tmax"]) / 2
        log("tavg was reconstructed from tmin and tmax")
    else:
        raise ValueError(
            "Column 'tavg' is missing, and 'tmin'/'tmax' are also unavailable. "
            f"Available columns: {weather_df.columns.tolist()}"
        )

# GDD
weather_df["gdd"] = (weather_df["tavg"] - BASE_TEMP).clip(lower=0)
weather_df["gdd_cum"] = weather_df.groupby("point_name")["gdd"].cumsum()
weather_df["month"] = weather_df["date"].dt.month

weather_df = weather_df.sort_values(["point_name", "date"])
for lag in LAGS:
    weather_df[f"gdd_lag{lag}"] = weather_df.groupby("point_name")["gdd"].shift(lag)
    weather_df[f"gdd_lag{lag}_sq"] = weather_df[f"gdd_lag{lag}"] ** 2
    weather_df[f"temp_lag{lag}"] = weather_df.groupby("point_name")["tavg"].shift(lag)
    weather_df[f"prcp_lag{lag}"] = weather_df.groupby("point_name")["prcp"].shift(lag)

log(weather_df.isna().sum())


merged = pd.concat([
    gen1.merge(weather_df, on=["date","point_name"], how="left"),
    gen2.merge(weather_df, on=["date","point_name"], how="left")
])


def to_numeric_clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce"
    )


def run_ols_model(
    data: pd.DataFrame,
    y_col: str,
    predictors: list[str],
    formula_predictors: list[str] | None = None,
    add_city_dummy: bool = True,
    model_name: str = "Model"
) -> tuple:
    """
    Fit OLS model with optional city dummy variable.
    Returns (fitted_model, model_data_df).
    """
    formula_terms = formula_predictors or predictors
    required_cols = [y_col] + predictors + (["city"] if add_city_dummy else [])
    model_data = data.dropna(subset=required_cols).copy()

    if model_data.empty:
        log(f"WARNING: No rows for {model_name}")
        return None, pd.DataFrame()

    if add_city_dummy:
        formula = f"{y_col} ~ {' + '.join(formula_terms)} + C(city)"
    else:
        formula = f"{y_col} ~ {' + '.join(formula_terms)}"

    fitted = smf.ols(formula, model_data).fit()
    return fitted, model_data


# Normalize column names: replace spaces with underscores
merged.columns = merged.columns.str.replace(" ", "_", regex=False)

for col in ["density_1_gen", "density_2_gen", "gdd", "tavg", "prcp"]:
    if col in merged.columns:
        merged[col] = to_numeric_clean(merged[col])

merged = merged.sort_values(["point_name", "date"])

# =========================
# LOG TRANSFORMATION
# =========================
merged["log_density_2_gen"] = np.log1p(merged["density_2_gen"])
merged["log_density_1_gen"] = np.log1p(merged["density_1_gen"])

# =========================
# DAMAGE FEATURES
# =========================
# Format: damage_*_gen = "value±stderr" → extract and log the value
def parse_damage(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.strip().str.split("±").str[0].str.strip().str.replace(",", ".", regex=False),
        errors="coerce"
    )

if "damage_2_gen" in merged.columns:
    merged["damage_2_gen_mean"] = parse_damage(merged["damage_2_gen"])
    merged["log_damage_2_gen_mean"] = np.log1p(merged["damage_2_gen_mean"])
    has_damage_2 = True
else:
    has_damage_2 = False

if "damage_1_gen" in merged.columns:
    merged["damage_1_gen_mean"] = parse_damage(merged["damage_1_gen"])
    merged["log_damage_1_gen_mean"] = np.log1p(merged["damage_1_gen_mean"])
    has_damage_1 = True
else:
    has_damage_1 = False


# =========================
# 🟢 MODEL 1 — DENSITY GEN2 (MAIN)
# =========================
# Formula: log_density_2_gen ~ gdd_lag7 + I(gdd_lag7^2) + city
# Question: влияет ли температура (GDD) на заселённость 2-го поколения?

model1, df1 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=[f"gdd_lag{BEST_LAG}"],
    formula_predictors=[f"gdd_lag{BEST_LAG}", f"I(gdd_lag{BEST_LAG} ** 2)"],
    add_city_dummy=True,
    model_name="Model 1 — Density Gen2"
)

if model1 is None:
    raise ValueError(
        "No rows available for Model 1 after lag filtering. "
        "Check date alignment between weather and Excel datasets."
    )


# =========================
# 🔵 MODEL 2 — DAMAGE GEN2
# =========================
# Formula: log_damage_2_gen_mean ~ density_2_gen + gdd_lag7 + city
# Question: зависит ли повреждение 2-го поколения от плотности + погоды?

if has_damage_2:
    model2, df2 = run_ols_model(
        merged,
        y_col="log_damage_2_gen_mean",
        predictors=["density_2_gen", f"gdd_lag{BEST_LAG}"],
        add_city_dummy=True,
        model_name="Model 2 — Damage Gen2"
    )
else:
    model2 = None
    df2 = pd.DataFrame()


# =========================
# 🟡 MODEL 3 — DENSITY GEN1
# =========================
# Formula: log_density_1_gen ~ gdd_lag7 + I(gdd_lag7^2) + city
# Question: влияет ли температура (GDD) на заселённость 1-го поколения?

model3, df3 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=[f"gdd_lag{BEST_LAG}"],
    formula_predictors=[f"gdd_lag{BEST_LAG}", f"I(gdd_lag{BEST_LAG} ** 2)"],
    add_city_dummy=True,
    model_name="Model 3 — Density Gen1"
)


# =========================
# 🟠 MODEL 4 — DAMAGE GEN1
# =========================
# Formula: log_damage_1_gen_mean ~ density_1_gen + gdd_lag7 + city
# Question: зависит ли повреждение 1-го поколения от плотности + погоды?

if has_damage_1:
    model4, df4 = run_ols_model(
        merged,
        y_col="log_damage_1_gen_mean",
        predictors=["density_1_gen", f"gdd_lag{BEST_LAG}"],
        add_city_dummy=True,
        model_name="Model 4 — Damage Gen1"
    )
else:
    model4 = None
    df4 = pd.DataFrame()


# =========================
# 🟣 MODEL 5 — DAMAGE GEN2 ~ DENSITY
# =========================
# Formula: log_damage_2_gen_mean ~ density_2_gen
# Question: зависит ли повреждение 2-го поколения только от плотности?

if has_damage_2:
    model5, df5 = run_ols_model(
        merged,
        y_col="log_damage_2_gen_mean",
        predictors=["density_2_gen"],
        add_city_dummy=False,
        model_name="Model 5 — Damage Gen2 ~ Density"
    )
else:
    model5 = None
    df5 = pd.DataFrame()


# =========================
# 🟤 MODEL 6 — DAMAGE GEN1 ~ DENSITY
# =========================
# Formula: log_damage_1_gen_mean ~ density_1_gen
# Question: зависит ли повреждение 1-го поколения только от плотности?

if has_damage_1:
    model6, df6 = run_ols_model(
        merged,
        y_col="log_damage_1_gen_mean",
        predictors=["density_1_gen"],
        add_city_dummy=False,
        model_name="Model 6 — Damage Gen1 ~ Density"
    )
else:
    model6 = None
    df6 = pd.DataFrame()


# =========================
# ⚫ MODEL 7 — LAG EFFECT (LAG-7)
# =========================
# Formula: log_density_2_gen ~ gdd_lag7
# Question: есть ли лаг-эффект погоды на плотность 2-го поколения при lag-7?

model7, df7 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=["gdd_lag7"],
    add_city_dummy=False,
    model_name="Model 7 — Lag Effect Density Gen2 (lag-7)"
)


# =========================
# ⚪ MODEL 8 — LAG EFFECT (LAG-14)
# =========================
# Formula: log_density_2_gen ~ gdd_lag14
# Question: есть ли лаг-эффект погоды на плотность 2-го поколения при lag-14?

model8, df8 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=["gdd_lag14"],
    add_city_dummy=False,
    model_name="Model 8 — Lag Effect Density Gen2 (lag-14)"
)


# =========================
# ⚫ MODEL 9 — LAG EFFECT GEN1 (LAG-7)
# =========================
# Formula: log_density_1_gen ~ gdd_lag7
# Question: есть ли лаг-эффект погоды на плотность 1-го поколения при lag-7?

model9, df9 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=["gdd_lag7"],
    add_city_dummy=False,
    model_name="Model 9 — Lag Effect Density Gen1 (lag-7)"
)


# =========================
# ⚪ MODEL 10 — LAG EFFECT GEN1 (LAG-14)
# =========================
# Formula: log_density_1_gen ~ gdd_lag14
# Question: есть ли лаг-эффект погоды на плотность 1-го поколения при lag-14?

model10, df10 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=["gdd_lag14"],
    add_city_dummy=False,
    model_name="Model 10 — Lag Effect Density Gen1 (lag-14)"
)


# =========================
# 📊 LAG COMPARISON — R² across lag-3 / lag-7 / lag-14
# =========================
LAG_MODELS = [
    {
        "label": "Model 1 — Density Gen2",
        "y_col": "log_density_2_gen",
        "predictors_tpl": lambda lag: [f"gdd_lag{lag}"],
        "formula_predictors_tpl": lambda lag: [f"gdd_lag{lag}", f"I(gdd_lag{lag} ** 2)"],
        "enabled": True,
    },
    {
        "label": "Model 2 — Damage Gen2",
        "y_col": "log_damage_2_gen_mean",
        "predictors_tpl": lambda lag: ["density_2_gen", f"gdd_lag{lag}"],
        "formula_predictors_tpl": lambda lag: ["density_2_gen", f"gdd_lag{lag}"],
        "enabled": has_damage_2,
    },
    {
        "label": "Model 3 — Density Gen1",
        "y_col": "log_density_1_gen",
        "predictors_tpl": lambda lag: [f"gdd_lag{lag}"],
        "formula_predictors_tpl": lambda lag: [f"gdd_lag{lag}", f"I(gdd_lag{lag} ** 2)"],
        "enabled": True,
    },
    {
        "label": "Model 4 — Damage Gen1",
        "y_col": "log_damage_1_gen_mean",
        "predictors_tpl": lambda lag: ["density_1_gen", f"gdd_lag{lag}"],
        "formula_predictors_tpl": lambda lag: ["density_1_gen", f"gdd_lag{lag}"],
        "enabled": has_damage_1,
    },
]

lag_comparison_rows = []
for m in LAG_MODELS:
    row = {"model": m["label"]}
    for lag in LAGS:
        if m["enabled"]:
            fitted, _ = run_ols_model(
                merged,
                y_col=m["y_col"],
                predictors=m["predictors_tpl"](lag),
                formula_predictors=m["formula_predictors_tpl"](lag),
                add_city_dummy=True,
                model_name=f"{m['label']} lag{lag}",
            )
            row[f"R2_lag{lag}"] = round(fitted.rsquared, 4) if fitted is not None else None
            row[f"adjR2_lag{lag}"] = round(fitted.rsquared_adj, 4) if fitted is not None else None
        else:
            row[f"R2_lag{lag}"] = None
            row[f"adjR2_lag{lag}"] = None
    lag_comparison_rows.append(row)

lag_comparison_df = pd.DataFrame(lag_comparison_rows)
lag_comparison_csv = OUTPUT_DIR / "lag_comparison.csv"
lag_comparison_df.to_csv(lag_comparison_csv, index=False)

print("\n📊 Lag R² comparison:")
print(lag_comparison_df.to_string(index=False))


# =========================
# WILCOXON
# =========================
minsk = df1[df1["city"] == "Minsk"]["density_2_gen"]
vitebsk = df1[df1["city"] == "Vitebsk"]["density_2_gen"]

stat, p = mannwhitneyu(minsk.dropna(), vitebsk.dropna())


# =========================
# SPEARMAN CORRELATIONS
# =========================
# 1. density vs gdd — gen1 & gen2
# 2. damage vs density — gen1 & gen2

def _corr_row(label: str, x: pd.Series, y: pd.Series) -> dict:
    mask = x.notna() & y.notna()
    n = mask.sum()
    if n < 3:
        return {
            "pair": label,
            "spearman_rho": None, "spearman_p": None,
            "pearson_r": None,   "pearson_p": None,
            "n": n, "interpretation": "too few observations",
        }
    xs, ys = x[mask], y[mask]
    rho, sp = spearmanr(xs, ys)
    r,   pp = pearsonr(xs, ys)
    strength = "strong" if abs(rho) >= 0.6 else ("moderate" if abs(rho) >= 0.3 else "weak")
    direction = "positive" if rho > 0 else "negative"
    sig = "significant" if sp < 0.05 else "not significant"
    return {
        "pair": label,
        "spearman_rho": round(rho, 4),
        "spearman_p":   round(sp,  4),
        "pearson_r":    round(r,   4),
        "pearson_p":    round(pp,  4),
        "n": n,
        "interpretation": f"{strength} {direction}, {sig}",
    }

spearman_rows = [
    _corr_row(
        "density_2_gen vs gdd_lag7",
        merged[f"gdd_lag{BEST_LAG}"],
        merged["density_2_gen"],
    ),
    _corr_row(
        "density_1_gen vs gdd_lag7",
        merged[f"gdd_lag{BEST_LAG}"],
        merged["density_1_gen"],
    ),
]

if has_damage_2:
    spearman_rows.append(_corr_row(
        "damage_2_gen vs density_2_gen",
        merged["density_2_gen"],
        merged["damage_2_gen_mean"],
    ))

if has_damage_1:
    spearman_rows.append(_corr_row(
        "damage_1_gen vs density_1_gen",
        merged["density_1_gen"],
        merged["damage_1_gen_mean"],
    ))

spearman_df = pd.DataFrame(spearman_rows)
spearman_csv = OUTPUT_DIR / "spearman_correlations.csv"
spearman_df.to_csv(spearman_csv, index=False)

print("\n📌 Spearman (robust) & Pearson correlations:")
print(spearman_df.to_string(index=False))

# =========================
# VISUALIZATIONS
# =========================
CITY_COLORS = {
    "Minsk": "#1f77b4",
    "Vitebsk": "#d62728",
}
REGRESSION_COLOR = "#2f2f2f"


def _city_color(city: str) -> str:
    return CITY_COLORS.get(str(city), "#6c757d")


def _style_axes(ax) -> None:
    ax.grid(alpha=0.2, linestyle="--")


def _save_figure(fig, base_name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{base_name}.png", dpi=300)
    fig.savefig(OUTPUT_DIR / f"{base_name}.svg")
    plt.close(fig)


def _plot_generation_set(
    generation_label: str,
    density_df: pd.DataFrame,
    damage_df: pd.DataFrame,
    density_col: str,
    damage_col: str,
    damage_available: bool,
    file_prefix: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for city, city_df in density_df.groupby("city"):
        ax.scatter(
            city_df[f"gdd_lag{BEST_LAG}"],
            city_df[density_col],
            alpha=0.8,
            color=_city_color(city),
            edgecolor="white",
            linewidth=0.5,
            label=city,
        )
    if len(density_df) >= 2:
        x_plot = density_df[f"gdd_lag{BEST_LAG}"]
        y_plot = density_df[density_col]
        coef = np.polyfit(x_plot, y_plot, 1)
        reg = np.poly1d(coef)
        x_line = np.linspace(x_plot.min(), x_plot.max(), 200)
        ax.plot(x_line, reg(x_line), color=REGRESSION_COLOR, linewidth=2, label="Overall regression")
    ax.set_title(f"{generation_label}: Density vs GDD")
    ax.set_xlabel(f"GDD lag-{BEST_LAG}")
    ax.set_ylabel(density_col)
    ax.legend(frameon=False)
    _style_axes(ax)
    _save_figure(fig, f"density_vs_gdd_{file_prefix}")

    fig, ax = plt.subplots(figsize=(7, 5))
    if damage_available and not damage_df.empty:
        for city, city_df in damage_df.groupby("city"):
            ax.scatter(
                city_df[density_col],
                city_df[damage_col],
                alpha=0.8,
                color=_city_color(city),
                edgecolor="white",
                linewidth=0.5,
                label=city,
            )
        if len(damage_df) >= 2:
            x_plot = damage_df[density_col]
            y_plot = damage_df[damage_col]
            coef = np.polyfit(x_plot, y_plot, 1)
            reg = np.poly1d(coef)
            x_line = np.linspace(x_plot.min(), x_plot.max(), 200)
            ax.plot(x_line, reg(x_line), color=REGRESSION_COLOR, linewidth=2, label="Overall regression")
        ax.legend(frameon=False)
        ax.set_xlabel(density_col)
        ax.set_ylabel(damage_col)
    else:
        ax.text(0.5, 0.5, f"Damage {generation_label} data unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(f"{generation_label}: Damage vs Density")
    _style_axes(ax)
    _save_figure(fig, f"damage_vs_density_{file_prefix}")

    fig, ax = plt.subplots(figsize=(7, 5))
    box_df = merged.dropna(subset=["city", density_col])
    city_order = sorted(box_df["city"].astype(str).unique())
    city_groups = [box_df.loc[box_df["city"] == city, density_col] for city in city_order]
    boxplot = ax.boxplot(
        city_groups,
        tick_labels=city_order,
        patch_artist=True,
        medianprops=dict(color=REGRESSION_COLOR, linewidth=2),
        whiskerprops=dict(color="#51606f"),
        capprops=dict(color="#51606f"),
    )
    for patch, city in zip(boxplot["boxes"], city_order):
        patch.set_facecolor(_city_color(city))
        patch.set_alpha(0.35)
        patch.set_edgecolor(_city_color(city))
    ax.set_title(f"{generation_label}: Density by City")
    ax.set_xlabel("city")
    ax.set_ylabel(density_col)
    _style_axes(ax)
    _save_figure(fig, f"density_by_city_{file_prefix}")

    fig, ax = plt.subplots(figsize=(8, 5))
    if damage_available:
        ts_df = (
            merged.dropna(subset=["date", "city", damage_col])
            .groupby(["date", "city"], as_index=False)[damage_col]
            .mean()
            .sort_values("date")
        )
        for city, city_df in ts_df.groupby("city"):
            ax.plot(
                city_df["date"],
                city_df[damage_col],
                marker="o",
                linewidth=1.8,
                color=_city_color(city),
                label=city,
            )
        ax.legend(frameon=False)
        ax.set_ylabel(f"mean {damage_col}")
    else:
        ax.text(0.5, 0.5, f"Damage {generation_label} data unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title(f"{generation_label}: Time Series of Mean Damage by City")
    ax.set_xlabel("date")
    ax.tick_params(axis="x", rotation=45)
    _style_axes(ax)
    _save_figure(fig, f"damage_time_series_{file_prefix}")


for obsolete_plot in [OUTPUT_DIR / "final_model.png", OUTPUT_DIR / "final_model.svg"]:
    if obsolete_plot.exists():
        obsolete_plot.unlink()

_plot_generation_set(
    generation_label="Gen2",
    density_df=df1,
    damage_df=df2,
    density_col="density_2_gen",
    damage_col="damage_2_gen_mean",
    damage_available=has_damage_2,
    file_prefix="gen2",
)

_plot_generation_set(
    generation_label="Gen1",
    density_df=df3,
    damage_df=df4,
    density_col="density_1_gen",
    damage_col="damage_1_gen_mean",
    damage_available=has_damage_1,
    file_prefix="gen1",
)

summary_path = OUTPUT_DIR / "model_summaries.txt"
with summary_path.open("w", encoding="utf-8") as f:
    def _write_model(label, model):
        f.write(f"\n{label}\n{'=' * 80}\n")
        if model is not None:
            f.write(model.summary().as_text())
        else:
            f.write("Not fitted: columns missing or no rows after filtering.\n")

    _write_model("Model 1 — Density Gen2", model1)
    _write_model("Model 2 — Damage Gen2",  model2)
    _write_model("Model 3 — Density Gen1", model3)
    _write_model("Model 4 — Damage Gen1",  model4)
    _write_model("Model 5 — Damage Gen2 ~ Density", model5)
    _write_model("Model 6 — Damage Gen1 ~ Density", model6)
    _write_model("Model 7 — Lag Effect Density Gen2 (lag-7)", model7)
    _write_model("Model 8 — Lag Effect Density Gen2 (lag-14)", model8)
    _write_model("Model 9 — Lag Effect Density Gen1 (lag-7)", model9)
    _write_model("Model 10 — Lag Effect Density Gen1 (lag-14)", model10)

    f.write("\n\nLag R\u00b2 Comparison\n" + "=" * 80 + "\n")
    f.write(lag_comparison_df.to_string(index=False))
    f.write("\n")

quality_report = pd.DataFrame([
    {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "weather_data_source": weather_data_source,
        "weather_rows": len(weather_df),
        "gen1_raw_rows": gen1_stats["raw_rows"],
        "gen1_clean_rows": gen1_stats["clean_rows"],
        "gen2_raw_rows": gen2_stats["raw_rows"],
        "gen2_clean_rows": gen2_stats["clean_rows"],
        "merged_rows": len(merged),
        "model1_rows": len(df1),
        "model2_rows": len(df2),
        "model3_rows": len(df3) if df3 is not None else 0,
        "model4_rows": len(df4) if df4 is not None else 0,
        "model5_rows": len(df5) if df5 is not None else 0,
        "model6_rows": len(df6) if df6 is not None else 0,
        "model7_rows": len(df7) if df7 is not None else 0,
        "model8_rows": len(df8) if df8 is not None else 0,
        "model9_rows": len(df9) if df9 is not None else 0,
        "model10_rows": len(df10) if df10 is not None else 0,
        "wilcoxon_p": p,
    }
])
quality_report_path = OUTPUT_DIR / "run_quality_report.csv"
quality_report.to_csv(quality_report_path, index=False)

print(f"✅ Model summaries saved to: {summary_path}")
print(f"✅ Quality report saved to: {quality_report_path}")
print(f"✅ Wilcoxon p-value: {p:.6f}")
print(
    f"✅ Model 1 rows: {len(df1)}, Model 2 rows: {len(df2)}, "
    f"Model 3 rows: {len(df3) if df3 is not None else 0}, Model 4 rows: {len(df4) if df4 is not None else 0}, "
    f"Model 5 rows: {len(df5) if df5 is not None else 0}, Model 6 rows: {len(df6) if df6 is not None else 0}, "
    f"Model 7 rows: {len(df7) if df7 is not None else 0}, Model 8 rows: {len(df8) if df8 is not None else 0}, "
    f"Model 9 rows: {len(df9) if df9 is not None else 0}, Model 10 rows: {len(df10) if df10 is not None else 0}"
)

import generate_docs
generate_docs.generate()

print("🎉 PIPELINE COMPLETE")