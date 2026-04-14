from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import meteostat as ms
from scipy.stats import spearmanr, mannwhitneyu
import statsmodels.api as sm
import statsmodels.formula.api as smf

# =========================
# SETTINGS
# =========================
START = datetime(2020, 1, 1)
END = datetime(2023, 12, 31)
BASE_TEMP = 10
LAGS = [3, 7, 14]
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
file = "dataset_trees.xlsx"

gen1, gen2, gen1_stats, gen2_stats, tree_point_names = load_tree_datasets(file)

missing_points = [point_name for point_name in tree_point_names if point_name not in POINT_METADATA_BY_NAME]
if missing_points:
    raise ValueError(f"Missing metadata for tree dataset points: {missing_points}")

POINTS = [POINT_METADATA_BY_NAME[point_name] for point_name in tree_point_names]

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


for col in ["density_1_gen", "density_2_gen", "gdd", "tavg", "prcp"]:
    if col in merged.columns:
        merged[col] = to_numeric_clean(merged[col])

merged = merged.sort_values(["point_name", "date"])

# =========================
# LOG TRANSFORMATION
# =========================
merged["log_density"] = np.log1p(merged["density_2_gen"])

# =========================
# LAGS
# =========================
# Lag columns are prepared on weather_df before merge.

# =========================
# BEST LAG
# =========================
best_lag = 7  # можно оставить автоматический выбор, но фиксируем для модели

# =========================
# INTERACTION MODEL
# =========================
df = merged.dropna(subset=[
    "log_density",
    f"gdd_lag{best_lag}",
    f"temp_lag{best_lag}",
    f"prcp_lag{best_lag}"
]).copy()

if df.empty:
    raise ValueError(
        "No rows available for modeling after merge and lag filtering. "
        "Check date alignment between weather and Excel datasets."
    )

df["interaction"] = df[f"gdd_lag{best_lag}"] * df[f"prcp_lag{best_lag}"]

model_cols = [
    "log_density",
    f"gdd_lag{best_lag}",
    f"temp_lag{best_lag}",
    f"prcp_lag{best_lag}",
    "interaction",
]
for col in model_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=model_cols).copy()

X = df[[f"gdd_lag{best_lag}", f"temp_lag{best_lag}", f"prcp_lag{best_lag}", "interaction"]]
X = sm.add_constant(X).astype(float)
y = df["log_density"].astype(float)

model = sm.OLS(y, X).fit()

# =========================
# MIXED EFFECTS MODEL
# =========================
mixed = smf.mixedlm(
    "log_density ~ gdd_lag7 + temp_lag7 + prcp_lag7",
    df,
    groups=df["point_name"]
).fit()

# =========================
# SEASONAL MODEL
# =========================
season_model = smf.ols(
    "log_density ~ gdd_lag7 + prcp_lag7 + C(month)",
    df
).fit()

# =========================
# WILCOXON
# =========================
minsk = df[df["city"]=="Minsk"]["density_2_gen"]
vitebsk = df[df["city"]=="Vitebsk"]["density_2_gen"]

stat, p = mannwhitneyu(minsk.dropna(), vitebsk.dropna())

# =========================
# GRAPH
# =========================
plt.figure()

x = df[f"gdd_lag{best_lag}"]
y = df["density_2_gen"]

plt.scatter(x, y)

coef = np.polyfit(x, y, 1)
reg = np.poly1d(coef)

x_line = np.linspace(x.min(), x.max(), 200)
plt.plot(x_line, reg(x_line))

plt.savefig(OUTPUT_DIR / "final_model.png", dpi=300)
plt.close()

summary_path = OUTPUT_DIR / "model_summaries.txt"
with summary_path.open("w", encoding="utf-8") as f:
    f.write("OLS model\n")
    f.write(model.summary().as_text())
    f.write("\n\nMixed effects model\n")
    f.write(mixed.summary().as_text())
    f.write("\n\nSeasonal model\n")
    f.write(season_model.summary().as_text())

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
        "model_rows": len(df),
        "wilcoxon_p": p,
    }
])
quality_report_path = OUTPUT_DIR / "run_quality_report.csv"
quality_report.to_csv(quality_report_path, index=False)

print(f"Model summaries saved to: {summary_path}")
print(f"Quality report saved to: {quality_report_path}")
print(f"Wilcoxon p: {p:.6f}")

import generate_docs
generate_docs.generate()

print("DONE")