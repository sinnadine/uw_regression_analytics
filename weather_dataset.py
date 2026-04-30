from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import meteostat as ms
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu, spearmanr, pearsonr, norm, chi2
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import statsmodels.formula.api as smf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

# =========================
# SETTINGS
# =========================
START = datetime(2020, 1, 1)
END = datetime(2023, 12, 31)
BASE_TEMP = 10
LAGS = [3, 7, 14]
BEST_LAG = 7
TEMP_THRESHOLD_C = 18.0
HOT_DAY_THRESHOLD_C = 25.0
COLD_DAY_THRESHOLD_C = 0.0
VERBOSE = False

OUTPUT_DIR = Path("weather_output")
OUTPUT_DIR.mkdir(exist_ok=True)

POINTS_DAILY_CSV = OUTPUT_DIR / "weather_points_daily_2020_2024.csv"
POINTS_DAILY_XLSX = OUTPUT_DIR / "weather_points_daily_2020_2024.xlsx"
CITY_DAILY_CSV = OUTPUT_DIR / "weather_city_daily_avg_2020_2024.csv"
CITY_DAILY_XLSX = OUTPUT_DIR / "weather_city_daily_avg_2020_2024.xlsx"
QUALITY_SUMMARY_CSV = OUTPUT_DIR / "weather_points_quality_summary.csv"

# Input Excel files
INPUT_1GEN_XLSX = Path("dataset_trees_relative_damage_1gen.xlsx")
INPUT_2GEN_XLSX = Path("dataset_trees_relative_damage_2gen.xlsx")
GEO_TREES_XLSX  = Path("geo_trees.xlsx")

# Default altitude (m) per city for meteostat interpolation
CITY_ALTITUDE = {"Minsk": 280, "Vitebsk": 170, "Mogilev": 200, "Grodno": 150, "Brest": 135}

# Column renaming maps: raw Excel names → internal script names
GEN_COL_RENAMES_1 = {
    "Mine density (mean \u00b1 SD)": "density_1_gen",
    "Damaged leaf area (%)": "damage_1_gen",
    "Infestation (%)": "infestation_1_gen",
}
GEN_COL_RENAMES_2 = {
    "Mine density (mean / SD)": "density_2_gen",
    "Damaged leaf area (%)": "damage_2_gen",
    "Infestation (%)": "infestation_2_gen",
}

SPECIES_PREFIX_MAP = {
    "canesc": "Populus canescens",
    "ber": "Populus berolinensis",
    "can": "Populus canadensis",
    "nig": "Populus nigra",
}

TARGET_SPECIES = [
    "Populus berolinensis",
    "Populus canadensis",
    "Populus nigra",
]


def log(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def infer_species_from_point_name(series: pd.Series) -> pd.Series:
    point_names = series.astype("string").str.strip().str.lower()
    species = pd.Series(pd.NA, index=series.index, dtype="string")
    for prefix, label in sorted(SPECIES_PREFIX_MAP.items(), key=lambda item: len(item[0]), reverse=True):
        species = species.mask(species.isna() & point_names.str.startswith(prefix), label)
    return species.fillna("Unknown species")


def load_cached_weather_data(path: Path) -> pd.DataFrame:
    """Load cached weather data from CSV or Excel."""
    if path.suffix.lower() == ".csv":
        weather_df = pd.read_csv(path)
    elif path.suffix.lower() == ".xlsx":
        weather_df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported cached weather file format: {path}")

    weather_df["date"] = pd.to_datetime(weather_df["date"])
    if "point_name" in weather_df.columns:
        weather_df["species"] = infer_species_from_point_name(weather_df["point_name"])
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
        dataframe["species"] = infer_species_from_point_name(dataframe["point_name"])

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


def load_tree_datasets() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict, list[str]]:
    """Load gen1 and gen2 datasets from their separate Excel input files."""
    gen1 = pd.read_excel(INPUT_1GEN_XLSX, sheet_name="1gen")
    gen2 = pd.read_excel(INPUT_2GEN_XLSX, sheet_name="2gen")
    # Strip whitespace from column names before renaming to avoid mismatch
    gen1.columns = gen1.columns.str.strip()
    gen2.columns = gen2.columns.str.strip()
    gen1 = gen1.rename(columns=GEN_COL_RENAMES_1)
    gen2 = gen2.rename(columns=GEN_COL_RENAMES_2)

    gen1, gen1_stats = normalize_tree_sheet(gen1, "1gen")
    gen2, gen2_stats = normalize_tree_sheet(gen2, "2gen")

    tree_point_names = sorted(set(gen1["point_name"]).union(gen2["point_name"]))
    return gen1, gen2, gen1_stats, gen2_stats, tree_point_names


def load_geo_points() -> list[dict]:
    """Load measurement point coordinates from geo_trees.xlsx, adding altitude by city."""
    df = pd.read_excel(GEO_TREES_XLSX)
    df.columns = df.columns.str.strip()
    df["alt"] = df["city"].map(CITY_ALTITUDE).fillna(200).astype(int)
    df["species"] = infer_species_from_point_name(df["point_name"])
    return df.to_dict(orient="records")


def build_weather_outputs(weather_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quality_summary = (
        weather_df.groupby(["city", "species", "point_name"], as_index=False)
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


def fetch_weather_for_points(points: list[dict]) -> pd.DataFrame:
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
        df["species"] = point["species"]
        df["lat"] = point["lat"]
        df["lon"] = point["lon"]
        df["alt"] = point["alt"]
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df["date"] = pd.to_datetime(weather_df["date"])
    return weather_df


def load_weather_data(points: list[dict], point_names: list[str]) -> tuple[pd.DataFrame, str]:
    cache_candidates = [
        (POINTS_DAILY_CSV, "cached_csv"),
        (POINTS_DAILY_XLSX, "cached_xlsx"),
    ]

    requested_point_names = set(point_names)

    for path, source_name in cache_candidates:
        if path.exists():
            log(f"Loading cached weather data from {path}")
            weather_df = load_cached_weather_data(path)
            weather_df = weather_df[weather_df["point_name"].isin(point_names)].copy()
            cached_point_names = set(weather_df["point_name"].dropna().astype(str))
            missing_point_names = requested_point_names - cached_point_names

            if not missing_point_names:
                save_weather_outputs(weather_df)
                return weather_df, source_name

            log(f"Cached weather data missing points: {sorted(missing_point_names)}")
            missing_points = [point for point in points if point["point_name"] in missing_point_names]
            fetched_missing = fetch_weather_for_points(missing_points)

            if not fetched_missing.empty:
                weather_df = pd.concat([weather_df, fetched_missing], ignore_index=True)
                weather_df = weather_df.sort_values(["point_name", "date"]).drop_duplicates(
                    subset=["point_name", "date"], keep="last"
                )

            remaining_missing = requested_point_names - set(weather_df["point_name"].dropna().astype(str))
            if remaining_missing:
                log(f"Still missing weather data for points: {sorted(remaining_missing)}")

            if weather_df.empty:
                continue

            save_weather_outputs(weather_df)
            return weather_df, f"{source_name}_plus_missing_fetch"

    weather_df = fetch_weather_for_points(points)
    if weather_df.empty:
        raise ValueError("No weather data was fetched for any configured point.")

    save_weather_outputs(weather_df)
    return weather_df, "fetched_live"

# =========================
# POINTS
# =========================
POINT_METADATA = load_geo_points()

POINT_METADATA_BY_NAME = {point["point_name"]: point for point in POINT_METADATA}

# =========================
# LOAD DATA
# =========================
gen1, gen2, gen1_stats, gen2_stats, tree_point_names = load_tree_datasets()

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
    if "tmax" in weather_df.columns:
        weather_df[f"tmax_lag{lag}"] = weather_df.groupby("point_name")["tmax"].shift(lag)
    if "tmin" in weather_df.columns:
        weather_df[f"tmin_lag{lag}"] = weather_df.groupby("point_name")["tmin"].shift(lag)
    if "rhum" in weather_df.columns:
        weather_df[f"rhum_lag{lag}"] = weather_df.groupby("point_name")["rhum"].shift(lag)

# Extreme-temperature stress features: counts in the recent lag window (excluding current day)
if "tmax" in weather_df.columns:
    weather_df["hot_day"] = (weather_df["tmax"] > HOT_DAY_THRESHOLD_C).fillna(False).astype(int)
if "tmin" in weather_df.columns:
    weather_df["cold_day"] = (weather_df["tmin"] < COLD_DAY_THRESHOLD_C).fillna(False).astype(int)

for lag in LAGS:
    if "hot_day" in weather_df.columns:
        weather_df[f"hot_days_gt{int(HOT_DAY_THRESHOLD_C)}_lag{lag}"] = (
            weather_df.groupby("point_name")["hot_day"]
            .transform(lambda s: s.shift(1).rolling(lag, min_periods=lag).sum())
        )
    if "cold_day" in weather_df.columns:
        weather_df[f"cold_days_lt{int(COLD_DAY_THRESHOLD_C)}_lag{lag}"] = (
            weather_df.groupby("point_name")["cold_day"]
            .transform(lambda s: s.shift(1).rolling(lag, min_periods=lag).sum())
        )

log(weather_df.isna().sum())


merged = pd.concat([
    gen1.merge(weather_df, on=["date", "point_name", "species"], how="left"),
    gen2.merge(weather_df, on=["date", "point_name", "species"], how="left")
])


def to_numeric_clean(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce"
    )


def parse_density(series: pd.Series) -> pd.Series:
    """Extract mean from 'mean,dec\t/SD' or 'mean/SD' format used in mine density columns."""
    return pd.to_numeric(
        series.astype(str)
              .str.strip()
              .str.split(r"[/\t]", regex=True).str[0]
              .str.strip()
              .str.replace(",", ".", regex=False),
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

for col in ["density_1_gen", "density_2_gen"]:
    if col in merged.columns:
        merged[col] = parse_density(merged[col])
for col in ["gdd", "tavg", "prcp"]:
    if col in merged.columns:
        merged[col] = to_numeric_clean(merged[col])

merged = merged.sort_values(["point_name", "date"])

# Threshold effect feature: hinge above a biologically plausible warm-day level
for lag in LAGS:
    temp_lag_col = f"temp_lag{lag}"
    temp_excess_col = f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{lag}"
    if temp_lag_col in merged.columns:
        merged[temp_excess_col] = (merged[temp_lag_col] - TEMP_THRESHOLD_C).clip(lower=0)

# =========================
# LOG TRANSFORMATION
# =========================
merged["log_density_2_gen"] = np.log1p(merged["density_2_gen"])
merged["log_density_1_gen"] = np.log1p(merged["density_1_gen"])

# =========================
# DAMAGE FEATURES
# =========================
# Format: damage_*_gen = "value±stderr" or "value%\tSD%" → extract mean value
def parse_damage(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
              .str.strip()
              .str.replace("%", "", regex=False)
              .str.split(r"[±\t/]", regex=True).str[0]
              .str.strip()
              .str.replace(",", ".", regex=False),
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
# 🟩 MODEL 11 — INTERACTION GEN2 (GDD × CITY)
# =========================
# Formula: log_density_2_gen ~ gdd_lag7 * C(city)
# Question: различается ли эффект GDD на плотность 2-го поколения между городами?

model11, df11 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=[f"gdd_lag{BEST_LAG}", "city"],
    formula_predictors=[f"gdd_lag{BEST_LAG} * C(city)"],
    add_city_dummy=False,
    model_name="Model 11 — Interaction Density Gen2 (GDD × City)"
)


# =========================
# 🟪 MODEL 12 — INTERACTION GEN1 (GDD × CITY)
# =========================
# Formula: log_density_1_gen ~ gdd_lag7 * C(city)
# Question: различается ли эффект GDD на плотность 1-го поколения между городами?

model12, df12 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=[f"gdd_lag{BEST_LAG}", "city"],
    formula_predictors=[f"gdd_lag{BEST_LAG} * C(city)"],
    add_city_dummy=False,
    model_name="Model 12 — Interaction Density Gen1 (GDD × City)"
)


# =========================
# 🟫 MODEL 13 — THRESHOLD GEN2 (TEMP EXCESS)
# =========================
# Formula: log_density_2_gen ~ gdd_lag7 + temp_excess_18_lag7 + city
# Question: есть ли пороговый температурный эффект (выше 18C) для плотности 2-го поколения?

model13, df13 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
    add_city_dummy=True,
    model_name="Model 13 — Threshold Density Gen2 (Temp Excess)"
)


# =========================
# ⬛ MODEL 14 — THRESHOLD GEN1 (TEMP EXCESS)
# =========================
# Formula: log_density_1_gen ~ gdd_lag7 + temp_excess_18_lag7 + city
# Question: есть ли пороговый температурный эффект (выше 18C) для плотности 1-го поколения?

model14, df14 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
    add_city_dummy=True,
    model_name="Model 14 — Threshold Density Gen1 (Temp Excess)"
)


# =========================
# 🧩 MODEL 15 — MULTI-LAG GEN2 (lag3 + lag7 + lag14)
# =========================
# Formula: log_density_2_gen ~ gdd_lag3 + gdd_lag7 + gdd_lag14 + city
# Question: какой лаг температуры наиболее важен при совместном учете?

model15, df15 = run_ols_model(
    merged,
    y_col="log_density_2_gen",
    predictors=["gdd_lag3", "gdd_lag7", "gdd_lag14"],
    add_city_dummy=True,
    model_name="Model 15 — Multi-lag Density Gen2"
)


# =========================
# 🧩 MODEL 16 — MULTI-LAG GEN1 (lag3 + lag7 + lag14)
# =========================
# Formula: log_density_1_gen ~ gdd_lag3 + gdd_lag7 + gdd_lag14 + city
# Question: какой лаг температуры наиболее важен при совместном учете?

model16, df16 = run_ols_model(
    merged,
    y_col="log_density_1_gen",
    predictors=["gdd_lag3", "gdd_lag7", "gdd_lag14"],
    add_city_dummy=True,
    model_name="Model 16 — Multi-lag Density Gen1"
)


def _build_stress_predictors(data: pd.DataFrame, y_col: str, lag: int) -> list[str]:
    candidate_predictors = [
        f"gdd_lag{lag}",
        f"prcp_lag{lag}",
        f"tmax_lag{lag}",
        f"tmin_lag{lag}",
        f"rhum_lag{lag}",
        f"hot_days_gt{int(HOT_DAY_THRESHOLD_C)}_lag{lag}",
        f"cold_days_lt{int(COLD_DAY_THRESHOLD_C)}_lag{lag}",
    ]

    valid_predictors = []
    for col in candidate_predictors:
        if col not in data.columns:
            continue
        series = data[col]
        if series.notna().sum() == 0:
            continue
        valid_predictors.append(col)

    if not valid_predictors:
        return []

    # Re-check variability on the exact complete-case sample used by the model.
    required = [y_col, "city"] + valid_predictors
    complete = data[required].dropna()
    if complete.empty:
        return []

    return [col for col in valid_predictors if complete[col].nunique(dropna=True) > 1]


# =========================
# 🌡️ MODEL 17 — STRESS EFFECTS GEN2
# =========================
# Formula: log_density_2_gen ~ GDD + precipitation + Tmax/Tmin + humidity + hot/cold day counts + city

stress_predictors_gen2 = _build_stress_predictors(merged, "log_density_2_gen", BEST_LAG)
if stress_predictors_gen2:
    model17, df17 = run_ols_model(
        merged,
        y_col="log_density_2_gen",
        predictors=stress_predictors_gen2,
        add_city_dummy=True,
        model_name="Model 17 — Stress Effects Density Gen2"
    )
else:
    model17, df17 = None, pd.DataFrame()


# =========================
# ❄️ MODEL 18 — STRESS EFFECTS GEN1
# =========================
# Formula: log_density_1_gen ~ GDD + precipitation + Tmax/Tmin + humidity + hot/cold day counts + city

stress_predictors_gen1 = _build_stress_predictors(merged, "log_density_1_gen", BEST_LAG)
if stress_predictors_gen1:
    model18, df18 = run_ols_model(
        merged,
        y_col="log_density_1_gen",
        predictors=stress_predictors_gen1,
        add_city_dummy=True,
        model_name="Model 18 — Stress Effects Density Gen1"
    )
else:
    model18, df18 = None, pd.DataFrame()


def run_mediation_analysis(
    data: pd.DataFrame,
    x_col: str,
    mediator_col: str,
    y_col: str,
    controls: list[str] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    controls = controls or []
    required = [x_col, mediator_col, y_col] + controls
    d = data.dropna(subset=required).copy()

    if d.empty:
        return {
            "n": 0,
            "a": None,
            "b": None,
            "c_total": None,
            "c_prime": None,
            "indirect_ab": None,
            "sobel_z": None,
            "sobel_p": None,
            "boot_ci_low": None,
            "boot_ci_high": None,
            "prop_mediated": None,
        }

    controls_terms = [f"C({c})" if c == "city" else c for c in controls]
    controls_part = (" + " + " + ".join(controls_terms)) if controls_terms else ""

    formula_a = f"{mediator_col} ~ {x_col}{controls_part}"
    formula_b = f"{y_col} ~ {mediator_col} + {x_col}{controls_part}"
    formula_total = f"{y_col} ~ {x_col}{controls_part}"

    m_a = smf.ols(formula_a, d).fit()
    m_b = smf.ols(formula_b, d).fit()
    m_total = smf.ols(formula_total, d).fit()

    a = float(m_a.params[x_col])
    sa = float(m_a.bse[x_col])
    b = float(m_b.params[mediator_col])
    sb = float(m_b.bse[mediator_col])
    c_total = float(m_total.params[x_col])
    c_prime = float(m_b.params[x_col])
    indirect_ab = a * b

    sobel_se = np.sqrt((b ** 2) * (sa ** 2) + (a ** 2) * (sb ** 2))
    if sobel_se > 0:
        sobel_z = indirect_ab / sobel_se
        sobel_p = 2 * (1 - norm.cdf(abs(sobel_z)))
    else:
        sobel_z = np.nan
        sobel_p = np.nan

    rng = np.random.default_rng(seed)
    boot_indirect = []
    for _ in range(n_boot):
        sample_idx = rng.integers(0, len(d), len(d))
        bs = d.iloc[sample_idx]
        try:
            bs_a = smf.ols(formula_a, bs).fit()
            bs_b = smf.ols(formula_b, bs).fit()
            boot_indirect.append(float(bs_a.params[x_col]) * float(bs_b.params[mediator_col]))
        except Exception:
            continue

    if boot_indirect:
        ci_low, ci_high = np.percentile(boot_indirect, [2.5, 97.5])
    else:
        ci_low, ci_high = np.nan, np.nan

    prop_mediated = (indirect_ab / c_total) if c_total != 0 else np.nan

    return {
        "n": len(d),
        "a": a,
        "b": b,
        "c_total": c_total,
        "c_prime": c_prime,
        "indirect_ab": indirect_ab,
        "sobel_z": float(sobel_z),
        "sobel_p": float(sobel_p),
        "boot_ci_low": float(ci_low),
        "boot_ci_high": float(ci_high),
        "prop_mediated": float(prop_mediated),
    }


mediation_rows = []
if has_damage_2:
    med2 = run_mediation_analysis(
        data=merged,
        x_col=f"gdd_lag{BEST_LAG}",
        mediator_col="log_density_2_gen",
        y_col="log_damage_2_gen_mean",
        controls=["city"],
        n_boot=1000,
    )
    med2["generation"] = "gen2"
    med2["chain"] = "GDD -> density_2 -> damage_2"
    mediation_rows.append(med2)

if has_damage_1:
    med1 = run_mediation_analysis(
        data=merged,
        x_col=f"gdd_lag{BEST_LAG}",
        mediator_col="log_density_1_gen",
        y_col="log_damage_1_gen_mean",
        controls=["city"],
        n_boot=1000,
    )
    med1["generation"] = "gen1"
    med1["chain"] = "GDD -> density_1 -> damage_1"
    mediation_rows.append(med1)

mediation_df = pd.DataFrame(mediation_rows)
mediation_csv = OUTPUT_DIR / "mediation_analysis.csv"
mediation_df.to_csv(mediation_csv, index=False)

print("\n🧠 Mediation analysis (GDD -> density -> damage):")
if mediation_df.empty:
    print("No mediation rows: damage columns unavailable.")
else:
    print(mediation_df.to_string(index=False))


city_mediation_rows = []
for city_name in ["Minsk", "Vitebsk"]:
    city_data = merged[merged["city"] == city_name].copy()

    if has_damage_2:
        med2_city = run_mediation_analysis(
            data=city_data,
            x_col=f"gdd_lag{BEST_LAG}",
            mediator_col="log_density_2_gen",
            y_col="log_damage_2_gen_mean",
            controls=[],
            n_boot=1000,
        )
        med2_city["generation"] = "gen2"
        med2_city["city"] = city_name
        med2_city["chain"] = f"GDD -> density_2 -> damage_2 ({city_name})"
        city_mediation_rows.append(med2_city)

    if has_damage_1:
        med1_city = run_mediation_analysis(
            data=city_data,
            x_col=f"gdd_lag{BEST_LAG}",
            mediator_col="log_density_1_gen",
            y_col="log_damage_1_gen_mean",
            controls=[],
            n_boot=1000,
        )
        med1_city["generation"] = "gen1"
        med1_city["city"] = city_name
        med1_city["chain"] = f"GDD -> density_1 -> damage_1 ({city_name})"
        city_mediation_rows.append(med1_city)

city_mediation_df = pd.DataFrame(city_mediation_rows)
city_mediation_csv = OUTPUT_DIR / "city_mediation_analysis.csv"
city_mediation_df.to_csv(city_mediation_csv, index=False)

print("\n🧠 City-stratified mediation analysis:")
if city_mediation_df.empty:
    print("No city mediation rows: damage columns unavailable.")
else:
    print(city_mediation_df.to_string(index=False))


def _build_dominant_lag_row(model, model_data: pd.DataFrame, y_col: str, generation: str) -> dict:
    lag_terms = ["gdd_lag3", "gdd_lag7", "gdd_lag14"]

    row = {
        "generation": generation,
        "n": len(model_data),
        "dominant_by_p": None,
        "dominant_by_abs_std_beta": None,
    }

    for lag in lag_terms:
        row[f"coef_{lag}"] = None
        row[f"p_{lag}"] = None
        row[f"std_beta_{lag}"] = None

    if model is None or model_data.empty:
        return row

    y_std = model_data[y_col].std(ddof=0)
    p_candidates = []
    beta_candidates = []

    for lag in lag_terms:
        if lag not in model.params.index:
            continue

        coef = float(model.params[lag])
        pval = float(model.pvalues.get(lag, np.nan))
        x_std = model_data[lag].std(ddof=0) if lag in model_data.columns else np.nan
        if np.isfinite(x_std) and np.isfinite(y_std) and y_std != 0:
            std_beta = coef * (x_std / y_std)
        else:
            std_beta = np.nan

        row[f"coef_{lag}"] = round(coef, 4)
        row[f"p_{lag}"] = round(pval, 4) if np.isfinite(pval) else None
        row[f"std_beta_{lag}"] = round(float(std_beta), 4) if np.isfinite(std_beta) else None

        if np.isfinite(pval):
            p_candidates.append((lag, pval))
        if np.isfinite(std_beta):
            beta_candidates.append((lag, abs(std_beta)))

    if p_candidates:
        row["dominant_by_p"] = min(p_candidates, key=lambda x: x[1])[0]
    if beta_candidates:
        row["dominant_by_abs_std_beta"] = max(beta_candidates, key=lambda x: x[1])[0]

    return row


dominant_lag_df = pd.DataFrame(
    [
        _build_dominant_lag_row(model15, df15, "log_density_2_gen", "gen2"),
        _build_dominant_lag_row(model16, df16, "log_density_1_gen", "gen1"),
    ]
)
dominant_lag_csv = OUTPUT_DIR / "dominant_lag_summary.csv"
dominant_lag_df.to_csv(dominant_lag_csv, index=False)

print("\n🧩 Dominant lag summary (multi-lag models):")
print(dominant_lag_df.to_string(index=False))


# =========================
# 🏙️ CITY-SPECIFIC DENSITY MODELS
# =========================
# Separate models by city to reveal potentially different weather drivers.

CITY_MODELS = []
for city_name in ["Minsk", "Vitebsk"]:
    city_df = merged[merged["city"] == city_name].copy()

    m_gen2, d_gen2 = run_ols_model(
        city_df,
        y_col="log_density_2_gen",
        predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
        add_city_dummy=False,
        model_name=f"City Model Gen2 — {city_name}"
    )

    m_gen1, d_gen1 = run_ols_model(
        city_df,
        y_col="log_density_1_gen",
        predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
        add_city_dummy=False,
        model_name=f"City Model Gen1 — {city_name}"
    )

    CITY_MODELS.append(
        {
            "city": city_name,
            "gen2_model": m_gen2,
            "gen2_data": d_gen2,
            "gen1_model": m_gen1,
            "gen1_data": d_gen1,
        }
    )


def _extract_city_driver_row(city: str, generation: str, model, n_rows: int) -> dict:
    gdd_term = f"gdd_lag{BEST_LAG}"
    threshold_term = f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"

    if model is None:
        return {
            "city": city,
            "generation": generation,
            "n": n_rows,
            "r2": None,
            "adj_r2": None,
            f"coef_{gdd_term}": None,
            f"p_{gdd_term}": None,
            f"coef_{threshold_term}": None,
            f"p_{threshold_term}": None,
        }

    params = model.params
    pvals = model.pvalues
    return {
        "city": city,
        "generation": generation,
        "n": n_rows,
        "r2": round(model.rsquared, 4),
        "adj_r2": round(model.rsquared_adj, 4),
        f"coef_{gdd_term}": round(float(params.get(gdd_term, np.nan)), 4),
        f"p_{gdd_term}": round(float(pvals.get(gdd_term, np.nan)), 4),
        f"coef_{threshold_term}": round(float(params.get(threshold_term, np.nan)), 4),
        f"p_{threshold_term}": round(float(pvals.get(threshold_term, np.nan)), 4),
    }


city_driver_rows = []
for cm in CITY_MODELS:
    city_driver_rows.append(
        _extract_city_driver_row(
            city=cm["city"],
            generation="gen2",
            model=cm["gen2_model"],
            n_rows=len(cm["gen2_data"]),
        )
    )
    city_driver_rows.append(
        _extract_city_driver_row(
            city=cm["city"],
            generation="gen1",
            model=cm["gen1_model"],
            n_rows=len(cm["gen1_data"]),
        )
    )

city_driver_df = pd.DataFrame(city_driver_rows)
city_driver_csv = OUTPUT_DIR / "city_driver_comparison.csv"
city_driver_df.to_csv(city_driver_csv, index=False)

print("\n🏙️ City-specific driver comparison:")
print(city_driver_df.to_string(index=False))


# =========================
# 🌳 SPECIES-SPECIFIC DENSITY MODELS
# =========================
# Separate models by species to compare ber / can / nig driver structure.

SPECIES_MODELS = []
for species_name in TARGET_SPECIES:
    species_df = merged[merged["species"] == species_name].copy()
    use_city_dummy = species_df["city"].nunique(dropna=True) > 1

    sp_gen2, sp_df_gen2 = run_ols_model(
        species_df,
        y_col="log_density_2_gen",
        predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
        add_city_dummy=use_city_dummy,
        model_name=f"Species Model Gen2 — {species_name}"
    )

    sp_gen1, sp_df_gen1 = run_ols_model(
        species_df,
        y_col="log_density_1_gen",
        predictors=[f"gdd_lag{BEST_LAG}", f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"],
        add_city_dummy=use_city_dummy,
        model_name=f"Species Model Gen1 — {species_name}"
    )

    SPECIES_MODELS.append(
        {
            "species": species_name,
            "use_city_dummy": use_city_dummy,
            "gen2_model": sp_gen2,
            "gen2_data": sp_df_gen2,
            "gen1_model": sp_gen1,
            "gen1_data": sp_df_gen1,
        }
    )


def _extract_species_driver_row(species: str, generation: str, model, n_rows: int, use_city_dummy: bool) -> dict:
    gdd_term = f"gdd_lag{BEST_LAG}"
    threshold_term = f"temp_excess_{int(TEMP_THRESHOLD_C)}_lag{BEST_LAG}"

    if model is None:
        return {
            "species": species,
            "generation": generation,
            "n": n_rows,
            "uses_city_dummy": use_city_dummy,
            "r2": None,
            "adj_r2": None,
            f"coef_{gdd_term}": None,
            f"p_{gdd_term}": None,
            f"coef_{threshold_term}": None,
            f"p_{threshold_term}": None,
        }

    params = model.params
    pvals = model.pvalues
    return {
        "species": species,
        "generation": generation,
        "n": n_rows,
        "uses_city_dummy": use_city_dummy,
        "r2": round(model.rsquared, 4),
        "adj_r2": round(model.rsquared_adj, 4),
        f"coef_{gdd_term}": round(float(params.get(gdd_term, np.nan)), 4),
        f"p_{gdd_term}": round(float(pvals.get(gdd_term, np.nan)), 4),
        f"coef_{threshold_term}": round(float(params.get(threshold_term, np.nan)), 4),
        f"p_{threshold_term}": round(float(pvals.get(threshold_term, np.nan)), 4),
    }


species_driver_rows = []
for sm in SPECIES_MODELS:
    species_driver_rows.append(
        _extract_species_driver_row(
            species=sm["species"],
            generation="gen2",
            model=sm["gen2_model"],
            n_rows=len(sm["gen2_data"]),
            use_city_dummy=sm["use_city_dummy"],
        )
    )
    species_driver_rows.append(
        _extract_species_driver_row(
            species=sm["species"],
            generation="gen1",
            model=sm["gen1_model"],
            n_rows=len(sm["gen1_data"]),
            use_city_dummy=sm["use_city_dummy"],
        )
    )

species_driver_df = pd.DataFrame(species_driver_rows)
species_driver_csv = OUTPUT_DIR / "species_driver_comparison.csv"
species_driver_df.to_csv(species_driver_csv, index=False)

print("\n🌳 Species-specific driver comparison:")
print(species_driver_df.to_string(index=False))


# =========================
# 🧪 SATURATION EFFECT (PLATEAU) — DAMAGE ~ DENSITY
# =========================
# Test whether damage stops increasing at high density via a quadratic term.
# Plateau evidence (strict): density^2 < 0, p(density^2) < 0.05, slope at max observed density <= 0.


def run_saturation_analysis(data: pd.DataFrame, y_col: str, density_col: str, generation: str) -> dict:
    model_linear, data_linear = run_ols_model(
        data,
        y_col=y_col,
        predictors=[density_col],
        add_city_dummy=True,
        model_name=f"Saturation Linear — {generation}",
    )

    model_quadratic, data_quadratic = run_ols_model(
        data,
        y_col=y_col,
        predictors=[density_col],
        formula_predictors=[density_col, f"I({density_col} ** 2)"],
        add_city_dummy=True,
        model_name=f"Saturation Quadratic — {generation}",
    )

    n_rows = len(data_quadratic) if not data_quadratic.empty else len(data_linear)

    if model_linear is None or model_quadratic is None or data_quadratic.empty:
        return {
            "generation": generation,
            "n": n_rows,
            "aic_linear": None,
            "aic_quadratic": None,
            "r2_linear": None,
            "r2_quadratic": None,
            "lrt_chi2": None,
            "lrt_p_linear_vs_quadratic": None,
            "coef_density": None,
            "coef_density_sq": None,
            "p_density_sq": None,
            "turning_density": None,
            "density_p90": None,
            "density_max": None,
            "slope_at_p90": None,
            "slope_at_max": None,
            "plateau_strict": False,
        }

    coef_density = float(model_quadratic.params.get(density_col, np.nan))
    coef_density_sq = float(model_quadratic.params.get(f"I({density_col} ** 2)", np.nan))
    p_density_sq = float(model_quadratic.pvalues.get(f"I({density_col} ** 2)", np.nan))

    llr = 2 * (model_quadratic.llf - model_linear.llf)
    p_lrt = float(chi2.sf(llr, 1))

    density_p90 = float(data_quadratic[density_col].quantile(0.90))
    density_max = float(data_quadratic[density_col].max())
    slope_at_p90 = float(coef_density + 2 * coef_density_sq * density_p90)
    slope_at_max = float(coef_density + 2 * coef_density_sq * density_max)

    turning_density = None
    if np.isfinite(coef_density_sq) and coef_density_sq != 0:
        turning_density = float(-coef_density / (2 * coef_density_sq))

    plateau_strict = bool(
        np.isfinite(coef_density_sq)
        and coef_density_sq < 0
        and np.isfinite(p_density_sq)
        and p_density_sq < 0.05
        and slope_at_max <= 0
    )

    return {
        "generation": generation,
        "n": n_rows,
        "aic_linear": round(float(model_linear.aic), 4),
        "aic_quadratic": round(float(model_quadratic.aic), 4),
        "r2_linear": round(float(model_linear.rsquared), 4),
        "r2_quadratic": round(float(model_quadratic.rsquared), 4),
        "lrt_chi2": round(float(llr), 4),
        "lrt_p_linear_vs_quadratic": round(p_lrt, 4),
        "coef_density": round(coef_density, 6),
        "coef_density_sq": round(coef_density_sq, 6),
        "p_density_sq": round(p_density_sq, 4),
        "turning_density": round(turning_density, 4) if turning_density is not None else None,
        "density_p90": round(density_p90, 4),
        "density_max": round(density_max, 4),
        "slope_at_p90": round(slope_at_p90, 6),
        "slope_at_max": round(slope_at_max, 6),
        "plateau_strict": plateau_strict,
    }


saturation_rows = []
if has_damage_2:
    saturation_rows.append(
        run_saturation_analysis(
            merged,
            y_col="log_damage_2_gen_mean",
            density_col="density_2_gen",
            generation="gen2",
        )
    )
if has_damage_1:
    saturation_rows.append(
        run_saturation_analysis(
            merged,
            y_col="log_damage_1_gen_mean",
            density_col="density_1_gen",
            generation="gen1",
        )
    )

saturation_df = pd.DataFrame(saturation_rows)
saturation_csv = OUTPUT_DIR / "saturation_effect.csv"
saturation_df.to_csv(saturation_csv, index=False)

print("\n🧪 Saturation (plateau) analysis:")
if saturation_df.empty:
    print("No rows for saturation analysis.")
else:
    print(saturation_df.to_string(index=False))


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
# ⏱️ TIME SERIES ANALYSIS
# =========================
# Includes ACF, seasonal decomposition (monthly), and peak analysis.


def _month_name(month_number: int) -> str:
    return datetime(2000, int(month_number), 1).strftime("%B")


def _monthly_generation_series(
    data: pd.DataFrame,
    generation: str,
    density_col: str,
    damage_col: str,
) -> pd.DataFrame:
    subset = data[["date", density_col, damage_col]].dropna().copy()
    if subset.empty:
        return pd.DataFrame(columns=["density", "damage"]) 

    daily = (
        subset.groupby("date", as_index=False)
        .agg({density_col: "mean", damage_col: "mean"})
        .sort_values("date")
    )
    monthly = daily.set_index("date").resample("MS").mean()
    monthly = monthly.interpolate(method="time").ffill().bfill()
    monthly = monthly.rename(columns={density_col: "density", damage_col: "damage"})
    monthly["generation"] = generation
    return monthly


def _extract_peak_indices(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    if len(values) == 0:
        return np.array([], dtype=int)

    prominence = float(np.nanstd(values)) * 0.25
    if not np.isfinite(prominence) or prominence < 0:
        prominence = 0.0

    peak_idx, _ = find_peaks(values, prominence=prominence, distance=2)

    global_idx = int(np.nanargmax(values))
    if global_idx not in peak_idx:
        peak_idx = np.append(peak_idx, global_idx)

    if peak_idx.size == 0:
        peak_idx = np.array([global_idx], dtype=int)

    peak_idx = np.array(sorted(set(int(i) for i in peak_idx)), dtype=int)
    peak_idx = np.array(sorted(peak_idx, key=lambda i: values[i], reverse=True), dtype=int)
    return peak_idx[:3]


def _peak_gap_months(idx_a: pd.DatetimeIndex, idx_b: pd.DatetimeIndex) -> int | None:
    if len(idx_a) == 0 or len(idx_b) == 0:
        return None

    a_months = np.array([d.year * 12 + d.month for d in idx_a], dtype=int)
    b_months = np.array([d.year * 12 + d.month for d in idx_b], dtype=int)

    min_gap = int(np.min(np.abs(a_months[:, None] - b_months[None, :])))
    return min_gap


ts_generation_frames = []
if has_damage_2:
    ts_gen2 = _monthly_generation_series(merged, "gen2", "density_2_gen", "damage_2_gen_mean")
    if not ts_gen2.empty:
        ts_generation_frames.append(ts_gen2)
if has_damage_1:
    ts_gen1 = _monthly_generation_series(merged, "gen1", "density_1_gen", "damage_1_gen_mean")
    if not ts_gen1.empty:
        ts_generation_frames.append(ts_gen1)

acf_rows = []
seasonal_summary_rows = []
seasonal_component_frames = []
peak_rows = []
peak_overlap_rows = []

for ts_df in ts_generation_frames:
    generation = str(ts_df["generation"].iloc[0])

    for variable in ["density", "damage"]:
        series = ts_df[variable].dropna()
        if len(series) < 3:
            continue

        max_lag = min(12, len(series) - 1)
        if max_lag >= 1:
            acf_values = acf(series, nlags=max_lag, fft=False)
            for lag, value in enumerate(acf_values):
                acf_rows.append(
                    {
                        "generation": generation,
                        "variable": variable,
                        "lag": lag,
                        "acf": round(float(value), 6),
                    }
                )

        if len(series) >= 24:
            decomposition = seasonal_decompose(series, model="additive", period=12, extrapolate_trend="freq")

            comp_df = pd.DataFrame(
                {
                    "date": series.index,
                    "generation": generation,
                    "variable": variable,
                    "observed": decomposition.observed.values,
                    "trend": decomposition.trend.values,
                    "seasonal": decomposition.seasonal.values,
                    "resid": decomposition.resid.values,
                }
            )
            seasonal_component_frames.append(comp_df)

            seasonal_by_month = decomposition.seasonal.groupby(decomposition.seasonal.index.month).mean()
            peak_month = int(seasonal_by_month.idxmax())
            trough_month = int(seasonal_by_month.idxmin())

            resid_var = float(np.nanvar(decomposition.resid.values))
            seasonal_plus_resid_var = float(np.nanvar((decomposition.seasonal + decomposition.resid).values))
            if seasonal_plus_resid_var > 0:
                seasonal_strength = 1 - (resid_var / seasonal_plus_resid_var)
            else:
                seasonal_strength = np.nan

            seasonal_summary_rows.append(
                {
                    "generation": generation,
                    "variable": variable,
                    "n_months": len(series),
                    "seasonal_peak_month": peak_month,
                    "seasonal_peak_month_name": _month_name(peak_month),
                    "seasonal_trough_month": trough_month,
                    "seasonal_trough_month_name": _month_name(trough_month),
                    "seasonal_strength": round(float(seasonal_strength), 6) if np.isfinite(seasonal_strength) else None,
                }
            )

    density_peaks = _extract_peak_indices(ts_df["density"])
    damage_peaks = _extract_peak_indices(ts_df["damage"])

    density_peak_dates = ts_df.index[density_peaks]
    damage_peak_dates = ts_df.index[damage_peaks]

    for rank, idx in enumerate(density_peaks, start=1):
        peak_rows.append(
            {
                "generation": generation,
                "variable": "density",
                "peak_rank": rank,
                "peak_date": ts_df.index[idx].date().isoformat(),
                "peak_month": ts_df.index[idx].strftime("%Y-%m"),
                "peak_value": round(float(ts_df["density"].iloc[idx]), 6),
            }
        )

    for rank, idx in enumerate(damage_peaks, start=1):
        peak_rows.append(
            {
                "generation": generation,
                "variable": "damage",
                "peak_rank": rank,
                "peak_date": ts_df.index[idx].date().isoformat(),
                "peak_month": ts_df.index[idx].strftime("%Y-%m"),
                "peak_value": round(float(ts_df["damage"].iloc[idx]), 6),
            }
        )

    density_peak_months = sorted({d.strftime("%Y-%m") for d in density_peak_dates})
    damage_peak_months = sorted({d.strftime("%Y-%m") for d in damage_peak_dates})
    exact_overlap = sorted(set(density_peak_months).intersection(damage_peak_months))
    min_gap = _peak_gap_months(density_peak_dates, damage_peak_dates)

    peak_overlap_rows.append(
        {
            "generation": generation,
            "density_peak_months": ", ".join(density_peak_months),
            "damage_peak_months": ", ".join(damage_peak_months),
            "exact_overlap_months": ", ".join(exact_overlap),
            "exact_overlap_count": len(exact_overlap),
            "min_peak_gap_months": min_gap,
            "coincide_exact": len(exact_overlap) > 0,
            "coincide_within_1_month": (min_gap is not None and min_gap <= 1),
        }
    )

    fig, ax_density = plt.subplots(figsize=(10, 5))
    ax_damage = ax_density.twinx()

    ax_density.plot(ts_df.index, ts_df["density"], color="#1f77b4", linewidth=2.2, label="Density")
    ax_damage.plot(ts_df.index, ts_df["damage"], color="#d62728", linewidth=2.2, label="Damage")

    ax_density.scatter(
        density_peak_dates,
        ts_df.loc[density_peak_dates, "density"],
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.8,
        s=70,
        zorder=5,
        label="Density peaks",
    )
    ax_damage.scatter(
        damage_peak_dates,
        ts_df.loc[damage_peak_dates, "damage"],
        color="#d62728",
        edgecolor="white",
        linewidth=0.8,
        s=70,
        zorder=5,
        label="Damage peaks",
    )

    ax_density.set_title(f"{generation.upper()}: Peak Analysis (Monthly Density vs Damage)")
    ax_density.set_xlabel("date")
    ax_density.set_ylabel("density", color="#1f77b4")
    ax_damage.set_ylabel("damage", color="#d62728")
    ax_density.tick_params(axis="y", labelcolor="#1f77b4")
    ax_damage.tick_params(axis="y", labelcolor="#d62728")
    ax_density.grid(alpha=0.25, linestyle="--")

    density_handles, density_labels = ax_density.get_legend_handles_labels()
    damage_handles, damage_labels = ax_damage.get_legend_handles_labels()
    ax_density.legend(
        density_handles + damage_handles,
        density_labels + damage_labels,
        loc="upper left",
        frameon=False,
    )

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"peak_timeline_{generation}.png", dpi=300)
    fig.savefig(OUTPUT_DIR / f"peak_timeline_{generation}.svg")
    plt.close(fig)

acf_df = pd.DataFrame(acf_rows)
acf_csv = OUTPUT_DIR / "time_series_acf.csv"
acf_df.to_csv(acf_csv, index=False)

seasonal_summary_df = pd.DataFrame(seasonal_summary_rows)
seasonal_summary_csv = OUTPUT_DIR / "seasonal_decomposition_summary.csv"
seasonal_summary_df.to_csv(seasonal_summary_csv, index=False)

if seasonal_component_frames:
    seasonal_components_df = pd.concat(seasonal_component_frames, ignore_index=True)
else:
    seasonal_components_df = pd.DataFrame(
        columns=["date", "generation", "variable", "observed", "trend", "seasonal", "resid"]
    )
seasonal_components_csv = OUTPUT_DIR / "seasonal_decomposition_components.csv"
seasonal_components_df.to_csv(seasonal_components_csv, index=False)

peak_df = pd.DataFrame(peak_rows)
peak_csv = OUTPUT_DIR / "peak_analysis.csv"
peak_df.to_csv(peak_csv, index=False)

peak_overlap_df = pd.DataFrame(peak_overlap_rows)
peak_overlap_csv = OUTPUT_DIR / "peak_overlap_summary.csv"
peak_overlap_df.to_csv(peak_overlap_csv, index=False)

print("\n⏱️ Time series analysis:")
print(f"✅ ACF saved to: {acf_csv}")
print(f"✅ Seasonal summary saved to: {seasonal_summary_csv}")
print(f"✅ Seasonal components saved to: {seasonal_components_csv}")
print(f"✅ Peak analysis saved to: {peak_csv}")
print(f"✅ Peak overlap summary saved to: {peak_overlap_csv}")
if not peak_overlap_df.empty:
    print(peak_overlap_df.to_string(index=False))


# =========================
# 🗺️ SPATIAL ANALYSIS
# =========================
# 5.1 Point variability + clustering
# 5.2 Spatial autocorrelation (Moran's I) when coordinates are available


def _point_level_summary(
    data: pd.DataFrame,
    generation: str,
    density_col: str,
    damage_col: str,
) -> pd.DataFrame:
    cols = ["point_name", "city", "species", "lat", "lon", density_col, damage_col]
    subset = data[cols].copy()

    point_df = (
        subset.groupby(["point_name", "city", "species", "lat", "lon"], dropna=False, as_index=False)
        .agg(
            n_density=(density_col, "count"),
            mean_density=(density_col, "mean"),
            var_density=(density_col, "var"),
            n_damage=(damage_col, "count"),
            mean_damage=(damage_col, "mean"),
            var_damage=(damage_col, "var"),
        )
    )
    point_df["generation"] = generation
    return point_df


def _variability_rows(point_df: pd.DataFrame, generation: str) -> list[dict]:
    rows = []
    for metric in ["mean_density", "mean_damage"]:
        values = point_df[metric].dropna()
        if values.empty:
            rows.append(
                {
                    "generation": generation,
                    "metric": metric,
                    "n_points": 0,
                    "mean_of_point_means": None,
                    "sd_of_point_means": None,
                    "cv_percent": None,
                    "min_point_mean": None,
                    "max_point_mean": None,
                }
            )
            continue

        mean_val = float(values.mean())
        sd_val = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        cv = (sd_val / mean_val * 100) if mean_val != 0 else np.nan
        rows.append(
            {
                "generation": generation,
                "metric": metric,
                "n_points": int(len(values)),
                "mean_of_point_means": round(mean_val, 6),
                "sd_of_point_means": round(sd_val, 6),
                "cv_percent": round(float(cv), 4) if np.isfinite(cv) else None,
                "min_point_mean": round(float(values.min()), 6),
                "max_point_mean": round(float(values.max()), 6),
            }
        )
    return rows


def _cluster_points(point_df: pd.DataFrame, generation: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = point_df.copy()
    feature_cols = ["mean_density", "mean_damage"]
    for col in feature_cols:
        if col not in work.columns:
            work[col] = np.nan

    if work["mean_damage"].notna().sum() == 0:
        feature_cols = ["mean_density"]

    usable = work.dropna(subset=feature_cols).copy()
    if len(usable) < 3:
        return pd.DataFrame(), pd.DataFrame()

    features = usable[feature_cols].to_numpy(dtype=float)
    means = features.mean(axis=0)
    stds = features.std(axis=0, ddof=0)
    stds[stds == 0] = 1.0
    z = (features - means) / stds

    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    linkage_matrix = linkage(z, method="ward")
    k = min(3, len(usable))
    labels = fcluster(linkage_matrix, t=k, criterion="maxclust")

    usable = usable.copy()
    usable["cluster_id"] = labels
    usable["generation"] = generation
    assignment_cols = [
        "generation",
        "point_name",
        "city",
        "species",
        "lat",
        "lon",
        "cluster_id",
        "mean_density",
        "mean_damage",
    ]
    assignments = usable[assignment_cols].sort_values(["cluster_id", "point_name"])

    cluster_summary = (
        usable.groupby("cluster_id", as_index=False)
        .agg(
            n_points=("point_name", "size"),
            mean_density=("mean_density", "mean"),
            mean_damage=("mean_damage", "mean"),
        )
        .sort_values("cluster_id")
    )
    cluster_summary["generation"] = generation
    cluster_summary = cluster_summary[
        ["generation", "cluster_id", "n_points", "mean_density", "mean_damage"]
    ]
    return assignments, cluster_summary


def _morans_i(values: np.ndarray, coords: np.ndarray, n_perm: int = 499) -> tuple[float | None, float | None]:
    n = len(values)
    if n < 4:
        return None, None

    if np.nanstd(values) == 0:
        return None, None

    dist = squareform(pdist(coords))
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(dist > 0, 1.0 / dist, 0.0)

    np.fill_diagonal(weights, 0.0)
    row_sums = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 0)

    s0 = weights.sum()
    if s0 == 0:
        return None, None

    z = values - values.mean()
    denom = float(np.dot(z, z))
    if denom == 0:
        return None, None

    i_obs = float((n / s0) * ((z @ weights @ z) / denom))

    perm_values = []
    rng = np.random.default_rng(42)
    for _ in range(n_perm):
        z_perm = rng.permutation(z)
        i_perm = float((n / s0) * ((z_perm @ weights @ z_perm) / denom))
        perm_values.append(i_perm)

    perm_arr = np.array(perm_values, dtype=float)
    p_value = float((np.sum(np.abs(perm_arr) >= abs(i_obs)) + 1) / (len(perm_arr) + 1))
    return i_obs, p_value


point_generation_frames = []
if has_damage_2:
    point_generation_frames.append(_point_level_summary(merged, "gen2", "density_2_gen", "damage_2_gen_mean"))
if has_damage_1:
    point_generation_frames.append(_point_level_summary(merged, "gen1", "density_1_gen", "damage_1_gen_mean"))

if point_generation_frames:
    point_variability_detail_df = pd.concat(point_generation_frames, ignore_index=True)
else:
    point_variability_detail_df = pd.DataFrame()

point_variability_rows = []
cluster_assignment_frames = []
cluster_summary_frames = []
moran_rows = []

for generation, point_df in point_variability_detail_df.groupby("generation") if not point_variability_detail_df.empty else []:
    point_variability_rows.extend(_variability_rows(point_df, generation))

    cluster_assign_df, cluster_summary_df = _cluster_points(point_df, generation)
    if not cluster_assign_df.empty:
        cluster_assignment_frames.append(cluster_assign_df)
    if not cluster_summary_df.empty:
        cluster_summary_frames.append(cluster_summary_df)

    for metric_col, metric_name in [("mean_density", "density"), ("mean_damage", "damage")]:
        spatial = point_df.dropna(subset=["lat", "lon", metric_col]).copy()
        if spatial.empty:
            moran_rows.append(
                {
                    "generation": generation,
                    "metric": metric_name,
                    "n_points": 0,
                    "morans_i": None,
                    "perm_p_value": None,
                    "significant_0_05": None,
                    "weight_scheme": "inverse_distance_row_standardized",
                }
            )
            continue

        coords = spatial[["lat", "lon"]].to_numpy(dtype=float)
        values = spatial[metric_col].to_numpy(dtype=float)
        i_val, p_val = _morans_i(values, coords)

        moran_rows.append(
            {
                "generation": generation,
                "metric": metric_name,
                "n_points": int(len(spatial)),
                "morans_i": round(float(i_val), 6) if i_val is not None else None,
                "perm_p_value": round(float(p_val), 6) if p_val is not None else None,
                "significant_0_05": (p_val is not None and p_val < 0.05),
                "weight_scheme": "inverse_distance_row_standardized",
            }
        )

point_variability_df = pd.DataFrame(point_variability_rows)
point_variability_csv = OUTPUT_DIR / "point_variability.csv"
point_variability_df.to_csv(point_variability_csv, index=False)

point_variability_detail_csv = OUTPUT_DIR / "point_variability_detail.csv"
point_variability_detail_df.to_csv(point_variability_detail_csv, index=False)

if cluster_assignment_frames:
    point_clusters_df = pd.concat(cluster_assignment_frames, ignore_index=True)
else:
    point_clusters_df = pd.DataFrame(
        columns=["generation", "point_name", "city", "species", "lat", "lon", "cluster_id", "mean_density", "mean_damage"]
    )
point_clusters_csv = OUTPUT_DIR / "point_clusters.csv"
point_clusters_df.to_csv(point_clusters_csv, index=False)

if cluster_summary_frames:
    point_cluster_summary_df = pd.concat(cluster_summary_frames, ignore_index=True)
else:
    point_cluster_summary_df = pd.DataFrame(
        columns=["generation", "cluster_id", "n_points", "mean_density", "mean_damage"]
    )
point_cluster_summary_csv = OUTPUT_DIR / "point_cluster_summary.csv"
point_cluster_summary_df.to_csv(point_cluster_summary_csv, index=False)

morans_df = pd.DataFrame(moran_rows)
morans_csv = OUTPUT_DIR / "morans_i.csv"
morans_df.to_csv(morans_csv, index=False)

print("\n🗺️ Spatial analysis:")
print(f"✅ Point variability saved to: {point_variability_csv}")
print(f"✅ Point clusters saved to: {point_clusters_csv}")
print(f"✅ Moran's I saved to: {morans_csv}")
if not morans_df.empty:
    print(morans_df.to_string(index=False))


# =========================
# 🤖 RANDOM FOREST VS OLS (PREDICTIVE COMPARISON)
# =========================


def _rf_vs_ols_benchmark(
    data: pd.DataFrame,
    benchmark: str,
    target_col: str,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict:
    feature_cols = numeric_features + categorical_features
    required_cols = [target_col] + feature_cols
    subset = data[required_cols].dropna().copy()

    if subset.empty or len(subset) < 8:
        return {
            "benchmark": benchmark,
            "target": target_col,
            "n": len(subset),
            "status": "insufficient_rows",
            "ols_r2": None,
            "rf_r2": None,
            "ols_rmse": None,
            "rf_rmse": None,
            "ols_mae": None,
            "rf_mae": None,
            "delta_r2_rf_minus_ols": None,
            "delta_rmse_ols_minus_rf": None,
            "delta_mae_ols_minus_rf": None,
            "winner": None,
        }

    X = subset[feature_cols]
    y = subset[target_col].to_numpy(dtype=float)

    n_splits = min(5, len(subset))
    if n_splits < 3:
        return {
            "benchmark": benchmark,
            "target": target_col,
            "n": len(subset),
            "status": "insufficient_folds",
            "ols_r2": None,
            "rf_r2": None,
            "ols_rmse": None,
            "rf_rmse": None,
            "ols_mae": None,
            "rf_mae": None,
            "delta_r2_rf_minus_ols": None,
            "delta_rmse_ols_minus_rf": None,
            "delta_mae_ols_minus_rf": None,
            "winner": None,
        }

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    ols_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=600,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    y_pred_ols = cross_val_predict(ols_pipeline, X, y, cv=cv, n_jobs=None)
    y_pred_rf = cross_val_predict(rf_pipeline, X, y, cv=cv, n_jobs=None)

    ols_r2 = float(r2_score(y, y_pred_ols))
    rf_r2 = float(r2_score(y, y_pred_rf))
    ols_rmse = float(np.sqrt(mean_squared_error(y, y_pred_ols)))
    rf_rmse = float(np.sqrt(mean_squared_error(y, y_pred_rf)))
    ols_mae = float(mean_absolute_error(y, y_pred_ols))
    rf_mae = float(mean_absolute_error(y, y_pred_rf))

    delta_r2 = rf_r2 - ols_r2
    delta_rmse = ols_rmse - rf_rmse
    delta_mae = ols_mae - rf_mae

    winner = "RandomForest" if (delta_rmse > 0 and delta_mae > 0) else "OLS"

    return {
        "benchmark": benchmark,
        "target": target_col,
        "n": len(subset),
        "status": "ok",
        "ols_r2": round(ols_r2, 6),
        "rf_r2": round(rf_r2, 6),
        "ols_rmse": round(ols_rmse, 6),
        "rf_rmse": round(rf_rmse, 6),
        "ols_mae": round(ols_mae, 6),
        "rf_mae": round(rf_mae, 6),
        "delta_r2_rf_minus_ols": round(delta_r2, 6),
        "delta_rmse_ols_minus_rf": round(delta_rmse, 6),
        "delta_mae_ols_minus_rf": round(delta_mae, 6),
        "winner": winner,
    }


benchmark_specs = [
    {
        "benchmark": "Density Gen2",
        "target": "log_density_2_gen",
        "num": [f"gdd_lag{BEST_LAG}", f"gdd_lag{BEST_LAG}_sq"],
        "cat": ["city"],
    },
    {
        "benchmark": "Density Gen1",
        "target": "log_density_1_gen",
        "num": [f"gdd_lag{BEST_LAG}", f"gdd_lag{BEST_LAG}_sq"],
        "cat": ["city"],
    },
]

if has_damage_2:
    benchmark_specs.append(
        {
            "benchmark": "Damage Gen2",
            "target": "log_damage_2_gen_mean",
            "num": ["density_2_gen", f"gdd_lag{BEST_LAG}"],
            "cat": ["city"],
        }
    )
if has_damage_1:
    benchmark_specs.append(
        {
            "benchmark": "Damage Gen1",
            "target": "log_damage_1_gen_mean",
            "num": ["density_1_gen", f"gdd_lag{BEST_LAG}"],
            "cat": ["city"],
        }
    )

rf_ols_rows = []
for spec in benchmark_specs:
    rf_ols_rows.append(
        _rf_vs_ols_benchmark(
            merged,
            benchmark=spec["benchmark"],
            target_col=spec["target"],
            numeric_features=spec["num"],
            categorical_features=spec["cat"],
        )
    )

rf_vs_ols_df = pd.DataFrame(rf_ols_rows)
rf_vs_ols_csv = OUTPUT_DIR / "rf_vs_ols_comparison.csv"
rf_vs_ols_df.to_csv(rf_vs_ols_csv, index=False)

rf_vs_ols_plot_png = OUTPUT_DIR / "rf_vs_ols_improvement.png"
rf_vs_ols_plot_svg = OUTPUT_DIR / "rf_vs_ols_improvement.svg"

plot_df = rf_vs_ols_df[rf_vs_ols_df["status"] == "ok"].copy()
if not plot_df.empty:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    y_labels = plot_df["benchmark"].tolist()
    y_pos = np.arange(len(y_labels))

    axes[0].barh(y_pos, plot_df["delta_rmse_ols_minus_rf"], color="#1f77b4", alpha=0.8)
    axes[0].set_yticks(y_pos, y_labels)
    axes[0].axvline(0, color="#444", linewidth=1)
    axes[0].set_title("RMSE Improvement (OLS - RF)")
    axes[0].set_xlabel("positive = RF better")
    axes[0].grid(alpha=0.2, linestyle="--")

    axes[1].barh(y_pos, plot_df["delta_r2_rf_minus_ols"], color="#2ca02c", alpha=0.8)
    axes[1].set_yticks(y_pos, y_labels)
    axes[1].axvline(0, color="#444", linewidth=1)
    axes[1].set_title("R² Improvement (RF - OLS)")
    axes[1].set_xlabel("positive = RF better")
    axes[1].grid(alpha=0.2, linestyle="--")

    fig.tight_layout()
    fig.savefig(rf_vs_ols_plot_png, dpi=300)
    fig.savefig(rf_vs_ols_plot_svg)
    plt.close(fig)

print("\n🤖 Random Forest vs OLS:")
print(f"✅ RF vs OLS comparison saved to: {rf_vs_ols_csv}")
print(f"✅ RF vs OLS plot saved to: {rf_vs_ols_plot_png}")
if not rf_vs_ols_df.empty:
    print(rf_vs_ols_df.to_string(index=False))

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
            try:
                f.write(model.summary().as_text())
            except ValueError:
                f.write("Summary unavailable: model has too few residual degrees of freedom for statsmodels summary.\n")
                f.write(f"nobs={getattr(model, 'nobs', 'NA')}\n")
                f.write("params:\n")
                f.write(model.params.to_string())
                f.write("\n")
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
    _write_model("Model 11 — Interaction Density Gen2 (GDD × City)", model11)
    _write_model("Model 12 — Interaction Density Gen1 (GDD × City)", model12)
    _write_model("Model 13 — Threshold Density Gen2 (Temp Excess)", model13)
    _write_model("Model 14 — Threshold Density Gen1 (Temp Excess)", model14)
    _write_model("Model 15 — Multi-lag Density Gen2", model15)
    _write_model("Model 16 — Multi-lag Density Gen1", model16)
    _write_model("Model 17 — Stress Effects Density Gen2", model17)
    _write_model("Model 18 — Stress Effects Density Gen1", model18)

    for cm in CITY_MODELS:
        _write_model(f"City Model Gen2 — {cm['city']}", cm["gen2_model"])
        _write_model(f"City Model Gen1 — {cm['city']}", cm["gen1_model"])

    for sm in SPECIES_MODELS:
        _write_model(f"Species Model Gen2 — {sm['species']}", sm["gen2_model"])
        _write_model(f"Species Model Gen1 — {sm['species']}", sm["gen1_model"])

    f.write("\n\nLag R\u00b2 Comparison\n" + "=" * 80 + "\n")
    f.write(lag_comparison_df.to_string(index=False))
    f.write("\n")

    f.write("\nDominant Lag Summary\n" + "=" * 80 + "\n")
    f.write(dominant_lag_df.to_string(index=False))
    f.write("\n")

    f.write("\nMediation Analysis\n" + "=" * 80 + "\n")
    if mediation_df.empty:
        f.write("No mediation rows: damage columns unavailable.\n")
    else:
        f.write(mediation_df.to_string(index=False))
        f.write("\n")

    f.write("\nCity-Stratified Mediation Analysis\n" + "=" * 80 + "\n")
    if city_mediation_df.empty:
        f.write("No city mediation rows: damage columns unavailable.\n")
    else:
        f.write(city_mediation_df.to_string(index=False))
        f.write("\n")

    f.write("\nCity Driver Comparison\n" + "=" * 80 + "\n")
    f.write(city_driver_df.to_string(index=False))
    f.write("\n")

    f.write("\nSpecies Driver Comparison\n" + "=" * 80 + "\n")
    f.write(species_driver_df.to_string(index=False))
    f.write("\n")

    f.write("\nSaturation Effect (Plateau)\n" + "=" * 80 + "\n")
    if saturation_df.empty:
        f.write("No saturation rows: damage columns unavailable.\n")
    else:
        f.write(saturation_df.to_string(index=False))
        f.write("\n")

    f.write("\nTime Series ACF\n" + "=" * 80 + "\n")
    if acf_df.empty:
        f.write("No ACF rows: insufficient time-series observations.\n")
    else:
        f.write(acf_df.to_string(index=False))
        f.write("\n")

    f.write("\nSeasonal Decomposition Summary\n" + "=" * 80 + "\n")
    if seasonal_summary_df.empty:
        f.write("No seasonal decomposition rows: insufficient monthly observations.\n")
    else:
        f.write(seasonal_summary_df.to_string(index=False))
        f.write("\n")

    f.write("\nPeak Analysis\n" + "=" * 80 + "\n")
    if peak_df.empty:
        f.write("No peak rows: insufficient time-series observations.\n")
    else:
        f.write(peak_df.to_string(index=False))
        f.write("\n")

    f.write("\nPeak Overlap Summary\n" + "=" * 80 + "\n")
    if peak_overlap_df.empty:
        f.write("No peak-overlap rows: insufficient time-series observations.\n")
    else:
        f.write(peak_overlap_df.to_string(index=False))
        f.write("\n")

    f.write("\nPoint Variability\n" + "=" * 80 + "\n")
    if point_variability_df.empty:
        f.write("No point-variability rows.\n")
    else:
        f.write(point_variability_df.to_string(index=False))
        f.write("\n")

    f.write("\nPoint Cluster Summary\n" + "=" * 80 + "\n")
    if point_cluster_summary_df.empty:
        f.write("No clustering rows: insufficient points.\n")
    else:
        f.write(point_cluster_summary_df.to_string(index=False))
        f.write("\n")

    f.write("\nMoran's I\n" + "=" * 80 + "\n")
    if morans_df.empty:
        f.write("No Moran rows: coordinates/variability unavailable.\n")
    else:
        f.write(morans_df.to_string(index=False))
        f.write("\n")

    f.write("\nRandom Forest vs OLS\n" + "=" * 80 + "\n")
    if rf_vs_ols_df.empty:
        f.write("No RF-vs-OLS rows.\n")
    else:
        f.write(rf_vs_ols_df.to_string(index=False))
        f.write("\n")


def _dominant_lag_pvalue(df: pd.DataFrame, generation: str) -> float | None:
    row = df.loc[df["generation"] == generation]
    if row.empty:
        return None
    dominant = row["dominant_by_p"].iloc[0]
    if not dominant:
        return None
    p_col = f"p_{dominant}"
    if p_col not in row.columns:
        return None
    p_val = row[p_col].iloc[0]
    return float(p_val) if pd.notna(p_val) else None


def _rf_metric(df: pd.DataFrame, benchmark: str, col: str) -> float | None:
    row = df.loc[df["benchmark"] == benchmark]
    if row.empty or col not in row.columns:
        return None
    val = row[col].iloc[0]
    return float(val) if pd.notna(val) else None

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
        "model11_rows": len(df11) if df11 is not None else 0,
        "model12_rows": len(df12) if df12 is not None else 0,
        "model13_rows": len(df13) if df13 is not None else 0,
        "model14_rows": len(df14) if df14 is not None else 0,
        "model15_rows": len(df15) if df15 is not None else 0,
        "model16_rows": len(df16) if df16 is not None else 0,
        "model17_rows": len(df17) if df17 is not None else 0,
        "model18_rows": len(df18) if df18 is not None else 0,
        "mediation_gen2_indirect": mediation_df.loc[mediation_df["generation"] == "gen2", "indirect_ab"].iloc[0]
            if not mediation_df.empty and (mediation_df["generation"] == "gen2").any() else None,
        "mediation_gen2_sobel_p": mediation_df.loc[mediation_df["generation"] == "gen2", "sobel_p"].iloc[0]
            if not mediation_df.empty and (mediation_df["generation"] == "gen2").any() else None,
        "mediation_gen1_indirect": mediation_df.loc[mediation_df["generation"] == "gen1", "indirect_ab"].iloc[0]
            if not mediation_df.empty and (mediation_df["generation"] == "gen1").any() else None,
        "mediation_gen1_sobel_p": mediation_df.loc[mediation_df["generation"] == "gen1", "sobel_p"].iloc[0]
            if not mediation_df.empty and (mediation_df["generation"] == "gen1").any() else None,
        "minsk_mediation_gen2_indirect": city_mediation_df.loc[
            (city_mediation_df["city"] == "Minsk") & (city_mediation_df["generation"] == "gen2"), "indirect_ab"
        ].iloc[0] if not city_mediation_df.empty and ((city_mediation_df["city"] == "Minsk") & (city_mediation_df["generation"] == "gen2")).any() else None,
        "minsk_mediation_gen1_indirect": city_mediation_df.loc[
            (city_mediation_df["city"] == "Minsk") & (city_mediation_df["generation"] == "gen1"), "indirect_ab"
        ].iloc[0] if not city_mediation_df.empty and ((city_mediation_df["city"] == "Minsk") & (city_mediation_df["generation"] == "gen1")).any() else None,
        "vitebsk_mediation_gen2_indirect": city_mediation_df.loc[
            (city_mediation_df["city"] == "Vitebsk") & (city_mediation_df["generation"] == "gen2"), "indirect_ab"
        ].iloc[0] if not city_mediation_df.empty and ((city_mediation_df["city"] == "Vitebsk") & (city_mediation_df["generation"] == "gen2")).any() else None,
        "vitebsk_mediation_gen1_indirect": city_mediation_df.loc[
            (city_mediation_df["city"] == "Vitebsk") & (city_mediation_df["generation"] == "gen1"), "indirect_ab"
        ].iloc[0] if not city_mediation_df.empty and ((city_mediation_df["city"] == "Vitebsk") & (city_mediation_df["generation"] == "gen1")).any() else None,
        "dominant_lag_gen2": dominant_lag_df.loc[dominant_lag_df["generation"] == "gen2", "dominant_by_p"].iloc[0],
        "dominant_lag_gen1": dominant_lag_df.loc[dominant_lag_df["generation"] == "gen1", "dominant_by_p"].iloc[0],
        "dominant_lag_gen2_p": _dominant_lag_pvalue(dominant_lag_df, "gen2"),
        "dominant_lag_gen1_p": _dominant_lag_pvalue(dominant_lag_df, "gen1"),
        "minsk_gen2_rows": len(CITY_MODELS[0]["gen2_data"]),
        "minsk_gen1_rows": len(CITY_MODELS[0]["gen1_data"]),
        "vitebsk_gen2_rows": len(CITY_MODELS[1]["gen2_data"]),
        "vitebsk_gen1_rows": len(CITY_MODELS[1]["gen1_data"]),
        "ber_gen2_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus berolinensis")["gen2_data"]),
        "ber_gen1_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus berolinensis")["gen1_data"]),
        "can_gen2_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus canadensis")["gen2_data"]),
        "can_gen1_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus canadensis")["gen1_data"]),
        "nig_gen2_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus nigra")["gen2_data"]),
        "nig_gen1_rows": len(next(sm for sm in SPECIES_MODELS if sm["species"] == "Populus nigra")["gen1_data"]),
        "saturation_gen2_plateau": saturation_df.loc[saturation_df["generation"] == "gen2", "plateau_strict"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen2").any() else None,
        "saturation_gen2_lrt_p": saturation_df.loc[saturation_df["generation"] == "gen2", "lrt_p_linear_vs_quadratic"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen2").any() else None,
        "saturation_gen2_coef_density_sq": saturation_df.loc[saturation_df["generation"] == "gen2", "coef_density_sq"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen2").any() else None,
        "saturation_gen1_plateau": saturation_df.loc[saturation_df["generation"] == "gen1", "plateau_strict"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen1").any() else None,
        "saturation_gen1_lrt_p": saturation_df.loc[saturation_df["generation"] == "gen1", "lrt_p_linear_vs_quadratic"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen1").any() else None,
        "saturation_gen1_coef_density_sq": saturation_df.loc[saturation_df["generation"] == "gen1", "coef_density_sq"].iloc[0]
            if not saturation_df.empty and (saturation_df["generation"] == "gen1").any() else None,
        "peak_overlap_gen2_exact": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen2", "coincide_exact"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen2").any() else None,
        "peak_overlap_gen2_within_1m": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen2", "coincide_within_1_month"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen2").any() else None,
        "peak_overlap_gen2_min_gap_months": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen2", "min_peak_gap_months"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen2").any() else None,
        "peak_overlap_gen1_exact": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen1", "coincide_exact"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen1").any() else None,
        "peak_overlap_gen1_within_1m": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen1", "coincide_within_1_month"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen1").any() else None,
        "peak_overlap_gen1_min_gap_months": peak_overlap_df.loc[peak_overlap_df["generation"] == "gen1", "min_peak_gap_months"].iloc[0]
            if not peak_overlap_df.empty and (peak_overlap_df["generation"] == "gen1").any() else None,
        "moran_gen2_density_i": morans_df.loc[(morans_df["generation"] == "gen2") & (morans_df["metric"] == "density"), "morans_i"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen2") & (morans_df["metric"] == "density")).any() else None,
        "moran_gen2_density_p": morans_df.loc[(morans_df["generation"] == "gen2") & (morans_df["metric"] == "density"), "perm_p_value"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen2") & (morans_df["metric"] == "density")).any() else None,
        "moran_gen2_damage_i": morans_df.loc[(morans_df["generation"] == "gen2") & (morans_df["metric"] == "damage"), "morans_i"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen2") & (morans_df["metric"] == "damage")).any() else None,
        "moran_gen2_damage_p": morans_df.loc[(morans_df["generation"] == "gen2") & (morans_df["metric"] == "damage"), "perm_p_value"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen2") & (morans_df["metric"] == "damage")).any() else None,
        "moran_gen1_density_i": morans_df.loc[(morans_df["generation"] == "gen1") & (morans_df["metric"] == "density"), "morans_i"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen1") & (morans_df["metric"] == "density")).any() else None,
        "moran_gen1_density_p": morans_df.loc[(morans_df["generation"] == "gen1") & (morans_df["metric"] == "density"), "perm_p_value"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen1") & (morans_df["metric"] == "density")).any() else None,
        "moran_gen1_damage_i": morans_df.loc[(morans_df["generation"] == "gen1") & (morans_df["metric"] == "damage"), "morans_i"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen1") & (morans_df["metric"] == "damage")).any() else None,
        "moran_gen1_damage_p": morans_df.loc[(morans_df["generation"] == "gen1") & (morans_df["metric"] == "damage"), "perm_p_value"].iloc[0]
            if not morans_df.empty and ((morans_df["generation"] == "gen1") & (morans_df["metric"] == "damage")).any() else None,
        "rf_ols_density_gen2_delta_r2": _rf_metric(rf_vs_ols_df, "Density Gen2", "delta_r2_rf_minus_ols"),
        "rf_ols_density_gen2_delta_rmse": _rf_metric(rf_vs_ols_df, "Density Gen2", "delta_rmse_ols_minus_rf"),
        "rf_ols_density_gen2_winner": rf_vs_ols_df.loc[rf_vs_ols_df["benchmark"] == "Density Gen2", "winner"].iloc[0]
            if (rf_vs_ols_df["benchmark"] == "Density Gen2").any() else None,
        "rf_ols_density_gen1_delta_r2": _rf_metric(rf_vs_ols_df, "Density Gen1", "delta_r2_rf_minus_ols"),
        "rf_ols_density_gen1_delta_rmse": _rf_metric(rf_vs_ols_df, "Density Gen1", "delta_rmse_ols_minus_rf"),
        "rf_ols_density_gen1_winner": rf_vs_ols_df.loc[rf_vs_ols_df["benchmark"] == "Density Gen1", "winner"].iloc[0]
            if (rf_vs_ols_df["benchmark"] == "Density Gen1").any() else None,
        "wilcoxon_p": p,
    }
])
quality_report_path = OUTPUT_DIR / "run_quality_report.csv"
quality_report.to_csv(quality_report_path, index=False)

print(f"✅ Model summaries saved to: {summary_path}")
print(f"✅ Quality report saved to: {quality_report_path}")
print(f"✅ City driver comparison saved to: {city_driver_csv}")
print(f"✅ Species driver comparison saved to: {species_driver_csv}")
print(f"✅ Saturation analysis saved to: {saturation_csv}")
print(f"✅ Time-series ACF saved to: {acf_csv}")
print(f"✅ Seasonal decomposition summary saved to: {seasonal_summary_csv}")
print(f"✅ Peak analysis saved to: {peak_csv}")
print(f"✅ Peak overlap summary saved to: {peak_overlap_csv}")
print(f"✅ Point variability saved to: {point_variability_csv}")
print(f"✅ Point clusters saved to: {point_clusters_csv}")
print(f"✅ Moran's I saved to: {morans_csv}")
print(f"✅ RF vs OLS comparison saved to: {rf_vs_ols_csv}")
print(f"✅ RF vs OLS improvement plot saved to: {rf_vs_ols_plot_png}")
print(f"✅ Dominant lag summary saved to: {dominant_lag_csv}")
print(f"✅ Mediation analysis saved to: {mediation_csv}")
print(f"✅ City mediation analysis saved to: {city_mediation_csv}")
print(f"✅ Wilcoxon p-value: {p:.6f}")
print(
    f"✅ Model 1 rows: {len(df1)}, Model 2 rows: {len(df2)}, "
    f"Model 3 rows: {len(df3) if df3 is not None else 0}, Model 4 rows: {len(df4) if df4 is not None else 0}, "
    f"Model 5 rows: {len(df5) if df5 is not None else 0}, Model 6 rows: {len(df6) if df6 is not None else 0}, "
    f"Model 7 rows: {len(df7) if df7 is not None else 0}, Model 8 rows: {len(df8) if df8 is not None else 0}, "
    f"Model 9 rows: {len(df9) if df9 is not None else 0}, Model 10 rows: {len(df10) if df10 is not None else 0}, "
    f"Model 11 rows: {len(df11) if df11 is not None else 0}, Model 12 rows: {len(df12) if df12 is not None else 0}, "
    f"Model 13 rows: {len(df13) if df13 is not None else 0}, Model 14 rows: {len(df14) if df14 is not None else 0}, "
    f"Model 15 rows: {len(df15) if df15 is not None else 0}, Model 16 rows: {len(df16) if df16 is not None else 0}, "
    f"Model 17 rows: {len(df17) if df17 is not None else 0}, Model 18 rows: {len(df18) if df18 is not None else 0}"
)
print(
    f"✅ City rows — Minsk gen2: {len(CITY_MODELS[0]['gen2_data'])}, Minsk gen1: {len(CITY_MODELS[0]['gen1_data'])}, "
    f"Vitebsk gen2: {len(CITY_MODELS[1]['gen2_data'])}, Vitebsk gen1: {len(CITY_MODELS[1]['gen1_data'])}"
)
print(
    f"✅ Species rows — Ber gen2: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus berolinensis')['gen2_data'])}, "
    f"Ber gen1: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus berolinensis')['gen1_data'])}, "
    f"Can gen2: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus canadensis')['gen2_data'])}, "
    f"Can gen1: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus canadensis')['gen1_data'])}, "
    f"Nig gen2: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus nigra')['gen2_data'])}, "
    f"Nig gen1: {len(next(sm for sm in SPECIES_MODELS if sm['species'] == 'Populus nigra')['gen1_data'])}"
)

import generate_docs
generate_docs.generate()

print("🎉 PIPELINE COMPLETE")