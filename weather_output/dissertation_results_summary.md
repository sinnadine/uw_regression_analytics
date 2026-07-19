# Dissertation Results Summary

Generated: 2026-05-01 01:36:53

## Dataset and Quality
- Weather source: cached_csv
- Daily weather rows: 65,266
- Clean biological rows: gen1=69, gen2=70
- Integrated rows used in modeling: 139

## Core Inferential Highlights
- Minsk vs Vitebsk distribution contrast (Mann-Whitney): p=0.011417.
- Dominant lag by minimum p-value: gen2=gdd_lag14, gen1=gdd_lag7.
- Mediation indirect effects: gen2=-0.0372, gen1=-0.0658.

## Model-Comparison Highlights
- Random Forest wins in 3 benchmark(s); OLS wins in 1 benchmark(s).
- Largest RF gain appears for Damage Gen1: ΔR2=0.3070, ΔRMSE=0.1963.

## Saturation and Seasonality
- GEN2: plateau_strict=True, LRT p=0.0007, turning_density=15.144
- GEN1: plateau_strict=False, LRT p=0.1094, turning_density=21.028

## Peak Synchrony
- GEN2: exact overlap=1, within 1 month=—, min gap months=0
- GEN1: exact overlap=1, within 1 month=—, min gap months=0

## Species-Level Contrasts
- Populus canadensis GEN2: R2=0.5653, n=7
- Populus canadensis GEN1: R2=0.5571, n=8
- Populus berolinensis GEN1: R2=0.4432, n=28

## Suggested Dissertation Placement
- Methodology chapter: conceptual scheme and monitoring map.
- Results chapter: lag comparison, saturation curve, seasonal timeline.
- Discussion chapter: species-specific differences and RF variable importance.