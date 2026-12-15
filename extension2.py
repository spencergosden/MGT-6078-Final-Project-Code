"""
MGT 6078 Final Project - Extension 2: Fixing the regime signal

After 2014 the paper's quadratic-trend output gap says "below trend" every
year from 2016 to 2025, so the strategy stops rotating. This file re-runs the
strategy with other ways of labeling good and bad years and checks whether
the alpha comes back after 2014.

Regime measures (bad year = 1):
  Quadratic      the paper's measure: log IP on a quadratic trend since 1927
  Hamilton       Hamilton (2018) filter: log IP vs. its value 2 years earlier
  Rolling 30y    quadratic trend fit on only the last 30 years of IP
  CFNAI          Chicago Fed National Activity Index (3-month avg) below 0
  Yield curve    10-year minus 3-month Treasury below its median

Each year's regime uses data through the previous November, like the paper.

Put these files in the same folder:
  INDPRO.csv, 49_Industry_Portfolios.csv,
  F-F_Research_Data_Factors.csv, F-F_Research_Data_5_Factors_2x3.csv

Optional, from FRED (click "Download" -> CSV on each series page):
  CFNAIMA3.csv   https://fred.stlouisfed.org/series/CFNAIMA3
  GS10.csv       https://fred.stlouisfed.org/series/GS10
  TB3MS.csv      https://fred.stlouisfed.org/series/TB3MS
If a file is missing, that measure is skipped.

Output goes to ./output_ext2.
"""

import csv
import math
import os
import re
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

#Settings

DATA_DIR = "."
OUT_DIR = "output_ext2"
NW_LAGS = 6
MIN_FIRMS = 30
DECILE = 0.10
START, SPLIT, END = 1985, 2015, 2025   
ROLLING_MONTHS = 360                   
HAMILTON_H, HAMILTON_P = 24, 12        
MIN_REGIME_YEARS = 3                   

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.width", 200)


def path(name):
    return os.path.join(DATA_DIR, name)


def first_existing(*names):
    for name in names:
        if os.path.exists(path(name)):
            return path(name)
    return None


def header(title):
    print(f"\n--- {title} ---")


#Load data

def read_french_table(filename, heading):
    """Read one table from a Ken French CSV by its title."""
    with open(filename, newline="", encoding="utf-8-sig") as file:
        lines = iter(file)
        for line in lines:
            if line.strip() == heading:
                break
        else:
            raise ValueError(f"Table not found in {filename}: {heading}")
        header_line = next(line for line in lines if line.strip())
        rows = [header_line]
        for line in lines:
            if not line.strip():
                break
            rows.append(line)
    records = list(csv.reader(rows))
    columns = [name.strip() for name in records[0][1:]]
    dates = [int(row[0]) for row in records[1:]]
    values = [row[1:] for row in records[1:]]
    return (
        pd.DataFrame(values, index=dates, columns=columns)
        .apply(pd.to_numeric)
        .replace([-99.99, -999], np.nan)
    )


def read_factor_file(filename):
    monthly, annual = {}, {}
    columns = None
    with open(filename, encoding="utf-8-sig") as file:
        for line in file:
            text = line.strip()
            if text.startswith(","):
                columns = [c.strip() for c in text.split(",")[1:]]
                continue
            if re.match(r"^(\d{4}|\d{6})\s*,", text) and columns:
                parts = [p.strip() for p in text.split(",")]
                values = [float(v) for v in parts[1:len(columns) + 1]]
                target = monthly if len(parts[0]) == 6 else annual
                target[int(parts[0])] = dict(zip(columns, values))
    to_frame = lambda d: pd.DataFrame.from_dict(d, orient="index").sort_index()
    return to_frame(monthly), to_frame(annual)


def read_fred(name):
    file = first_existing(f"{name}.csv")
    if file is None:
        print(f"Note: {name}.csv not found, skipping measures that need it.")
        return None
    data = pd.read_csv(file, na_values=".")
    series = pd.Series(data.iloc[:, 1].to_numpy(dtype=float),
                       index=pd.to_datetime(data.iloc[:, 0]))
    return series.resample("MS").mean().dropna()


IP = (
    pd.read_csv(path("INDPRO.csv"), parse_dates=["observation_date"])
    .set_index("observation_date")["INDPRO"].sort_index()
)
industry_file = path("49_Industry_Portfolios.csv")
RET_M = read_french_table(industry_file, "Average Value Weighted Returns -- Monthly")
RET_A = read_french_table(industry_file, "Average Value Weighted Returns -- Annual")
NFIRMS = read_french_table(industry_file, "Number of Firms in Portfolios")

FF3_M, FF3_A = read_factor_file(
    first_existing("F-F_Research_Data_Factors.csv", "F-F_Research_Data_Factors-1.csv"))
FF5_M, _ = read_factor_file(path("F-F_Research_Data_5_Factors_2x3.csv"))
F = pd.DataFrame({"MKT": FF3_M["Mkt-RF"], "SMB3": FF3_M["SMB"],
                  "HML3": FF3_M["HML"], "RF": FF3_M["RF"]})
F = F.join(FF5_M[["SMB", "HML", "RMW", "CMA"]].rename(
    columns={"SMB": "SMB5", "HML": "HML5"}), how="left")
RF_A = FF3_A["RF"]

MODELS = {
    "CAPM": ["MKT"],
    "FF3": ["MKT", "SMB3", "HML3"],
    "FF5": ["MKT", "SMB5", "HML5", "RMW", "CMA"],
}

CFNAI = read_fred("CFNAIMA3")
GS10, TB3MS = read_fred("GS10"), read_fred("TB3MS")
SLOPE = (GS10 - TB3MS).dropna() if GS10 is not None and TB3MS is not None else None


#Regime measures
def november_labels(bad):
    """Turn a monthly True/False series into labels by return year."""
    nov = bad[bad.index.month == 11]
    return pd.Series(nov.to_numpy(), index=nov.index.year + 1)


def split(labels, year):
    return bool(labels.loc[year]), labels.loc[1928:year - 1]


@lru_cache(maxsize=None)
def quadratic(year):
    series = np.log(IP.loc["1927-01-01":f"{year - 1}-11-01"])
    t = np.arange(len(series), dtype=float)
    gap = series - np.polyval(np.polyfit(t, series.to_numpy(), 2), t)
    return split(november_labels(gap < 0), year)


@lru_cache(maxsize=None)
def hamilton(year):
    y = np.log(IP.loc[:f"{year - 1}-11-01"])
    lags = pd.concat({j: y.shift(HAMILTON_H + j) for j in range(HAMILTON_P)}, axis=1)
    data = pd.concat([y.rename("y"), lags], axis=1).dropna()
    fit = sm.OLS(data["y"], sm.add_constant(data.drop(columns="y"))).fit()
    return split(november_labels(fit.resid < 0), year)


@lru_cache(maxsize=None)
def rolling_gap_sign(nov_year):
    series = np.log(IP.loc[:f"{nov_year}-11-01"]).iloc[-ROLLING_MONTHS:]
    if len(series) < ROLLING_MONTHS:
        return None
    t = np.arange(len(series), dtype=float)
    resid = series.to_numpy() - np.polyval(np.polyfit(t, series.to_numpy(), 2), t)
    return bool(resid[-1] < 0)


@lru_cache(maxsize=None)
def rolling(year):
    labels = {z: rolling_gap_sign(z - 1) for z in range(1928, year + 1)}
    labels = pd.Series({z: v for z, v in labels.items() if v is not None})
    return split(labels, year)


@lru_cache(maxsize=None)
def cfnai(year):
    series = CFNAI.loc[:f"{year - 1}-11-01"]
    return split(november_labels(series < 0), year)


@lru_cache(maxsize=None)
def yield_curve(year):
    # A flat curve (slope below its median so far) counts as a bad year.
    series = SLOPE.loc[:f"{year - 1}-11-01"]
    return split(november_labels(series < series.median()), year)


MEASURES = {"Quadratic": quadratic, "Hamilton": hamilton, "Rolling 30y": rolling}
if CFNAI is not None:
    MEASURES["CFNAI"] = cfnai
if SLOPE is not None:
    MEASURES["Yield curve"] = yield_curve


#Strategy

def eligible(year):
    ok = RET_A.loc[1927:year - 1].notna().all()
    ok &= NFIRMS.loc[(year - 1) * 100 + 12] > MIN_FIRMS
    return ok[ok].index


def strategy_year(year, measure):
    current, past = MEASURES[measure](year)
    years = past.index[past.to_numpy() == current]
    if len(years) < MIN_REGIME_YEARS:
        raise ValueError(f"{measure}: only {len(years)} past years in the {year} regime")

    names = eligible(year)
    excess = RET_A.loc[years, names].sub(RF_A.loc[years], axis=0) / 100
    sharpe = (excess.mean() / excess.std(ddof=0)).sort_values(ascending=False, kind="mergesort")
    k = max(1, int(math.floor(len(sharpe) * DECILE + 0.5)))
    long_names, short_names = list(sharpe.index[:k]), list(sharpe.index[-k:])

    months = [year * 100 + m for m in range(1, 13)]
    returns = RET_M.loc[months]
    high, low = returns[long_names].mean(axis=1), returns[short_names].mean(axis=1)
    return pd.DataFrame({"H-L": high - low, "bad": current, "measure": measure})


#Regressions
def hac_fit(y, X=None):
    X = np.ones((len(y), 1)) if X is None else sm.add_constant(X)
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def fmt(estimate, t, p):
    return f"{estimate:.2f}{stars(p)} ({t:.2f})"


def period_stats(r):
    out = {}
    fit = hac_fit(r)
    out["Exc. Ret."] = fmt(12 * fit.params.iloc[0], fit.tvalues.iloc[0], fit.pvalues.iloc[0])
    for name, cols in MODELS.items():
        fit = hac_fit(r, F.loc[r.index, cols])
        out[name] = fmt(12 * fit.params["const"], fit.tvalues["const"], fit.pvalues["const"])
    return out


def alpha_change(r):
    post = pd.Series((r.index >= SPLIT * 100 + 1).astype(float), index=r.index)
    X = F.loc[r.index, MODELS["FF5"]].copy()
    X["post"] = post
    for c in MODELS["FF5"]:
        X[f"{c}_post"] = X[c] * post
    fit = hac_fit(r, X)
    return 12 * fit.params["post"], fit.tvalues["post"], fit.pvalues["post"]


#Run every measure
results, labels = {}, {}
for measure in MEASURES:
    try:
        frame = pd.concat([strategy_year(y, measure) for y in range(START, END + 1)])
    except ValueError as error:
        print(f"Skipping {measure}: {error}")
        continue
    results[measure] = frame
    labels[measure] = pd.Series({y: MEASURES[measure](y)[0] for y in range(START, END + 1)})

labels = pd.DataFrame(labels)

header("Regimes by measure (1 = bad year)")
print(labels.astype(int).to_string())
save_labels = labels.astype(int)
save_labels.to_csv(os.path.join(OUT_DIR, "regime_labels.csv"))

summary = []
for measure, frame in results.items():
    lab = labels[measure]
    switches = int((lab != lab.shift()).iloc[1:].sum())
    for period, (a, b) in {"1985-2014": (START, SPLIT - 1), "2015-2025": (SPLIT, END)}.items():
        r = frame["H-L"].loc[a * 100 + 1:b * 100 + 12]
        row = {"Measure": measure, "Period": period,
               "Bad years": int(lab.loc[a:b].sum()), "Years": b - a + 1}
        row.update(period_stats(r))
        summary.append(row)
    change, t, p = alpha_change(frame["H-L"])
    summary.append({"Measure": measure, "Period": "Change in FF5 alpha",
                    "FF5": fmt(change, t, p),
                    "Bad years": f"{switches} switches"})
summary = pd.DataFrame(summary).set_index(["Measure", "Period"]).fillna("")
summary = summary[["Years", "Bad years", "Exc. Ret."] + list(MODELS)]

header("Long-short spread and alphas by regime measure (annualized %, t-stat in parentheses)")
print(summary.to_string())
summary.to_csv(os.path.join(OUT_DIR, "alphas_by_measure.csv"))

agree = labels.apply(lambda col: (col == labels["Quadratic"]).mean())
header("Share of years that agree with the quadratic measure")
print(agree.round(2).to_string())

#Charts
fig, (ax, side) = plt.subplots(
    1, 2, figsize=(14, 0.6 * len(labels.columns) + 1.6), sharey=True,
    gridspec_kw={"width_ratios": [4, 1.3], "wspace": 0.03})
ax.imshow(labels.T.astype(int).to_numpy(), aspect="auto", cmap="Greys",
          vmin=-0.3, vmax=1.1, interpolation="nearest")
ax.set_yticks(range(len(labels.columns)), labels.columns)
ticks = list(range(0, len(labels.index), 5))
ax.set_xticks(ticks, [labels.index[i] for i in ticks])
ax.axvline(labels.index.get_loc(SPLIT) - 0.5, color="red", linewidth=1.5)
ax.set_title("Regime by measure (dark = bad year); red line = start of extension", pad=12)

n_post = len(labels.loc[SPLIT:])
headers = [f"Bad years\n{SPLIT}-{END}", "Regime\nswitches", "Matches\npaper"]
side.set_xlim(0, 3)
side.axis("off")
for j, text in enumerate(headers):
    side.text(j + 0.5, -0.6, text, ha="center", va="bottom")
for i, measure in enumerate(labels.columns):
    post = int(labels.loc[SPLIT:, measure].sum())
    switches = int((labels[measure] != labels[measure].shift()).iloc[1:].sum())
    match = (labels[measure] == labels["Quadratic"]).mean()
    for j, value in enumerate([f"{post} / {n_post}", str(switches), f"{match:.0%}"]):
        side.text(j + 0.5, i, value, ha="center", va="center")

fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.1)
fig.savefig(os.path.join(OUT_DIR, "regime_labels.png"), dpi=200)
plt.close(fig)

def ff5_alpha(r):
    fit = hac_fit(r, F.loc[r.index, MODELS["FF5"]])
    return 12 * fit.params["const"], fit.tvalues["const"], fit.pvalues["const"]


row_labels, cell_text = [], []
for measure, frame in results.items():
    r = frame["H-L"]
    before = ff5_alpha(r.loc[START * 100 + 1:(SPLIT - 1) * 100 + 12])
    after = ff5_alpha(r.loc[SPLIT * 100 + 1:END * 100 + 12])
    change = alpha_change(r)
    row_labels.append(measure)
    cell_text.append([f"{a:.2f}{stars(p)}\n({t:.2f})" for a, t, p in (before, after, change)])

col_labels = [f"FF5 alpha\n{START}-{SPLIT - 1}", f"FF5 alpha\n{SPLIT}-{END}",
              f"Change\nafter {SPLIT - 1}"]
fig, ax = plt.subplots(figsize=(8, 0.55 * len(row_labels) + 1.0))
ax.axis("off")
table = ax.table(cellText=cell_text, rowLabels=row_labels, colLabels=col_labels,
                 loc="center", cellLoc="center")
table.scale(1, 2.6)
ax.set_title("Annualized FF5 alpha (%), Newey-West t-stats in parentheses\n"
             "*** p < 0.01, ** p < 0.05, * p < 0.10", pad=24)
fig.savefig(os.path.join(OUT_DIR, "alpha_table.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 5))
for measure, frame in results.items():
    value = (1 + frame["H-L"] / 100).cumprod()
    dates = pd.to_datetime(value.index.astype(str), format="%Y%m")
    ax.plot(dates, np.log(value), label=measure)
ax.axvline(pd.Timestamp(f"{SPLIT}-01-01"), color="red", linewidth=1, linestyle="--")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title(f"Long-short strategy by regime measure, {START}-{END}")
ax.set_ylabel("Log cumulative return")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "cumulative_by_measure.png"), dpi=200)
plt.close(fig)

print(f"\nTables and charts saved to ./{OUT_DIR}/")