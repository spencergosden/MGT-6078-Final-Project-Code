"""
MGT 6078 Final Project
Replicates and extends Chava, Hsu & Zeng (2020), "Does history repeat itself?
Business cycle and industry returns," Journal of Monetary Economics.

Put these files in the same folder or its parent:
  INDPRO.csv, 49_Industry_Portfolios.csv,
  F-F_Research_Data_Factors.csv, F-F_Research_Data_5_Factors_2x3.csv

Optional (from Ken French's site):
  F-F_Momentum_Factor.csv     -> Carhart4 and FF5M alphas
  F-F_LT_Reversal_Factor.csv  -> long-term reversal in Table 5
  30_Industry_Portfolios.csv  -> Table 4 Panel E

Tables are saved as CSVs and figures as PNGs in ./output.

Not replicated (no data): FF3D, PS4, and q-factor alphas, Table 4 Panels F-I,
the sentiment splits, and the firm-level tests in Section 4.

We use the current INDPRO and French data, which have been revised since the
paper came out, so our numbers differ a little from the published ones.
"""

import csv
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# ---- Settings ----

DATA_DIR = ""
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = "output"
NW_LAGS = 6            # Newey-West lags for monthly time-series regressions
MIN_FIRMS = 30         # "well-diversified" filter: more than 30 firms at formation
DECILE = 0.10          # fraction of industries held on each side
FIRST_RETURN_YEAR = 1928
BASE_START, BASE_END = 1985, 2014
EXT_START, EXT_END = 2015, 2025

os.makedirs(OUT_DIR, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def path(name):
    local = Path(DATA_DIR) / name
    return next((file for file in (local, SCRIPT_DIR / name, SCRIPT_DIR.parent / name)
                 if file.is_file()), local)


def first_existing(*names):
    for name in names:
        if os.path.exists(path(name)):
            return path(name)
    return None


def n_per_side(n_industries):
    """Number of industries on each side: 10%, rounded (35 -> 4)."""
    return max(1, int(math.floor(n_industries * DECILE + 0.5)))


def save(table, name):
    table.to_csv(os.path.join(OUT_DIR, f"{name}.csv"))


def header(title):
    print(f"\n--- {title} ---")


# ---- Load data ----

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
    """Read a French factor file into monthly and annual tables (in percent)."""
    monthly, annual = {}, {}
    columns = None
    with open(filename, encoding="utf-8-sig") as file:
        for line in file:
            text = line.strip()
            if text.startswith(","):
                columns = [c.strip() for c in text.split(",")[1:]]
                continue
            match = re.match(r"^(\d{4}|\d{6})\s*,", text)
            if match and columns:
                parts = [p.strip() for p in text.split(",")]
                values = [float(v) for v in parts[1:len(columns) + 1]]
                target = monthly if len(parts[0]) == 6 else annual
                target[int(parts[0])] = dict(zip(columns, values))
    def to_frame(d): return pd.DataFrame.from_dict(d, orient="index").sort_index().replace(
        [-99.99, -999], np.nan)
    return to_frame(monthly), to_frame(annual)


def load_industries(filename):
    return {
        "ret_m": read_french_table(filename, "Average Value Weighted Returns -- Monthly"),
        "ret_a": read_french_table(filename, "Average Value Weighted Returns -- Annual"),
        "nfirms": read_french_table(filename, "Number of Firms in Portfolios"),
        "size": read_french_table(filename, "Average Firm Size"),
        "bm": read_french_table(filename, "Sum of BE / Sum of ME"),
    }


IP = (
    pd.read_csv(path("INDPRO.csv"), parse_dates=["observation_date"])
    .set_index("observation_date")["INDPRO"]
    .sort_index()
)
IND49 = load_industries(path("49_Industry_Portfolios.csv"))

ff3_file = first_existing("F-F_Research_Data_Factors.csv",
                          "F-F_Research_Data_Factors-1.csv")
FF3_M, FF3_A = read_factor_file(ff3_file)
FF5_M, _ = read_factor_file(path("F-F_Research_Data_5_Factors_2x3.csv"))

# All monthly factors in one table. SMB and HML differ between FF3 and FF5.
F = pd.DataFrame({
    "MKT": FF3_M["Mkt-RF"],
    "SMB3": FF3_M["SMB"],
    "HML3": FF3_M["HML"],
    "RF": FF3_M["RF"],
})
F = F.join(FF5_M[["SMB", "HML", "RMW", "CMA"]].rename(
    columns={"SMB": "SMB5", "HML": "HML5"}), how="left")
RF_A = FF3_A["RF"]

mom_file = first_existing("F-F_Momentum_Factor.csv")
if mom_file:
    mom_m, _ = read_factor_file(mom_file)
    F["MOM"] = mom_m.iloc[:, 0]
ltr_file = first_existing("F-F_LT_Reversal_Factor.csv")
if ltr_file:
    ltr_m, _ = read_factor_file(ltr_file)
    F["LTR"] = ltr_m.iloc[:, 0]

ALL_MODELS = {
    "CAPM": ["MKT"],
    "FF3": ["MKT", "SMB3", "HML3"],
    "Carhart4": ["MKT", "SMB3", "HML3", "MOM"],
    "FF5": ["MKT", "SMB5", "HML5", "RMW", "CMA"],
    "FF5M": ["MKT", "SMB5", "HML5", "RMW", "CMA", "MOM"],
}
MODELS = {k: v for k, v in ALL_MODELS.items() if all(
    c in F.columns for c in v)}
skipped = sorted(set(ALL_MODELS) - set(MODELS))
if skipped:
    print(f"Note: momentum factor file not found, skipping {skipped}.")

# ---- Output gap and regimes ----


@lru_cache(maxsize=None)
def output_gap(end_date):
    """Output gap: residual from fitting log IP on a quadratic trend (Eq. 1)."""
    series = IP.loc["1927-01-01":end_date]
    t = np.arange(len(series), dtype=float)
    log_ip = np.log(series.to_numpy())
    resid = log_ip - np.polyval(np.polyfit(t, log_ip, 2), t)
    resid = (resid - resid.mean()) / resid.std()
    return pd.Series(resid, index=series.index)


@lru_cache(maxsize=None)
def annual_regimes(year):
    """Regime for this year and all past years, using IP data through Nov of last year.
    Each year's regime is the sign of the previous November's gap."""
    gap = output_gap(f"{year - 1}-11-01")
    nov = gap[gap.index.month == 11]
    labels = pd.Series(nov.to_numpy() < 0, index=nov.index.year + 1)
    return bool(labels.loc[year]), labels.loc[FIRST_RETURN_YEAR:year - 1]


def same_regime_years(year):
    current, past = annual_regimes(year)
    return past.index[past.to_numpy() == current]


def add_months(yyyymm, k):
    total = (yyyymm // 100) * 12 + (yyyymm % 100 - 1) + k
    return (total // 12) * 100 + total % 12 + 1


@lru_cache(maxsize=None)
def monthly_regimes(month):
    """Monthly regimes for Table 1 Panel B. Each month uses the gap from two
    months earlier, the latest IP number available."""
    end = add_months(month, -2)
    gap = output_gap(f"{end // 100}-{end % 100:02d}-01")
    labels = pd.Series(
        gap.to_numpy() < 0,
        index=[add_months(d.year * 100 + d.month, 2) for d in gap.index],
    )
    return bool(labels.loc[month]), labels.loc[192801:add_months(month, -1)]


# ---- Regime Sharpe ratio and strategy ----

def eligible(ind, year, min_firms):
    """Industries with full data since 1927 and enough firms last December."""
    ok = ind["ret_a"].loc[1927:year - 1].notna().all()
    if min_firms:
        ok &= ind["nfirms"].loc[(year - 1) * 100 + 12] > min_firms
    return ok[ok].index


def regime_sharpe(ind, year, names, exclude_last=False):
    years = same_regime_years(year)
    if exclude_last:
        years = years[years != year - 1]
    excess = ind["ret_a"].loc[years, names].sub(RF_A.loc[years], axis=0) / 100
    mean, vol = excess.mean(), excess.std(ddof=0)   # ddof=0 matches Eq. 2
    return mean, vol, mean / vol


def basket_return(ind, year, names, weighting):
    months = [year * 100 + m for m in range(1, 13)]
    returns = ind["ret_m"].loc[months, names]
    if returns.isna().any().any():
        raise ValueError(f"Missing holding-period returns in {year}")
    if weighting == "equal":
        return returns.mean(axis=1)
    # Weight by last month's market cap (average size x number of firms).
    cap = (ind["size"] * ind["nfirms"]).shift(1).loc[months, names]
    weights = cap.div(cap.sum(axis=1), axis=0)
    return (returns * weights).sum(axis=1)


def strategy_year(year, ind=IND49, min_firms=MIN_FIRMS, weighting="equal",
                  exclude_last=False):
    names = eligible(ind, year, min_firms)
    _, _, sharpe = regime_sharpe(ind, year, names, exclude_last)
    sharpe = sharpe.sort_values(ascending=False, kind="mergesort")
    k = n_per_side(len(sharpe))
    long_names, short_names = list(sharpe.index[:k]), list(sharpe.index[-k:])

    high = basket_return(ind, year, long_names, weighting)
    low = basket_return(ind, year, short_names, weighting)
    rf = F["RF"].loc[high.index]
    returns = pd.DataFrame(
        {"Low": low - rf, "High": high - rf, "H-L": high - low})
    holdings = {
        "year": year,
        "negative_regime": annual_regimes(year)[0],
        "n_eligible": len(sharpe),
        "long": long_names,
        "short": short_names,
    }
    return returns, holdings


def run_strategy(years, **options):
    results = [strategy_year(y, **options) for y in years]
    returns = pd.concat([r for r, _ in results])
    holdings = pd.DataFrame([h for _, h in results]).set_index("year")
    return returns, holdings


# ---- Regression helpers ----

def hac_fit(y, X=None):
    X = np.ones((len(y), 1)) if X is None else sm.add_constant(X)
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": NW_LAGS})


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def alpha(returns, columns):
    """Annualized alpha, t-stat, and p-value. Returns NaN if factor data is missing."""
    factors = F.reindex(returns.index)[columns]
    if factors.isna().any().any():
        return np.nan, np.nan, np.nan
    fit = hac_fit(returns, factors)
    return 12 * fit.params.iloc[0], fit.tvalues.iloc[0], fit.pvalues.iloc[0]


def mean_return(returns):
    fit = hac_fit(returns)
    return 12 * fit.params.iloc[0], fit.tvalues.iloc[0], fit.pvalues.iloc[0]


def cell(estimate, t, p):
    if np.isnan(estimate):
        return "-", "-"
    return f"{estimate:.2f}{stars(p)}", f"({t:.2f})"


def performance_table(frame, portfolios=("Low", "High", "H-L"), models=None):
    """Excess return and alphas for each portfolio."""
    models = MODELS if models is None else models
    rows = {}
    for name in portfolios:
        series = frame[name]
        cells = [cell(*mean_return(series))]
        cells += [cell(*alpha(series, cols)) for cols in models.values()]
        rows[(name, "estimate")] = [c[0] for c in cells]
        rows[(name, "t-stat")] = [c[1] for c in cells]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=[
                                   "Exc. Ret."] + list(models))
    table.index = pd.MultiIndex.from_tuples(table.index)
    return table


# ---- Run strategy 1960-2025 ----

BASE_RETURNS, BASE_HOLDINGS = run_strategy(range(1960, EXT_END + 1))


def window(frame, start, end):
    return frame.loc[start * 100 + 1:end * 100 + 12]


baseline = window(BASE_RETURNS, BASE_START, BASE_END)

# ---- Summary stats ----

header("Summary stats")

realtime = pd.Series({y: annual_regimes(y)[0]
                     for y in range(BASE_START, EXT_END + 1)})
final_labels = annual_regimes(BASE_END + 1)[1]
regime_counts = pd.DataFrame({
    "Negative regime (below trend)": [
        int(final_labels.sum()), int(realtime.loc[BASE_START:BASE_END].sum()),
        int(realtime.loc[EXT_START:EXT_END].sum())],
    "Positive regime (above trend)": [
        int((~final_labels).sum()), int(
            (~realtime.loc[BASE_START:BASE_END]).sum()),
        int((~realtime.loc[EXT_START:EXT_END]).sum())],
}, index=["1928-2014 (labels from the 2014 fit)",
          f"{BASE_START}-{BASE_END} (real time)", f"{EXT_START}-{EXT_END} (real time)"])
print("\nPanel A: Regime years")
print(regime_counts.to_string())
save(regime_counts, "summary_A_regimes")


def describe_returns(frame):
    out = {}
    for name, r in frame.items():
        beta = hac_fit(r, F.loc[r.index, ["MKT"]]).params["MKT"]
        out[name] = {
            "Mean (ann. %)": 12 * r.mean(),
            "SD (ann. %)": np.sqrt(12) * r.std(),
            "Sharpe (ann.)": np.sqrt(12) * r.mean() / r.std(),
            "Skewness": stats.skew(r),
            "Excess kurtosis": stats.kurtosis(r),
            "Min (%)": r.min(),
            "Max (%)": r.max(),
            "Market beta": beta,
            "Months": len(r),
        }
    return pd.DataFrame(out).T


strategy_stats = describe_returns(
    baseline.assign(Market=F.loc[baseline.index, "MKT"])[["Low", "High", "H-L", "Market"]])
print(f"\nPanel B: Monthly strategy returns, {BASE_START}-{BASE_END} "
      "(Low/High/Market are excess of RF)")
print(strategy_stats.round(2).to_string())
save(strategy_stats, "summary_B_strategy_returns")

# ---- Table 1 ----

MONTH_INDEX = IND49["ret_m"].index


def ols_slopes(Y, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(Xc, Y, rcond=None)[0][1:]


def rolling_ff5_betas(excess_m, end_month, names):
    pos = MONTH_INDEX.get_loc(end_month)
    months = MONTH_INDEX[pos - 59:pos + 1]
    X = F.loc[months, ["MKT", "SMB5", "HML5", "RMW", "CMA"]].to_numpy() / 100
    if np.isnan(X).any():
        return pd.DataFrame(np.nan, index=names, columns=ROLL_COLS)
    b = ols_slopes(excess_m.loc[months, names].to_numpy(), X)
    return pd.DataFrame(b.T, index=names, columns=ROLL_COLS)


def regime_ff3_betas(excess_m, months, names):
    X = F.loc[months, ["MKT", "SMB3", "HML3"]].to_numpy() / 100
    b = ols_slopes(excess_m.loc[months, names].to_numpy(), X)
    return pd.DataFrame(b.T, index=names, columns=REGIME_COLS)


REGIME_COLS = ["Regime_b_MKT", "Regime_b_SMB", "Regime_b_HML"]
ROLL_COLS = ["Rolling_b_MKT", "Rolling_b_SMB",
             "Rolling_b_HML", "Rolling_b_RMW", "Rolling_b_CMA"]
EXCESS_M = IND49["ret_m"].sub(F["RF"].reindex(MONTH_INDEX), axis=0) / 100
RET_M = IND49["ret_m"] / 100


def bm_row(month):
    """Which year of BE/ME to use (French updates it each July)."""
    y, m = month // 100, month % 100
    return y if m >= 7 else y - 1


def annual_panel(year):
    names = eligible(IND49, year, 0)
    mean, vol, sr = regime_sharpe(IND49, year, names)
    prev, dec = year - 1, (year - 1) * 100 + 12
    regime_months = [
        y * 100 + m for y in same_regime_years(year) for m in range(1, 13)]
    frame = pd.DataFrame({
        "Ret": (IND49["ret_a"].loc[year, names] - RF_A.loc[year]) / 100,
        "Regime_Avg_Ret": mean, "Regime_Vol": vol, "Regime_SR": sr,
        "Log(Size)": np.log(IND49["size"].loc[dec, names]),
        "BM": IND49["bm"].loc[bm_row(year * 100 + 1), names],
        "Ret_212": (1 + RET_M.loc[prev * 100 + 1:prev * 100 + 11, names]).prod() - 1,
        "Vol_112": RET_M.loc[prev * 100 + 1:dec, names].std(),
        "Vol_124": RET_M.loc[(prev - 1) * 100 + 1:dec, names].std(),
        "diversified": IND49["nfirms"].loc[dec, names] > MIN_FIRMS,
        "negative_regime": annual_regimes(year)[0],
    })
    frame = frame.join(regime_ff3_betas(EXCESS_M, regime_months, names))
    frame = frame.join(rolling_ff5_betas(EXCESS_M, dec, names))
    return frame.assign(period=year)


def monthly_panel(month):
    year, prev_m = month // 100, add_months(month, -1)
    names = eligible(IND49, year, 0)
    current, past = monthly_regimes(month)
    months = past.index[past.to_numpy() == current]
    excess = EXCESS_M.loc[months, names]
    mean, vol = excess.mean(), excess.std(ddof=0)
    pos = MONTH_INDEX.get_loc(month)
    frame = pd.DataFrame({
        "Ret": EXCESS_M.loc[month, names],
        "Regime_Avg_Ret": mean, "Regime_Vol": vol, "Regime_SR": mean / vol,
        "Log(Size)": np.log(IND49["size"].loc[prev_m, names]),
        "BM": IND49["bm"].loc[bm_row(month), names],
        "Ret_212": (1 + RET_M.iloc[pos - 12:pos - 1][names]).prod() - 1,
        "Vol_112": RET_M.iloc[pos - 12:pos][names].std(),
        "Vol_124": RET_M.iloc[pos - 24:pos][names].std(),
        "diversified": IND49["nfirms"].loc[prev_m, names] > MIN_FIRMS,
        "negative_regime": current,
    })
    frame = frame.join(regime_ff3_betas(EXCESS_M, list(months), names))
    frame = frame.join(rolling_ff5_betas(EXCESS_M, prev_m, names))
    return frame.assign(period=month)


SPECS = [
    ["Regime_Avg_Ret", "Regime_Vol"],
    ["Regime_SR"],
    ["Regime_SR", "Log(Size)", "BM", "Ret_212", "Vol_112"],
    ["Regime_SR", "Log(Size)", "BM", "Ret_212", "Vol_124"],
    ["Regime_SR"] + REGIME_COLS,
    ["Regime_SR"] + ROLL_COLS,
]
VARIABLE_ORDER = ["Regime_Avg_Ret", "Regime_Vol", "Regime_SR", "Log(Size)", "BM",
                  "Ret_212", "Vol_112", "Vol_124"] + REGIME_COLS + ROLL_COLS


def fama_macbeth(panel, columns):
    slopes, n_obs = [], 0
    for _, group in panel.groupby("period"):
        data = group[["Ret"] + columns].dropna()
        if len(data) <= len(columns) + 1:
            continue
        fit = sm.OLS(data["Ret"], sm.add_constant(data[columns])).fit()
        slopes.append(fit.params[columns])
        n_obs += len(data)
    slopes = pd.DataFrame(slopes)
    T = len(slopes)
    mean = slopes.mean()
    t = mean / (slopes.std(ddof=1) / np.sqrt(T))
    p = pd.Series(2 * stats.t.sf(t.abs(), df=T - 1), index=t.index)
    return mean, t, p, n_obs, T


def fm_table(panel):
    rows = [(v, s) for v in VARIABLE_ORDER for s in ("coef", "t-stat")]
    rows += [("Observations", ""), ("Periods", "")]
    columns = {}
    number = 1
    for sample in ("WD", "All"):
        data = panel[panel["diversified"]] if sample == "WD" else panel
        for spec in SPECS:
            mean, t, p, n_obs, T = fama_macbeth(data, spec)
            entries = {}
            for v in spec:
                entries[(v, "coef")] = f"{mean[v]:.3f}{stars(p[v])}"
                entries[(v, "t-stat")] = f"({t[v]:.2f})"
            entries[("Observations", "")] = n_obs
            entries[("Periods", "")] = T
            columns[f"({number}) {sample}"] = entries
            number += 1
    out = pd.DataFrame(columns).reindex(
        pd.MultiIndex.from_tuples(rows)).fillna("")
    return out


header("Table 1: Fama-MacBeth regressions")
print("WD = more than 30 firms, All = all industries")

panel_a = pd.concat([annual_panel(y) for y in range(BASE_START, BASE_END + 1)])
table1a = fm_table(panel_a)
print("\nPanel A: Annual frequency")
print(table1a.to_string())
save(table1a, "table1_panelA_annual")

# Effect of a one-SD change in Regime_SR (paper footnote 7).
b_sr = fama_macbeth(panel_a[panel_a["diversified"]], [
                    "Regime_SR"])[0]["Regime_SR"]
xsd = (panel_a[panel_a["diversified"]].groupby("period")
       .agg(sd=("Regime_SR", "std"), neg=("negative_regime", "first")))
sd_neg, sd_pos = xsd.loc[xsd["neg"], "sd"].mean(
), xsd.loc[~xsd["neg"], "sd"].mean()
print(f"\nOne-SD increase in Regime_SR -> {100 * b_sr * sd_neg:.2f}% (negative regime, "
      f"SD {sd_neg:.2f}) and {100 * b_sr * sd_pos:.2f}% (positive regime, SD {sd_pos:.2f}) "
      "higher annual expected return. Paper: 2.32% and 1.66%.")

months_1b = [
    y * 100 + m for y in range(BASE_START, BASE_END + 1) for m in range(1, 13)]
panel_b = pd.concat([monthly_panel(m) for m in months_1b])
table1b = fm_table(panel_b)
print("\nPanel B: Monthly frequency")
print(table1b.to_string())
save(table1b, "table1_panelB_monthly")

characteristics = panel_a.loc[panel_a["diversified"], ["Ret"] + VARIABLE_ORDER].describe(
    percentiles=[0.25, 0.5, 0.75]).T
print("\nSummary statistics, Panel C: Industry characteristics in the annual FM sample (WD)")
print(characteristics.round(3).to_string())
save(characteristics, "summary_C_characteristics")

# ---- Table 2 and Figure 1 ----

header("Table 2: Strategy performance")
table2 = performance_table(baseline)
print(table2.to_string())
save(table2, "table2_performance")
print("\nPaper (H-L): Exc. Ret. 8.45, CAPM 8.86, FF3 11.91, Carhart4 9.95, FF5 14.02, FF5M 12.58")

rf = F.loc[baseline.index, "RF"]
values = pd.DataFrame({
    "Long": (1 + (baseline["High"] + rf) / 100).cumprod(),
    "Short": (1 + (baseline["Low"] + rf) / 100).cumprod(),
    "Market": (1 + (F.loc[baseline.index, "MKT"] + rf) / 100).cumprod(),
    "Risk-free": (1 + rf / 100).cumprod(),
})
print("\nValue of $1 invested at the end of 1984, by end of 2014:")
print(values.iloc[-1].round(1).to_string())
print("Paper: Long $68.7, Market $24.6")

dates = pd.to_datetime(values.index.astype(str), format="%Y%m")
fig, ax = plt.subplots(figsize=(10, 5))
for name, style in zip(values.columns, ["-", "--", "-.", ":"]):
    ax.plot(dates, np.log(values[name]), style, label=name)
ax.set_title(f"Figure 1: Log value of $1 invested, {BASE_START}-{BASE_END}")
ax.set_ylabel("Log portfolio value")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "figure1_portfolio_values.png"), dpi=200)
plt.close(fig)

# Turnover and which industries get picked.
base_holdings = BASE_HOLDINGS.loc[BASE_START:BASE_END]


def turnover(lists):
    replaced = [len(set(cur) - set(prev)) / len(cur)
                for prev, cur in zip(lists[:-1], lists[1:])]
    return np.mean(replaced)


print(f"\nAverage annual industry turnover: long {100 * turnover(list(base_holdings['long'])):.1f}%, "
      f"short {100 * turnover(list(base_holdings['short'])):.1f}%. Paper: 20.0% and 22.2%.")

frequency = []
for side in ("long", "short"):
    for neg, group in base_holdings.groupby("negative_regime"):
        counts = pd.Series([n for names in group[side]
                           for n in names]).value_counts()
        for industry, count in counts.items():
            frequency.append({"side": side,
                              "regime": "negative" if neg else "positive",
                              "industry": industry, "years_held": count,
                              "regime_years": len(group)})
frequency = pd.DataFrame(frequency).sort_values(["side", "regime", "years_held"],
                                                ascending=[True, True, False])
print("\nMost frequently held industries by regime (top 4 per side/regime):")
print(frequency.groupby(["side", "regime"]).head(4).to_string(index=False))
save(frequency, "appendix_holdings_frequency")
save(base_holdings.assign(long=base_holdings["long"].str.join(", "),
                          short=base_holdings["short"].str.join(", ")),
     "appendix_holdings_by_year")

# ---- Table 3 ----

header("Table 3: Different sample periods")
table3 = {}
for end, label in ((BASE_END, "Panel A: Full sample"), (2005, "Panel B: Pre-crisis")):
    for start in range(1960, BASE_START + 1, 5):
        t = performance_table(
            window(BASE_RETURNS, start, end), portfolios=("H-L",))
        t.index = pd.MultiIndex.from_tuples(
            [(label, f"{start}-{end}", s) for _, s in t.index])
        table3[(label, start)] = t
table3 = pd.concat(table3.values())
print(table3.to_string())
save(table3, "table3_windows")

# ---- Table 4 ----

header("Table 4: Robustness checks")
years = range(BASE_START, BASE_END + 1)
panels = {
    "A: Value weighted": run_strategy(years, weighting="value")[0],
    "B: Excluding most recent year for sorting": run_strategy(years, exclude_last=True)[0],
    "D: Include all industry portfolios": run_strategy(years, min_firms=0)[0],
}
ind30_file = first_existing("30_Industry_Portfolios.csv")
if ind30_file:
    panels["E: 30 industry portfolios"] = run_strategy(
        years, ind=load_industries(ind30_file))[0]
else:
    print("Note: 30_Industry_Portfolios.csv not found, skipping Panel E.")

table4 = []
for name, frame in panels.items():
    t = performance_table(frame, portfolios=("H-L",))
    t.index = pd.MultiIndex.from_tuples([(name, s) for _, s in t.index])
    table4.append(t)

# Panel C: factor loadings can differ by regime (Eq. 5).
negative = pd.Series(
    [annual_regimes(m // 100)[0] for m in baseline.index], index=baseline.index)
rows_c = [cell(*mean_return(baseline["H-L"]))]
for cols in MODELS.values():
    X = pd.concat({f"{c}_pos": F.loc[baseline.index, c] * (~negative) for c in cols} |
                  {f"{c}_neg": F.loc[baseline.index, c] * negative for c in cols}, axis=1)
    X = X.astype(float)
    if X.isna().any().any():
        rows_c.append(("-", "-"))
        continue
    fit = hac_fit(baseline["H-L"], X)
    rows_c.append(
        cell(12 * fit.params["const"], fit.tvalues["const"], fit.pvalues["const"]))
table4.insert(2, pd.DataFrame(
    [[c[0] for c in rows_c], [c[1] for c in rows_c]],
    index=pd.MultiIndex.from_tuples([("C: Time-varying factor loadings", "estimate"),
                                     ("C: Time-varying factor loadings", "t-stat")]),
    columns=["Exc. Ret."] + list(MODELS)))
table4 = pd.concat(table4)
print(table4.to_string())
save(table4, "table4_robustness")

# ---- Table 5 ----


def industry_momentum(ind, J=6, K=6, fraction=0.15):
    """Industry momentum (Moskowitz and Grinblatt 1999): buy the top 15% of industries
    by past 6-month return, short the bottom 15%, hold for 6 months."""
    r = ind["ret_m"] / 100
    past = np.log1p(r).rolling(J, min_periods=J).sum()
    legs = {}
    for f in r.index[J - 1:]:
        score = past.loc[f].dropna()
        k = max(1, int(round(len(score) * fraction)))
        ranked = score.sort_values(ascending=False)
        legs[f] = (list(ranked.index[:k]), list(ranked.index[-k:]))
    # Average the spread across the portfolios formed in each of the last K months.
    spreads = pd.DataFrame(index=r.index, columns=range(1, K + 1), dtype=float)
    positions = {m: i for i, m in enumerate(r.index)}
    for f, (winners, losers) in legs.items():
        i = positions[f]
        for h in range(1, K + 1):
            if i + h < len(r.index):
                m = r.index[i + h]
                spreads.loc[m, h] = r.loc[m, winners].mean() - \
                    r.loc[m, losers].mean()
    return 100 * spreads.mean(axis=1, skipna=False)


F["IM"] = industry_momentum(IND49)

header("Table 5: Other anomalies")
im_mean = mean_return(F.loc[baseline.index, "IM"])
print(f"Constructed industry momentum (IM) mean: {im_mean[0]:.2f}% (t = {im_mean[1]:.2f}). "
      "Paper: 10.36% (t = 2.42)")
anomalies = ["IM"] + (["LTR"] if "LTR" in F.columns else [])
if "LTR" not in F.columns:
    print("Note: F-F_LT_Reversal_Factor.csv not found, skipping LTR.")
table5 = {}
for base_name, base_cols in (("Panel A: MKT +", ["MKT"]), ("Panel B: FF3 +", ["MKT", "SMB3", "HML3"])):
    row = {"none": cell(*alpha(baseline["H-L"], base_cols))}
    for a in anomalies:
        row[a] = cell(*alpha(baseline["H-L"], base_cols + [a]))
    table5[(base_name, "estimate")] = {k: v[0] for k, v in row.items()}
    table5[(base_name, "t-stat")] = {k: v[1] for k, v in row.items()}
table5 = pd.DataFrame.from_dict(table5, orient="index")
print(table5.to_string())
print("Paper Panel A: none 8.86, IM 7.26, LTR 9.92. Panel B: none 11.91, IM 10.40, LTR 12.02")
save(table5, "table5_anomalies")

# ---- Table 8 ----


def first_half_years(end_year):
    """Mark each year as first or second half of its regime.
    For odd lengths, the middle year counts as first half."""
    years = list(range(1929, end_year + 1))
    labels = [annual_regimes(y)[0] for y in years]
    first, i = {}, 0
    while i < len(years):
        j = i
        while j + 1 < len(years) and labels[j + 1] == labels[i]:
            j += 1
        length = j - i + 1
        for k in range(length):
            first[years[i + k]] = k < math.ceil(length / 2)
        i = j + 1
    return pd.Series(first)


header("Table 8: First vs second half of regime")
halves = first_half_years(BASE_END)
in_first = baseline.index.map(lambda m: halves[m // 100]).to_numpy(dtype=bool)
table8 = pd.concat([
    performance_table(baseline[in_first], portfolios=("H-L",)).rename(
        index={"H-L": "First half"}, level=0),
    performance_table(baseline[~in_first], portfolios=("H-L",)).rename(
        index={"H-L": "Second half"}, level=0),
])
print(table8.to_string())
print("Paper: first half Exc. Ret. 10.66, FF5 17.46; second half 6.24, FF5 6.54")
save(table8, "table8_regime_halves")

# ---- Extension: 2015-2025 ----

header("Extension: 2015-2025")
extension = window(BASE_RETURNS, EXT_START, EXT_END)
if len(extension) != 12 * (EXT_END - EXT_START + 1):
    raise ValueError("Incomplete extension sample.")

print("Real-time regime by year (True = below trend):")
print(realtime.loc[EXT_START:EXT_END].to_string())

table_ext = performance_table(extension)
print("\n" + table_ext.to_string())
save(table_ext, "extension_performance")

# Test if the FF5 alpha changed after 2014. The post_2014 coefficient is the change.
pooled = pd.concat([baseline, extension])
post = pd.Series((pooled.index >= EXT_START * 100 +
                 1).astype(float), index=pooled.index)
ff5_cols = MODELS["FF5"]
X = F.loc[pooled.index, ff5_cols].copy()
X["post_2014"] = post
for c in ff5_cols:
    X[f"{c}_post"] = X[c] * post
change = hac_fit(pooled["H-L"], X)
lo, hi = 12 * change.conf_int().loc["post_2014"]
print(f"\nChange in annualized FF5 alpha after 2014: {12 * change.params['post_2014']:.2f} pp "
      f"(95% CI [{lo:.2f}, {hi:.2f}], p = {change.pvalues['post_2014']:.4g}, "
      f"{int(change.nobs)} months)")

# Long-short return by year.
year = extension.index // 100
annual_hl = 100 * ((1 + extension["H-L"] / 100).groupby(year).prod() - 1)
print("\nCompounded long-short return by year (%):")
print(annual_hl.round(2).to_string())
print(f"Worst year: {annual_hl.idxmin()} ({annual_hl.min():.2f}%); "
      f"negative years: {(annual_hl < 0).sum()} of {len(annual_hl)}")
save(annual_hl.to_frame("H-L compounded (%)"), "extension_annual_returns")

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(annual_hl.index.astype(str), annual_hl,
       color=["#b94b4b" if v < 0 else "#327a68" for v in annual_hl])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title(
    f"Sector rotation long-short return by year, {EXT_START}-{EXT_END}")
ax.set_ylabel("Compounded annual return (%)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "extension_annual_returns.png"), dpi=200)
plt.close(fig)

# Check that 2023 alone isn't driving the result.
without_2023 = extension[extension.index // 100 != 2023]
m, t, p = mean_return(without_2023["H-L"])
a, ta, pa = alpha(without_2023["H-L"], ff5_cols)
print(f"\nExcluding 2023 ({len(without_2023)} months): mean {m:.2f}% (t = {t:.2f}, p = {p:.4f}); "
      f"FF5 alpha {a:.2f}% (t = {ta:.2f}, p = {pa:.4f})")

print(f"\nAll tables and figures saved to ./{OUT_DIR}/")
