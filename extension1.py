import numpy as np
import pandas as pd

indpro = pd.read_csv("INDPRO.csv", parse_dates=["observation_date"])
history = indpro.loc[
    indpro["observation_date"].between("1927-01-01", "1984-11-01")
].sort_values("observation_date")

t = np.arange(len(history))
log_production = np.log(history["INDPRO"].to_numpy())
trend = np.polyfit(t, log_production, deg=2)

actual = history["INDPRO"].iloc[-1]
fitted = np.exp(np.polyval(trend, t[-1]))

print(f"Months used: {len(history)}")
print(f"November 1984 actual: {actual:.2f}")
print(f"November 1984 trend:  {fitted:.2f}")
print("1985 regime:", "Above trend" if actual > fitted else "Below trend")

# ____________________________________________________

history = history.copy()
history["log_gap"] = log_production - np.polyval(trend, t)

novembers = history.loc[history["observation_date"].dt.month == 11].copy()
novembers["return_year"] = novembers["observation_date"].dt.year + 1

matching_years = novembers.loc[
    novembers["return_year"].between(1928, 1984)
    & (novembers["log_gap"] < 0),
    "return_year",
].tolist()

print("Past below-trend years:", matching_years)
print("Number of matching years:", len(matching_years))

#_____________________________________________________

import csv

def read_french_table(filename, heading):
    with open(filename, newline="", encoding="utf-8-sig") as file:
        lines = iter(file)
        for line in lines:
            if line.strip() == heading:
                break
        else:
            raise ValueError(f"Table not found: {heading}")

        header = next(line for line in lines if line.strip())
        rows = [header]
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

industry_file = "49_Industry_Portfolios.csv"

annual_returns = read_french_table(
    industry_file, "Average Value Weighted Returns -- Annual"
)
annual_rf = read_french_table(
    "F-F_Research_Data_Factors.csv", "Annual Factors: January-December"
)["RF"]
firm_counts = read_french_table(
    industry_file, "Number of Firms in Portfolios"
)

complete_history = annual_returns.loc[1927:1984].notna().all()
eligible = complete_history & (firm_counts.loc[198412] > 30)

excess_returns = annual_returns.loc[matching_years, eligible].sub(
    annual_rf.loc[matching_years], axis=0
)

sharpe_1985 = (
    excess_returns.mean() / excess_returns.std(ddof=0)
).sort_values(ascending=False)

print("\nEligible industries:", len(sharpe_1985))
print("\nHighest Sharpe ratios:")
print(sharpe_1985.head())
print("\nLowest Sharpe ratios:")
print(sharpe_1985.tail())

# ____________________________________________________

monthly_returns = read_french_table(
    industry_file, "Average Value Weighted Returns -- Monthly"
)

n_per_side = int(np.floor(len(sharpe_1985) * 0.10 + 0.5))
long_industries = sharpe_1985.head(n_per_side).index.tolist()
short_industries = sharpe_1985.tail(n_per_side).index.tolist()

returns_1985 = monthly_returns.loc[198501:198512]

portfolio_1985 = pd.DataFrame({
    "Long basket (%)": returns_1985[long_industries].mean(axis=1),
    "Short basket (%)": returns_1985[short_industries].mean(axis=1),
})
portfolio_1985["Long minus short (%)"] = (
    portfolio_1985["Long basket (%)"] - portfolio_1985["Short basket (%)"]
)

print("\nLong industries:", long_industries)
print("Short industries:", short_industries)
print(portfolio_1985.round(4).to_string())

#____________________________________________________________________________

def backtest_year(year):
    previous_year = year - 1

    production = indpro.loc[
        indpro["observation_date"].between(
            "1927-01-01", f"{previous_year}-11-01"
        )
    ].sort_values("observation_date").copy()

    months = np.arange(len(production))
    log_output = np.log(production["INDPRO"].to_numpy())
    trend = np.polyfit(months, log_output, deg=2)
    production["gap"] = log_output - np.polyval(trend, months)

    november = production.loc[
        production["observation_date"].dt.month == 11
    ].copy()
    november["return_year"] = november["observation_date"].dt.year + 1
    below_trend = november["gap"].iloc[-1] < 0

    matching_years = november.loc[
        november["return_year"].between(1928, previous_year)
        & (november["gap"].lt(0) == below_trend),
        "return_year",
    ].tolist()

    complete_history = annual_returns.loc[1927:previous_year].notna().all()
    eligible = complete_history & (firm_counts.loc[previous_year * 100 + 12] > 30)

    excess_returns = annual_returns.loc[matching_years, eligible].sub(
        annual_rf.loc[matching_years], axis=0
    )
    sharpe = (
        excess_returns.mean() / excess_returns.std(ddof=0)
    ).sort_values(ascending=False)

    n_per_side = int(np.floor(len(sharpe) * 0.10 + 0.5))
    long_names = sharpe.head(n_per_side).index.tolist()
    short_names = sharpe.tail(n_per_side).index.tolist()

    month_ids = [year * 100 + month for month in range(1, 13)]
    realized = monthly_returns.loc[month_ids, long_names + short_names]
    if realized.isna().any().any():
        raise ValueError(f"Missing holding-period returns for {year}")

    long_return = realized[long_names].mean(axis=1)
    short_return = realized[short_names].mean(axis=1)

    return pd.DataFrame({
        "Long basket (%)": long_return,
        "Short basket (%)": short_return,
        "Long minus short (%)": long_return - short_return,
    })


backtest = pd.concat([backtest_year(year) for year in range(1985, 2015)])
spread = backtest["Long minus short (%)"]

print("\nMonths in backtest:", len(backtest))
print(f"January 1985 spread: {spread.loc[198501]:.4f}%")
print(f"Annualized average spread: {12 * spread.mean():.2f}%")

#___________________________________

import re
from io import StringIO

import statsmodels.api as sm

with open("F-F_Research_Data_5_Factors_2x3.csv", encoding="utf-8-sig") as file:
    monthly_section = file.read().split("Annual Factors:", 1)[0]

monthly_lines = [
    line for line in monthly_section.splitlines()
    if line.lstrip().startswith(",Mkt-RF")
    or re.match(r"^\s*\d{6},", line)
]

ff5 = pd.read_csv(StringIO("\n".join(monthly_lines)), index_col=0)
ff5.columns = ff5.columns.str.strip()
ff5.index = ff5.index.astype(int)
ff5 = ff5.apply(pd.to_numeric, errors="raise").astype(float)

factor_columns = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
regression_data = backtest.join(ff5[factor_columns], how="left")

if len(regression_data) != 360 or regression_data[factor_columns].isna().any().any():
    raise ValueError("Expected five-factor data for all 360 backtest months.")

y = regression_data["Long minus short (%)"]
X = sm.add_constant(regression_data[factor_columns])

model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
annual_alpha = 12 * model.params["const"]

print(f"\nMonths in regression: {int(model.nobs)}")
print(f"Annualized average spread: {12 * y.mean():.2f}%")
print(f"Annualized five-factor alpha: {annual_alpha:.2f}%")
print(f"Alpha t-statistic: {model.tvalues['const']:.2f}")
print(f"Alpha p-value: {model.pvalues['const']:.4f}")
#__________________________________________________________________
# 2015 to 2025 --> Paper Extension

extension = pd.concat([backtest_year(year) for year in range(2015, 2026)])
extension_data = extension.join(ff5[factor_columns], how="left")

if len(extension_data) != 132 or extension_data.isna().any().any():
    raise ValueError("Expected 132 complete months for 2015–2025.")

y_extension = extension_data["Long minus short (%)"]
X_extension = sm.add_constant(extension_data[factor_columns])

extension_model = sm.OLS(y_extension, X_extension).fit(
    cov_type="HAC", cov_kwds={"maxlags": 6}
)

print("\n2015–2025 extension")
print(f"Months: {int(extension_model.nobs)}")
print(f"Annualized average spread: {12 * y_extension.mean():.2f}%")
print(f"Annualized five-factor alpha: {12 * extension_model.params['const']:.2f}%")
print(f"Alpha p-value: {extension_model.pvalues['const']:.4g}")


import matplotlib.pyplot as plt

monthly_spread = extension_data["Long minus short (%)"]

year = monthly_spread.index // 100
annual_spread = monthly_spread.groupby(year).sum()

print("\nLong–short spread by year (percentage points):")
print(annual_spread.round(2).to_string())
print(f"\nWorst year: {annual_spread.idxmin()} ({annual_spread.min():.2f} pp)")
print(f"Negative years: {(annual_spread < 0).sum()} of {len(annual_spread)}")

colors = ["#b94b4b" if value < 0 else "#327a68" for value in annual_spread]

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(annual_spread.index.astype(str), annual_spread, color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Sector Rotation Performance by Year, 2015–2025")
ax.set_ylabel("Sum of monthly long–short spreads (pp)")
fig.tight_layout()
fig.savefig("annual_spread_2015_2025.png", dpi=200)
#
pooled = pd.concat([regression_data, extension_data]).sort_index()
post_2014 = pd.Series(
    (pooled.index >= 201501).astype(float), index=pooled.index
)

X_pooled = pooled[factor_columns].copy()
X_pooled["post_2014"] = post_2014

for factor in factor_columns:
    X_pooled[f"{factor}_post"] = pooled[factor] * post_2014

change_model = sm.OLS(
    pooled["Long minus short (%)"],
    sm.add_constant(X_pooled),
).fit(cov_type="HAC", cov_kwds={"maxlags": 6})

alpha_change = 12 * change_model.params["post_2014"]
ci_low, ci_high = 12 * change_model.conf_int().loc["post_2014"]

print(f"\nMonths in comparison: {int(change_model.nobs)}")
print(f"Annualized alpha change: {alpha_change:.2f} pp")
print(f"95% confidence interval: [{ci_low:.2f}, {ci_high:.2f}] pp")
print(f"P-value for alpha change: {change_model.pvalues['post_2014']:.4g}")
#
plt.show()

#Ignoring 2023:

without_2023 = extension_data.loc[extension_data.index // 100 != 2023]

y_check = without_2023["Long minus short (%)"]
X_check = sm.add_constant(without_2023[factor_columns])
check_model = sm.OLS(y_check, X_check).fit()

print("\n2015–2025 excluding 2023")
print(f"Months: {len(without_2023)}")
print(f"Annualized average spread: {12 * y_check.mean():.2f}%")
print(f"Annualized five-factor alpha: {12 * check_model.params['const']:.2f}%")