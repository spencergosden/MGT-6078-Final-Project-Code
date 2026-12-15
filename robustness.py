"""Run the project's robustness checks and write a three-slide summary.

Run with a Python environment that has numpy, pandas, scipy, statsmodels,
and matplotlib. The main project and three extensions run in a temporary
directory using CSV inputs from this folder or its parent.
"""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import S_hac_simple


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "robustness_results"
BASE = ("1985-01", "2014-12")
POST = ("2015-01", "2025-12")
FULL = (BASE[0], POST[1])
BASE_LABEL = "1985–2014"
POST_LABEL = "2015–2025"
EX_2023 = "2015–2025 ex 2023"
ORIGINAL = "Quadratic"
IP_NEWS = "IP growth surprise"
RATE_NEWS = "10y yield surprise"
PERIOD_COLORS = {BASE_LABEL: "#295575", POST_LABEL: "#a44832", EX_2023: "#6d5794"}
SPLITS = {
    "1980 cutoff": (
        ("1964–1979", ("1964-01", "1979-12")),
        ("1980–2014", ("1980-01", "2014-12")),
    ),
    "GFC": (
        ("1985–2007", ("1985-01", "2007-12")),
        ("2010–2014", ("2010-01", "2014-12")),
    ),
    "2015 cutoff": ((BASE_LABEL, BASE), (POST_LABEL, POST)),
    "COVID": (
        ("2015–2019", ("2015-01", "2019-12")),
        ("2020–2025", ("2020-01", "2025-12")),
    ),
}


def run_rebalance_extension():
    script = ROOT / "extension3.py"
    if script.is_file():
        return runpy.run_path(str(script))

    notebook = ROOT / "extension3.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    namespace = {"__name__": "__main__", "__file__": str(notebook)}
    for index, cell in enumerate(cells, start=1):
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            exec(compile(source, f"{notebook}:cell {index}", "exec"), namespace)
    return namespace


def upstream_results():
    """Run the project and extensions with the same input files."""
    data_files = {file.name: file for folder in (ROOT.parent, ROOT)
                  for file in folder.glob("*.csv")}
    alternate_ff3 = "F-F_Research_Data_Factors-1.csv"
    if alternate_ff3 in data_files:
        data_files.setdefault("F-F_Research_Data_Factors.csv", data_files[alternate_ff3])
    required = ("INDPRO.csv", "49_Industry_Portfolios.csv",
                "F-F_Research_Data_Factors.csv", "F-F_Research_Data_5_Factors_2x3.csv",
                "GS10.csv")
    missing = [name for name in required if name not in data_files]
    if missing:
        raise FileNotFoundError(f"Missing CSV inputs in {ROOT} and its parent: {', '.join(missing)}")

    with TemporaryDirectory(prefix="mgt6078-robustness-") as workspace:
        for name, file in data_files.items():
            (Path(workspace) / name).symlink_to(file)
        original_dir = Path.cwd()
        log = io.StringIO()
        try:
            os.chdir(workspace)
            with redirect_stdout(log):
                base = runpy.run_path(str(ROOT / "6078Project_full.py"))
                out_of_sample = runpy.run_path(str(ROOT / "extension1.py"))
                regimes = runpy.run_path(str(ROOT / "extension2.py"))
                with plt.rc_context():
                    rebalancing = run_rebalance_extension()
        finally:
            os.chdir(original_dir)
            plt.close("all")
    skips = [line for line in log.getvalue().splitlines() if line.startswith("Skipping ")]
    skips.extend(
        f"{measure} unavailable from local inputs."
        for measure in ("CFNAI", "Yield curve")
        if measure not in regimes["MEASURES"]
    )
    return base, out_of_sample, regimes, rebalancing, skips


def strategy_returns(base, out_of_sample, regimes):
    column = "Long minus short (%)"
    original = monthly(pd.concat([out_of_sample["backtest"][column],
                                  out_of_sample["extension"][column]]))
    baseline = monthly(base["BASE_RETURNS"]["H-L"])
    gaps = []
    for name, comparison in (
        ("6078Project_full.py", sample(baseline, FULL)),
        ("extension2.py", monthly(regimes["results"][ORIGINAL]["H-L"])),
    ):
        if not original.index.equals(comparison.index):
            raise ValueError(f"extension1.py and {name} cover different quadratic strategy months.")
        gap = (original - comparison).abs().max()
        if not np.allclose(original, comparison):
            raise ValueError(f"extension1.py and {name} differ by up to {gap:.3g} pp.")
        gaps.append(gap)

    # Extension 1 covers 1985 onward. Use the main project's earlier history for the 1980 split.
    strategies = {ORIGINAL: pd.concat([baseline.loc[baseline.index < original.index[0]], original])}
    strategies.update({
        name: monthly(frame["H-L"])
        for name, frame in regimes["results"].items() if name != ORIGINAL
    })
    return strategies, max(gaps)


def monthly(data):
    result = data.copy()
    result.index = pd.to_datetime(result.index.astype(str), format="%Y%m").to_period("M")
    return result


def quarterly(data):
    """Sum fixed-notional payoffs within complete, nonoverlapping calendar quarters."""
    groups = data.groupby(data.index.asfreq("Q"))
    return groups.sum(min_count=3)


def sample(data, dates, omitted_years=()):
    frame = data.loc[dates[0]:dates[1]]
    return frame.loc[~frame.index.year.isin(omitted_years)]


def estimate(returns, factors, lags):
    """OLS with Bartlett HAC using actual calendar lags across excluded dates."""
    data = pd.concat([returns.rename("return"), factors], axis=1).dropna()
    x = sm.add_constant(data[factors.columns], has_constant="add")
    if len(data) <= x.shape[1] or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError(f"Insufficient observations or rank for {list(factors.columns)}")
    fit = sm.OLS(data["return"], x).fit()
    scores = x.mul(fit.resid, axis=0)
    calendar = pd.period_range(scores.index[0], scores.index[-1], freq=scores.index.freq)
    meat = S_hac_simple(scores.reindex(calendar, fill_value=0).to_numpy(), nlags=lags)
    bread = fit.normalized_cov_params.to_numpy()
    se = np.sqrt(np.diag(bread @ meat @ bread))
    return pd.DataFrame({
        "coef": fit.params,
        "se": se,
        "p": 2 * norm.sf(np.abs(fit.params / se)),
        "n": len(data),
    }), fit.rsquared


def statistic(fit, term, scale=1):
    row = fit.loc[term]
    return {
        "estimate": scale * row["coef"],
        "ci_low": scale * (row["coef"] - 1.96 * row["se"]),
        "ci_high": scale * (row["coef"] + 1.96 * row["se"]),
        "p_value": row["p"],
        "n_obs": int(row["n"]),
    }


def alpha(data, columns, periods_per_year=12, lags=6):
    fit, _ = estimate(data["H-L"], data[columns], lags)
    return statistic(fit, "const", periods_per_year)


def split_results(strategies, factors, ff5, lags):
    rows = []
    for name, returns in strategies.items():
        data = returns.to_frame("H-L").join(factors[ff5])
        for event, ((before, before_dates), (after, after_dates)) in SPLITS.items():
            if name != ORIGINAL and event == "1980 cutoff":
                continue
            halves = [sample(data, dates) for dates in (before_dates, after_dates)]
            for label, half in zip((before, after), halves):
                rows.append({
                    "strategy": name, "split": event, "period": label,
                    **alpha(half, ff5, lags=lags),
                })
            pooled = pd.concat(halves)
            post = pooled.index >= pd.Period(after_dates[0], freq="M")
            design = pooled[ff5].assign(post=post.astype(float))
            # Allow factor exposures in addition to the intercept to change after the split.
            design = design.join(pooled[ff5].mul(post, axis=0).add_suffix("_post"))
            fit, _ = estimate(pooled["H-L"], design, lags)
            rows.append({
                "strategy": name, "split": event, "period": "Change",
                **statistic(fit, "post", 12),
            })
    return pd.DataFrame(rows)


def model_results(strategies, factors, models, lags):
    rows = []
    samples = (
        (BASE_LABEL, BASE, ()), (POST_LABEL, POST, ()), (EX_2023, POST, (2023,)),
    )
    for name, returns in strategies.items():
        data = returns.to_frame("H-L").join(factors)
        for label, dates, omitted in samples:
            window = sample(data, dates, omitted)
            for frequency, observations, annualize, hac_lags in (
                ("Monthly", window, 12, lags),
                ("Quarterly", quarterly(window), 4, max(1, lags // 3)),
            ):
                for model, cols in models.items():
                    rows.append({
                        "strategy": name, "period": label, "frequency": frequency,
                        "model": model, **alpha(observations, cols, annualize, hac_lags),
                    })
        # Drop every extension year in turn to benchmark the choice to drop 2023.
        for year in range(2015, 2026):
            if year == 2023:
                continue
            rows.append({
                "strategy": name, "period": f"2015–2025 ex {year}",
                "frequency": "Monthly", "model": "FF5",
                **alpha(sample(data, POST, (year,)), models["FF5"], lags=lags),
            })
    return pd.DataFrame(rows)


def predictive_results(base):
    """Check the base project's controlled Table 1 slope in the extended sample."""
    start, end = base["EXT_START"], base["EXT_END"]
    samples = [
        ("Annual", BASE_LABEL, base["panel_a"]),
        ("Monthly", BASE_LABEL, base["panel_b"]),
        ("Annual", POST_LABEL, pd.concat([base["annual_panel"](y) for y in range(start, end + 1)])),
        ("Monthly", POST_LABEL, pd.concat([
            base["monthly_panel"](y * 100 + m)
            for y in range(start, end + 1) for m in range(1, 13)
        ])),
    ]
    rows = []
    for frequency, label, panel in samples:
        mean, t, p, n, periods = base["fama_macbeth"](
            panel.loc[panel["diversified"]], ["Regime_SR"] + base["ROLL_COLS"]
        )
        rows.append({
            "frequency": frequency, "period": label,
            "estimate": 100 * mean["Regime_SR"], "t_stat": t["Regime_SR"],
            "p_value": p["Regime_SR"], "n_obs": n, "n_periods": periods,
        })
    return pd.DataFrame(rows)


def expanding_surprise(series, min_history=60, ar_lags=3):
    """One-step forecast errors, scaled by the prior fit's residual standard deviation."""
    series = series.sort_index().asfreq("MS")
    lags = pd.concat({f"lag{i}": series.shift(i) for i in range(1, ar_lags + 1)}, axis=1)
    data = pd.concat([series.rename("actual"), lags], axis=1).dropna()
    x = sm.add_constant(data[lags.columns], has_constant="add").to_numpy()
    y = data["actual"].to_numpy()
    shocks = {}
    for i in range(min_history, len(data)):
        coef = np.linalg.lstsq(x[:i], y[:i], rcond=None)[0]
        residuals = y[:i] - x[:i] @ coef
        scale = np.sqrt(residuals @ residuals / (i - x.shape[1]))
        shocks[data.index[i].to_period("M")] = (y[i] - x[i] @ coef) / scale
    return pd.Series(shocks, dtype=float)


def proxy_results(strategies, factors, ff5, industry_production, treasury_yield, lags):
    # Changes are computed on a calendar grid before lagging to respect missing months.
    yield_change = treasury_yield.asfreq("MS").diff()
    surprises = pd.DataFrame({
        IP_NEWS: expanding_surprise(np.log(industry_production.asfreq("MS")).diff()),
        RATE_NEWS: expanding_surprise(yield_change),
    })
    rows = []
    for name, returns in strategies.items():
        data = returns.to_frame("H-L").join(factors[ff5]).join(surprises)
        for label, dates, omitted in (
            (BASE_LABEL, BASE, ()), (POST_LABEL, POST, ()), (EX_2023, POST, (2023,)),
            ("2015–2025 ex 2020", POST, (2020,)),
        ):
            window = sample(data, dates, omitted).dropna()
            fit, r2 = estimate(window["H-L"], window[ff5 + list(surprises)], lags)
            _, ff5_r2 = estimate(window["H-L"], window[ff5], lags)
            for proxy in surprises:
                rows.append({
                    "strategy": name, "period": label, "proxy": proxy,
                    **statistic(fit, proxy),
                    "joint_incremental_r2": r2 - ff5_r2,
                })
    return pd.DataFrame(rows)


def format_estimate(row, suffix="%"):
    p_value = "p<0.001" if row.p_value < 0.001 else f"p={row.p_value:.3f}"
    return f"{row.estimate:+.2f}{suffix} ({p_value})"


def slide_summary(splits, models, predictive, news, rebalancing, skips, quadratic_gap):
    split = splits.set_index(["strategy", "split", "period"])
    model = models.set_index(["strategy", "period", "frequency", "model"])
    proxy = news.set_index(["strategy", "period", "proxy"])
    lines = [
        "SLIDE 1 | When did the original strategy work?",
        "Original long–short strategy | Annualized FF5 alpha",
        "Window                       Before                   After                    Change",
    ]
    for event, ((before, _), (after, _)) in SPLITS.items():
        left, right, change = (format_estimate(split.loc[ORIGINAL, event, label], suffix)
                               for label, suffix in [(before, "%"), (after, "%"), ("Change", " pp")])
        lines.append(f"{before} / {after:<13} {left:<24} {right:<24} {change}")
    ex = model.loc[ORIGINAL, EX_2023, "Monthly", "FF5"]
    leave_one_out = models.loc[
        (models.strategy == ORIGINAL) & (models.frequency == "Monthly")
        & (models.model == "FF5") & models.period.str.contains(" ex ")
    ]
    lines.extend([
        f"Drop 2023: FF5 alpha {format_estimate(ex)}. Dropping any single extension year gives "
        f"{leave_one_out.estimate.min():+.2f}% to {leave_one_out.estimate.max():+.2f}%.",
        "The 1980 cutoff is descriptive. The GFC split leaves out 2008–2009. COVID starts in 2020.",
        "Change tests whether the two alphas differ, allowing FF5 factor exposures to change.",
    ])
    prediction = predictive.set_index(["frequency", "period"])
    lines.append("Table 1 predictive slope, controlling for rolling FF5 betas")
    for frequency in ("Annual", "Monthly"):
        before, after = (format_estimate(prediction.loc[frequency, label], " pp")
                         for label in (BASE_LABEL, POST_LABEL))
        lines.append(f"{frequency}: {before} in {BASE_LABEL} and {after} in {POST_LABEL} "
                     "per unit increase in regime Sharpe.")
    lines.extend([
        "Chart: subsample_sensitivity.png",
        "",
        "SLIDE 2 | Do factor controls, observation frequency, or regime choice change the result?",
        "Original regime | Annualized return or alpha",
        "Period                   Raw (M)                  FF3 (M)                  FF5 + IM (M)             FF5 (Q)",
    ])
    for label in (BASE_LABEL, POST_LABEL, EX_2023):
        values = [format_estimate(model.loc[ORIGINAL, label, freq, spec])
                  for freq, spec in [("Monthly", "Raw"), ("Monthly", "FF3"),
                                     ("Monthly", "FF5 + IM"), ("Quarterly", "FF5")]]
        lines.append(f"{label:<24} " + " ".join(f"{value:<24}" for value in values).rstrip())
    lines.extend([
        "Alternative regimes | Annualized monthly FF5 alpha",
        "Signal                   1985–2014                2015–2025                2015–2025 ex 2023",
    ])
    for name in models.strategy.unique():
        if name != ORIGINAL:
            values = [format_estimate(model.loc[name, label, "Monthly", "FF5"])
                      for label in (BASE_LABEL, POST_LABEL, EX_2023)]
            lines.append(f"{name:<24} " + " ".join(f"{value:<24}" for value in values).rstrip())
    lines.extend([
        "Quarterly estimates sum calendar-quarter payoffs with the same holdings. "
        "IM is the project's industry momentum factor. Daily and q-factor inputs are absent.",
        "Charts: factor_frequency.png and regime_alpha.png",
    ])
    lines.append("Annual rebalancing across the 12 start months (Extension 3)")
    returns = rebalancing["rets"][rebalancing["MONTHS"]]
    for window in (rebalancing["SAMPLE"], rebalancing["AFTER"]):
        period = returns.loc[window]
        alphas = [12 * rebalancing["fit"](period[month], rebalancing["FF5"]).params["const"]
                  for month in period]
        before, after = period.index[[0, -1]].year
        lines.append(f"{before}–{after}: annualized FF5 alpha across start months ranges "
                     f"from {min(alphas):+.2f}% to {max(alphas):+.2f}%.")
    lines.extend([
        "",
        "SLIDE 3 | Are returns sensitive to activity or interest-rate surprises?",
        "Change in monthly long–short return (percentage points) per one-standard-deviation surprise, controlling for FF5",
        "Strategy and period           Industrial production    10-year Treasury yield   Joint increase in R²",
    ])
    display = [(ORIGINAL, label) for label in (BASE_LABEL, POST_LABEL, EX_2023)]
    if "CFNAI" in news.strategy.values:
        display.append(("CFNAI", POST_LABEL))
    for name, label in display:
        ip, rates = (proxy.loc[name, label, term] for term in (IP_NEWS, RATE_NEWS))
        lines.append(f"{name + ' ' + label:<29} {format_estimate(ip, ' pp'):<24} "
                     f"{format_estimate(rates, ' pp'):<24} {100 * ip.joint_incremental_r2:.1f} pp")
    lines.extend([
        "Aggregate activity and nominal yields are proxies. These associations cannot identify "
        "revisions to industry cash flows or expected equity returns.",
        "Surprises use expanding AR(3) fits to revised monthly data. Industrial production is aligned "
        "to its observation month, so this is a contemporaneous diagnostic.",
        "Chart: news_sensitivities.png",
        "Formal news decomposition reference: Campbell and Ammer, https://www.nber.org/papers/w3760",
        "",
        "Notes | Portfolio regressions use Newey–West HAC with six monthly or two quarterly lags. "
        "Table 1 uses the project's Fama–MacBeth standard errors. "
        "Tests are descriptive and p-values are unadjusted for multiple comparisons.",
        "Quadratic returns from Extension 1, Extension 2, and the main project agree "
        f"within {quadratic_gap:.3g} percentage points.",
        *skips,
    ])
    (OUT / "slide_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_intervals(ax, rows, positions, color, label=None):
    errors = np.vstack([rows.estimate - rows.ci_low, rows.ci_high - rows.estimate])
    ax.errorbar(rows.estimate, positions, xerr=errors, fmt="o", capsize=3,
                color=color, label=label)


def format_interval_axis(ax, positions, labels, xlabel):
    ax.axvline(0, color="#777777", linewidth=0.8, zorder=0)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)


def subsample_chart(splits, models):
    figure, (changes, exclusions) = plt.subplots(
        1, 2, figsize=(11.2, 4.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.15]}
    )
    window_labels = ["1980 cutoff", "Before / after GFC", "2015 cutoff", "Before / after COVID"]
    rows = splits.loc[(splits.strategy == ORIGINAL) & (splits.period == "Change")]
    rows = rows.set_index("split").loc[list(SPLITS)]
    positions = np.arange(len(rows))
    is_2015 = rows.index == "2015 cutoff"
    plot_intervals(changes, rows.loc[~is_2015], positions[~is_2015], "#295575")
    plot_intervals(changes, rows.loc[is_2015], positions[is_2015], "#a44832")
    format_interval_axis(changes, positions, window_labels, "Change in annualized FF5 alpha (pp)")
    changes.set_title("Alpha after minus before each cutoff", loc="left")

    original = models.loc[(models.strategy == ORIGINAL) & (models.frequency == "Monthly")
                          & (models.model == "FF5")].set_index("period")
    years = list(range(2015, 2026))
    rows = original.loc[[f"2015–2025 ex {year}" for year in years]]
    positions = np.arange(len(years))
    is_2023 = np.array(years) == 2023
    plot_intervals(exclusions, rows.loc[~is_2023], positions[~is_2023], "#295575")
    plot_intervals(exclusions, rows.loc[is_2023], positions[is_2023], "#a44832")
    exclusions.axvline(original.loc[POST_LABEL, "estimate"], color="#295575",
                       linestyle="--", linewidth=1, alpha=0.75)
    format_interval_axis(exclusions, positions, years,
                         "Annualized FF5 alpha (%)\nDashed line shows the full 2015–2025 estimate")
    exclusions.set_ylabel("Year omitted")
    exclusions.set_title("Exclude one extension year at a time", loc="left")
    figure.suptitle("When did the original strategy's alpha change?  |  95% confidence intervals")
    figure.savefig(OUT / "subsample_sensitivity.png", dpi=200)
    plt.close(figure)


def factor_frequency_chart(models):
    figure, (factors, frequencies) = plt.subplots(
        1, 2, figsize=(10.4, 4), sharex=True, layout="constrained"
    )
    original = models.loc[models.strategy == ORIGINAL].set_index(["period", "frequency", "model"])
    factor_specs = ["Raw", "FF3", "FF5", "FF5 + IM"]
    frequency_specs = ["Monthly", "Quarterly"]
    factor_positions = np.arange(len(factor_specs))
    frequency_positions = np.arange(len(frequency_specs))
    for offset, (period, color) in zip((-0.19, 0, 0.19), PERIOD_COLORS.items()):
        factor_rows = original.xs((period, "Monthly"), level=["period", "frequency"]).loc[factor_specs]
        frequency_rows = original.loc[[(period, freq, "FF5") for freq in frequency_specs]]
        plot_intervals(factors, factor_rows, factor_positions + offset, color, period)
        plot_intervals(frequencies, frequency_rows, frequency_positions + offset, color, period)
    format_interval_axis(factors, factor_positions, ["Raw return", "FF3", "FF5", "FF5 + IM"],
                         "Annualized return or alpha (%)")
    format_interval_axis(frequencies, frequency_positions, frequency_specs, "Annualized FF5 alpha (%)")
    factors.set_title("Monthly results by factor model", loc="left")
    frequencies.set_title("FF5 alpha with the same holdings", loc="left")
    frequencies.legend(loc="lower right", frameon=False, fontsize=8)
    figure.suptitle("Factor controls and observation frequency  |  95% confidence intervals")
    figure.savefig(OUT / "factor_frequency.png", dpi=200)
    plt.close(figure)


def news_chart(news):
    figure, (effects, fit) = plt.subplots(
        1, 2, figsize=(10.7, 4.9), sharey=True, layout="constrained",
        gridspec_kw={"width_ratios": [3.1, 1]}
    )
    results = news.set_index(["strategy", "period", "proxy"])
    comparisons = [(ORIGINAL, period) for period in (BASE_LABEL, POST_LABEL, EX_2023)]
    comparisons.extend((name, POST_LABEL) for name in news.strategy.unique() if name != ORIGINAL)
    labels = [
        f"Original · {period}" if name == ORIGINAL else f"{name} · {period}"
        for name, period in comparisons
    ]
    positions = np.arange(len(comparisons))
    for term, offset, color, label in (
        (IP_NEWS, -0.13, "#295575", "Industrial production"),
        (RATE_NEWS, 0.13, "#a44832", "10-year Treasury yield"),
    ):
        rows = results.loc[[(name, period, term) for name, period in comparisons]]
        plot_intervals(effects, rows, positions + offset, color, label)
    format_interval_axis(effects, positions, labels, "Change in monthly return per one-SD surprise (pp)")
    effects.set_title("Return sensitivity | 95% confidence intervals", loc="left")
    effects.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8)

    increments = 100 * results.loc[
        [(name, period, IP_NEWS) for name, period in comparisons], "joint_incremental_r2"
    ]
    fit.barh(positions, increments, height=0.55, color="#6f818c")
    fit.bar_label(fit.containers[0], fmt="%.1f", padding=3, fontsize=8)
    fit.set_xlim(0, increments.max() * 1.27)
    fit.tick_params(axis="y", left=False, labelleft=False)
    fit.spines[["top", "right", "left"]].set_visible(False)
    fit.set_xlabel("Joint increase in R² (pp)")
    fit.set_title("Added model fit", loc="left")
    figure.suptitle("Activity and yield surprises after controlling for FF5")
    figure.savefig(OUT / "news_sensitivities.png", dpi=200)
    plt.close(figure)


def regime_chart(models):
    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    frame = models.query("frequency == 'Monthly' and model == 'FF5'")
    names = frame.strategy.unique()
    positions = np.arange(len(names))
    for offset, label in ((-0.12, BASE_LABEL), (0.12, POST_LABEL)):
        rows = frame.loc[frame.period == label].set_index("strategy").loc[names]
        plot_intervals(ax, rows, positions + offset, PERIOD_COLORS[label], label)
    format_interval_axis(ax, positions, names, "Annualized FF5 alpha (%) with 95% confidence intervals")
    ax.set_title("Industry rotation alpha by regime signal", loc="left")
    ax.legend(loc="lower right", frameon=False)
    figure.savefig(OUT / "regime_alpha.png", dpi=200)
    plt.close(figure)


def main():
    base, out_of_sample, regimes, rebalancing, skips = upstream_results()
    strategies, quadratic_gap = strategy_returns(base, out_of_sample, regimes)

    ff3, ff5 = base["MODELS"]["FF3"], base["MODELS"]["FF5"]
    specs = {"Raw": [], "FF3": ff3, "FF5": ff5, "FF5 + IM": ff5 + ["IM"]}
    factors = monthly(base["F"][list(dict.fromkeys(ff3 + ff5 + ["IM"]))])
    lags = base["NW_LAGS"]
    splits = split_results(strategies, factors, ff5, lags)
    models = model_results(strategies, factors, specs, lags)
    predictive = predictive_results(base)
    news = proxy_results(strategies, factors, ff5, base["IP"], regimes["GS10"], lags)

    OUT.mkdir(exist_ok=True)
    splits.to_csv(OUT / "subsample_alpha.csv", index=False, float_format="%.6f")
    models.to_csv(OUT / "factor_frequency.csv", index=False, float_format="%.6f")
    predictive.to_csv(OUT / "predictive_slopes.csv", index=False, float_format="%.6f")
    news.to_csv(OUT / "news_proxies.csv", index=False, float_format="%.6f")
    slide_summary(splits, models, predictive, news, rebalancing, skips, quadratic_gap)
    subsample_chart(splits, models)
    factor_frequency_chart(models)
    regime_chart(models)
    news_chart(news)
    print(f"Robustness results saved to {OUT}")


if __name__ == "__main__":
    main()
