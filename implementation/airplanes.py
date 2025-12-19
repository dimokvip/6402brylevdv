import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def fig_path(out_dir: str, name: str) -> str:
    ensure_dir(out_dir)
    return os.path.join(out_dir, name)


def iter_chunks(csv_path: str, chunksize: int):
    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        yield chunk


def gen_select_clean(df_iter):
    for df in df_iter:
        d = df.copy()
        d["Statistics.Flights.Total"] = pd.to_numeric(d["Statistics.Flights.Total"], errors="coerce")
        d["Statistics.Minutes Delayed.Total"] = pd.to_numeric(d["Statistics.Minutes Delayed.Total"], errors="coerce")
        d["Statistics.Flights.Delayed"] = pd.to_numeric(d["Statistics.Flights.Delayed"], errors="coerce")
        d["Statistics.Flights.Cancelled"] = pd.to_numeric(d["Statistics.Flights.Cancelled"], errors="coerce")
        d["Time.Year"] = pd.to_numeric(d["Time.Year"], errors="coerce").astype("Int64")
        d["Time.Month"] = pd.to_numeric(d["Time.Month"], errors="coerce").astype("Int64")
        d = d.dropna(subset=[
            "Airport.Code", "Time.Year", "Time.Month",
            "Statistics.Flights.Total",
            "Statistics.Flights.Delayed", "Statistics.Flights.Cancelled",
            "Statistics.Minutes Delayed.Total"
        ])
        d = d[d["Statistics.Flights.Total"] > 0]
        yield d


def gen_groupby_sum(df_iter, by, sum_cols):
    for df in df_iter:
        yield df.groupby(by, as_index=False)[sum_cols].sum()


def gen_reduce_sum(partial_iter, by, sum_cols):
    acc = None
    for part in partial_iter:
        acc = part if acc is None else (
            pd.concat([acc, part], axis=0).groupby(by, as_index=False)[sum_cols].sum()
        )
    if acc is None:
        acc = pd.DataFrame(columns=by + sum_cols)
    yield acc


def gen_add_dt(df_iter, year_col="Time.Year", month_col="Time.Month", out_col="dt"):
    for df in df_iter:
        d = df.copy()
        d[out_col] = pd.to_datetime(d[year_col].astype(str) + "-" + d[month_col].astype(str) + "-01")
        d = d.sort_values([year_col, month_col]).reset_index(drop=True)
        yield d


def gen_filter_airport(df_iter, code):
    for df in df_iter:
        d = df[df["Airport.Code"] == code]
        if not d.empty:
            yield d


def plot_bar(df, x, y, title, out_path):
    plt.figure()
    plt.title(title)
    plt.bar(df[x].astype(str), df[y].values)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_bar_with_ci(df, x, y, lo, hi, title, out_path):
    plt.figure()
    plt.title(title)
    yerr = np.vstack([df[y] - df[lo], df[hi] - df[y]])
    plt.bar(df[x].astype(str), df[y].values, yerr=yerr)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_line(df, x, y, label, title, out_path):
    plt.figure()
    plt.title(title)
    plt.plot(df[x].values, df[y].values, label=label)
    plt.xticks(rotation=45, ha="right")
    if label:
        plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_two_lines(df, x, y1, y2, l1, l2, title, out_path):
    plt.figure()
    plt.title(title)
    plt.plot(df[x].values, df[y1].values, label=l1)
    plt.plot(df[x].values, df[y2].values, label=l2)
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def task1_best_worst_months_delay_cancel_share(csv_path: str, out_dir: str, chunksize: int):
    stream = iter_chunks(csv_path, chunksize)
    stream = gen_select_clean(stream)
    stream = gen_groupby_sum(
        stream,
        by=["Time.Month"],
        sum_cols=[
            "Statistics.Flights.Delayed",
            "Statistics.Flights.Cancelled",
            "Statistics.Flights.Total",
        ],
    )
    months = next(gen_reduce_sum(stream,
                                 by=["Time.Month"],
                                 sum_cols=[
                                     "Statistics.Flights.Delayed",
                                     "Statistics.Flights.Cancelled",
                                     "Statistics.Flights.Total",
                                 ]))
    months["share"] = (
        (months["Statistics.Flights.Delayed"] + months["Statistics.Flights.Cancelled"])
        / months["Statistics.Flights.Total"]
    )
    best3 = months.nsmallest(3, "share").assign(kind="best")
    worst3 = months.nlargest(3, "share").assign(kind="worst")
    top6 = pd.concat([best3, worst3], axis=0).sort_values(["kind", "share"]).reset_index(drop=True)
    plot_bar(top6, x="Time.Month", y="share",
             title="Месяцы: доля (задерж+отмена)",
             out_path=fig_path(out_dir, "task1_months_delay_cancel_share_top_bottom.png"))
    return top6


def task2_airports_with_ci(csv_path: str, out_dir: str, chunksize: int):
    stream = iter_chunks(csv_path, chunksize)
    stream = gen_select_clean(stream)
    stream = gen_groupby_sum(
        stream,
        by=["Airport.Code", "Time.Year", "Time.Month"],
        sum_cols=["Statistics.Minutes Delayed.Total", "Statistics.Flights.Total"],
    )
    agg_m = next(gen_reduce_sum(stream,
                                by=["Airport.Code", "Time.Year", "Time.Month"],
                                sum_cols=["Statistics.Minutes Delayed.Total", "Statistics.Flights.Total"]))
    agg_m["delay_per_flight"] = agg_m["Statistics.Minutes Delayed.Total"] / agg_m["Statistics.Flights.Total"]
    rows = []
    for code, d in agg_m.groupby("Airport.Code"):
        vals = d["delay_per_flight"].values
        n = len(vals)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 0 else np.nan
        half = 1.96 * se
        rows.append({"Airport.Code": code, "mean_delay": mean, "ci_lo": mean - half, "ci_hi": mean + half})
    res = pd.DataFrame(rows).sort_values("mean_delay")
    bottom3 = res.head(3).assign(rank="bottom")
    top3 = res.tail(3).assign(rank="top")
    res2 = pd.concat([bottom3, top3], axis=0).sort_values(["rank", "mean_delay"])
    plot_bar_with_ci(res2, x="Airport.Code", y="mean_delay", lo="ci_lo", hi="ci_hi",
                     title="Задержка по аэропортам (мин/рейс, 95% ДИ)",
                     out_path=fig_path(out_dir, "task2_airports_bar_ci.png"))
    return res2


def task3_busiest_airport_flights_series(csv_path: str, out_dir: str, chunksize: int, ma_window: int = 6):
    stream = iter_chunks(csv_path, chunksize)
    stream = gen_select_clean(stream)
    stream = gen_groupby_sum(stream, by=["Airport.Code"], sum_cols=["Statistics.Flights.Total"])
    agg_air = next(gen_reduce_sum(stream, by=["Airport.Code"], sum_cols=["Statistics.Flights.Total"]))
    busiest = agg_air.sort_values("Statistics.Flights.Total", ascending=False).iloc[0]["Airport.Code"]
    stream = iter_chunks(csv_path, chunksize)
    stream = gen_select_clean(stream)
    stream = gen_filter_airport(stream, busiest)
    stream = gen_groupby_sum(stream, by=["Time.Year", "Time.Month"], sum_cols=["Statistics.Flights.Total"])
    series_m = next(gen_reduce_sum(stream, by=["Time.Year", "Time.Month"], sum_cols=["Statistics.Flights.Total"]))
    series_m = next(gen_add_dt(iter([series_m]), year_col="Time.Year", month_col="Time.Month", out_col="dt"))
    series_m = series_m.reset_index(drop=True)
    series_m["MA"] = series_m["Statistics.Flights.Total"].rolling(ma_window, min_periods=1).mean()
    plot_two_lines(series_m, x="dt",
                   y1="Statistics.Flights.Total", y2="MA",
                   l1="Рейсы", l2=f"MA{ma_window}",
                   title=f"Полёты по месяцам: {busiest}",
                   out_path=fig_path(out_dir, "task3_busiest_airport_flights_series.png"))
    return series_m
