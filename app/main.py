# -*- coding: utf-8 -*-
"""
Система мониторинга и прогнозирования отказов (вариант 29).

Логика работы:
1. Генерируются синтетические почасовые данные с датчиков
   (температура электродвигателя, вибрация, ток) за 90 суток.
2. Для температуры выполняется STL-разложение (период 24 ч).
3. По трендовой составляющей за последние 30 суток строится
   линейный тренд, он продлевается в будущее до порога 90 °C.
4. Вычисляется остаточный ресурс (RUL) и прогнозируемая дата отказа.
5. Строятся графики и пишется текстовый отчёт в папку results/.

Запуск:  python main.py
"""

import os
from datetime import timedelta

import matplotlib

matplotlib.use("Agg")  # графики сразу в файлы, окно не нужно
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthetic_data import generate_data
from analysis import (
    TEMP_FAIL,
    TEMP_WARN,
    TEMP_CRIT,
    VIB_WARN,
    do_stl,
    linear_forecast,
    threshold_stats,
    save_results,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE, "data", "sensor_data.csv")
RESULTS = os.path.join(BASE, "results")


def plot_timeseries(df):
    """Исходный ряд температуры с пороговыми линиями."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["timestamp"], df["temp_motor"], lw=0.7, color="#2456a6")
    ax.axhline(TEMP_WARN, color="#e0a100", ls="--", lw=1.2,
               label=f"предупреждение {TEMP_WARN:.0f} °C")
    ax.axhline(TEMP_CRIT, color="#d43d2a", ls="--", lw=1.2,
               label=f"критично {TEMP_CRIT:.0f} °C")
    ax.axhline(TEMP_FAIL, color="#8b0000", ls="-", lw=1.4,
               label=f"отказ {TEMP_FAIL:.0f} °C")
    ax.set_title("Температура электродвигателя за 90 суток (почасовые данные)")
    ax.set_ylabel("Температура, °C")
    ax.set_xlabel("Дата")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS, "fig_timeseries.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_stl(df, trend, seasonal, resid):
    """Четыре панели STL: исходный ряд, тренд, сезонность, остатки."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    dates = df["timestamp"]

    axes[0].plot(dates, df["temp_motor"], lw=0.7, color="#2456a6")
    axes[0].set_title("Исходный ряд")
    axes[0].set_ylabel("°C")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dates, trend, lw=1.2, color="#1a7a33")
    axes[1].set_title("Тренд")
    axes[1].set_ylabel("°C")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(dates, seasonal, lw=0.7, color="#8a5a00")
    axes[2].set_title("Сезонная составляющая (период 24 ч)")
    axes[2].set_ylabel("°C")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(dates, resid, lw=0.5, color="#777777")
    axes[3].axhline(0, color="black", lw=0.8)
    axes[3].set_title("Остатки")
    axes[3].set_ylabel("°C")
    axes[3].set_xlabel("Дата")
    axes[3].grid(True, alpha=0.3)

    fig.suptitle("STL-разложение температуры электродвигателя")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(RESULTS, "fig_stl.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_forecast(df, forecast, resid_std):
    """
    Последние 30 суток тренда, прямая линия и прогноз до порога.
    Коридор считается как +-1.96*sigma по остаткам STL - это
    приближённая доверительная граница, в отчёте это оговорено.
    """
    n = len(df)
    x_last = forecast["x_last"]
    y_last = forecast["y_last"]
    y_fit = forecast["y_fit"]
    a = forecast["slope_per_hour"]
    b = forecast["intercept"]

    dates = df["timestamp"]
    start_date = dates.iloc[0]

    # будущее: от конца ряда до момента отказа + запас 3 суток
    t_fail = forecast["t_fail_hours"]
    x_fut_end = int(t_fail + 72) if t_fail else n + 30 * 24
    x_fut = np.arange(n - 1, x_fut_end)
    y_fut = a * x_fut + b

    dates_last = [start_date + timedelta(hours=int(i)) for i in x_last]
    dates_fut = [start_date + timedelta(hours=int(i)) for i in x_fut]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates_last, y_last, color="#2456a6", lw=1.4,
            label="тренд STL, последние 30 суток")
    ax.plot(dates_last, y_fit, color="#d43d2a", ls="--", lw=1.2,
            label="линейный тренд (история)")
    ax.plot(dates_fut, y_fut, color="#d43d2a", lw=1.8,
            label="прогноз по линейному тренду")

    delta = 1.96 * resid_std
    ax.fill_between(dates_fut, y_fut - delta, y_fut + delta,
                    color="#d43d2a", alpha=0.15,
                    label="коридор ±1.96·σ остатков STL")

    ax.axhline(TEMP_FAIL, color="#8b0000", lw=1.4,
               label=f"порог отказа {TEMP_FAIL:.0f} °C")
    if t_fail:
        fail_date = start_date + timedelta(hours=float(t_fail))
        ax.axvline(fail_date, color="#8b0000", ls=":", lw=1.4)
        ax.plot([fail_date], [TEMP_FAIL], "o", color="#8b0000", ms=6)
        ax.annotate(
            f"прогноз отказа\n{fail_date.strftime('%d.%m.%Y %H:%M')}",
            xy=(fail_date, TEMP_FAIL),
            xytext=(-165, -42), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="#8b0000", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#8b0000",
                            shrinkA=2, shrinkB=4),
            fontsize=10, color="#8b0000",
        )

    ax.set_title("Прогноз времени отказа по линейному тренду")
    ax.set_ylabel("Температура тренда, °C")
    ax.set_xlabel("Дата")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    path = os.path.join(RESULTS, "fig_forecast.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_sensors(df):
    """Вибрация и ток - контрольные параметры, без прогноза."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    axes[0].plot(df["timestamp"], df["vibration"], lw=0.7, color="#5a3d99")
    axes[0].axhline(VIB_WARN, color="#e0a100", ls="--", lw=1.2,
                    label=f"предупреждение {VIB_WARN} мм/с")
    axes[0].set_ylabel("Вибрация, мм/с")
    axes[0].set_title("Вибрация подшипникового узла")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["timestamp"], df["current"], lw=0.7, color="#1a7a33")
    axes[1].set_ylabel("Ток, А")
    axes[1].set_xlabel("Дата")
    axes[1].set_title("Ток электродвигателя")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTS, "fig_sensors.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    os.makedirs(os.path.dirname(DATA_CSV), exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # 1. данные
    df = generate_data(days=90)
    df.to_csv(DATA_CSV, index=False)
    print(f"Сгенерировано строк: {len(df)}")
    print(f"Период: {df['timestamp'].iloc[0]} ... {df['timestamp'].iloc[-1]}")

    # 2. STL
    trend, seasonal, resid = do_stl(df["temp_motor"].to_numpy(), period=24)
    resid_std = float(np.std(resid))

    # 3. линейный тренд и прогноз
    fc = linear_forecast(trend, temp_fail=TEMP_FAIL, last_days=30)
    stats = threshold_stats(df)

    start_date = df["timestamp"].iloc[0]
    last_date = df["timestamp"].iloc[-1]
    fail_date = None
    if fc["t_fail_hours"] is not None:
        fail_date = start_date + pd.Timedelta(hours=fc["t_fail_hours"])

    # 4. графики
    plot_timeseries(df)
    plot_stl(df, trend, seasonal, resid)
    plot_forecast(df, fc, resid_std)
    plot_sensors(df)

    # 5. числа для отчёта и для пояснительной записки
    extra = {
        "start_date": str(start_date),
        "last_date": str(last_date),
        "fail_date": str(fail_date) if fail_date is not None else None,
        "resid_std": resid_std,
        "temp_min": float(df["temp_motor"].min()),
        "temp_mean": float(df["temp_motor"].mean()),
        "temp_max": float(df["temp_motor"].max()),
        "temp_last_trend": float(trend[-1]),
        "vib_mean": float(df["vibration"].mean()),
        "vib_max": float(df["vibration"].max()),
        "current_mean": float(df["current"].mean()),
        "current_max": float(df["current"].max()),
        "n_points": int(len(df)),
    }
    save_results(os.path.join(RESULTS, "results.json"), fc, stats, extra)

    # 6. текстовый отчёт
    lines = []
    lines.append("Система мониторинга и прогнозирования отказов, вариант 29")
    lines.append("=" * 60)
    lines.append(f"Период данных: {start_date} - {last_date}")
    lines.append(f"Точек: {len(df)} (почасовая дискретность)")
    lines.append("")
    lines.append("STL-разложение (период = 24 ч):")
    lines.append(f"  ст. отклонение остатков sigma = {resid_std:.3f} °C")
    lines.append(f"  тренд на конец периода = {trend[-1]:.2f} °C")
    lines.append("")
    lines.append("Линейный тренд по последним 30 суткам:")
    lines.append(f"  наклон a = {fc['slope_per_hour']:.6f} °C/час "
                 f"({fc['slope_per_day']:.3f} °C/сутки)")
    lines.append(f"  свободный член b = {fc['intercept']:.3f} °C")
    lines.append(f"  R^2 = {fc['r2']:.4f}, RMSE = {fc['rmse_trend']:.3f} °C")
    lines.append("")
    lines.append(f"Порог отказа: {TEMP_FAIL:.0f} °C")
    if fail_date is not None:
        lines.append(f"Прогнозируемая дата отказа: {fail_date}")
        lines.append(f"Остаточный ресурс (RUL): {fc['rul_hours']:.1f} ч "
                     f"= {fc['rul_days']:.1f} суток")
    lines.append("")
    lines.append("Превышения порогов за период наблюдений:")
    for k, v in stats.items():
        lines.append(f"  {k}: {v} ч")
    lines.append("")
    lines.append("Графики лежат в папке results/:")
    lines.append("  fig_timeseries.png - исходный ряд")
    lines.append("  fig_stl.png        - STL-разложение")
    lines.append("  fig_forecast.png   - прогноз до порога")
    lines.append("  fig_sensors.png    - вибрация и ток")

    text = "\n".join(lines)
    with open(os.path.join(RESULTS, "forecast_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(text + "\n")

    print()
    print(text)


if __name__ == "__main__":
    main()
