# -*- coding: utf-8 -*-
"""
Анализ временного ряда: STL-разложение и линейный тренд.

Алгоритм по варианту:
1) STL (Seasonal-Trend decomposition using LOESS) разбивает ряд на
   тренд, сезонную составляющую с периодом 24 часа и остатки.
2) По последним 30 суткам трендовой составляющей строится прямая
   y = a*x + b методом наименьших квадратов (np.polyfit).
3) Прямая продлевается в будущее. Время отказа - это момент,
   когда прогноз пересечёт пороговое значение температуры.
"""

import json

import numpy as np
from statsmodels.tsa.seasonal import STL


# пороги для температуры электродвигателя, °C
TEMP_WARN = 80.0
TEMP_CRIT = 85.0
TEMP_FAIL = 90.0  # предельное значение, при его достижении - отказ

# пороги для вибрации, мм/с (ориентир - ГОСТ ИСО 10816)
VIB_WARN = 4.5
VIB_CRIT = 7.1


def do_stl(series, period=24):
    """STL-разложение для ряда с суточной периодичностью."""
    decomposition = STL(series, period=period, robust=True)
    result = decomposition.fit()
    return result.trend, result.seasonal, result.resid


def linear_forecast(trend, temp_fail=TEMP_FAIL, last_days=30):
    """
    Линейный тренд по последним last_days суткам и прогноз отказа.

    trend - трендовая составляющая STL (массив длиной N).
    Возвращает словарь с коэффициентами, R^2 и временем отказа.
    Нумерация x идёт от начала ряда в часах, так удобнее
    возвращаться к реальным датам.
    """
    n = len(trend)
    x = np.arange(n)
    take = last_days * 24

    x_last = x[-take:]
    y_last = trend[-take:]

    # прямая y = a*x + b
    a, b = np.polyfit(x_last, y_last, 1)

    y_fit = a * x_last + b
    resid = y_last - y_fit

    # коэффициент детерминации R^2 для прямой на последнем участке
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y_last - np.mean(y_last)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0

    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # момент пересечения прямой с порогом отказа
    if a > 0:
        t_fail = (temp_fail - b) / a
        rul_hours = float(t_fail - (n - 1))
    else:
        t_fail = None
        rul_hours = None

    return {
        "slope_per_hour": float(a),
        "slope_per_day": float(a * 24),
        "intercept": float(b),
        "r2": float(r2),
        "rmse_trend": rmse,
        "t_fail_hours": float(t_fail) if t_fail is not None else None,
        "rul_hours": rul_hours,
        "rul_days": float(rul_hours / 24) if rul_hours is not None else None,
        "x_last": x_last,
        "y_last": y_last,
        "y_fit": y_fit,
    }


def threshold_stats(df):
    """Сколько часов значения находились выше порогов."""
    stats = {}
    stats["temp_above_warn"] = int((df["temp_motor"] > TEMP_WARN).sum())
    stats["temp_above_crit"] = int((df["temp_motor"] > TEMP_CRIT).sum())
    stats["temp_above_fail"] = int((df["temp_motor"] > TEMP_FAIL).sum())
    stats["vib_above_warn"] = int((df["vibration"] > VIB_WARN).sum())
    stats["vib_above_crit"] = int((df["vibration"] > VIB_CRIT).sum())
    return stats


def save_results(path, forecast, stats, extra):
    """Сохраняет только числа (без массивов) в JSON, для отчёта."""
    out = {
        "slope_per_hour": forecast["slope_per_hour"],
        "slope_per_day": forecast["slope_per_day"],
        "intercept": forecast["intercept"],
        "r2": forecast["r2"],
        "rmse_trend": forecast["rmse_trend"],
        "t_fail_hours": forecast["t_fail_hours"],
        "rul_hours": forecast["rul_hours"],
        "rul_days": forecast["rul_days"],
    }
    out.update(stats)
    out.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out
