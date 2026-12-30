# -*- coding: utf-8 -*-
"""
Генерация синтетических данных с датчиков.

Настоящего оборудования в работе нет, поэтому данные собираются
искусственно по заданной модели. Это позволяет заранее знать,
когда параметр выйдет за порог, и проверить работу прогноза.

Модель ряда для температуры:
    X(t) = T(t) + S(t) + E(t),
где T(t) - тренд (в том числе постепенная деградация узла),
    S(t) - сезонная составляющая с периодом 24 часа и 7 суток,
    E(t) - случайный шум и редкие всплески (помехи датчика).

seed равен номеру варианта - 29, чтобы при повторных запусках
получался один и тот же ряд.
"""

import numpy as np
import pandas as pd


def generate_data(days=90, start="2026-09-01"):
    np.random.seed(29)

    n = days * 24  # измерения каждый час
    t = np.arange(n)
    timestamps = pd.date_range(start=start, periods=n, freq="h")

    hour = timestamps.hour.to_numpy()
    day_number = t // 24

    # --- тренд температуры ---
    # первые 30 суток узел работает в обычном режиме, рост почти незаметен.
    # потом начинается деградация: температура растёт примерно линейно.
    trend_temp = np.where(
        t < 720,
        52.0 + 0.003 * t,
        52.0 + 0.003 * 720 + 0.018 * (t - 720),
    )

    # --- сезонность ---
    # суточная: теплее во второй половине дня, когда нагрузка выше
    season_day = 2.8 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    # недельная: в будни нагрузка больше, чем в выходные
    season_week = 1.1 * np.sin(2 * np.pi * day_number / 7.0)

    # шум датчика
    noise_temp = np.random.normal(0, 0.8, n)

    temp = trend_temp + season_day + season_week + noise_temp

    # --- вибрация, мм/с ---
    # пока деградации нет, вибрация около 1.8. Дальше растёт вместе
    # с температурой, но нелинейно в исходной модели это не учитываем -
    # просто добавляем линейный участок после 30 суток.
    vib_trend = np.where(t < 720, 1.8, 1.8 + 0.0012 * (t - 720))
    vibration = (
        vib_trend
        + 0.25 * np.sin(2 * np.pi * (hour - 9) / 24.0)
        + np.random.normal(0, 0.22, n)
    )

    # --- ток электродвигателя, А ---
    current_trend = np.where(t < 720, 12.5, 12.5 + 0.0015 * (t - 720))
    current = (
        current_trend
        + 1.4 * np.sin(2 * np.pi * (hour - 8) / 24.0)
        + np.random.normal(0, 0.30, n)
    )

    # редкие всплески: помехи / короткая перегрузка.
    # их немного (12 точек из 2160), на тренд они влиять не должны,
    # для этого в STL ниже используется robust=True.
    spikes = np.random.choice(n, size=12, replace=False)
    temp[spikes] += np.random.uniform(5, 9, size=12)
    vibration[spikes] += np.random.uniform(0.8, 1.6, size=12)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temp_motor": np.round(temp, 2),
            "vibration": np.round(vibration, 2),
            "current": np.round(current, 2),
        }
    )
    return df


if __name__ == "__main__":
    data = generate_data()
    print(data.head(10).to_string(index=False))
    print(data.describe().to_string())
