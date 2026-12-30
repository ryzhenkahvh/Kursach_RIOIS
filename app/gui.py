# -*- coding: utf-8 -*-
"""
Графический интерфейс системы мониторинга и прогнозирования отказов.

Запуск:  python gui.py   (в сборке курсача этот файл стартует Kursach.exe)

Окно показывает параметры прогноза, результаты расчёта (наклон
тренда, R², прогнозируемую дату отказа и остаточный ресурс),
графики и последние измерения. Расчёт выполняется в отдельном
потоке, чтобы окно не «замерзало» на время работы STL: библиотека
statsmodels и сам расчёт занимают несколько секунд, и если делать
их в главном потоке, Windows пометит окно как неотвечающее.

Тяжёлые библиотеки (pandas, statsmodels, matplotlib) импортируются
внутри функции расчёта, а не в начале файла, - иначе окно
появлялось бы только секунд через десять после запуска.
"""

import os
import queue
import subprocess
import sys
import threading
import traceback
import tkinter as tk
from tkinter import messagebox, ttk

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE, "results")
DATA_DIR = os.path.join(BASE, "data")

# файлы графиков, которые строит main.py
CHART_FILES = {
    "timeseries": "fig_timeseries.png",
    "stl": "fig_stl.png",
    "forecast": "fig_forecast.png",
    "sensors": "fig_sensors.png",
}


def do_calculation(temp_fail=90.0, window_days=30):
    """Генерация данных, STL, линейный тренд и графики. Возвращает словарь."""
    import pandas as pd

    from synthetic_data import generate_data
    from analysis import do_stl, linear_forecast, threshold_stats, save_results
    from main import plot_timeseries, plot_stl, plot_forecast, plot_sensors

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = generate_data(days=90)
    df.to_csv(os.path.join(DATA_DIR, "sensor_data.csv"), index=False)

    trend, seasonal, resid = do_stl(df["temp_motor"].to_numpy(), period=24)
    resid_std = float(resid.std())

    fc = linear_forecast(trend, temp_fail=temp_fail, last_days=window_days)
    stats = threshold_stats(df)

    plot_timeseries(df)
    plot_stl(df, trend, seasonal, resid)
    plot_forecast(df, fc, resid_std)
    plot_sensors(df)

    start_date = df["timestamp"].iloc[0]
    fail_date = None
    if fc["t_fail_hours"] is not None:
        fail_date = start_date + pd.Timedelta(hours=fc["t_fail_hours"])

    extra = {
        "start_date": str(start_date),
        "last_date": str(df["timestamp"].iloc[-1]),
        "fail_date": str(fail_date) if fail_date is not None else None,
        "resid_std": resid_std,
        "temp_last_trend": float(trend[-1]),
        "n_points": int(len(df)),
        "window_days": int(window_days),
        "temp_fail_threshold": float(temp_fail),
    }
    save_results(os.path.join(RESULTS_DIR, "results.json"), fc, stats, extra)

    lines = [
        "Система мониторинга и прогнозирования отказов, вариант 29",
        "=" * 60,
        f"Порог отказа: {temp_fail:.1f} °C, окно тренда: {window_days} суток",
        f"Наклон тренда: {fc['slope_per_day']:.3f} °C/сутки "
        f"(R^2 = {fc['r2']:.4f}, RMSE = {fc['rmse_trend']:.3f} °C)",
    ]
    if fail_date is not None:
        lines.append(f"Прогнозируемый отказ: {fail_date}")
        lines.append(
            f"Остаточный ресурс (RUL): {fc['rul_days']:.1f} суток"
        )
    lines.append(f"Часов выше предупреждения (80 °C): {stats['temp_above_warn']}")
    with open(
        os.path.join(RESULTS_DIR, "forecast_summary.txt"), "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(lines) + "\n")

    return {
        "fc": fc,
        "stats": stats,
        "resid_std": resid_std,
        "trend_last": float(trend[-1]),
        "fail_date": fail_date,
        "temp_fail": temp_fail,
        "window_days": window_days,
        "tail": df.tail(12).to_dict("records"),
    }


class MonitoringGUI:
    def __init__(self, root):
        self.root = root
        root.title("Мониторинг и прогнозирование отказов — вариант 29")
        root.geometry("1120x740")
        root.minsize(980, 660)

        self.queue = queue.Queue()
        self.photo = None  # ссылка на картинку, иначе Tk её выгрузит

        # --- шапка ---
        tk.Label(
            root,
            text="Система мониторинга и прогнозирования отказов",
            font=("Arial", 15, "bold"),
        ).pack(pady=(10, 0))
        tk.Label(
            root,
            text="IoT-датчики электродвигателя · STL-разложение + линейный тренд · "
            "Андреянов К.В., группа ИТ-13",
            font=("Arial", 10),
        ).pack(pady=(2, 6))

        # --- параметры ---
        params = tk.LabelFrame(root, text="Параметры прогноза", padx=8, pady=6)
        params.pack(fill="x", padx=10, pady=(0, 8))

        tk.Label(params, text="Порог отказа, °C:").pack(side="left")
        self.threshold_var = tk.StringVar(value="90")
        tk.Entry(params, textvariable=self.threshold_var, width=7).pack(
            side="left", padx=(4, 12)
        )
        tk.Label(params, text="Окно тренда, суток:").pack(side="left")
        self.window_var = tk.StringVar(value="30")
        ttk.Combobox(
            params,
            textvariable=self.window_var,
            values=["7", "14", "30", "45", "60", "90"],
            width=6,
            state="readonly",
        ).pack(side="left", padx=(4, 12))

        self.calc_button = tk.Button(
            params, text="Пересчитать", command=self.start_calculation, width=14
        )
        self.calc_button.pack(side="left", padx=(0, 8))
        tk.Button(params, text="Открыть папку results", command=self.open_results).pack(
            side="left"
        )
        self.status_var = tk.StringVar(value="Готово")
        tk.Label(params, textvariable=self.status_var, font=("Arial", 10, "italic")).pack(
            side="right", padx=6
        )

        # --- середина: результаты слева, график справа ---
        middle = tk.Frame(root)
        middle.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        middle.columnconfigure(1, weight=1)
        middle.rowconfigure(0, weight=1)

        results_box = tk.LabelFrame(middle, text="Результаты прогноза", padx=10, pady=8)
        results_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.vars = {}
        rows = [
            ("slope", "Наклон тренда, °C/сутки"),
            ("r2", "R² линейного тренда"),
            ("rmse", "RMSE тренда, °C"),
            ("trend_last", "Тренд в конце ряда, °C"),
            ("sigma", "Остатки STL (σ), °C"),
            ("fail_date", "Прогноз отказа"),
            ("rul_days", "Остаточный ресурс, суток"),
            ("rul_hours", "Остаточный ресурс, часов"),
            ("above_warn", "Часов выше 80 °C"),
            ("above_crit", "Часов выше 85 °C"),
        ]
        for i, (key, label) in enumerate(rows):
            tk.Label(results_box, text=label, font=("Arial", 10)).grid(
                row=i, column=0, sticky="w", pady=2
            )
            self.vars[key] = tk.StringVar(value="—")
            tk.Label(
                results_box,
                textvariable=self.vars[key],
                font=("Arial", 10, "bold"),
            ).grid(row=i, column=1, sticky="w", padx=(10, 0), pady=2)

        # пороги 80/85 °C - те же, что заданы константами в analysis.py
        self.state_var = tk.StringVar(value="Состояние: —")
        self.state_label = tk.Label(
            results_box, textvariable=self.state_var, font=("Arial", 11, "bold")
        )
        self.state_label.grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(12, 0))

        chart_box = tk.LabelFrame(middle, text="Графики", padx=8, pady=8)
        chart_box.grid(row=0, column=1, sticky="nsew")
        chart_box.rowconfigure(1, weight=1)
        chart_box.columnconfigure(0, weight=1)

        buttons = tk.Frame(chart_box)
        buttons.grid(row=0, column=0, sticky="w", pady=(0, 6))
        for text, kind in [
            ("Исходный ряд", "timeseries"),
            ("STL-разложение", "stl"),
            ("Прогноз", "forecast"),
            ("Датчики", "sensors"),
        ]:
            tk.Button(
                buttons,
                text=text,
                command=lambda k=kind: self.show_chart(k),
                width=16,
            ).pack(side="left", padx=(0, 6))

        self.chart_label = tk.Label(chart_box, text="Здесь будет график", bg="white",
                                    relief="sunken", bd=1)
        self.chart_label.grid(row=1, column=0, sticky="nsew")

        # --- низ: последние измерения и журнал ---
        bottom = tk.Frame(root)
        bottom.pack(fill="x", padx=10, pady=(0, 10))
        bottom.columnconfigure(0, weight=1)
        bottom.columnconfigure(1, weight=2)

        table_box = tk.LabelFrame(bottom, text="Последние измерения", padx=6, pady=6)
        table_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.tree = ttk.Treeview(
            table_box,
            columns=("time", "temp", "vib", "cur"),
            show="headings",
            height=6,
        )
        for col, title, width in [
            ("time", "Дата и время", 135),
            ("temp", "Темп., °C", 85),
            ("vib", "Вибрация", 80),
            ("cur", "Ток, А", 70),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(col, width=width, anchor="center")
        self.tree.pack(fill="both", expand=True)

        log_box = tk.LabelFrame(bottom, text="Ход работы", padx=6, pady=6)
        log_box.grid(row=0, column=1, sticky="nsew")
        self.log_text = tk.Text(log_box, height=6, state="disabled", font=("Courier New", 9))
        self.log_text.pack(fill="both", expand=True)

        # опрос очереди результатов и первый расчёт
        self.root.after(200, self.poll_queue)
        self.root.after(300, self.start_calculation)
        self.log("Открыто окно программы. Выполняется первый расчёт...")

    # ------------------------------------------------------------ расчёт
    def start_calculation(self):
        try:
            temp_fail = float(self.threshold_var.get().replace(",", "."))
            window_days = int(self.window_var.get())
            if not (40 <= temp_fail <= 200):
                raise ValueError
        except (ValueError, tk.TclError):
            messagebox.showwarning(
                "Параметры", "Порог отказа должен быть числом, например 90."
            )
            return

        self.calc_button.config(state="disabled")
        self.status_var.set("Идёт расчёт (STL + тренд)...")
        self.log(f"Расчёт: порог {temp_fail:g} °C, окно тренда {window_days} суток.")

        worker = threading.Thread(
            target=self._worker, args=(temp_fail, window_days), daemon=True
        )
        worker.start()

    def _worker(self, temp_fail, window_days):
        try:
            result = do_calculation(temp_fail=temp_fail, window_days=window_days)
            self.queue.put(("ok", result))
        except Exception:
            self.queue.put(("error", traceback.format_exc()))

    def poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "ok":
                    self.handle_result(payload)
                else:
                    self.handle_error(payload)
        except queue.Empty:
            pass
        self.root.after(200, self.poll_queue)

    def handle_result(self, res):
        fc = res["fc"]
        stats = res["stats"]

        self.vars["slope"].set(f"{fc['slope_per_day']:.3f}")
        self.vars["r2"].set(f"{fc['r2']:.4f}")
        self.vars["rmse"].set(f"{fc['rmse_trend']:.3f}")
        self.vars["trend_last"].set(f"{res['trend_last']:.2f}")
        self.vars["sigma"].set(f"{res['resid_std']:.3f}")
        if res["fail_date"] is not None:
            self.vars["fail_date"].set(res["fail_date"].strftime("%d.%m.%Y %H:%M"))
            self.vars["rul_days"].set(f"{fc['rul_days']:.1f}")
            self.vars["rul_hours"].set(f"{fc['rul_hours']:.0f}")
        else:
            self.vars["fail_date"].set("не прогнозируется")
            self.vars["rul_days"].set("—")
            self.vars["rul_hours"].set("—")
        self.vars["above_warn"].set(str(stats["temp_above_warn"]))
        self.vars["above_crit"].set(str(stats["temp_above_crit"]))

        # состояние по последнему значению тренда
        trend_last = res["trend_last"]
        temp_fail = res["temp_fail"]
        if trend_last >= temp_fail:
            text, color = "Состояние: отказ по тренду", "#c00000"
        elif trend_last >= 85:
            text, color = "Состояние: критическое", "#c00000"
        elif trend_last >= 80:
            text, color = "Состояние: предупреждение", "#cc6600"
        else:
            text, color = "Состояние: норма", "#1a7a33"
        self.state_var.set(text)
        self.state_label.config(fg=color)

        # последние измерения (свежие сверху)
        for item in self.tree.get_children():
            self.tree.delete(item)
        for rec in reversed(res["tail"]):
            self.tree.insert(
                "",
                "end",
                values=(
                    rec["timestamp"].strftime("%d.%m.%Y %H:%M"),
                    f"{rec['temp_motor']:.2f}",
                    f"{rec['vibration']:.2f}",
                    f"{rec['current']:.2f}",
                ),
            )

        self.show_chart("forecast")
        self.status_var.set("Готово")
        self.calc_button.config(state="normal")
        if res["fail_date"] is not None:
            self.log(
                f"Готово. Наклон {fc['slope_per_day']:.3f} °C/сутки, "
                f"RUL {fc['rul_days']:.1f} суток, "
                f"прогноз отказа {res['fail_date'].strftime('%d.%m.%Y %H:%M')}."
            )
        else:
            self.log("Готово. Тренд не приближается к порогу - отказ не прогнозируется.")

    def handle_error(self, tb_text):
        self.calc_button.config(state="normal")
        self.status_var.set("Ошибка расчёта")
        self.log("Ошибка при выполнении расчёта:")
        for line in tb_text.strip().splitlines()[-5:]:
            self.log("  " + line)
        try:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(
                os.path.join(RESULTS_DIR, "gui_error.log"), "a", encoding="utf-8"
            ) as f:
                f.write(tb_text + "\n\n")
        except OSError:
            pass
        messagebox.showerror(
            "Ошибка расчёта", "Подробности записаны в results\\gui_error.log."
        )

    # ------------------------------------------------------------ графики
    def show_chart(self, kind):
        path = os.path.join(RESULTS_DIR, CHART_FILES[kind])
        if not os.path.exists(path):
            self.log("График ещё не построен - сначала выполните расчёт.")
            return
        from PIL import Image, ImageTk

        self.root.update_idletasks()
        width = self.chart_label.winfo_width()
        height = self.chart_label.winfo_height()
        if width < 200:
            width = 700
        if height < 150:
            height = 380
        with Image.open(path) as img:
            img.thumbnail((width - 12, height - 12))
            self.photo = ImageTk.PhotoImage(img)
        self.chart_label.config(image=self.photo, text="")

    # ------------------------------------------------------------ прочее
    def open_results(self):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        if sys.platform.startswith("win"):
            os.startfile(RESULTS_DIR)
        else:
            subprocess.Popen(["xdg-open", RESULTS_DIR])

    def log(self, text):
        self.log_text.config(state="normal")
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")


def main():
    root = tk.Tk()
    MonitoringGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        # показать ошибку, а не закрываться молча (pythonw.exe не имеет консоли)
        tb_text = traceback.format_exc()
        try:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(
                os.path.join(RESULTS_DIR, "gui_error.log"), "a", encoding="utf-8"
            ) as f:
                f.write(tb_text + "\n\n")
        except OSError:
            pass
        try:
            messagebox.showerror(
                "Ошибка запуска",
                "Программа завершилась с ошибкой.\n"
                "Подробности записаны в results\\gui_error.log.",
            )
        except Exception:
            pass
        raise SystemExit(1)
