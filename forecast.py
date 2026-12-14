"""Прогноз на сутки D+1 (FR-05, FR-06, FR-09 ... FR-11).

Используется и приложением (app.py), и командной строкой:
    python forecast.py --date 2023-12-30
"""
import argparse
import json
import sys
from datetime import datetime

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as cfg
import data_loader as dl
import features as ft
import models as md
from data_loader import DataError


def load_bundle():
    path = cfg.MODELS_DIR / "bundle.joblib"
    if not path.exists():
        raise DataError("Обученные модели не найдены. Сначала выполните в папке проекта команду: python train.py")
    try:
        return joblib.load(path)
    except Exception:
        raise DataError("Не удалось прочитать файл моделей (возможно, другая версия scikit-learn). Выполните заново: python train.py")


def load_prepared():
    """Читает данные всех станций и готовит их (перенос значений вперёд с лимитом)."""
    raw = dl.load_all_raw()
    return {ks: ft.prepare_causal(df) for ks, df in raw.items()}


def check_date(D):
    try:
        D = pd.Timestamp(D).normalize()
    except Exception:
        raise DataError(f"Не удалось распознать дату: {D!r}. Формат: ГГГГ-ММ-ДД, например 2023-12-30.")
    lo, hi = pd.Timestamp(cfg.FIRST_FORECAST_DAY), pd.Timestamp(cfg.LAST_FORECAST_DAY)
    if not lo <= D <= hi:
        raise DataError(f"Дата {D:%d.%m.%Y} вне допустимого диапазона: {lo:%d.%m.%Y} – {hi:%d.%m.%Y} (период данных проекта).")
    return D


def split_of(D):
    """К какой выборке относятся прогнозируемые сутки D+1."""
    t = pd.Timestamp(D) + pd.Timedelta(days=1)
    if t <= pd.Timestamp(cfg.TRAIN_END):
        return "обучающая"
    if t <= pd.Timestamp(cfg.VAL_END):
        return "валидационная"
    if t <= pd.Timestamp(cfg.TEST_END):
        return "тестовая"
    return "вне данных (факта нет)"


def forecast_day(D, bundle, prepared, stations=None):
    """Возвращает таблицу 4 станции x 24 часа = 96 строк (192 значения давления)."""
    D = check_date(D)
    c = bundle["cutoff"]
    parts = []
    for ks in (stations or cfg.STATIONS):
        F = ft.build_station_features(prepared[ks], ks, cutoff=c, days=[D])
        if F.empty:
            raise DataError(f"{ks}: на момент отсечки ({D:%d.%m.%Y} {c - 1:02d}:00) нет значения давления — прогноз построить нельзя. Выберите другую дату.")
        t = pd.DataFrame({"Станция": ks, "Время": F["target_time"], "Час": F["h"]})
        for p in md.PRESSURES:
            m = bundle["models"][f"{ks}|{p}"]
            t[f"P_{p}_прогноз"] = np.maximum(F[f"last_{p}"] + m["k1"].predict(F[m["cols"]]), 0).to_numpy()
            t[f"P_{p}_B2"] = F[f"B2_{p}"].to_numpy()
            t[f"P_{p}_факт"] = F[f"y_{p}"].to_numpy()
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def day_metrics(res):
    """MAPE за сутки для модели и B2 по каждой из 8 целей (если известен факт)."""
    rows = []
    for ks, g in res.groupby("Станция", sort=False):
        for p in md.PRESSURES:
            y = g[f"P_{p}_факт"]
            if y.notna().sum() == 0:
                continue
            rows.append({"Станция": ks, "Давление": f"P_{p}", "MAPE модели, %": md.mape(y, g[f"P_{p}_прогноз"]),
                         "MAPE B2, %": md.mape(y, g[f"P_{p}_B2"]), "MAE модели": md.mae(y, g[f"P_{p}_прогноз"])})
    return pd.DataFrame(rows)


def make_figure(res, ks):
    """График факт / прогноз / B2 для одной станции (FR-10)."""
    g = res[res["Станция"] == ks]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    for ax, p, name in zip(axes, md.PRESSURES, ("Входное давление P_in", "Выходное давление P_out")):
        ax.plot(g["Час"], g[f"P_{p}_прогноз"], "o-", color="black", label="Прогноз модели", markersize=3)
        ax.plot(g["Час"], g[f"P_{p}_B2"], "--", color="gray", label="B2: последнее известное")
        if g[f"P_{p}_факт"].notna().any():
            ax.plot(g["Час"], g[f"P_{p}_факт"], "-", color="tab:red", label="Факт")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[1].set_xlabel("Час суток D+1")
    axes[1].set_xticks(range(0, 24, 2))
    fig.suptitle(f"{ks}: прогноз на {g['Время'].iloc[0]:%d.%m.%Y}")
    fig.tight_layout()
    return fig


def rounded(df, digits=2):
    """Округляет только числовые столбцы (для вывода на экран)."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(digits)
    return out


def to_csv_bytes(res):
    """CSV для Excel: разделитель ';', десятичная запятая, кодировка UTF-8 с BOM."""
    return res.to_csv(index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.3f").encode("utf-8-sig")


def save_outputs(res, D, bundle):
    """Сохраняет CSV, PNG и параметры запуска в results/forecast_ГГГГ-ММ-ДД/ (FR-11, FR-14)."""
    D = pd.Timestamp(D)
    out = cfg.RESULTS_DIR / f"forecast_{D:%Y-%m-%d}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "forecast.csv").write_bytes(to_csv_bytes(res))
    for ks in res["Станция"].unique():
        fig = make_figure(res, ks)
        fig.savefig(out / f"{ks}.png", dpi=110)
        plt.close(fig)
    (out / "params.json").write_text(json.dumps({
        "дата D": f"{D:%Y-%m-%d}", "прогноз на сутки": f"{D + pd.Timedelta(days=1):%Y-%m-%d}",
        "отсечка (часов суток D известно)": bundle["cutoff"], "выборка прогнозируемых суток": split_of(D),
        "время запуска": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="Прогноз давления КС на сутки D+1")
    ap.add_argument("--date", required=True, help="дата D («сегодня»), формат ГГГГ-ММ-ДД")
    args = ap.parse_args()
    try:
        bundle = load_bundle()
        res = forecast_day(args.date, bundle, load_prepared())
        out = save_outputs(res, args.date, bundle)
    except DataError as e:
        print("Ошибка:", e)
        sys.exit(1)
    print(rounded(res).head(10).to_string(index=False))
    print(f"... всего строк: {len(res)} (4 станции x 24 часа), значений давления: {res.shape[0] * 2}")
    m = day_metrics(res)
    if len(m):
        print("\nТочность за сутки (факт известен):\n", rounded(m, 3).to_string(index=False))
    print(f"\nСохранено в: {out}")


if __name__ == "__main__":
    main()
