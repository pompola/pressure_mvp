"""Проверка отсутствия утечки данных (FR-13, AC-08).

Идея: берём дату D, УДАЛЯЕМ из исходных данных всё, что относится ко времени
после отсечки суток D, заново строим признаки и сравниваем с признаками,
построенными по полным данным. Если хоть один признак изменился — в признаки
попали данные из будущего.

Запуск:  python check_leak.py
"""
import sys

import numpy as np
import pandas as pd

import config as cfg
import data_loader as dl
import features as ft
import models as md

N_DAYS = 25
CHECK_COLS = ft.FEATURE_COLS + ["last_in", "last_out", "B1_in", "B2_in", "B3_in", "B1_out", "B2_out", "B3_out"]


def main():
    try:
        import joblib
        bundle = joblib.load(cfg.MODELS_DIR / "bundle.joblib")
        c = bundle["cutoff"]
    except Exception:
        bundle, c = None, cfg.CUTOFF_HOUR
    raw = dl.load_all_raw()
    full = {ks: ft.prepare_causal(df) for ks, df in raw.items()}
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    all_days = pd.date_range(cfg.FIRST_FORECAST_DAY, cfg.LAST_FORECAST_DAY, freq="D")
    days = sorted(rng.choice(all_days, N_DAYS, replace=False))
    bad, sens_ok, total = 0, 0, 0
    for ks in cfg.STATIONS:
        F_full = ft.build_station_features(full[ks], ks, c, days).set_index(["D", "h"], drop=False)
        for D in days:
            D = pd.Timestamp(D)
            cut_at = D + pd.Timedelta(hours=c)
            trunc = raw[ks].copy()
            trunc.loc[trunc.index >= cut_at] = np.nan                     # «будущего» нет
            F_cut = ft.build_station_features(ft.prepare_causal(trunc), ks, c, [D])
            if F_cut.empty:
                continue
            F_cut = F_cut.set_index(["D", "h"], drop=False)
            a, b = F_full.loc[F_cut.index, CHECK_COLS], F_cut[CHECK_COLS]
            total += 1
            if not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True):
                bad += 1
                diff = [col for col in CHECK_COLS if not np.allclose(a[col].to_numpy(float), b[col].to_numpy(float), equal_nan=True)]
                print(f"УТЕЧКА: {ks}, D={D:%Y-%m-%d}, признаки: {diff}")
            # контроль чувствительности: если убрать ещё и последний известный час, признаки обязаны измениться
            trunc2 = raw[ks].copy()
            trunc2.loc[trunc2.index >= cut_at - pd.Timedelta(hours=1)] = np.nan
            F2 = ft.build_station_features(ft.prepare_causal(trunc2), ks, c, [D])
            if F2.empty or not np.allclose(F2.set_index(["D", "h"], drop=False)[CHECK_COLS].to_numpy(float), a.to_numpy(float), equal_nan=True):
                sens_ok += 1
            if bundle is not None:
                for p in md.PRESSURES:
                    m = bundle["models"][f"{ks}|{p}"]
                    p1 = m["k1"].predict(F_cut[m["cols"]])
                    p2 = m["k1"].predict(F_full.loc[F_cut.index, m["cols"]])
                    if not np.allclose(p1, p2):
                        bad += 1
                        print(f"УТЕЧКА в прогнозе: {ks}, D={D:%Y-%m-%d}, P_{p}")
    print(f"Проверено пар «станция–дата»: {total}; отсечка: часы 00–{c - 1:02d} суток D.")
    print(f"Контроль чувствительности: признаки менялись при удалении часа до отсечки в {sens_ok} из {total} случаев.")
    if bad == 0 and sens_ok > 0:
        print("РЕЗУЛЬТАТ: утечек не найдено — OK.")
        return 0
    print("РЕЗУЛЬТАТ: ПРОВЕРКА НЕ ПРОЙДЕНА." if bad else "РЕЗУЛЬТАТ: тест нечувствителен, проверьте код.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
