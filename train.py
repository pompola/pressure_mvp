"""Подготовка данных, обучение и оценка моделей (FR-01 ... FR-08, FR-13, FR-14).

Запуск:  python train.py            (отсечка из config.py)
         python train.py --cutoff 9  (отсечка другого часа, риск R3)
Результаты: models/bundle.joblib, results/*.csv, results/*.md, results/run_params.json
"""
import argparse
import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn

import config as cfg
import data_loader as dl
import features as ft
import models as md


def acceptance_report(M, raw, F):
    """Автоматическая проверка части критериев приёмки (AC-02 ... AC-07) -> текст markdown."""
    t = M[M["Выборка"] == "test"]
    fmt = lambda x: f"{x:.3f}".replace(".", ",")
    g = lambda ks, p, m: float(t[(t["Станция"] == ks) & (t["Давление"] == p) & (t["Метод"] == m)]["MAPE, %"].iloc[0])
    L = ["# Автоматическая проверка критериев приёмки", "",
         f"Отсечка: часы 00:00–{cfg.CUTOFF_HOUR - 1:02d}:00 суток D известны. Порог MAPE: {str(cfg.MAPE_THRESHOLD).replace(".", ",")}%.", ""]
    dup = sum(int(df.index.duplicated().sum()) for df in raw.values())
    ok_rows = all(len(df) == 26280 for df in raw.values())
    L += [f"- **AC-02** Почасовой датасет четырёх КС: {'выполнен' if dup == 0 and ok_rows else 'НЕ выполнен'} (по 26 280 часов на станцию, дубликатов времени: {dup}).",
          f"- **AC-03** Границы выборок: обучение до {cfg.TRAIN_END}, валидация до {cfg.VAL_END}, тест до {cfg.TEST_END} (по дате прогнозируемых суток) — см. config.py.",
          f"- **AC-04** B1–B3 рассчитаны для всех 8 целей: {'выполнен' if all(t[t['Метод'] == m]['MAPE, %'].notna().all() for m in ('B1', 'B2', 'B3')) else 'НЕ выполнен'}.", ""]
    for ac, p in (("AC-05", "P_in"), ("AC-06", "P_out")):
        k1, b2 = g("КС-15", p, "K1"), g("КС-15", p, "B2")
        ok = k1 <= cfg.MAPE_THRESHOLD and k1 <= b2
        L.append(f"- **{ac}** {p} КС-15: K1 = {fmt(k1)}%, B2 = {fmt(b2)}% → {'выполнен' if ok else 'НЕ выполнен'} (требуется ≤ {str(cfg.MAPE_THRESHOLD).replace(".", ",")}% и ≤ B2).")
    L += ["", "> Если порог 2,0% не достигнут, но K1 не хуже B2, по п. 3.3 ТЗ результат фиксируется с анализом причин. "
          "Ориентиры из Приложения Б ТЗ (B2 = 1,85% и 1,62% для КС-15) получены для отсечки в конце суток D "
          "(`python train.py --cutoff 24`); сравнение двух отсечек — в docs/СРАВНЕНИЕ_ОТСЕЧЕК.md.", "",
          "- **AC-07** Остальные 6 целей (MAPE на тесте, ориентир ≤ 2,0% и не хуже B2):", "",
          "| Станция | Давление | K1, % | B2, % | ≤ 2,0% | не хуже B2 |", "|---|---|---|---|---|---|"]
    for ks in cfg.STATIONS:
        for p in ("P_in", "P_out"):
            if ks == "КС-15":
                continue
            k1, b2 = g(ks, p, "K1"), g(ks, p, "B2")
            L.append(f"| {ks} | {p} | {fmt(k1)} | {fmt(b2)} | {'да' if k1 <= cfg.MAPE_THRESHOLD else 'нет'} | {'да' if k1 <= b2 else 'нет'} |")
    L += ["", "Остальные критерии (AC-01, AC-08–AC-11) проверяются вручную по README и командой `python check_leak.py`."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", type=int, default=cfg.CUTOFF_HOUR, help="сколько часов суток D известно (10 = данные до 09:00)")
    args = ap.parse_args()
    cfg.CUTOFF_HOUR = args.cutoff
    t0 = time.time()
    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    cfg.MODELS_DIR.mkdir(exist_ok=True)

    print("1/5 Загрузка и проверка данных ...")
    raw = dl.load_all_raw()
    q = dl.quality_report(raw)
    q.to_csv(cfg.RESULTS_DIR / "data_quality_report.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    long = pd.concat([df.assign(Станция=ks) for ks, df in raw.items()]).rename_axis("Время").reset_index()
    long.to_csv(cfg.RESULTS_DIR / "dataset_hourly.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    print(f"    почасовой датасет: {len(long)} строк -> results/dataset_hourly.csv")

    print("2/5 Построение признаков (сутки D -> сутки D+1) ...")
    prepared = {ks: ft.prepare_causal(df) for ks, df in raw.items()}
    F = ft.build_all_features(prepared, cutoff=args.cutoff)
    print("    строк по выборкам:", F["split"].value_counts().to_dict())

    print("3/5 Обучение моделей (8 целей) ...")
    bundle = md.train_all(F, args.cutoff)

    print("4/5 Оценка на валидации и тесте ...")
    Fp = md.add_predictions(bundle, F[F["split"].isin(["val", "test"])])
    M = md.metrics_table(Fp)
    out = lambda df, name: df.to_csv(cfg.RESULTS_DIR / name, index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.4f")
    out(M, "metrics.csv")
    out(md.metrics_by_hour(Fp), "metrics_by_hour.csv")
    S = md.summary_table(M)
    out(S, "metrics_summary.csv")

    print("5/5 Сохранение ...")
    joblib.dump(bundle, cfg.MODELS_DIR / "bundle.joblib")
    (cfg.RESULTS_DIR / "acceptance_check.md").write_text(acceptance_report(M, raw, F), encoding="utf-8")
    params = {"дата запуска": datetime.now().isoformat(timespec="seconds"), "отсечка (часов суток D известно)": args.cutoff,
              "обучение до": cfg.TRAIN_END, "валидация до": cfg.VAL_END, "тест до": cfg.TEST_END,
              "random_state": cfg.RANDOM_STATE, "python": platform.python_version(), "pandas": pd.__version__,
              "numpy": np.__version__, "scikit-learn": sklearn.__version__, "время работы, с": round(time.time() - t0, 1),
              "выбранные параметры K1": {k: v["k1_params"] for k, v in bundle["models"].items()},
              "выбранные alpha K2": {k: v["k2_alpha"] for k, v in bundle["models"].items()}}
    (cfg.RESULTS_DIR / "run_params.json").write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")

    t = M[M["Выборка"] == "test"]
    piv = t.pivot_table(index=["Станция", "Давление"], columns="Метод", values="MAPE, %")[md.METHODS]
    print("\nMAPE на тесте, %:\n", piv.round(3).to_string())
    print("\nСреднее MAPE по 8 целям (M5):\n", S.to_string(index=False))
    print(f"\nГотово за {time.time() - t0:.0f} с. Подробности: папка results/")


if __name__ == "__main__":
    main()
