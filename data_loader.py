"""Загрузка и первичная очистка данных (FR-01, п. 4.3, 4.5 ТЗ)."""
import unicodedata

import numpy as np
import pandas as pd

import config as cfg


class DataError(Exception):
    """Понятная пользователю ошибка с данными (NFR-08)."""


def _nfc(s):
    return unicodedata.normalize("NFC", s)


def find_file(name):
    """Ищет файл по имени в папке data/ (включая вложенные папки).

    Так не важно, как именно распакован архив: достаточно положить его в data/.
    Имена сравниваются в нормализованном виде (на macOS кириллица хранится иначе).
    """
    if not cfg.DATA_DIR.exists():
        raise DataError(f"Папка с данными не найдена: {cfg.DATA_DIR}. Распакуйте архив проекта в папку data/.")
    target = _nfc(name)
    for p in cfg.DATA_DIR.rglob("*"):
        if p.is_file() and _nfc(p.name) == target:
            return p
    raise DataError(f"Файл «{name}» не найден в папке {cfg.DATA_DIR}. Распакуйте в неё архив проекта целиком.")


def read_csv(path, decimal):
    """Единые параметры чтения: разделитель ';', NULL как пропуск, BOM в заголовке."""
    return pd.read_csv(path, sep=";", decimal=decimal, na_values=["NULL"], encoding="utf-8-sig")


def hourly_index():
    return pd.date_range(cfg.HOURLY_START, cfg.HOURLY_END, freq="h")


def _pressure_series(kind, obj):
    """Факт давления (P_Fact) объекта из Автоплана на почасовой сетке. Значения <= 1 -> NaN."""
    df = read_csv(find_file(cfg.PRESSURE_FILES[kind]), decimal=".")
    df["Data"] = pd.to_datetime(df["Data"])
    s = df[df["Object"] == obj].drop_duplicates("Data").set_index("Data")["P_Fact"].sort_index()
    s = s.reindex(hourly_index())
    return s.where(s > cfg.P_MIN_VALID)


def load_station_raw(ks):
    """Сырой почасовой ряд станции БЕЗ переноса значений вперёд.

    Столбцы: P_in, P_out, gpa, tnv, t_in, t_out, p6, kp20, schema1, schema2, cons.
    Перенос значений вперёд (ffill) делается отдельно в features.prepare_causal,
    чтобы проверка на утечку могла обрезать сырые данные.
    """
    if ks not in cfg.STATIONS:
        raise DataError(f"Неизвестная станция: {ks}")
    st = cfg.STATIONS[ks]
    idx = hourly_index()
    out = pd.DataFrame(index=idx)
    out["P_in"] = _pressure_series("in", st["object"])
    out["P_out"] = _pressure_series("out", st["object"])

    k = read_csv(find_file(st["ks_file"]), decimal=",")
    k["DateTime"] = pd.to_datetime(k["DateTime"])
    k = k.drop_duplicates("DateTime").set_index("DateTime").sort_index()
    for name, col in cfg.KS_FEATURES.items():
        out[name] = pd.to_numeric(k[col], errors="coerce").reindex(idx)

    f = read_csv(find_file(st["feeders_file"]), decimal=",")
    f["Data"] = pd.to_datetime(f["Data"])
    f = f.drop_duplicates("Data").set_index("Data").sort_index()
    out["cons"] = f.sum(axis=1, min_count=1).reindex(idx)
    return out


def load_all_raw(stations=None):
    return {ks: load_station_raw(ks) for ks in (stations or cfg.STATIONS)}


def quality_report(raw_by_ks):
    """Отчёт о качестве данных (п. 4.5, шаг 8): пропуски, дубликаты, шаг времени, аномалии."""
    rows = []
    for ks, df in raw_by_ks.items():
        st = cfg.STATIONS[ks]
        k = read_csv(find_file(st["ks_file"]), decimal=",")
        k["DateTime"] = pd.to_datetime(k["DateTime"])
        step = k["DateTime"].sort_values().diff().dropna().dt.total_seconds() / 3600
        raw_p = read_csv(find_file(cfg.PRESSURE_FILES["in"]), decimal=".")
        raw_p = raw_p[raw_p["Object"] == st["object"]]
        rows.append({
            "Станция": ks,
            "Часов в почасовом ряду": len(df),
            "Файл КС: строк": len(k),
            "Файл КС: дубликатов времени": int(k["DateTime"].duplicated().sum()),
            "Файл КС: самый частый шаг, ч": float(step.mode().iloc[0]) if len(step) else np.nan,
            "Автоплан: дубликатов времени": int(raw_p["Data"].duplicated().sum()),
            "P_in: часов без факта": int(df["P_in"].isna().sum()),
            "P_out: часов без факта": int(df["P_out"].isna().sum()),
            "P_in: аномалий (<=1) в исходных данных": int((raw_p["P_Fact"] <= cfg.P_MIN_VALID).sum()),
            "Потребление: часов без данных": int(df["cons"].isna().sum()),
            "Потребление: доля нулевых часов, %": round(float((df["cons"] == 0).mean() * 100), 1),
            "Доля часов P_out = P_in, %": round(float(((df["P_in"] - df["P_out"]).abs() < 1e-9).mean() * 100), 1),
            "T_avo (исключён): пропуски в файле КС, %": round(float(k["T_avo"].isna().mean() * 100), 1),
            "PNA (исключён): пропуски в файле КС, %": round(float(k["PNA"].isna().mean() * 100), 1),
            **{f"Пропуски {c}, %": round(float(df[c].isna().mean() * 100), 1) for c in cfg.KS_FEATURES},
        })
    return pd.DataFrame(rows)
