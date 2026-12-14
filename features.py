"""Построение признаков и выборки «утро суток D -> сутки D+1» (п. 4.5, 4.7 ТЗ).

Главное правило: для суток D используются только данные до времени отсечки
(часы 00:00 ... CUTOFF_HOUR-1 суток D) и более ранние сутки. Данные после отсечки
в признаки не попадают. Это проверяет check_leak.py (AC-08).
"""
import warnings

import numpy as np
import pandas as pd

import config as cfg

HOURS = np.arange(24)
_FF_PRESSURE = ["P_in", "P_out"]
_FF_KS = ["gpa", "tnv", "t_in", "t_out", "p6", "kp20", "schema1", "schema2", "cons"]

SCALAR_COLS = [
    "last_in", "last_out", "dP_last",
    "mean_in_D", "min_in_D", "max_in_D", "std_in_D", "trend_in_D",
    "mean_out_D", "min_out_D", "max_out_D", "std_out_D", "trend_out_D",
    "mean_in_D1", "std_in_D1", "mean_out_D1", "std_out_D1", "dP_mean_D1",
    "gpa_last", "gpa_mean_D", "gpa_mean_D1", "p6_last", "kp20_last", "schema1_last", "schema2_last",
    "tnv_last", "tnv_mean_D", "tnv_mean_D1", "t_in_last", "t_out_last",
    "dow", "month", "is_weekend",
    "cons_last", "cons_mean_D", "cons_mean_D1",
]
HOUR_COLS = ["h", "vin_D", "vin_D1", "vin_D6", "vout_D", "vout_D1", "vout_D6"]
REL_COLS = ["rel_in_D", "rel_in_D1", "rel_in_D6", "rel_out_D", "rel_out_D1", "rel_out_D6"]
CONS_COLS = ["cons_last", "cons_mean_D", "cons_mean_D1"]
FEATURE_COLS = SCALAR_COLS + HOUR_COLS + REL_COLS
FEATURE_COLS_NO_CONS = [c for c in FEATURE_COLS if c not in CONS_COLS]


def prepare_causal(raw):
    """Перенос последнего известного значения вперёд (ffill с лимитом).

    ffill использует только прошлое, поэтому утечки не создаёт.
    Целевые значения (P_in, P_out) сохраняются отдельно без изменений.
    """
    df = raw.copy()
    for c in _FF_PRESSURE:
        df[c + "_ff"] = df[c].ffill(limit=cfg.MAX_FFILL_PRESSURE_H)
    for c in _FF_KS:
        df[c] = df[c].ffill(limit=cfg.MAX_FFILL_KS_H)
    return df


def _extend(df, hours=48):
    """Добавляет пустые часы в конец, чтобы можно было строить сутки D+1 за пределами данных."""
    new_idx = pd.date_range(df.index[0], periods=len(df) + hours, freq="h")
    return df.reindex(new_idx)


def _nm(a, f):
    """Статистика, игнорирующая пропуски; NaN если значений нет."""
    a = a[~np.isnan(a)]
    return f(a) if len(a) else np.nan


def _trend(a):
    a = a[~np.isnan(a)]
    return a[-1] - a[0] if len(a) else np.nan


def build_station_features(df_ff, ks, cutoff=None, days=None):
    """Строит строки «станция, сутки D, час h суток D+1».

    df_ff - результат prepare_causal; days - список дат D (по умолчанию все допустимые).
    Возвращает DataFrame: идентификаторы, признаки, цели y_in/y_out и бейзлайны B1..B3.
    """
    c = cfg.CUTOFF_HOUR if cutoff is None else int(cutoff)
    n_real = len(df_ff)
    df = _extend(df_ff)
    start = df.index[0]
    A = {col: df[col].to_numpy(dtype=float) for col in df.columns}
    if days is None:
        days = pd.date_range(cfg.FIRST_FORECAST_DAY, cfg.LAST_FORECAST_DAY, freq="D")

    S, H, ids = [], [], []
    pin, pout = A["P_in_ff"], A["P_out_ff"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for D in days:
            D = pd.Timestamp(D).normalize()
            i0 = int((D - start) / pd.Timedelta(hours=1))
            if i0 - 6 * 24 < 0 or i0 + 48 > len(df) or i0 + c > n_real:
                continue
            k = slice(i0, i0 + c)          # известные часы суток D
            p1 = slice(i0 - 24, i0)        # сутки D-1 целиком
            last_in, last_out = pin[i0 + c - 1], pout[i0 + c - 1]
            if np.isnan(last_in) or np.isnan(last_out):
                continue  # на момент отсечки нет опорного значения давления
            ki, ko = pin[k], pout[k]
            tgt = D + pd.Timedelta(days=1)
            s = [
                last_in, last_out, last_out - last_in,
                _nm(ki, np.mean), _nm(ki, np.min), _nm(ki, np.max), _nm(ki, np.std), _trend(ki),
                _nm(ko, np.mean), _nm(ko, np.min), _nm(ko, np.max), _nm(ko, np.std), _trend(ko),
                _nm(pin[p1], np.mean), _nm(pin[p1], np.std), _nm(pout[p1], np.mean), _nm(pout[p1], np.std),
                _nm(pout[p1] - pin[p1], np.mean),
                A["gpa"][i0 + c - 1], _nm(A["gpa"][k], np.mean), _nm(A["gpa"][p1], np.mean),
                A["p6"][i0 + c - 1], A["kp20"][i0 + c - 1], A["schema1"][i0 + c - 1], A["schema2"][i0 + c - 1],
                A["tnv"][i0 + c - 1], _nm(A["tnv"][k], np.mean), _nm(A["tnv"][p1], np.mean),
                A["t_in"][i0 + c - 1], A["t_out"][i0 + c - 1],
                tgt.dayofweek, tgt.month, float(tgt.dayofweek >= 5),
                A["cons"][i0 + c - 1], _nm(A["cons"][k], np.mean), _nm(A["cons"][p1], np.mean),
            ]
            known = HOURS < c
            vin_D = np.where(known, pin[i0 + HOURS], np.nan)
            vout_D = np.where(known, pout[i0 + HOURS], np.nan)
            h = np.column_stack([
                HOURS, vin_D, pin[i0 - 24 + HOURS], pin[i0 - 144 + HOURS],
                vout_D, pout[i0 - 24 + HOURS], pout[i0 - 144 + HOURS],
                A["P_in"][i0 + 24 + HOURS], A["P_out"][i0 + 24 + HOURS],   # цели (сырые, без ffill)
            ])
            S.append(s)
            H.append(h)
            ids.append(D)
    if not S:
        return pd.DataFrame()

    S = np.asarray(S, dtype=float)
    H = np.asarray(H, dtype=float)
    nd = len(ids)
    out = pd.DataFrame(np.repeat(S, 24, axis=0), columns=SCALAR_COLS)
    Hf = H.reshape(nd * 24, -1)
    for j, name in enumerate(HOUR_COLS + ["y_in", "y_out"]):
        out[name] = Hf[:, j]
    out["h"] = out["h"].astype(int)
    out.insert(0, "D", np.repeat(pd.to_datetime(ids).values, 24))
    out.insert(0, "ks", ks)
    out.insert(2, "target_time", out["D"] + pd.Timedelta(days=1) + pd.to_timedelta(out["h"], unit="h"))

    for p in ("in", "out"):
        last = out[f"last_{p}"]
        out[f"rel_{p}_D"] = out[f"v{p}_D"] - last
        out[f"rel_{p}_D1"] = out[f"v{p}_D1"] - last
        out[f"rel_{p}_D6"] = out[f"v{p}_D6"] - last
        # бейзлайны (п. 5.2 ТЗ)
        out[f"B2_{p}"] = last                                                    # последнее известное
        out[f"B1_{p}"] = np.where(out["h"] < c, out[f"v{p}_D"], out[f"v{p}_D1"])  # как вчера (последние известные сутки)
        out[f"B3_{p}"] = out[f"v{p}_D6"]                                         # как неделю назад

    td = out["target_time"].dt.normalize()
    out["split"] = np.select(
        [td <= pd.Timestamp(cfg.TRAIN_END), td <= pd.Timestamp(cfg.VAL_END), td <= pd.Timestamp(cfg.TEST_END)],
        ["train", "val", "test"], default="future")
    return out


def build_all_features(prepared_by_ks, cutoff=None, days=None):
    parts = [build_station_features(df, ks, cutoff, days) for ks, df in prepared_by_ks.items()]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)
