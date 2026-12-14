"""Метрики, бейзлайны B1-B3 и модели K1 (бустинг), K2 (Ridge) — п. 5 ТЗ."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg
import features as ft

PRESSURES = ("in", "out")
# Столбцы признаков, которые берутся из файла КС / фидеров: если у станции они почти пустые - исключаются (п. 4.3, №4)
STATION_DEPENDENT = [c for c in ft.FEATURE_COLS if c.split("_")[0] in ("gpa", "p6", "kp20", "schema1", "schema2", "tnv", "t", "cons")]

K1_GRID = [
    dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0),
    dict(max_iter=400, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=2.0),
    dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=3.0),
    dict(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50),
]
K2_GRID = [1.0, 10.0, 100.0]
METHODS = ["B1", "B2", "B3", "K1", "K2", "K1 без потребления"]


# ----------------------------- метрики (M1-M3) --------------------------------
def _mask(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return ~np.isnan(y) & ~np.isnan(p) & (y > cfg.P_MIN_VALID)


def mape(y, p):
    m = _mask(y, p)
    return float(np.mean(np.abs(np.asarray(p)[m] - np.asarray(y)[m]) / np.asarray(y)[m]) * 100) if m.any() else np.nan


def mae(y, p):
    m = _mask(y, p)
    return float(np.mean(np.abs(np.asarray(p)[m] - np.asarray(y)[m]))) if m.any() else np.nan


def rmse(y, p):
    m = _mask(y, p)
    return float(np.sqrt(np.mean((np.asarray(p)[m] - np.asarray(y)[m]) ** 2))) if m.any() else np.nan


# ----------------------------- обучение ---------------------------------------
def usable_columns(train_df, cols, drop_cols=()):
    """Исключает признаки станции с долей пропусков > 50% на обучающей части (п. 4.3, №4)."""
    keep = []
    for c in cols:
        if c in drop_cols:
            continue
        if c in STATION_DEPENDENT and train_df[c].isna().mean() > cfg.MAX_EMPTY_SHARE:
            continue
        keep.append(c)
    return keep


def _k1(params):
    return HistGradientBoostingRegressor(random_state=cfg.RANDOM_STATE, early_stopping=False, **params)


def _k2(alpha):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha, random_state=cfg.RANDOM_STATE))


def _xy(df, p, cols):
    ok = df[f"y_{p}"].notna() & df[f"last_{p}"].notna()
    d = df[ok]
    return d[cols], (d[f"y_{p}"] - d[f"last_{p}"]).to_numpy(), d


def train_all(F, cutoff, log=print):
    """Обучает по 8 моделей K1, K2 и K1 без потребления (4 станции x 2 давления).

    Цель — поправка к B2: y - последнее известное давление. Гиперпараметры выбираются
    по MAPE на валидации; тест здесь не используется.
    """
    bundle = {"cutoff": cutoff, "sklearn": sklearn.__version__, "models": {}}
    for ks in F["ks"].unique():
        Fk = F[F["ks"] == ks]
        tr, va = Fk[Fk["split"] == "train"], Fk[Fk["split"] == "val"]
        cols = usable_columns(tr, ft.FEATURE_COLS)
        cols_nc = [c for c in cols if c not in ft.CONS_COLS]
        for p in PRESSURES:
            Xtr, ytr, _ = _xy(tr, p, cols)
            Xva, _, dva = _xy(va, p, cols)
            score = lambda m, c: mape(dva[f"y_{p}"], dva[f"last_{p}"] + m.predict(dva[c]))
            best1 = min(((score(m, cols), i, m) for i, m in ((i, _k1(g).fit(Xtr, ytr)) for i, g in enumerate(K1_GRID))), key=lambda t: t[0])
            best2 = min(((score(m, cols), a, m) for a, m in ((a, _k2(a).fit(Xtr, ytr)) for a in K2_GRID)), key=lambda t: t[0])
            Xtr_nc, ytr_nc, _ = _xy(tr, p, cols_nc)
            k1nc = _k1(K1_GRID[best1[1]]).fit(Xtr_nc, ytr_nc)
            bundle["models"][f"{ks}|{p}"] = {
                "k1": best1[2], "k2": best2[2], "k1nc": k1nc,
                "cols": cols, "cols_nc": cols_nc,
                "k1_params": K1_GRID[best1[1]], "k2_alpha": best2[1],
                "val_mape_k1": best1[0], "val_mape_k2": best2[0],
            }
            log(f"  {ks} P_{p}: K1 (набор параметров №{best1[1] + 1}) val MAPE {best1[0]:.3f}% | K2 (alpha={best2[1]}) val MAPE {best2[0]:.3f}%")
    return bundle


def add_predictions(bundle, F):
    """Добавляет столбцы с прогнозами K1_in, K1_out, K2_*, K1nc_* (давление, не поправка)."""
    out = F.copy()
    for name in ("K1_in", "K1_out", "K2_in", "K2_out", "K1nc_in", "K1nc_out"):
        out[name] = np.nan
    for ks in out["ks"].unique():
        idx = out.index[out["ks"] == ks]
        for p in PRESSURES:
            m = bundle["models"][f"{ks}|{p}"]
            sub = out.loc[idx]
            last = sub[f"last_{p}"]
            out.loc[idx, f"K1_{p}"] = np.maximum(last + m["k1"].predict(sub[m["cols"]]), 0)
            out.loc[idx, f"K2_{p}"] = np.maximum(last + m["k2"].predict(sub[m["cols"]]), 0)
            out.loc[idx, f"K1nc_{p}"] = np.maximum(last + m["k1nc"].predict(sub[m["cols_nc"]]), 0)
    return out


# ----------------------------- таблицы метрик ---------------------------------
_COL = {"B1": "B1", "B2": "B2", "B3": "B3", "K1": "K1", "K2": "K2", "K1 без потребления": "K1nc"}


def metrics_table(Fp):
    """Метрики M1-M3 для валидации и теста по каждой из 8 целей и каждому методу."""
    rows = []
    for split in ("val", "test"):
        for ks, g in Fp[Fp["split"] == split].groupby("ks"):
            for p in PRESSURES:
                for meth in METHODS:
                    pred = g[f"{_COL[meth]}_{p}"]
                    rows.append({"Выборка": split, "Станция": ks, "Давление": f"P_{p}", "Метод": meth,
                                 "n часов": int(_mask(g[f"y_{p}"], pred).sum()),
                                 "MAPE, %": mape(g[f"y_{p}"], pred), "MAE": mae(g[f"y_{p}"], pred), "RMSE": rmse(g[f"y_{p}"], pred)})
    return pd.DataFrame(rows)


def metrics_by_hour(Fp):
    """M4: MAPE на тесте отдельно для каждого часа суток D+1."""
    rows = []
    for ks, g in Fp[Fp["split"] == "test"].groupby("ks"):
        for p in PRESSURES:
            for meth in ("B2", "K1"):
                for h, gh in g.groupby("h"):
                    rows.append({"Станция": ks, "Давление": f"P_{p}", "Метод": meth, "Час": int(h),
                                 "MAPE, %": mape(gh[f"y_{p}"], gh[f"{_COL[meth]}_{p}"])})
    return pd.DataFrame(rows)


def summary_table(M):
    """M5: среднее MAPE по 4 станциям и 8 переменным для каждого метода."""
    s = M.groupby(["Выборка", "Метод"])["MAPE, %"].mean().unstack("Метод")[METHODS]
    return s.round(3).reset_index().rename(columns={"Выборка": "Выборка (среднее MAPE по 8 целям, %)"})
