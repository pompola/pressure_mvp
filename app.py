"""Простое приложение (Streamlit): прогноз давления КС-15, 16, 17, 19 на сутки D+1.

Запуск:  streamlit run app.py
"""
import datetime as dt

import pandas as pd
import streamlit as st

import config as cfg
import forecast as fc
from data_loader import DataError

st.set_page_config(page_title="Прогноз давления КС", layout="wide")


@st.cache_resource(show_spinner=False)
def load_everything():
    """Модели и данные читаются один раз и остаются в памяти."""
    return fc.load_bundle(), fc.load_prepared()


st.title("Прогноз почасового давления на входе и выходе КС")
st.caption("КС-15, КС-16, КС-17, КС-19 · учебный MVP · прогноз на сутки вперёд")

try:
    with st.spinner("Загружаю данные и модели..."):
        bundle, prepared = load_everything()
except DataError as e:
    st.error(str(e))
    st.stop()

cutoff = bundle["cutoff"]
st.write(
    f"Выберите дату **D** («сегодня»). Приложение использует данные суток D до **{cutoff - 1:02d}:00** включительно "
    f"и более ранние сутки и строит прогноз на **сутки D+1** (4 станции × 2 давления × 24 часа = 192 значения)."
)
D = st.date_input(
    "Дата D",
    value=dt.date(2023, 12, 30),
    min_value=pd.Timestamp(cfg.FIRST_FORECAST_DAY).date(),
    max_value=pd.Timestamp(cfg.LAST_FORECAST_DAY).date(),
)

if st.button("Построить прогноз"):
    try:
        with st.spinner("Считаю прогноз..."):
            result = fc.forecast_day(D, bundle, prepared)
            folder = fc.save_outputs(result, D, bundle)
        st.session_state["last"] = (D, result, folder)
    except DataError as e:
        st.session_state.pop("last", None)
        st.error(str(e))

if "last" in st.session_state:
    D0, result, folder = st.session_state["last"]
    target = pd.Timestamp(D0) + pd.Timedelta(days=1)
    st.success(f"Прогноз на {target:%d.%m.%Y} построен. Файлы сохранены в папку: {folder}")
    part = fc.split_of(D0)
    if part == "обучающая":
        st.warning("Эти сутки входят в обучающую выборку: точность на них завышена. Для честной оценки берите даты D с 30.09.2023 по 30.12.2023 (тест).")
    elif part.startswith("вне"):
        st.info("Фактических данных на эти сутки нет — показан только прогноз и правило B2.")

    st.subheader("Таблица прогноза")
    st.dataframe(fc.rounded(result))
    st.download_button("Скачать таблицу (CSV)", data=fc.to_csv_bytes(result),
                       file_name=f"forecast_{target:%Y-%m-%d}.csv", mime="text/csv")

    metrics = fc.day_metrics(result)
    if len(metrics):
        st.subheader("Точность за эти сутки (факт известен)")
        st.dataframe(fc.rounded(metrics, 3))

    st.subheader("Графики по станциям")
    for ks in result["Станция"].unique():
        fig = fc.make_figure(result, ks)
        st.pyplot(fig)
