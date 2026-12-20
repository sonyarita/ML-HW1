import json
from pathlib import Path
import pickle

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
BLUE = "#227C81"
RED = "#BD5048"

COLUMN_LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег",
    "mileage": "Топливная экономичность",
    "engine": "Объём двигателя",
    "max_power": "Мощность",
    "fuel": "Топливо",
    "seller_type": "Продавец",
    "transmission": "Коробка передач",
    "owner": "Владельцы",
    "seats": "Число мест",
}
CATEGORY_LABELS = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "Dealer": "Дилер",
    "Individual": "Частное лицо",
    "Trustmark Dealer": "Сертифицированный дилер",
    "Automatic": "Автомат",
    "Manual": "Механика",
    "First Owner": "Первый владелец",
    "Second Owner": "Второй владелец",
    "Third Owner": "Третий владелец",
    "Fourth & Above Owner": "Четвёртый или следующий владелец",
    "Test Drive Car": "Автомобиль для тест-драйва",
}


@st.cache_resource
def load_model():
    with (ROOT / "ridge_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_summary():
    return json.loads((ROOT / "eda_summary.json").read_text(encoding="utf-8"))


def category_picker(column, options, default):
    return st.selectbox(
        COLUMN_LABELS[column],
        options,
        index=options.index(default),
        format_func=lambda value: CATEGORY_LABELS.get(value, str(value)),
    )


def feature_label(feature):
    group, name = feature.split("__", maxsplit=1)
    if group == "num":
        return COLUMN_LABELS[name]

    for column, label in COLUMN_LABELS.items():
        prefix = column + "_"
        if name.startswith(prefix):
            value = name.removeprefix(prefix)
            return f"{label} · {CATEGORY_LABELS.get(value, value)}"
    return name


st.set_page_config(page_title="Цена автомобиля", page_icon="🚗", layout="wide")
st.title("Цена автомобиля")

artifact = load_model()
pipeline = artifact["pipeline"]
transformer = pipeline.named_steps["columntransformer"]
encoder = transformer.named_transformers_["cat"]
category_cols = next(cols for name, _, cols in transformer.transformers_ if name == "cat")
categories = {
    column: values.tolist()
    for column, values in zip(category_cols, encoder.categories_)
}
summary = load_summary()

estimate_tab, data_tab = st.tabs(["Прогноз", "Данные и модель"])

with estimate_tab:
    with st.form("car"):
        left, right = st.columns(2, gap="large")
        with left:
            year = st.number_input(
                "Год выпуска",
                min_value=summary["year_min"],
                max_value=summary["year_max"],
                value=2015,
                step=1,
            )
            km_driven = st.number_input("Пробег, км", min_value=0, value=70000, step=1000)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248, step=50)
            max_power = st.number_input("Мощность, bhp", min_value=0.0, value=82.0)
            mileage = st.number_input(
                "Топливная экономичность, км/л или км/кг",
                min_value=0.0,
                value=20.0,
            )
        with right:
            fuel = category_picker("fuel", categories["fuel"], "Diesel")
            seller_type = category_picker("seller_type", categories["seller_type"], "Individual")
            transmission = category_picker("transmission", categories["transmission"], "Manual")
            owner = category_picker("owner", categories["owner"], "First Owner")
            seats = category_picker("seats", categories["seats"], 5)
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = pd.DataFrame([{
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": seats,
        }])
        car = car[artifact["feature_columns"]]
        prediction = pipeline.predict(car)[0]
        formatted = f"{prediction:,.0f}".replace(",", " ")
        st.metric("Прогноз цены", formatted)
        st.caption("Цена в единицах учебного датасета.")

with data_tab:
    st.caption(f"Графики по обучающей выборке после удаления дублей · {summary['train_rows']:,} строк".replace(",", " "))
    left, right = st.columns(2, gap="large")

    price_bins = pd.DataFrame(summary["price_bins"])
    price_histogram = alt.Chart(price_bins).mark_bar(color=BLUE).encode(
        x=alt.X("interval:N", title="Цена, тыс.", sort=price_bins["interval"].tolist()),
        y=alt.Y("count:Q", title="Число машин"),
        tooltip=[alt.Tooltip("interval:N", title="Цена, тыс."), alt.Tooltip("count:Q", title="Машин")],
    )
    with left:
        st.subheader("Распределение цен")
        st.altair_chart(price_histogram, width="stretch")

    median_prices = pd.DataFrame(summary["transmission_prices"])
    median_prices["label"] = median_prices["transmission"].map(CATEGORY_LABELS)
    median_prices["price_thousands"] = median_prices["median"] / 1000
    gearbox_chart = alt.Chart(median_prices).mark_bar(color=BLUE).encode(
        x=alt.X("label:N", title=None),
        y=alt.Y("price_thousands:Q", title="Медианная цена, тыс."),
        tooltip=[alt.Tooltip("label:N", title="Коробка"), alt.Tooltip("median:Q", title="Медианная цена")],
    )
    with right:
        st.subheader("Цена по коробке передач")
        st.altair_chart(gearbox_chart, width="stretch")

    st.subheader("Коэффициенты Ridge")
    feature_names = transformer.get_feature_names_out()
    coefficients = pd.DataFrame({
        "feature": [feature_label(name) for name in feature_names],
        "weight": pipeline.named_steps["ridge"].coef_,
    })
    coefficients["absolute_weight"] = coefficients["weight"].abs()
    coefficients = coefficients.sort_values("absolute_weight", ascending=False)
    weights_chart = alt.Chart(coefficients).mark_bar().encode(
        x=alt.X("weight:Q", title="Коэффициент"),
        y=alt.Y("feature:N", title=None, sort=coefficients["feature"].tolist()),
        color=alt.condition(alt.datum.weight >= 0, alt.value(BLUE), alt.value(RED)),
        tooltip=[
            alt.Tooltip("feature:N", title="Признак"),
            alt.Tooltip("weight:Q", title="Коэффициент", format=".0f"),
        ],
    ).properties(height=540)
    st.altair_chart(weights_chart, width="stretch")
    st.caption("Числовые признаки стандартизированы. Вес категории показывает отличие от базовой категории.")
