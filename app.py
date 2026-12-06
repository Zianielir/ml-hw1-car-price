"""Запуск: streamlit run app.py"""

import io
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
RAW_COLUMNS = [
    "name", "year", "km_driven", "fuel", "seller_type", "transmission",
    "owner", "mileage", "engine", "max_power", "torque", "seats",
]
EDA_PLOTS = {
    "Корреляции Пирсона": (
        "pearson.png",
        "Цена положительно связана с мощностью и крутящим моментом. "
        "Чем старше машина, тем обычно больше пробег.",
    ),
    "Корреляции Спирмена": (
        "spearman.png",
        "Своя реализация дала результаты, близкие к библиотечной. "
        "Связь цены с годом и объёма двигателя с моментом сильнее, чем по Пирсону.",
    ),
    "Корреляции PhiK": (
        "phik.png",
        "PhiK позволяет оценить связи и с категориальными признаками. "
        "Видны связи owner с ценой и годом, fuel и transmission с характеристиками двигателя.",
    ),
    "Цена по категориям": (
        "price_by_category.png",
        "В этой выборке машины с тест-драйва дороже, "
        "а машины от частных продавцов дешевле в среднем.",
    ),
    "Распределения: трейн": (
        "pairplot_train.png",
        "У цены и пробега длинные правые хвосты. Большинство машин имеют 5 мест.",
    ),
    "Распределения: тест": (
        "pairplot_test.png",
        "Распределения трейна и теста в целом похожи.",
    ),
}


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


def example_data():
    return pd.DataFrame([
        ["Mahindra Xylo E4 BS IV", 2010, 168000, "Diesel", "Individual", "Manual",
         "First Owner", "14.0 kmpl", "2498 CC", "112 bhp", "260 Nm at 1800-2200 rpm", 7],
        ["Tata Nexon 1.5 Revotorq XE", 2017, 25000, "Diesel", "Individual", "Manual",
         "First Owner", "21.5 kmpl", "1497 CC", "108.5 bhp", "260Nm@ 1500-2750rpm", 5],
    ], columns=RAW_COLUMNS)


def read_csv(content):
    try:
        data = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", sep=None, engine="python")
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
        raise ValueError("Не удалось прочитать CSV. Нужен файл в UTF-8 с заголовками столбцов.") from error
    data.columns = data.columns.str.strip()
    if data.columns.duplicated().any():
        raise ValueError("Названия столбцов в CSV должны быть уникальными.")
    return data


def prepare_features(data, artifact):
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("В CSV не хватает столбцов: " + ", ".join(missing))
    if data.empty:
        raise ValueError("В CSV есть заголовки, но нет автомобилей для прогноза.")

    features = data[RAW_COLUMNS].copy()
    for column in ["name", "fuel", "seller_type", "transmission", "owner"]:
        features[column] = features[column].astype("string").str.strip().replace("", pd.NA)
        if features[column].isna().any():
            raise ValueError(f"Заполните пропуски в столбце {column}.")
        features[column] = features[column].astype(object)
    features["name"] = features["name"].str.split().str.get(0)

    # Правила разбора совпадают с предобработкой в ноутбуке.
    for column in ["year", "km_driven", "seats", "mileage", "engine", "max_power"]:
        text = features[column].astype("string").str.strip().replace("", pd.NA)
        values = text.str.split(" ").str.get(0) if column in ["mileage", "engine", "max_power"] else text
        numeric = pd.to_numeric(values, errors="coerce").astype(float)
        if (text.notna() & numeric.isna()).any():
            raise ValueError(f"В столбце {column} есть нечисловые значения. Проверьте формат по примеру CSV.")
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError(f"В столбце {column} есть бесконечные значения.")
        features[column] = numeric

    text = features["torque"].astype("string").str.strip().replace("", pd.NA)
    text = text.str.lower().str.replace(",", "", regex=False)
    torque = text.str.extract(r"^\s*(\d+(?:\.\d+)?)", expand=False).astype(float)
    if (text.notna() & torque.isna()).any():
        raise ValueError("Не удалось разобрать torque. Пример значения: 190Nm@ 2000rpm.")
    unit = text.str.extract(r"(nm|kgm)", expand=False)
    features["torque"] = torque.where(unit.ne("kgm").fillna(True), torque * 9.80665)
    features["max_torque_rpm"] = text.str.extract(
        r"(?:@|\bat\b)\s*(?:\d+\s*-\s*)?(\d+)", expand=False
    ).astype(float)

    feature = artifact["feature"]
    features[feature["name"]] = features[feature["source"]] ** 2
    had_missing = features.isna().any().any()
    features = features.fillna(artifact["fill_values"])
    bounds = artifact["clip_bounds"]
    if bounds is not None:
        columns = artifact["clip_columns"]
        features[columns] = features[columns].clip(
            lower=bounds.loc[0.05], upper=bounds.loc[0.95], axis=1
        )
    features = features[artifact["input_columns"]]
    if not np.isfinite(features.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("В CSV есть слишком большие или некорректные числовые значения.")
    return features, had_missing


def predict_prices(data, artifact):
    features, had_missing = prepare_features(data, artifact)
    encoder = artifact["pipeline"].named_steps["encoder"]
    _, one_hot, columns = encoder.transformers_[0]
    unknown_columns = [
        column for column, categories in zip(columns, one_hot.categories_)
        if (~features[column].isin(categories)).any()
    ]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
        prices = artifact["pipeline"].predict(features)
    if not np.isfinite(prices).all():
        raise ValueError("Не удалось получить конечные прогнозы. Проверьте значения признаков.")
    result = data.copy()
    result["predicted_price"] = prices
    return result, had_missing, unknown_columns


def render_predictions(artifact):
    st.subheader("Прогноз по CSV")
    st.write("Одна строка — один автомобиль. Столбец selling_price для прогноза не нужен.")
    sample = example_data()
    st.download_button(
        "Скачать пример CSV", sample.to_csv(index=False).encode("utf-8-sig"),
        "example_cars.csv", mime="text/csv",
    )
    mode = st.radio("Данные для прогноза", ["Загрузить CSV", "Посмотреть пример"], horizontal=True)
    with st.expander("Формат входного файла"):
        st.code(",".join(RAW_COLUMNS), language="text")
        st.write("Разделитель — запятая или точка с запятой; кодировка — UTF-8.")
        st.write("Примеры: mileage — 23.4 kmpl, engine — 1248 CC, max_power — 74 bhp, torque — 190Nm@ 2000rpm.")
        st.caption("Пустые числовые значения заполняются значениями из обучения. Название и категории должны быть заполнены.")
    if mode == "Посмотреть пример":
        data = sample
    else:
        uploaded = st.file_uploader("CSV с характеристиками автомобилей", type="csv", max_upload_size=10)
        if uploaded is None:
            st.info("Загрузите файл или выберите «Посмотреть пример».")
            return
        try:
            data = read_csv(uploaded.getvalue())
        except ValueError as error:
            st.error(str(error))
            return
    try:
        result, had_missing, unknown_columns = predict_prices(data, artifact)
    except ValueError as error:
        st.error(str(error))
        return
    if had_missing:
        st.info("Пропуски в числовых признаках заполнены значениями из обучения.")
    if unknown_columns:
        st.warning("Есть категории, которых не было при обучении, в столбцах: "
                   + ", ".join(unknown_columns) + ". Прогнозы для этих строк стоит проверить отдельно.")
    negative_count = int((result["predicted_price"] < 0).sum())
    if negative_count:
        st.warning(f"Для {negative_count} строк получилась отрицательная цена. "
                   "Это ограничение линейной модели; такие прогнозы нельзя использовать как оценку стоимости.")
    st.success(f"Готово прогнозов: {len(result)}")
    display_columns = ["name", "predicted_price"] + [
        column for column in result.columns if column not in ["name", "predicted_price"]
    ]
    st.dataframe(
        result[display_columns], hide_index=True, width="stretch",
        column_config={"predicted_price": st.column_config.NumberColumn("Прогноз цены", format="%.0f")},
    )
    st.caption("Цена в тех же единицах, что selling_price в исходных данных.")
    st.download_button(
        "Скачать CSV с прогнозами", result.to_csv(index=False).encode("utf-8-sig"),
        "predictions.csv", mime="text/csv",
    )


def render_eda():
    st.subheader("Что видно в данных")
    selected = st.selectbox("График из ноутбука", list(EDA_PLOTS))
    filename, description = EDA_PLOTS[selected]
    st.write(description)
    st.image(ROOT / "images" / filename, caption=selected, width="stretch")


def render_coefficients(artifact):
    st.subheader("Коэффициенты Ridge")
    pipeline = artifact["pipeline"]
    weights = pd.DataFrame({
        "Признак": pipeline.named_steps["encoder"].get_feature_names_out(),
        "Коэффициент": pipeline.named_steps["ridge"].coef_,
    }).sort_values("Коэффициент", key=abs, ascending=False)
    st.write("Коэффициенты относятся к стандартизованным признакам. "
             "Положительный вес повышает прогноз, отрицательный — снижает при неизменных остальных признаках.")
    st.caption("У year и year_square большие встречные веса: эти признаки связаны, "
               "поэтому их вклад в цену нужно рассматривать вместе.")
    hide_year = st.checkbox("Скрыть year и year_square, чтобы рассмотреть остальные признаки")
    filtered = weights[~weights["Признак"].isin(["year", "year_square"])] if hide_year else weights
    count = st.selectbox("Число признаков на графике", ["10", "20", "Все"], index=1)
    shown = filtered if count == "Все" else filtered.head(int(count))
    st.bar_chart(
        shown, x="Признак", y="Коэффициент", horizontal=True, sort=False,
        height=max(350, len(shown) * 25), color="#4878A8",
    )
    with st.expander("Все коэффициенты"):
        st.dataframe(weights, hide_index=True, width="stretch")
        st.caption(f"Свободный член: {pipeline.named_steps['ridge'].intercept_:,.2f}")


def main():
    st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
    st.title("Прогноз цены автомобиля")
    st.caption("Домашняя работа №1 · Ridge с квадратом года · R² на тесте: 0,775")
    try:
        artifact = load_model()
    except Exception:
        logging.exception("Failed to load model.pickle")
        st.error("Не удалось загрузить модель. Попробуйте открыть приложение позже.")
        st.stop()
    predictions, eda, coefficients = st.tabs(["Прогноз цены", "EDA", "Коэффициенты"])
    with predictions:
        render_predictions(artifact)
    with eda:
        render_eda()
    with coefficients:
        render_coefficients(artifact)


if __name__ == "__main__":
    main()
