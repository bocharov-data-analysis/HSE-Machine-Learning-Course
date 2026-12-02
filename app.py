import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


project_dir = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (project_dir / "ridge_pipeline.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda_data():
    return pd.read_csv(project_dir / "eda_train.csv")


def get_model():
    try:
        return load_model()
    except Exception as error:
        st.error(f"Не удалось загрузить модель: {error}")
        return None


def prepare_inputs(cars, features):
    missing = [name for name in features if name not in cars.columns]
    if missing:
        raise ValueError("В файле отсутствуют столбцы: " + ", ".join(missing))

    inputs = cars[features].copy()
    if inputs.empty or inputs.isna().any().any():
        raise ValueError("Добавь хотя бы одну машину и заполни все признаки каждой строки.")

    numeric_cols = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
    try:
        for name in numeric_cols:
            inputs[name] = pd.to_numeric(inputs[name])
    except (ValueError, TypeError) as error:
        raise ValueError("Числовые признаки должны содержать числа без единиц измерения.") from error

    if not np.isfinite(inputs[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Числовые признаки должны содержать конечные числа.")
    return inputs


def show_prediction():
    st.header("Предсказание стоимости")
    st.write("Загрузи CSV с характеристиками машин. В примере ниже показан формат данных.")

    path = project_dir / "example_car.csv"
    if path.is_file():
        st.download_button("Пример формата ввода", path.read_bytes(), path.name, "text/csv")
    else:
        st.warning(f"Файл {path.name} не найден.")

    uploaded_file = st.file_uploader("CSV с характеристиками автомобилей", type="csv")
    if uploaded_file is None:
        return  # Останавливаем только эту функцию, а не все приложение.

    try:
        cars = pd.read_csv(uploaded_file)
    except (ValueError, UnicodeError):
        st.error("Проверь формат файла. Нужен CSV в UTF-8 с названиями столбцов в первой строке.")
        return

    model = get_model()
    if model is None:
        return

    features = model.feature_names_in_.tolist()
    try:
        inputs = prepare_inputs(cars, features)
        predictions = model.predict(inputs)
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return

    results = inputs.copy()
    results.insert(0, "Прогноз цены", predictions.round(2))
    st.success(f"Получено прогнозов: {len(results)}")
    st.dataframe(results, hide_index=True)
    st.download_button(
        "Скачать результаты", results.to_csv(index=False).encode("utf-8"),
        "predictions.csv", "text/csv",
    )


def show_correlation_matrix(data):
    st.subheader("Матрица корреляций Пирсона")
    corr = data.corr(numeric_only=True)
    if corr.empty:
        st.warning("Нет числовых данных для расчета корреляций.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    heatmap = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    positions = range(len(corr.columns))
    ax.set_xticks(positions, corr.columns, rotation=45, ha="right")
    ax.set_yticks(positions, corr.index)
    for i in positions:
        for j in positions:
            value = corr.iloc[i, j]
            label = f"{value:.2f}" if np.isfinite(value) else "-"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if abs(value) > 0.65 else "black")
    fig.colorbar(heatmap, ax=ax, label="Коэффициент корреляции")
    fig.tight_layout()
    st.pyplot(fig, width=600)
    plt.close(fig)
    st.caption("Корреляции числовых столбцов, включая целевую переменную и seats")


def show_eda():
    st.header("Разведочный анализ данных (EDA)")
    st.write("Основные графики по очищенной тренировочной выборке.")

    if (project_dir / "eda_train.csv").is_file():
        try:
            data = load_eda_data()
            required = ["selling_price", "year", "max_power"]
            if not set(required).issubset(data.columns) or data.empty:
                raise ValueError("В eda_train.csv нет необходимых данных.")
            left, right = st.columns(2)
            with left:
                st.subheader("Распределение цен")
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(data["selling_price"].dropna(), bins=40, color="steelblue", edgecolor="white")
                ax.set_xlabel("Цена автомобиля")
                ax.set_ylabel("Количество автомобилей")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with right:
                st.subheader("Цена и год выпуска")
                median_price = data.groupby("year")["selling_price"].median().sort_index()
                st.line_chart(median_price.rename("Медианная цена"))
                st.caption("Медианная цена автомобилей для каждого года выпуска.")

            st.subheader("Цена и мощность двигателя")
            st.scatter_chart(data, x="max_power", y="selling_price")
            st.caption("Каждая точка - один автомобиль из тренировочной выборки.")

            st.divider()
            show_correlation_matrix(data)
        except (ValueError, TypeError) as error:
            st.warning(f"Не удалось построить графики: {error}")
    else:
        st.info("Нет eda_train.csv в рабочей дирректории. Полный отчет доступен ниже.")

    st.divider()
    st.subheader("Полный Data Profiling Report")
    report_path = project_dir / "data_profile_report.html"
    if report_path.is_file():
        st.caption("Исходный HTML-отчет из ноутбука: распределения, пропуски, корреляции и другие характеристики данных.")
        # Отчет может быть большим, поэтому загружаем его только по запросу.
        if st.checkbox("Показать полный интерактивный отчет"):
            if hasattr(st, "iframe"):
                st.iframe(report_path, height=800)
            else:
                # Совместимость с более ранними версиями Streamlit.
                import streamlit.components.v1 as components
                components.html(report_path.read_text(encoding="utf-8"), height=800, scrolling=True)
    else:
        st.warning("Файл data_profile_report.html не найден.")


def get_coefficients(model):
    # Имена признаков после OneHotEncoder должны соответствовать весам Ridge.
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    ridge = model.named_steps["ridge"]
    coefficients = pd.Series(ridge.coef_.ravel(), index=feature_names, name="Коэффициент")
    return coefficients.sort_values(key=abs, ascending=False)


def show_coefficients():
    st.header("Коэффициенты Ridge-регрессии")
    model = get_model()
    if model is None:
        return

    coefficients = get_coefficients(model)
    ridge = model.named_steps["ridge"]
    st.metric("Коэффициент регуляризации (alpha)", f"{ridge.alpha:g}")
    st.write("Признаки отсортированы по абсолютной величине коэффициента.")

    plot_data = coefficients.iloc[::-1]
    colors = ["#2878b5" if value >= 0 else "#d95f59" for value in plot_data]
    fig, ax = plt.subplots(figsize=(9, max(4, len(plot_data) * 0.32)))
    ax.barh(plot_data.index, plot_data.values, color=colors)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Коэффициент Ridge")
    ax.ticklabel_format(axis="x", style="plain")
    fig.tight_layout()
    st.pyplot(fig, width=800)
    plt.close(fig)

    st.caption("Синий - положительный вес, красный - отрицательный. После кодирования все признаки стандартизированы, поэтому модули весов можно сравнивать. Вес отражает связь с прогнозом при прочих равных, а не причинное влияние.")
    st.dataframe(coefficients.to_frame(), hide_index=False)


def main():
    st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
    st.title("Прогноз цены автомобиля")
    st.caption("Машинное обучение · Ridge-регрессия")

    prediction_tab, eda_tab, coefficients_tab = st.tabs([
        "Предсказание", "Анализ данных (EDA)", "Коэффициенты Ridge"
    ])
    with prediction_tab:
        show_prediction()
    with eda_tab:
        show_eda()
    with coefficients_tab:
        show_coefficients()


if __name__ == "__main__":
    main()
