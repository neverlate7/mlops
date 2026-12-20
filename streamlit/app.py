"""Streamlit-приложение для анализа предсказаний модели цены аренды (Лондон).

Запуск: streamlit run app.py
Принимает CSV с предсказаниями (базовая и новая выборки) и сравнивает распределения.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_BASELINE = DATA_DIR / "baseline_predictions.csv"
DEFAULT_NEW = DATA_DIR / "new_predictions.csv"

PRED_CANDIDATES = ["predicted_price", "prediction", "pred", "predictions"]
TRUE_COLUMN = "price"
GROUP_CANDIDATES = ["room_type", "neighbourhood_cleansed"]
COLORS = {"baseline": "#4C72B0", "new": "#DD8452"}


# ---------- расчёты ----------
def load_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def guess_prediction_column(df: pd.DataFrame):
    for name in PRED_CANDIDATES:
        if name in df.columns:
            return name
    numeric = df.select_dtypes("number").columns.tolist()
    return numeric[-1] if numeric else None


def summary_stats(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return pd.Series({
        "Объектов": len(s),
        "Пропусков": int(s.isna().sum()),
        "Среднее": s.mean(),
        "Медиана": s.median(),
        "Стд. отклонение": s.std(),
        "Минимум": s.min(),
        "P5": s.quantile(0.05),
        "P25": s.quantile(0.25),
        "P75": s.quantile(0.75),
        "P95": s.quantile(0.95),
        "Максимум": s.max(),
    })


def population_stability_index(base: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """PSI по децилям базовой выборки: <0.1 малый сдвиг, 0.1-0.25 средний, >0.25 сильный."""
    base, new = base.dropna(), new.dropna()
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(base, edges)[0] / len(base)
    q = np.histogram(new, edges)[0] / len(new)
    p, q = np.clip(p, 1e-6, None), np.clip(q, 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def quality_metrics(df: pd.DataFrame, pred_col: str):
    if TRUE_COLUMN not in df.columns or pred_col == TRUE_COLUMN:
        return None
    part = df[[TRUE_COLUMN, pred_col]].dropna()
    if part.empty:
        return None
    return {
        "MAE": mean_absolute_error(part[TRUE_COLUMN], part[pred_col]),
        "RMSE": mean_squared_error(part[TRUE_COLUMN], part[pred_col]) ** 0.5,
        "R2": r2_score(part[TRUE_COLUMN], part[pred_col]),
    }


def clip_upper(series: pd.Series, percentile: float) -> pd.Series:
    s = series.dropna()
    return s[s <= s.quantile(percentile / 100)]


# ---------- графики ----------
def histogram(series_map: dict, title: str, percentile: float, density: bool):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    clipped = {k: clip_upper(v, percentile) for k, v in series_map.items()}
    upper = max(c.max() for c in clipped.values())
    lower = min(c.min() for c in clipped.values())
    bins = np.linspace(lower, upper, 41)
    for name, values in clipped.items():
        ax.hist(values, bins=bins, alpha=0.6, density=density, label=name,
                color=COLORS.get(name))
    ax.set_xlabel("Предсказанная цена")
    ax.set_ylabel("Плотность" if density else "Число объектов")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def boxplot(series_map: dict, title: str, percentile: float):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    clipped = [clip_upper(v, percentile) for v in series_map.values()]
    ax.boxplot(clipped, showfliers=False)
    ax.set_xticklabels(list(series_map.keys()))
    ax.set_ylabel("Предсказанная цена")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def group_bar(frames: dict, group_col: str, pred_cols: dict):
    data = pd.DataFrame({
        name: df.groupby(group_col)[pred_cols[name]].mean() for name, df in frames.items()
    }).sort_values(list(frames)[0], ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data.plot.barh(ax=ax, color=[COLORS.get(c) for c in data.columns])
    ax.invert_yaxis()
    ax.set_xlabel("Средняя предсказанная цена")
    ax.set_ylabel("")
    ax.set_title(f"Средний прогноз по полю {group_col}")
    fig.tight_layout()
    return fig


# ---------- интерфейс ----------
def show(container, fig):
    container.pyplot(fig)
    plt.close(fig)



def pick_source(label: str, default_path: Path, key: str):
    uploaded = st.sidebar.file_uploader(label, type="csv", key=key)
    if uploaded is not None:
        return load_csv(uploaded), uploaded.name
    if default_path.exists():
        return load_csv(default_path), f"{default_path.name} (пример)"
    return None, None


def choose_prediction_column(df: pd.DataFrame, label: str, key: str) -> str:
    numeric = df.select_dtypes("number").columns.tolist()
    default = guess_prediction_column(df)
    index = numeric.index(default) if default in numeric else 0
    return st.sidebar.selectbox(label, numeric, index=index, key=key)


def render_single(name: str, df: pd.DataFrame, pred_col: str, percentile: float, density: bool):
    series = pd.to_numeric(df[pred_col], errors="coerce")
    stats_table = summary_stats(series)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов", f"{int(stats_table['Объектов']):,}".replace(",", " "))
    c2.metric("Среднее", f"{stats_table['Среднее']:.1f}")
    c3.metric("Медиана", f"{stats_table['Медиана']:.1f}")
    c4.metric("Стд. отклонение", f"{stats_table['Стд. отклонение']:.1f}")

    left, right = st.columns(2)
    show(left, histogram({name: series}, "Распределение предсказаний", percentile, density))
    show(right, boxplot({name: series}, "Boxplot предсказаний", percentile))

    st.subheader("Статистики")
    st.dataframe(stats_table.to_frame("Значение").style.format("{:.2f}"))

    quality = quality_metrics(df, pred_col)
    if quality:
        st.subheader("Качество (есть истинная цена)")
        q1, q2, q3 = st.columns(3)
        q1.metric("MAE", f"{quality['MAE']:.2f}")
        q2.metric("RMSE", f"{quality['RMSE']:.2f}")
        q3.metric("R²", f"{quality['R2']:.3f}")

    for group_col in GROUP_CANDIDATES:
        if group_col in df.columns:
            with st.expander(f"Средний прогноз по {group_col}"):
                show(st, group_bar({name: df}, group_col, {name: pred_col}))


def render_comparison(base_df, new_df, base_col, new_col, percentile: float, density: bool):
    base = pd.to_numeric(base_df[base_col], errors="coerce")
    new = pd.to_numeric(new_df[new_col], errors="coerce")

    table = pd.DataFrame({"baseline": summary_stats(base), "new": summary_stats(new)})
    table["Δ (new − baseline)"] = table["new"] - table["baseline"]
    table["Δ, %"] = np.where(table["baseline"] != 0,
                             100 * table["Δ (new − baseline)"] / table["baseline"], np.nan)

    ks = stats.ks_2samp(base.dropna(), new.dropna())
    psi = population_stability_index(base, new)

    c1, c2, c3 = st.columns(3)
    c1.metric("Сдвиг среднего", f"{new.mean() - base.mean():+.1f}",
              f"{100 * (new.mean() / base.mean() - 1):+.1f}%")
    c2.metric("KS-статистика", f"{ks.statistic:.3f}", f"p = {ks.pvalue:.3g}", delta_color="off")
    psi_label = "малый" if psi < 0.1 else "средний" if psi < 0.25 else "сильный"
    c3.metric("PSI", f"{psi:.3f}", psi_label, delta_color="off")

    left, right = st.columns(2)
    series_map = {"baseline": base, "new": new}
    show(left, histogram(series_map, "Сравнение распределений", percentile, density))
    show(right, boxplot(series_map, "Сравнение boxplot", percentile))

    st.subheader("Сравнение статистик")
    st.dataframe(table.style.format("{:.2f}"))

    for group_col in GROUP_CANDIDATES:
        if group_col in base_df.columns and group_col in new_df.columns:
            with st.expander(f"Средний прогноз по {group_col}"):
                show(st, group_bar({"baseline": base_df, "new": new_df}, group_col,
                                   {"baseline": base_col, "new": new_col}))


def main():
    st.set_page_config(page_title="Анализ предсказаний цены", layout="wide")
    st.title("Анализ предсказаний модели цены аренды")
    st.caption("Загрузите CSV с предсказаниями базовой и новой выборок. "
               "Без загрузки используются примеры из папки data/.")

    st.sidebar.header("Данные")
    base_df, base_name = pick_source("Базовая выборка (CSV)", DEFAULT_BASELINE, "base")
    new_df, new_name = pick_source("Новая выборка (CSV)", DEFAULT_NEW, "new")

    if base_df is None and new_df is None:
        st.info("Загрузите хотя бы один CSV с колонкой предсказаний.")
        return

    st.sidebar.header("Настройки")
    base_col = choose_prediction_column(base_df, "Колонка предсказаний (baseline)", "base_col") \
        if base_df is not None else None
    new_col = choose_prediction_column(new_df, "Колонка предсказаний (new)", "new_col") \
        if new_df is not None else None
    percentile = st.sidebar.slider("Обрезать хвост на графиках (перцентиль)", 90, 100, 99)
    density = st.sidebar.checkbox("Нормировать гистограммы (плотность)", value=True)

    tabs = st.tabs(["Базовая выборка", "Новая выборка", "Сравнение"])

    with tabs[0]:
        if base_df is None:
            st.warning("Базовая выборка не загружена.")
        else:
            st.write(f"Файл: **{base_name}**")
            render_single("baseline", base_df, base_col, percentile, density)
            with st.expander("Первые строки"):
                st.dataframe(base_df.head(20))

    with tabs[1]:
        if new_df is None:
            st.warning("Новая выборка не загружена.")
        else:
            st.write(f"Файл: **{new_name}**")
            render_single("new", new_df, new_col, percentile, density)
            with st.expander("Первые строки"):
                st.dataframe(new_df.head(20))

    with tabs[2]:
        if base_df is None or new_df is None:
            st.warning("Для сравнения нужны обе выборки.")
        else:
            render_comparison(base_df, new_df, base_col, new_col, percentile, density)


if __name__ == "__main__":
    main()
