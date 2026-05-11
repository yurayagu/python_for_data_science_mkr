"""МКР з Python for Data Science — наскрізний кейс «Метеослужба».

ШАБЛОН ДЛЯ СТУДЕНТА. Заповніть кожен пункт у блоках 1–4 та допишіть
ВИСНОВКИ у docstring наприкінці файлу.

Перед запуском скрипта підніміть СВІЙ Docker-контейнер з MySQL:

    docker pull <DOCKER_USER>/pfds-mkr-g<N>-<NN>
    docker run -d -p 3306:3306 --name mkr <DOCKER_USER>/pfds-mkr-g<N>-<NN>

(g<N>-<NN> — ваші група і номер у журналі, видається викладачем)

Потім чекайте ~30 секунд на ініціалізацію MySQL і запускайте:

    python solution.py

Графіки зберігаються в підпапку `plots/` поряд зі скриптом.
"""

# ====================================================================
# Прізвище, ім'я, по батькові: Ягуста Юрій Олександрович
# Група:                       ЗК-31
# Дата виконання:              05.05.2026
# ====================================================================

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 12, delay: float = 2.5) -> pd.DataFrame:
    """Підключитися до MySQL і завантажити таблицю observations.

    MySQL-контейнер на старті виконує LOAD DATA INFILE, що займає
    ~20–30 секунд. Тому робимо retry-цикл — перші спроби очікувано
    падають з OperationalError (server not ready).
    """
    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(url)
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except OperationalError:
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Unreachable")


# ====================================================================
# БЛОК 1. NumPy (15 балів)
# ====================================================================
# Працюємо з СИРИМИ даними (до очищення в Pandas). Використовуємо
# тільки numpy-арифметику, без pandas-арифметики.

def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    T = df_raw['temperature_c'].values
    RH = df_raw['humidity_pct'].values
    WS = df_raw['wind_speed_ms'].values

    # 1) Побудувати np.array apparent temperature за формулою:
    #    T_app = T - (100 - RH) / 5
    #    Працюйте з temperature_c і humidity_pct як з np.array.
    apparent = T - (100 - RH) / 5
    print(f"1) T_app: len={len(apparent)}, min={np.nanmin(apparent):.2f}, max={np.nanmax(apparent):.2f}")

    # 2) Замінити викидні значення:
    #    - temperature_c > 60 або < -60   -> np.nan
    #    - wind_speed_ms > 100            -> np.nan
    #    Використати np.where.
    temperature_clean = np.where((T > 60) | (T < -60), np.nan, T)
    wind_clean = np.where(WS > 100, np.nan, WS)

    t_outliers = np.isnan(temperature_clean).sum() - np.isnan(T).sum()
    w_outliers = np.isnan(wind_clean).sum() - np.isnan(WS).sum()

    print(f"2) Викидів температури замінено: {t_outliers}")
    print(f"   Викидів вітру замінено:       {w_outliers}")

    # 3) Порахувати mean / median / std температури ВРУЧНУ
    #    (без pandas .describe(), ігноруючи NaN). Дозволені np.nansum,
    #    np.nanmedian, np.sqrt, маски тощо.
    valid_mask = ~np.isnan(temperature_clean)
    n_valid = np.sum(valid_mask)

    mean_t = np.nansum(temperature_clean) / n_valid
    median_t = np.nanmedian(temperature_clean)
    std_t = np.sqrt(np.nansum((temperature_clean[valid_mask] - mean_t)**2) / n_valid)
    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Маска: скільки спостережень "морозних" (T<0) і "жарких" (T>30).
    n_frost = np.sum(temperature_clean < 0)
    n_hot = np.sum(temperature_clean > 30)
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin температури -> повернути obs_id і datetime
    #    цих рядків. Підказка: np.nanargmax / np.nanargmin.
    idx_max = np.nanargmax(temperature_clean)
    idx_min = np.nanargmin(temperature_clean)

    max_id, max_dt = df_raw['obs_id'].iloc[idx_max], df_raw['datetime'].iloc[idx_max]
    min_id, min_dt = df_raw['obs_id'].iloc[idx_min], df_raw['datetime'].iloc[idx_min]

    print(f"5) Максимум: obs_id={max_id} ({max_dt})")
    print(f"   Мінімум:  obs_id={min_id} ({min_dt})")


# ====================================================================
# БЛОК 2. Pandas — очищення (20 балів)
# ====================================================================

def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 1) Перевірте типи (info), статистику (describe).
    print("\nТипи даних:")
    df.info()
    print("\nОписова статистика:")
    print(df.describe())

    # 2) Перевести datetime у тип datetime та зробити індексом.
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)

    # 3) Видалити повні дублі рядків.
    len_before_dups = len(df)
    df.drop_duplicates(inplace=True)
    n_dups = len_before_dups - len(df)
    print(f"2) drop_duplicates: видалено {n_dups}")

    # 4) Заповнити NaN у humidity_pct МЕДІАНОЮ ПО МІСЯЦЮ В МЕЖАХ МІСТА.
    #    Підказка: groupby([city, month]).transform('median'),
    #    де month = df.index.month.
    df['month'] = df.index.month
    nas_before = df['humidity_pct'].isna().sum()
    df['humidity_pct'] = df.groupby(['city', 'month'])['humidity_pct'].transform(lambda s: s.fillna(s.median()))
    n_filled = nas_before - df['humidity_pct'].isna().sum()
    print(f"3) Заповнено NaN humidity_pct: {n_filled}")

    # 5) Прибрати фізичні викиди:
    #    - temperature_c має бути в [-60, 60]
    #    - wind_speed_ms (де не NaN) має бути в [0, 60]
    mask_t = df['temperature_c'].between(-60, 60)
    mask_w = df['wind_speed_ms'].isna() | df['wind_speed_ms'].between(0, 60)

    len_before_out = len(df)
    df = df[mask_t & mask_w]
    n_outliers = len_before_out - len(df)
    print(f"4) Видалено фізичних викидів: {n_outliers}")

    # 6) Звіт очищення.
    print(f"\n   Звіт: {rows_before} → {len(df)} рядків")

    return df


# ====================================================================
# БЛОК 3. Pandas — аналітика (30 балів)
# ====================================================================

def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    # 1) Середня температура по містах (sort_values).
    #    Хто найтепліше / найхолодніше?
    by_city_temp = df.groupby('city')['temperature_c'].mean().sort_values()
    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())

    # 2) Сумарні опади по містах. Хто найвологіше?
    by_city_precip = df.groupby('city')['precipitation_mm'].sum().sort_values(ascending=False)
    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())

    # 3) Місячна середня температура: resample('ME').mean()
    #    (для старих pandas — 'M' замість 'ME').
    try:
        monthly_mean = df['temperature_c'].resample('ME').mean()
    except ValueError:
        monthly_mean = df['temperature_c'].resample('M').mean()

    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot: місто × місяць, значення = середня T.
    pivot = df.pivot_table(index='city', columns='month', values='temperature_c', aggfunc='mean')
    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Кількість днів з опадами > 5 мм по містах.
    #    Підказка: спочатку зробіть денні суми по місту, потім порахуйте.
    daily_precip = df.groupby(['city', df.index.date])['precipitation_mm'].sum()
    rainy_days = daily_precip[daily_precip > 5].groupby(level='city').count()
    print("\n5) Дні з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Знайти аномальний місяць.
    #    Підхід: для кожного календарного місяця (1..12) обчислити
    #    "норму" як середню по тому ж місяцю обох років, потім знайти
    #    (year, month) з максимальним |відхиленням| від норми.
    monthly_temp = df.groupby([df.index.year, df.index.month])['temperature_c'].mean()
    norm_temp = df.groupby(df.index.month)['temperature_c'].mean()
    dev = monthly_temp.sub(norm_temp, level=1)

    anomaly_idx = dev.abs().idxmax()
    anomaly_month = anomaly_idx
    anomaly_dev = dev.loc[anomaly_idx]
    print(f"\n6) Аномальний місяць: {anomaly_month}  відхилення = {anomaly_dev:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
    }


# ====================================================================
# БЛОК 4. Matplotlib + інтерпретація (35 балів)
# ====================================================================

def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    # Графік 1: line — місячна динаміка температури по 3 обраних містах.
    # Вимоги: title, xlabel, ylabel, legend, форматування дат.
    fig, ax = plt.subplots(figsize=(11, 5))
    top_cities = df['city'].unique()[:3]
    for city in top_cities:
        city_data = df[df['city'] == city]['temperature_c']
        try:
            monthly_data = city_data.resample('ME').mean()
        except ValueError:
            monthly_data = city_data.resample('M').mean()
        ax.plot(monthly_data.index, monthly_data.values, label=city, marker='o')

    ax.set_title("Місячна динаміка температури (3 обрані міста)")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Температура (°C)")
    ax.grid(True)
    ax.legend()
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: bar — сумарні опади по містах.
    fig, ax = plt.subplots(figsize=(8, 5))
    analytics['by_city_precip'].plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    ax.set_title("Сумарні опади по містах")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Сума опадів (мм)")
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: hist — розподіл температур з вертикальними лініями
    #    mean і median.
    fig, ax = plt.subplots(figsize=(9, 5))
    df['temperature_c'].hist(bins=30, ax=ax, color='lightgreen', edgecolor='black')

    mean_val = df['temperature_c'].mean()
    median_val = df['temperature_c'].median()

    ax.axvline(mean_val, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_val:.2f}')
    ax.axvline(median_val, color='blue', linestyle='dashed', linewidth=2, label=f'Median: {median_val:.2f}')

    ax.set_title("Розподіл температурних показників")
    ax.set_xlabel("Температура (°C)")
    ax.set_ylabel("Частота")
    ax.legend()
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: heatmap pivot місто × місяць (plt.imshow).
    #    Не забудьте colorbar і підписи осей.
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = analytics['pivot']
    cax = ax.imshow(pivot.values, cmap='coolwarm', aspect='auto')

    fig.colorbar(cax, label='Середня температура (°C)')
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)

    ax.set_title("Heatmap: місто × місяць (Середня температура)")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Місто")
    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в {PLOTS_DIR}/")


# ====================================================================

def main() -> None:
    df_raw = load_observations()
    print(f"Завантажено: shape={df_raw.shape}")

    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()


"""
ВИСНОВКИ (5–8 речень).

За результатами аналізу даних метеостанцій можна зробити висновок, що у цьому наборі даних найтеплішим містом виявився 
Львів (середня температура ~11.96°C), а найхолоднішим — Київ (~7.47°C). Сезонність яскраво виражена: графіки 
демонструють чіткі температурні піки в літні місяці (червень-серпень) та стабільні мінімуми взимку. Головною 
кліматичною подією став грудень 2024 року, який показав аномальне відхилення від норми (+4.41°C), що свідчить про 
нетипову хвилю тепла посеред зими. Аналіз опадів показує, що Київ та Харків є найвологішими містами, тоді як Дніпро має 
найменше опадів. З огляду на ці дані, компаніям (наприклад, у сфері агропромисловості чи логістики) варто бути готовими 
до зимових відлиг, які можуть впливати на стан доріг та умови зберігання, а будівництво інфраструктури, чутливої до 
надмірної вологи, краще розгортати у регіоні Дніпра чи Одеси.
"""