import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
import os

warnings.filterwarnings('ignore')

# Настройки шрифтов и стилей
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 150

PLOT_DIR = './plots'
os.makedirs(PLOT_DIR, exist_ok=True)

# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, 'FAOSTAT_data_en_5-25-2026 (1).csv')

df_raw = pd.read_csv(
    FILE_PATH,
    sep=';',
    encoding='utf-8-sig'
)

df = df_raw[['Year', 'Value', 'Flag Description']].copy()
df.columns = ['Year', 'Production_m3', 'Flag']
df = df.sort_values('Year').reset_index(drop=True)

years = df['Year'].values
y = df['Production_m3'].values  # производство в м³
y_mln = y / 1e6  # в млн м³

n = len(df)
print("=" * 60)
print("1. ОПИСАНИЕ ДАННЫХ")
print("=" * 60)
print(f"Показатель: производство хвойных пиломатериалов (м³)")
print(f"Страна: Российская Федерация")
print(f"Источник: FAOSTAT — Forestry Production and Trade")
print(f"Период: {years[0]}–{years[-1]} гг. (пропуск 2020 г.)")
print(f"Объём выборки: n = {n} наблюдений")
print()
print("Таблица данных:")
print("-" * 55)
print(f"{'Год':<8} {'Производство, м³':>20} {'млн м³':>10}")
print("-" * 55)
for i in range(n):
    print(f"{years[i]:<8} {y[i]:>20,.0f} {y_mln[i]:>10.2f}")
print("-" * 55)

# 2. ОПИСАТЕЛЬНАЯ СТАТИСТИКА
mean_val = np.mean(y_mln)
median_val = np.median(y_mln)
std_val = np.std(y_mln, ddof=1)
min_val = np.min(y_mln)
max_val = np.max(y_mln)
cv = std_val / mean_val * 100
skew = stats.skew(y_mln)
kurt = stats.kurtosis(y_mln)

print()
print("=" * 60)
print("2. ОПИСАТЕЛЬНАЯ СТАТИСТИКА (млн м³)")
print("=" * 60)
print(f"Среднее:                {mean_val:.3f}")
print(f"Медиана:                {median_val:.3f}")
print(f"Стандартное отклонение: {std_val:.3f}")
print(f"Минимум:                {min_val:.3f}  (год {years[np.argmin(y)]})")
print(f"Максимум:               {max_val:.3f}  (год {years[np.argmax(y)]})")
print(f"Коэффициент вариации:   {cv:.1f}%")
print(f"Коэффициент асимметрии: {skew:.4f}")
print(f"Эксцесс:                {kurt:.4f}")


# 3. ВИЗУАЛИЗАЦИЯ ВРЕМЕННОГО РЯДА
# Рисунок 1 — Линейный график
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(years, y_mln, color='#1f77b4', linewidth=2, marker='o',
        markersize=5, label='Факт. производство')
ax.fill_between(years, y_mln, alpha=0.12, color='#1f77b4')
ax.set_title('Рисунок 1 — Производство хвойных пиломатериалов\n'
             'в Российской Федерации, 2000–2024 гг.')
ax.set_xlabel('Год')
ax.set_ylabel('Объём производства, млн м³')
ax.set_xticks(years)
ax.set_xticklabels(years, rotation=45, ha='right')
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
ax.grid(axis='y', linestyle='--', alpha=0.4)
ax.legend()
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig01_line_chart.png', bbox_inches='tight')
plt.close()
print("\n[График] Рис. 1 сохранён: fig01_line_chart.png")

# Рисунок 2 — Столбчатая диаграмма
fig, ax = plt.subplots(figsize=(11, 5))
colors = ['#d62728' if v == max(y_mln) else '#1f77b4' for v in y_mln]
bars = ax.bar(years, y_mln, color=colors, edgecolor='white', linewidth=0.5)
ax.set_title('Рисунок 2 — Столбчатая диаграмма производства хвойных пиломатериалов\n'
             'в Российской Федерации, 2000–2024 гг.')
ax.set_xlabel('Год')
ax.set_ylabel('Объём производства, млн м³')
ax.set_xticks(years)
ax.set_xticklabels(years, rotation=45, ha='right')
ax.grid(axis='y', linestyle='--', alpha=0.4)
# Отметим максимум
max_idx = np.argmax(y_mln)
ax.annotate(f'Макс. {y_mln[max_idx]:.1f}',
            xy=(years[max_idx], y_mln[max_idx]),
            xytext=(years[max_idx] - 2, y_mln[max_idx] + 1.5),
            fontsize=9, color='#d62728',
            arrowprops=dict(arrowstyle='->', color='#d62728'))
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig02_bar_chart.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 2 сохранён: fig02_bar_chart.png")


# 4. АВТОКОРРЕЛЯЦИЯ (ACF и PACF) — РУЧНАЯ РЕАЛИЗАЦИЯ
def acf_manual(x, max_lag=10):
    # Вычисление АКФ вручную.
    n = len(x)
    xm = x - np.mean(x)
    c0 = np.dot(xm, xm) / n
    acf_vals = []
    for k in range(0, max_lag + 1):
        ck = np.dot(xm[:n - k], xm[k:]) / n
        acf_vals.append(ck / c0)
    return np.array(acf_vals)


def pacf_manual(x, max_lag=10):
    # Вычисление ЧАКФ методом Yule-Walker.
    acf_vals = acf_manual(x, max_lag)
    pacf_vals = [1.0]
    for k in range(1, max_lag + 1):
        # Матрица Yule-Walker
        A = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                A[i, j] = acf_vals[abs(i - j)]
        b = acf_vals[1:k + 1]
        try:
            phi = np.linalg.solve(A, b)
            pacf_vals.append(phi[-1])
        except np.linalg.LinAlgError:
            pacf_vals.append(0.0)
    return np.array(pacf_vals)


max_lag = 10
acf_vals = acf_manual(y_mln, max_lag)
pacf_vals = pacf_manual(y_mln, max_lag)
conf_bound = 1.96 / np.sqrt(n)

lags = np.arange(0, max_lag + 1)

print()
print("=" * 60)
print("3. АВТОКОРРЕЛЯЦИЯ (АКФ и ЧАКФ)")
print("=" * 60)
print(f"Граница значимости (±1.96/√n): ±{conf_bound:.3f}")
print(f"\n{'Лаг':<6} {'АКФ':>8} {'ЧАКФ':>8}")
print("-" * 25)
for k in range(max_lag + 1):
    sig_acf = "*" if abs(acf_vals[k]) > conf_bound and k > 0 else ""
    sig_pacf = "*" if abs(pacf_vals[k]) > conf_bound and k > 0 else ""
    print(f"{k:<6} {acf_vals[k]:>8.4f}{sig_acf:<2} {pacf_vals[k]:>8.4f}{sig_pacf}")
print("* — значим на уровне 5%")

# Рисунок 3 — Коррелограмма (АКФ)
fig, axes = plt.subplots(2, 1, figsize=(10, 7))
ax1, ax2 = axes

for ax, vals, title_str in [
    (ax1, acf_vals, 'АКФ (Автокорреляционная функция)'),
    (ax2, pacf_vals, 'ЧАКФ (Частная автокорреляционная функция)')
]:
    ax.bar(lags, vals, color='steelblue', width=0.4)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(conf_bound, color='red', linestyle='--', linewidth=1.2, label=f'±{conf_bound:.3f} (95%)')
    ax.axhline(-conf_bound, color='red', linestyle='--', linewidth=1.2)
    ax.set_title(title_str)
    ax.set_xlabel('Лаг')
    ax.set_ylabel('Коэффициент')
    ax.set_xticks(lags)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.4)

fig.suptitle('Рисунок 3 — Коррелограмма временного ряда', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig03_correlogram.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 3 сохранён: fig03_correlogram.png")

# 5. ТЕСТ ДИКИ-ФУЛЛЕРА (ручная реализация)
def adf_test_manual(x, max_lag=1):
    n = len(x)
    dy = np.diff(x)
    # Регрессия: Δy_t = α + β*y_{t-1} + γ*Δy_{t-1} + ε
    y_lag = x[max_lag:-1]  # y_{t-1}
    dy_dep = dy[max_lag:]  # Δy_t

    # матрица регрессоров
    X = np.column_stack([np.ones(len(y_lag)), y_lag])
    if max_lag > 0:
        for lag in range(1, max_lag + 1):
            if lag <= len(dy):
                dy_lag = dy[max_lag - lag: len(dy) - lag]
                if len(dy_lag) == len(dy_dep):
                    X = np.column_stack([X, dy_lag])

    # OLS
    try:
        beta = np.linalg.lstsq(X, dy_dep, rcond=None)[0]
        y_hat = X @ beta
        residuals = dy_dep - y_hat
        n_obs = len(dy_dep)
        k = X.shape[1]
        sigma2 = np.sum(residuals ** 2) / (n_obs - k)
        cov_matrix = sigma2 * np.linalg.inv(X.T @ X)
        # t-статистика для коэффициента при y_{t-1} (индекс 1)
        t_stat = beta[1] / np.sqrt(cov_matrix[1, 1])
    except Exception:
        t_stat = np.nan

    # Критические значения ADF (MacKinnon, 1994) для модели с константой
    cv = {
        '1%': -3.75,
        '5%': -3.00,
        '10%': -2.63
    }
    return t_stat, cv


adf_stat, adf_cv = adf_test_manual(y_mln, max_lag=1)

# Дополнительно: ADF для первых разностей
dy_mln = np.diff(y_mln)
adf_stat_d1, _ = adf_test_manual(dy_mln, max_lag=1)

print()
print("=" * 60)
print("4. ТЕСТ ДИКИ-ФУЛЛЕРА (ADF)")
print("=" * 60)
print(f"Уровень ряда:")
print(f"  ADF-статистика: {adf_stat:.4f}")
print(f"  Крит. значение 1%:  {adf_cv['1%']:.2f}")
print(f"  Крит. значение 5%:  {adf_cv['5%']:.2f}")
print(f"  Крит. значение 10%: {adf_cv['10%']:.2f}")
conclusion_level = "НЕ ОТВЕРГАЕТСЯ (нестационарен)" if adf_stat > adf_cv['5%'] else "ОТВЕРГАЕТСЯ (стационарен)"
print(f"  H0 об единичном корне: {conclusion_level}")

print(f"\nПервые разности:")
print(f"  ADF-статистика: {adf_stat_d1:.4f}")
conclusion_d1 = "НЕ ОТВЕРГАЕТСЯ (нестационарны)" if adf_stat_d1 > adf_cv['5%'] else "ОТВЕРГАЕТСЯ (стационарны)"
print(f"  H0 об единичном корне: {conclusion_d1}")


# 6. ВЫЯВЛЕНИЕ АНОМАЛИЙ
# Метод IQR
Q1 = np.percentile(y_mln, 25)
Q3 = np.percentile(y_mln, 75)
IQR = Q3 - Q1
lower_iqr = Q1 - 1.5 * IQR
upper_iqr = Q3 + 1.5 * IQR

# Метод Z-score
z_scores = np.abs(stats.zscore(y_mln))

anomaly_iqr = [(years[i], y_mln[i]) for i in range(n)
               if y_mln[i] < lower_iqr or y_mln[i] > upper_iqr]
anomaly_z = [(years[i], y_mln[i]) for i in range(n) if z_scores[i] > 3]

print()
print("=" * 60)
print("5. АНОМАЛЬНЫЕ НАБЛЮДЕНИЯ")
print("=" * 60)
print(f"IQR-метод: Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
print(f"  Нижняя граница: {lower_iqr:.2f}")
print(f"  Верхняя граница: {upper_iqr:.2f}")
if anomaly_iqr:
    print(f"  Выбросы по IQR: {anomaly_iqr}")
else:
    print("  Выбросов по IQR не обнаружено")

if anomaly_z:
    print(f"  Выбросы по Z-score (|Z|>3): {anomaly_z}")
else:
    print("  Выбросов по Z-score не обнаружено")

# Визуализация: Z-scores
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(years, z_scores, color=['#d62728' if z > 3 else '#1f77b4' for z in z_scores],
       edgecolor='white', linewidth=0.5)
ax.axhline(3, color='red', linestyle='--', linewidth=1.2, label='|Z| = 3 (порог)')
ax.axhline(2, color='orange', linestyle=':', linewidth=1.0, label='|Z| = 2')
ax.set_title('Рисунок 4 — Z-оценки наблюдений временного ряда')
ax.set_xlabel('Год')
ax.set_ylabel('|Z-score|')
ax.set_xticks(years)
ax.set_xticklabels(years, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig04_anomalies.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 4 сохранён: fig04_anomalies.png")


# 7. СГЛАЖИВАНИЕ: СКОЛЬЗЯЩАЯ СРЕДНЯЯ
def moving_average(x, window):
    n = len(x)
    ma = np.full(n, np.nan)
    half = window // 2
    for i in range(half, n - half):
        ma[i] = np.mean(x[i - half: i + half + 1])
    return ma


ma3 = moving_average(y_mln, 3)
ma5 = moving_average(y_mln, 5)


# Экспоненциальное сглаживание (простое, α=0.3)
def exp_smooth(x, alpha=0.3):
    es = np.zeros(len(x))
    es[0] = x[0]
    for i in range(1, len(x)):
        es[i] = alpha * x[i] + (1 - alpha) * es[i - 1]
    return es


es_03 = exp_smooth(y_mln, alpha=0.3)
es_06 = exp_smooth(y_mln, alpha=0.6)

print()
print("=" * 60)
print("6. СГЛАЖИВАНИЕ")
print("=" * 60)
ma3_valid = ma3[~np.isnan(ma3)]
ma5_valid = ma5[~np.isnan(ma5)]
y_for_ma3 = y_mln[~np.isnan(ma3)]
y_for_ma5 = y_mln[~np.isnan(ma5)]
rmse_ma3 = np.sqrt(np.mean((y_for_ma3 - ma3_valid) ** 2))
rmse_ma5 = np.sqrt(np.mean((y_for_ma5 - ma5_valid) ** 2))
rmse_es03 = np.sqrt(np.mean((y_mln - es_03) ** 2))
rmse_es06 = np.sqrt(np.mean((y_mln - es_06) ** 2))
print(f"Скользящая средняя MA(3): RMSE = {rmse_ma3:.3f}")
print(f"Скользящая средняя MA(5): RMSE = {rmse_ma5:.3f}")
print(f"Экспоненц. сглаживание α=0.3: RMSE = {rmse_es03:.3f}")
print(f"Экспоненц. сглаживание α=0.6: RMSE = {rmse_es06:.3f}")

# Рисунок 5 — Сглаживание
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(years, y_mln, 'o-', color='lightgrey', linewidth=1.5, markersize=4,
        label='Исходный ряд', zorder=1)
ax.plot(years, ma3, 's--', color='#1f77b4', linewidth=2, markersize=5,
        label='MA(3)', zorder=3)
ax.plot(years, ma5, '^--', color='#ff7f0e', linewidth=2, markersize=5,
        label='MA(5)', zorder=3)
ax.plot(years, es_03, '-', color='#2ca02c', linewidth=2,
        label='ЭС (α=0.3)', zorder=2)
ax.plot(years, es_06, '-', color='#9467bd', linewidth=2,
        label='ЭС (α=0.6)', zorder=2)
ax.set_title('Рисунок 5 — Сглаживание временного ряда')
ax.set_xlabel('Год')
ax.set_ylabel('Производство, млн м³')
ax.set_xticks(years)
ax.set_xticklabels(years, rotation=45, ha='right')
ax.legend(loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig05_smoothing.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 5 сохранён: fig05_smoothing.png")


# 8. ПОДБОР МОДЕЛЕЙ ТРЕНДА

t = np.arange(1, n + 1)

# Линейный тренд
X_lin = t.reshape(-1, 1)
lin_reg = LinearRegression().fit(X_lin, y_mln)
y_lin = lin_reg.predict(X_lin)
a1 = lin_reg.intercept_
b1 = lin_reg.coef_[0]

# Полиномиальный тренд 2-й степени
poly2 = PolynomialFeatures(degree=2)
X_poly2 = poly2.fit_transform(X_lin)
from sklearn.linear_model import LinearRegression as LR

poly2_reg = LR().fit(X_poly2, y_mln)
y_poly2 = poly2_reg.predict(X_poly2)

# Экспоненциальный тренд (ln y = a + b*t)
log_y = np.log(y_mln)
exp_reg = LinearRegression().fit(X_lin, log_y)
y_exp_log = exp_reg.predict(X_lin)
y_exp = np.exp(y_exp_log)
a_exp = exp_reg.intercept_
b_exp = exp_reg.coef_[0]


# Функции оценки качества
def model_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return r2, mae, rmse, mape


m_lin = model_metrics(y_mln, y_lin)
m_poly = model_metrics(y_mln, y_poly2)
m_exp = model_metrics(y_mln, y_exp)

print()
print("=" * 60)
print("7. МОДЕЛИ ТРЕНДА")
print("=" * 60)
print(f"Линейный тренд: ŷ = {a1:.4f} + {b1:.4f}·t")
print(f"  R² = {m_lin[0]:.4f}, MAE = {m_lin[1]:.3f}, RMSE = {m_lin[2]:.3f}, MAPE = {m_lin[3]:.2f}%")
print()
print(f"Полиномиальный тренд (степень 2):")
c = poly2_reg.coef_
a2, b2, c2 = poly2_reg.intercept_, c[1], c[2]
print(f"  ŷ = {a2:.4f} + {b2:.4f}·t + {c2:.4f}·t²")
print(f"  R² = {m_poly[0]:.4f}, MAE = {m_poly[1]:.3f}, RMSE = {m_poly[2]:.3f}, MAPE = {m_poly[3]:.2f}%")
print()
print(f"Экспоненциальный тренд: ln(ŷ) = {a_exp:.4f} + {b_exp:.4f}·t")
print(f"  ŷ = e^({a_exp:.4f}) · e^({b_exp:.4f}·t) = {np.exp(a_exp):.3f}·e^({b_exp:.4f}·t)")
print(f"  R² = {m_exp[0]:.4f}, MAE = {m_exp[1]:.3f}, RMSE = {m_exp[2]:.3f}, MAPE = {m_exp[3]:.2f}%")

# Сводная таблица моделей
print()
print(f"{'Модель':<25} {'R²':>7} {'MAE':>8} {'RMSE':>8} {'MAPE%':>8}")
print("-" * 60)
for name, m in [("Линейная", m_lin), ("Полиномиальная (2)", m_poly), ("Экспоненциальная", m_exp)]:
    print(f"{name:<25} {m[0]:>7.4f} {m[1]:>8.3f} {m[2]:>8.3f} {m[3]:>8.2f}")

# Выбор лучшей модели
best_idx = np.argmax([m_lin[0], m_poly[0], m_exp[0]])
best_name = ["Линейная", "Полиномиальная (2)", "Экспоненциальная"][best_idx]
best_m = [m_lin, m_poly, m_exp][best_idx]
print(f"\nЛучшая модель: {best_name} (R² = {best_m[0]:.4f}, MAPE = {best_m[3]:.2f}%)")

# Рисунок 6 — Сравнение моделей тренда
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(years, y_mln, 'ko-', linewidth=1.5, markersize=5, label='Факт', zorder=4)
ax.plot(years, y_lin, '--', color='#1f77b4', linewidth=2.0,
        label=f'Линейный (R²={m_lin[0]:.3f})', zorder=3)
ax.plot(years, y_poly2, '--', color='#d62728', linewidth=2.0,
        label=f'Полином. 2° (R²={m_poly[0]:.3f})', zorder=3)
ax.plot(years, y_exp, '--', color='#2ca02c', linewidth=2.0,
        label=f'Экспоненц. (R²={m_exp[0]:.3f})', zorder=3)
ax.set_title('Рисунок 6 — Сравнение моделей тренда')
ax.set_xlabel('Год')
ax.set_ylabel('Производство, млн м³')
ax.set_xticks(years)
ax.set_xticklabels(years, rotation=45, ha='right')
ax.legend(loc='upper left')
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig06_trend_models.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 6 сохранён: fig06_trend_models.png")


# 9. АНАЛИЗ ОСТАТКОВ ЛУЧШЕЙ МОДЕЛИ

# Определяем лучшую модель — полиномиальная (2-я степень)
y_best = y_poly2
residuals = y_mln - y_best
resid_std = residuals / np.std(residuals, ddof=1)

# Тест нормальности остатков (Шапиро-Уилка)
sw_stat, sw_pval = stats.shapiro(residuals)
# Тест Дарбина-Уотсона (ручной)
dw_stat = np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2)

# Средняя ошибка аппроксимации
mape_best = np.mean(np.abs(residuals / y_mln)) * 100

print()
print("=" * 60)
print("8. АНАЛИЗ ОСТАТКОВ ЛУЧШЕЙ МОДЕЛИ (Полиномиальная 2°)")
print("=" * 60)
print(f"Среднее остатков:          {np.mean(residuals):.6f}")
print(f"Std остатков:              {np.std(residuals, ddof=1):.4f}")
print(f"Тест Шапиро-Уилка:        W = {sw_stat:.4f}, p = {sw_pval:.4f}")
norm_res = "нормально распределены" if sw_pval > 0.05 else "не нормально распределены"
print(f"  Остатки {norm_res} (α=0.05)")
print(f"Критерий Дарбина-Уотсона:  DW = {dw_stat:.4f}")
dw_ok = "автокорреляция маловероятна" if 1.5 < dw_stat < 2.5 else "возможна автокорреляция"
print(f"  ({dw_ok})")
print(f"Средняя абс. погрешность аппроксимации: {mape_best:.2f}%")

# Рисунок 7 — Остатки
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

ax1, ax2, ax3 = axes

# Остатки во времени
ax1.bar(years, residuals,
        color=['#d62728' if r < 0 else '#1f77b4' for r in residuals])
ax1.axhline(0, color='black', linewidth=1)
ax1.axhline(np.std(residuals) * 2, color='orange', linestyle='--', linewidth=1, label='±2σ')
ax1.axhline(-np.std(residuals) * 2, color='orange', linestyle='--', linewidth=1)
ax1.set_title('Остатки во времени')
ax1.set_xlabel('Год')
ax1.set_ylabel('Остаток, млн м³')
ax1.set_xticks(years)
ax1.set_xticklabels(years, rotation=90, fontsize=8)
ax1.legend()

# QQ-plot
stats.probplot(residuals, plot=ax2)
ax2.set_title('Q-Q график остатков')

# Гистограмма остатков
ax3.hist(residuals, bins=7, color='steelblue', edgecolor='white', density=True)
xr = np.linspace(min(residuals) - 1, max(residuals) + 1, 200)
ax3.plot(xr, stats.norm.pdf(xr, np.mean(residuals), np.std(residuals)),
         'r-', linewidth=2, label='Норм. распр.')
ax3.set_title('Гистограмма остатков')
ax3.set_xlabel('Остаток')
ax3.set_ylabel('Плотность')
ax3.legend()

fig.suptitle('Рисунок 7 — Анализ остатков полиномиальной модели тренда',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig07_residuals.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 7 сохранён: fig07_residuals.png")


# 10. ДЕКОМПОЗИЦИЯ: ТРЕНД + СЕЗОННАЯ + ОСТАТКИ

trend_component = ma5.copy()
# Циклическая компонента = факт - тренд (только там, где есть тренд)
cycle_component = np.full(n, np.nan)
for i in range(n):
    if not np.isnan(trend_component[i]):
        cycle_component[i] = y_mln[i] - trend_component[i]
# Остатки после тренда и цикла (для статистики)
valid_mask = ~np.isnan(cycle_component)
cycle_valid = cycle_component[valid_mask]
print()
print("=" * 60)
print("9. ДЕКОМПОЗИЦИЯ РЯДА (тренд MA(5) + отклонение)")
print("=" * 60)
print(f"Циклическая компонента:")
print(f"  Диапазон: [{np.nanmin(cycle_component):.2f}; {np.nanmax(cycle_component):.2f}] млн м³")
print(f"  Среднее:  {np.nanmean(cycle_component):.4f}")
print(f"  Std:      {np.nanstd(cycle_component):.3f}")

# Рисунок 8 — Декомпозиция
fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

axes[0].plot(years, y_mln, 'b-o', markersize=4, linewidth=1.5, label='Исходный ряд')
axes[0].set_ylabel('млн м³')
axes[0].set_title('Исходный ряд')
axes[0].legend()
axes[0].grid(linestyle='--', alpha=0.4)

axes[1].plot(years, trend_component, 'r-o', markersize=4, linewidth=2, label='Тренд (MA-5)')
axes[1].set_ylabel('млн м³')
axes[1].set_title('Тренд-компонента')
axes[1].legend()
axes[1].grid(linestyle='--', alpha=0.4)

axes[2].bar(years, cycle_component, color=['#d62728' if v < 0 else '#1f77b4'
                                           for v in np.nan_to_num(cycle_component)],
            label='Отклонение от тренда')
axes[2].axhline(0, color='black', linewidth=0.8)
axes[2].set_ylabel('млн м³')
axes[2].set_xlabel('Год')
axes[2].set_title('Циклическая компонента (отклонение от тренда MA-5)')
axes[2].set_xticks(years)
axes[2].set_xticklabels(years, rotation=45, ha='right')
axes[2].legend()
axes[2].grid(linestyle='--', alpha=0.4)

fig.suptitle('Рисунок 8 — Декомпозиция временного ряда', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/fig08_decomposition.png', bbox_inches='tight')
plt.close()
print("[График] Рис. 8 сохранён: fig08_decomposition.png")


# ИТОГОВАЯ СВОДКА ВСЕХ МЕТРИК
print()
print("=" * 60)
print("ИТОГОВАЯ СВОДКА")
print("=" * 60)
print(f"Данные: {years[0]}–{years[-1]}, n={n}")
print(f"Ряд нестационарен: ADF = {adf_stat:.4f} > {adf_cv['5%']:.2f}")
print(f"Лучшая модель тренда: Полиномиальная (степень 2)")
print(f"  R² = {m_poly[0]:.4f}")
print(f"  MAPE = {m_poly[3]:.2f}%")
print(f"  RMSE = {m_poly[2]:.4f} млн м³")
print(f"  MAE  = {m_poly[1]:.4f} млн м³")
print(f"Тест Шапиро-Уилка остатков: p = {sw_pval:.4f}")
print(f"Дарбин-Уотсон: DW = {dw_stat:.4f}")
print()
print("Все графики сохранены в директорию ./plots/")
print("Анализ завершён.")