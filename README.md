# sif-hybrid-ml

Код и результаты к статье Д.Ю. Долгих, А.В. Ильиных о прогнозировании коэффициента
интенсивности напряжений (КИН) полуэллиптической поверхностной трещины в пластине
при растяжении. Сравниваются модели чистого машинного обучения и гибридная схема
«эмпирическая формула Ньюмана–Раджу + ML-поправка» (журнал «Вычислительная механика
сплошных сред», в печати / на рецензировании).

*Code and results for the paper by D.Yu. Dolgikh and A.V. Ilinykh on predicting the
stress intensity factor of semi-elliptical surface cracks: direct ML vs. a hybrid
Newman–Raju + ML-correction scheme, trained and tested on SIFBench FEM data.*

## Постановка

- Безразмерный КИН: `Y = K / (σ √(πa))`. В SIFBench σ и t не заданы, поэтому
  `K = S √(π a/t) Y`, где калибровочная постоянная `S = σ√t` оценивается по данным
  (`compute/01_nr_calibration.py`, `compute/15_nr_scale_free.py`).
- Точки фронта: **A** — самая глубокая (φ = 90°), **C** — приповерхностная (φ = 6°,
  первый узел МКЭ SIFBench).
- База: эмпирическая формула Newman & Raju (NASA TM-83200, 1981), `compute/sif_nr.py`.
- Гибрид: `Y_hyb = Y_NR · Y_corr`, где модель (DT, RF, GB, MLP) обучается на `Y_corr = Y / Y_NR`;
  модель чистого машинного обучения обучается сразу на `Y`.
- Подбор гиперпараметров — блочная кросс-валидация на официальной обучающей выборке
  (2518 геометрий); итоговая оценка — на официальной тестовой (438 геометрий).

## Структура

| Путь | Содержание |
|---|---|
| `compute/sif_nr.py` | формула Ньюмана–Раджу (растяжение, a/c ≤ 1 и a/c > 1) |
| `compute/common.py`, `models_def.py` | загрузка данных, метрики, гибридный регрессор, модели |
| `compute/01…23_*.py` | шаги расчёта (назначение — в docstring каждого скрипта) |
| `compute/results/`, `tables/`, `figures/` | полученные результаты, таблицы и рисунки статьи |
| `compute/README_RESULTS.md` | подробный отчёт со всеми числами (на русском) |
| `sif_tool/sif_tool.py` | модуль и консольная программа для расчёта K гибридной моделью |
| `data/` | сюда положить CSV SIFBench (см. `data/README.md`) |

## Воспроизведение

```bash
pip install -r requirements.txt
# положить SURFACE_CRACK_TRAIN.csv и SURFACE_CRACK_TEST.csv в data/
cd compute
python3 01_nr_calibration.py        # формула NR, точки A и C, калибровка C
python3 02_original_repro.py        # воспроизведение исходной (ошибочной) постановки
python3 03_tune.py A; python3 03_tune.py C   # подбор гиперпараметров (долго)
bash run_pipeline.sh                # шаги 04–08
python3 04c_mlp_seeds.py A; python3 04c_mlp_seeds.py C
python3 12_grid_extension.py
for p in A C; do
  python3 13_mlp_ensemble.py $p; python3 14_mlp_ens_dataeff_extrap.py $p
  python3 16_cv_independent.py $p; python3 17_mlp_seedsets.py $p
  python3 18_mlp_dataeff_v3.py $p; python3 19_mlp_convergence.py $p
done
python3 15_nr_scale_free.py
for s in 20 21 22 23; do python3 ${s}_*.py; done
python3 09_figures.py && python3 10_collect.py && python3 11_check_tool.py
```

Расчёт однопоточный по BLAS (`threadpoolctl`): обучение MLP методом L-BFGS чувствительно
к порядку суммирования. Полный прогон занимает несколько часов на 2 ядрах. Версия
scikit-learn зафиксирована (1.9.1): сохранённая модель `sif_tool_model.joblib`
сериализована именно этой версией.

## Модуль sif_tool

```bash
cd sif_tool
python3 sif_tool.py --ac 0.5 --at 0.4 --cb 0.1 --point A --sigma 100 --a 0.004
python3 sif_tool.py            # интерактивный ввод
```

```python
from sif_tool import predict
predict(0.5, 0.4, 0.1, 'A', sigma=100.0, a=0.004)   # σ в МПа, a в м -> K в МПа·м^0.5
```

Модуль выдаёт `Y_NR`, `Y_corr`, `Y_hyb` и K и предупреждает о выходе за область
обучения (0.2 ≤ a/c ≤ 2; 0.2 ≤ a/t ≤ 0.85; 0.01 ≤ c/b ≤ 0.4) и применимости формулы
Ньюмана–Раджу (0 < a/c ≤ 2, a/t < 1, c/b < 0.5; точность ~5 % установлена авторами формулы при a/t ≤ 0.8). Средняя относительная ошибка `Y_hyb` против МКЭ на
тестовой выборке — около 0,15 %. Абсолютное значение K несёт дополнительную
неопределённость масштаба около ±1,5 %, так как σ√t в SIFBench не задано.

Обозначение: в статье калибровочная постоянная обозначена *S* (чтобы не путать с точкой фронта C); в коде и в `compute/README_RESULTS.md` она по историческим причинам называется `C` / `C_CALIB`.

## Дополнительные материалы к статье

| В статье | Файл | Содержание |
|---|---|---|
| Рис. Д1 | `compute/figures/fig4_error_hist.*` | распределение относительной погрешности на тестовой выборке (а — точка A, б — точка C) |
| Рис. Д2 | `compute/figures/fig9_overfitting.*` | проверка на переобучение: ошибка в зависимости от числа итераций обучения нейронной сети (а); ошибки всех моделей на обучающей выборке, при перекрёстной проверке и на тестовой выборке (б) |
| Рис. Д3 | `compute/figures/fig7_trends_A.*` | безразмерный КИН в точке A в зависимости от a/t и a/c: МКЭ, формула Ньюмана–Раджу, модель чистого машинного обучения, гибридная модель |
| Рис. Д4 | `compute/figures/fig8_trends_C.*` | то же для точки C (φ = 6°) |
| — | `compute/tables/*.csv` | таблицы всех расчётов |

Рисунки статьи: рис. 1 — `fig1_scheme`, рис. 2 — `fig2_scatter_A`, рис. 3 — `fig3_scatter_C`,
рис. 4 — `fig5_data_efficiency`, рис. 5 — `fig6_importance`. Имена файлов рабочие и не совпадают
с номерами рисунков статьи. Полные подписи — `compute/figures/CAPTIONS_v4.md`.
В коде и таблицах модель чистого машинного обучения называется `direct`, гибридная — `hybrid`.

## Лицензия и цитирование

Код — MIT (см. `LICENSE`). Данные SIFBench распространяются их авторами (MIT, см.
https://github.com/tgautam03/SIFBench). При использовании кода ссылайтесь на статью
(выходные данные будут добавлены после публикации) и на SIFBench.
