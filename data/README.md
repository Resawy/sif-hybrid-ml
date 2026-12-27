# Данные / Data

Исходные данные МКЭ не входят в репозиторий. Это набор **SIFBench**, сценарий
«semi-elliptical surface crack in a finite plate, tension»:

- статья: Gautam T., Kirby R.M., Hochhalter J., Zhe S. SIFBench: An Extensive Benchmark for Fatigue Analysis. arXiv:2506.01173 (2025);
- данные: https://huggingface.co/datasets/tgautam03/SIFBench (папка `SINGLE_CRACK/SURFACE_CRACK`);
- код авторов: https://github.com/tgautam03/SIFBench (лицензия MIT).

Скачайте `SURFACE_CRACK_TRAIN.csv` (2518 геометрий × 128 точек фронта) и
`SURFACE_CRACK_TEST.csv` (438 × 128) и положите их в эту папку. Колонки:
`c_index, a/c, a/t, c/b, phi, K-T`.

`original_subset_744.csv` — подвыборка из 744 геометрий обучающего файла SIFBench
(максимум K вдоль фронта), на которой была выполнена первоначальная версия работы.
Нужна только для `compute/02_original_repro.py`, который воспроизводит исходный результат.

Download `SURFACE_CRACK_TRAIN.csv` and `SURFACE_CRACK_TEST.csv` from the SIFBench
Hugging Face repository into this folder.
