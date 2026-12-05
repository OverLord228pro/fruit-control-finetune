# Проверка данных

| Требование | Минимум | Факт | Статус |
|---|---:|---:|---|
| Кадры без пары фото/TXT | 0 | 0 | PASS |
| Собственная съёмка, фото | 200 | 0 | FAIL |
| Собственная съёмка, пустые фото | 40 | 0 | FAIL |
| Собственная съёмка, рамки apple | 60 | 0 | FAIL |
| Собственная съёмка, рамки banana | 60 | 0 | FAIL |
| Собственная съёмка, рамки pear | 60 | 0 | FAIL |
| Собственная съёмка, рамки orange | 60 | 0 | FAIL |
| Собственная съёмка, фото с фруктами | 160 | 0 | FAIL |
| Own train, фото | 150 | 0 | FAIL |
| Own train, пустые фото | 30 | 0 | FAIL |
| Own train, рамки apple | 40 | 0 | FAIL |
| Own train, рамки banana | 40 | 0 | FAIL |
| Own train, рамки pear | 40 | 0 | FAIL |
| Own train, рамки orange | 40 | 0 | FAIL |
| Own val, фото | 50 | 0 | FAIL |
| Own val, пустые фото | 10 | 0 | FAIL |
| Own val, рамки apple | 15 | 0 | FAIL |
| Own val, рамки banana | 15 | 0 | FAIL |
| Own val, рамки pear | 15 | 0 | FAIL |
| Own val, рамки orange | 15 | 0 | FAIL |
| Open Images validation, основная часть, фото | 150 | 110 | FAIL |
| Open Images validation, основная часть, пустые фото | 0 | 40 | PASS |
| Open Images validation, основная часть, рамки apple | 50 | 87 | PASS |
| Open Images validation, основная часть, рамки banana | 50 | 11 | FAIL |
| Open Images validation, основная часть, рамки pear | 50 | 10 | FAIL |
| Open Images validation, основная часть, рамки orange | 50 | 84 | PASS |
| Объединённый val, фото | 150 | 202 | PASS |
| Объединённый val, пустые фото | 0 | 40 | PASS |
| Объединённый val, рамки apple | 50 | 128 | PASS |
| Объединённый val, рамки banana | 50 | 51 | PASS |
| Объединённый val, рамки pear | 50 | 81 | PASS |
| Объединённый val, рамки orange | 50 | 129 | PASS |
| Объединённый val, размер | 150–250 | 202 | PASS |
| Объединённый val, доля пустых | 15–25% | 19.8% | PASS |
| Пересечения train/val по путям, ID и pHash | 0 | 0 | PASS |
| Публичные негативы с цитрусами / кадры с orange в train | ≤ 1 | 689/1053 | PASS |
| Пересечения собственных сцен | 0 | 0 | PASS |

- Освещение собственных кадров — нет данных
- val_kaggle — 60 фото
- val_oi — 110 фото
- val_pear — 32 фото
