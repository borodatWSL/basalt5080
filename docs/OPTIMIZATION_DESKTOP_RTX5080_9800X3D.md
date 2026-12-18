# Оптимизация Basalt для десктопа (RTX 5080 16 GB + Ryzen 7 9800X3D + 128 GB RAM)

Документация по **100% lossless** профилю и нативному C++/LTCG-форку **Basalt** для рабочей станции с Blackwell GPU (RTX 5080) и Zen 5 CPU (Ryzen 7 9800X3D).

---

## 1. Целевое железо и модели

* **GPU:** NVIDIA GeForce RTX 5080, **16 303 MiB GDDR7** (`sm_120`, драйвер `621.40`, Blackwell CUDA).
* **CPU:** AMD Ryzen 7 9800X3D (8 ядер / 16 потоков Zen 5, 3D V-Cache, AVX-512).
* **RAM:** 128 GB (125.6 GiB) DDR5.
* **ОС:** Windows x64.
* **Основная протестированная модель:** `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` (`41.56 GiB`).
* **Дополнительно в пресете:** `Qwen4-35B-A3B-Unbound-v1.4-Q8_0.basalt` (`57.48 GiB`), `Qwen4-35B-A3B-NVFP4.basalt` (`43.01 GiB`), `Qwen3.8-FN-NVFP4-DQ8.basalt` (`123.28 GiB`), `Inkling-2-Mini-NVFP4-MX8.basalt` (`18.26 GiB`).

---

## 2. Как удалось добиться ускорения (100% Lossless)

### 2.1. Тюнинг конфигурации под 16 GB VRAM + 128 GB RAM + 8C/16T Zen 5
1. **Предзагрузка PLE в RAM (`--ple-io ram`):** при 128 GB DDR5 таблица n-gram PLE полностью держится в ОЗУ (`39.9 GiB` вместо `19.6 GiB` + случайных 4 KiB обращений с NVMe) — полностью lossless и устраняет провал скорости на первом холодном prefill (`12 058` → `20 871 tok/s` на 16K).
2. **Пул потоков ровно под 8 физических ядер (`--pool-workers 7 --pool-affinity auto`):** 7 воркеров на физических ядрах + 1 ядро свободно под управляющий поток и GPU-диспетчер.
3. **Гибридный prefill (`--prefill auto:32768 --prefill-cpu-share 0.5 --short-read 128`):** разделение вычислений длинного промпта между RTX 5080 и AVX-512 ядрами Ryzen 7 9800X3D.
4. **Контекст до 512K и пул KV (`--kv int8 --max-context 524288 --kv-pool 163840 --vram-reserve-mib 400`):** сжатый KV-кеш + динамический пул, а также кеш диалогов в RAM/на диске (`--conversation-cache-mib 16384 --conversation-cache-disk-mib 16384`).
5. **Агрессивная адаптация экспертов (`--adapt-every 1 --adapt-swaps 96 --adapt-decay 0.85` + сохранение `.prof`):** быстрый перенос горячих экспертов в 16 GB VRAM.

### 2.2. C++-оптимизации и нативная LTCG-сборка
В исходниках добавлены:
* [src/kernels/cpu/nvfp4_avx512.cpp](../src/kernels/cpu/nvfp4_avx512.cpp):
  * скалярная таблица `ScaleLut` заменена на полностью векторное AVX-512 декодирование шкал `UE4M3`;
  * добавлен упреждающий `_mm_prefetch` (`ib + 4`, `_MM_HINT_T0`);
  * разделён регистровый путь `if constexpr (R * NT <= 8)` и тайлинг при большом числе токенов.
* [include/basalt/platform/cpu.hpp](../include/basalt/platform/cpu.hpp), [src/platform/cpu.cpp](../src/platform/cpu.cpp), [src/kernels/cpu/pool.cpp](../src/kernels/cpu/pool.cpp):
  * добавлена `set_thread_ideal_cpu()` (через Windows API `SetThreadIdealProcessorEx`) для привязки воркеров `ExpertPool` к предпочтительным физическим ядрам без жёсткой изоляции.
* Сборка в `build-9800x3d-ltcg`: `Release`, `/O2 /Ob2 /GL /DNDEBUG` (LTCG), `CMAKE_CUDA_ARCHITECTURES=120`.

---

## 3. Результаты замеров (`basalt-bench`, строгий Lossless)

Стенд: `basalt-bench --model models/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt -t conv,struct,prose -p 16384 --seed 42 -r 2` (2 повтора: первый холодный, второй прогретый).

| Режим | `pp16384` (tok/s) | `tg conv` (tok/s) | `tg struct` (tok/s) | `tg prose` (tok/s) | Статус |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **[1] Стоковый `v0.8.0` + дефолтные флаги** | `15 602 ± 5 012` *(run 1: 12 058, run 2: 19 146)* | `288 ± 2` *(acc 58.7%)* | `673 ± 3` *(acc 92.3%)* | `232 ± 4` *(acc 50.3%)* | База, `19.6 GiB` |
| **[2] Стоковый `v0.8.0` + Lossless-тюнинг** | `20 312 ± 140` *(+30.2%)* | `307 ± 13` *(+6.6%, acc 57.6%)* | **`715 ± 3`** *(+6.2%, acc 92.6%)* | **`253 ± 1`** *(+9.1%, acc 52.8%)* | **100% Lossless**, `39.9 GiB` |
| **[3] Нативный LTCG-форк + Lossless-тюнинг** | **`20 937 ± 93`** *(+34.2%)* | **`316 ± 9`** *(+9.7%, acc 61.2%)* | `703 ± 1` *(+4.5%, acc 92.2%)* | `251 ± 4` *(+8.2%, acc 51.6%)* | **100% Lossless**, `39.9 GiB` |

В чистом lossless-режиме нативный LTCG-форк уверенно обходит стоковые настройки по всем метрикам (`+34.2%` на `pp16384`, `+9.7%` на диалоге, `+4.5%` на JSON/структуре, `+8.2%` на тексте) и опережает даже стоковый бинарник `v0.8.0` на тех же флагах по `pp16384` (`20 937` против `20 312`) и `tg conv` (`316` против `307`).

---

## 4. Опциональное дополнительное ускорение (`--relaxed-drafting 0.5`, LOSSY)

По умолчанию пресет настроен без потери качества. Если требуется ещё немного выжать скорость на текстах и диалогах и допустимо ослабление порога принятия черновых токенов (бенчмарк отмечает такой запуск предупреждением **`LOSSY`** — не для строгого кода/JSON), добавьте в параметры модели в JSON:

```json
"relaxed-drafting": 0.5
```

Замеры при добавлении `--relaxed-drafting 0.5` на том же стенде:
* `pp16384`: **`21 163 ± 76 tok/s`** *(сток v0.8.0 + тюнинг)* / `20 411 ± 71` *(форк)*
* `tg conv`: **`319 ± 2..3 tok/s`**
* `tg struct`: **`723 ± 1 tok/s`** *(сток v0.8.0 + тюнинг)* / `719 ± 6` *(форк)*
* `tg prose`: **`259–260 tok/s`**

---

## 5. Готовые пресеты и запуск

* Конфиг моделей: [presets/basalt_config.rtx5080-9800x3d.json](../presets/basalt_config.rtx5080-9800x3d.json)
* Скрипт запуска: [presets/start-rtx5080.ps1](../presets/start-rtx5080.ps1)

```powershell
.\presets\start-rtx5080.ps1
```
