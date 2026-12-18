# Оптимизация Basalt для десктопа (RTX 5080 16 GB + Ryzen 7 9800X3D + 128 GB RAM)

Документация по оптимизированному профилю и C++-форку **Basalt** для рабочей станции с Blackwell GPU (RTX 5080) и Zen 5 CPU (Ryzen 7 9800X3D).

---

## 1. Целевое железо и модели

* **GPU:** NVIDIA GeForce RTX 5080, **16 303 MiB GDDR7** (`sm_120`, драйвер `621.40`, OpenGL/CUDA Blackwell).
* **CPU:** AMD Ryzen 7 9800X3D (8 ядер / 16 потоков Zen 5, 3D V-Cache, AVX-512).
* **RAM:** 128 GB (125.6 GiB) DDR5.
* **ОС:** Windows x64.
* **Основная протестированная модель:** `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` (`41.56 GiB`).
* **Дополнительно в пресете:** `Qwen4-35B-A3B-Unbound-v1.4-Q8_0.basalt` (`57.48 GiB`), `Qwen4-35B-A3B-NVFP4.basalt` (`43.01 GiB`), `Qwen3.8-FN-NVFP4-DQ8.basalt` (`123.28 GiB`), `Inkling-2-Mini-NVFP4-MX8.basalt` (`18.26 GiB`).

---

## 2. Как удалось добиться ускорения

### 2.1. Тюнинг конфигурации под 16 GB VRAM + 128 GB RAM + 8C/16T Zen 5
1. **Предзагрузка PLE в RAM (`--ple-io ram`):** при 128 GB DDR5 таблица n-gram PLE полностью держится в ОЗУ вместо случайных 4 KiB обращений с NVMe — устраняет провал скорости на первом холодном prefill (`12 058` → `21 216 t/s` на 16K).
2. **Пул потоков ровно под 8 физических ядер (`--pool-workers 7 --pool-affinity auto`):** 7 воркеров на физических ядрах + 1 ядро свободно под управляющий поток и GPU-диспетчер.
3. **Гибридный prefill (`--prefill auto:32768 --prefill-cpu-share 0.5 --short-read 128`):** разделение вычислений длинного промпта между RTX 5080 и AVX-512 ядрами Ryzen 7 9800X3D.
4. **Контекст до 512K и пул KV (`--kv int8 --max-context 524288 --kv-pool 163840 --vram-reserve-mib 400`):** сжатый KV-кеш + динамический пул, а также кеш диалогов в RAM/на диске (`--conversation-cache-mib 16384 --conversation-cache-disk-mib 16384`).
5. **Агрессивная адаптация экспертов (`--adapt-every 1 --adapt-swaps 96 --adapt-decay 0.85` + сохранение `.prof`):** быстрый перенос горячих экспертов в 16 GB VRAM.
6. **Спекулятивный декодинг (`--relaxed-drafting 0.5`):** повышает скорость генерации, но помечается `basalt-bench` как `LOSSY` (принимает допустимые черновые токены с порогом `0.5`). Для 100% строгого вывода удалите `"relaxed-drafting": 0.5` из JSON-конфига.

### 2.2. C++-оптимизации и нативная LTCG-сборка (в ветке `opt-rtx5080-9800x3d`)
На базе коммита `2594a9f0c` в движок добавлены:
* [src/kernels/cpu/nvfp4_avx512.cpp](../src/kernels/cpu/nvfp4_avx512.cpp):
  * скалярная таблица `ScaleLut` заменена на полностью векторное AVX-512 декодирование шкал `UE4M3`;
  * добавлен упреждающий `_mm_prefetch` (`ib + 4`, `_MM_HINT_T0`);
  * разделён регистровый путь `if constexpr (R * NT <= 8)` и тайлинг при большом числе токенов.
* [include/basalt/platform/cpu.hpp](../include/basalt/platform/cpu.hpp), [src/platform/cpu.cpp](../src/platform/cpu.cpp), [src/kernels/cpu/pool.cpp](../src/kernels/cpu/pool.cpp):
  * добавлена `set_thread_ideal_cpu()` (через Windows API `SetThreadIdealProcessorEx`) для привязки воркеров `ExpertPool` к предпочтительным физическим ядрам без жёсткой изоляции.
* Сборка в `build-9800x3d-ltcg`: `Release`, `/O2 /Ob2 /GL /DNDEBUG` (LTCG), `CMAKE_CUDA_ARCHITECTURES=120`.

---

## 3. Результаты замеров (`basalt-bench`)

Стенд: `basalt-bench --model models/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt -t conv,struct,prose -p 16384 --seed 42 -r 2` (2 повтора: первый холодный, второй прогретый).

| Режим | `pp16384` (tok/s) | `tg conv` (tok/s) | `tg struct` (tok/s) | `tg prose` (tok/s) | Примечание |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **[1/3] Стоковый `v0.8.0` + дефолтные флаги** | `15 602 ± 5 012` *(run 1: 12 058, run 2: 19 146)* | `288 ± 2` *(acc 58.7%)* | `673 ± 3` *(acc 92.3%)* | `232 ± 4` *(acc 50.3%)* | 19.6 GiB |
| **[2/3] Стоковый `v0.8.0` + тюнинг RTX 5080/9800X3D** | **`21 163 ± 76`** *(+35.6%)* | **`319 ± 3`** *(+10.8%)* | **`723 ± 1`** *(+7.4%)* | **`259 ± 8`** *(+11.6%)* | `LOSSY` (`--relaxed-drafting 0.5`), 39.9 GiB |
| **[3/3] Нативный LTCG-форк (`2594a9f0c`) + тот же тюнинг** | `20 411 ± 71` *(+30.8% к стоку)* | **`319 ± 2`** *(+10.8%)* | `719 ± 6` *(+6.8%)* | **`260 ± 1`** *(+12.1%)* | `LOSSY`, на декоде вровень с `v0.8.0`, на `pp16384` -3.5% из-за более старой базы |

**Честный вывод по сравнению бинарников:** основной выигрыш даёт связка тюнингованных флагов под 16 GB VRAM + 128 GB RAM (`+35.6%` на `pp16384` и `+7.4–12.1%` на декоде). Нативный C++-бинарник из `basalt-main` (`2594a9f0c`) идёт на уровне стокового релиза `v0.8.0` (`bb70ebecd4`) по генерации (`319`/`260`), но чуть уступает ему по prefill (`20 411` против `21 163`), так как релиз `v0.8.0` собран на более свежем апстриме — поэтому рекомендуется применять пресет и с актуальным релизом `v0.8.0+`, а C++-патчи переносить поверх последнего `main`.

---

## 4. Готовые пресеты и запуск

* Конфиг моделей: [presets/basalt_config.rtx5080-9800x3d.json](../presets/basalt_config.rtx5080-9800x3d.json)
* Скрипт запуска: [presets/start-rtx5080.ps1](../presets/start-rtx5080.ps1)

```powershell
.\presets\start-rtx5080.ps1
```
