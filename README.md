# Basalt — оптимизированный форк для десктопа (RTX 5080 16 GB + Ryzen 7 9800X3D + 128 GB RAM)

Оптимизированный профиль конфигурации и нативный C++/LTCG-форк движка **Basalt** для рабочей станции на **NVIDIA RTX 5080 (Blackwell `sm_120`)** и **AMD Ryzen 7 9800X3D (Zen 5 AVX-512)** под семейство моделей **Qwen4-35B-A3B** (и совместимые MoE).

> Основан на апстриме [jesdga95/basalt](https://github.com/jesdga95/basalt).
> Подробный технический разбор: [docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md](docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md).

---

## 1. Железо и целевые модели

* **GPU:** NVIDIA GeForce RTX 5080, **16 303 MiB GDDR7** (`sm_120`, драйвер `621.40`)
* **CPU:** AMD Ryzen 7 9800X3D (8 ядер / 16 потоков Zen 5, 3D V-Cache, AVX-512)
* **RAM:** 128 GB (125.6 GiB) DDR5
* **ОС:** Windows x64
* **Основная протестированная модель:** `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` (`41.56 GiB`)
* **Дополнительные профили в пресете:** `Qwen4-35B-A3B-Unbound-v1.4-Q8_0.basalt` (`57.48 GiB`), `Qwen4-35B-A3B-NVFP4.basalt` (`43.01 GiB`), `Qwen3.8-FN-NVFP4-DQ8.basalt` (`123.28 GiB`), `Inkling-2-Mini-NVFP4-MX8.basalt` (`18.26 GiB`)

---

## 2. Как достигнуто ускорение

### 2.1. Тюнинг конфигурации под 16 GB VRAM + 128 GB RAM + 9800X3D
1. **Предзагрузка PLE в ОЗУ (`--ple-io ram`):** при 128 GB DDR5 таблица n-gram PLE полностью загружается в оперативную память вместо случайных 4 KiB чтений с NVMe — устраняет просадку первого холодного prefill (`12 058` → `21 216 tok/s` на 16K).
2. **Пул воркеров под 8 физических ядер (`--pool-workers 7 --pool-affinity auto`):** 7 воркеров на физических ядрах Zen 5 + 1 ядро остаётся под управляющий поток и GPU-диспетчер.
3. **Гибридный prefill (`--prefill auto:32768 --prefill-cpu-share 0.5 --short-read 128`):** баланс вычислений длинного промпта между RTX 5080 и AVX-512 блоками 9800X3D.
4. **Длинный контекст и быстрая адаптация VRAM (`--kv int8 --max-context 524288 --kv-pool 163840 --vram-reserve-mib 400 --adapt-every 1 --adapt-swaps 96 --adapt-decay 0.85`):** до 512K контекста с динамическим пулом KV и сохранением профиля горячих экспертов.
5. **Спекулятивный декодинг (`--relaxed-drafting 0.5`):** ускоряет генерацию, но `basalt-bench` помечает такой режим как `LOSSY` (ослабленный порог приёмки черновых токенов). Для строгого lossless-вывода уберите `"relaxed-drafting": 0.5` из пресета.

### 2.2. Нативные C++-патчи и сборка под Zen 5 / Blackwell (`opt-rtx5080-9800x3d`)
На базе коммита `2594a9f0c` (ветка [`opt-rtx5080-9800x3d`](https://github.com/borodatWSL/basalt5080/tree/opt-rtx5080-9800x3d)) внесены:
* `src/kernels/cpu/nvfp4_avx512.cpp` — векторное AVX-512 декодирование шкал `UE4M3` без скалярной LUT-таблицы, `_mm_prefetch` (`ib + 4`, `_MM_HINT_T0`) и регистровый путь `if constexpr (R * NT <= 8)`.
* `include/basalt/platform/cpu.hpp`, `src/platform/cpu.cpp`, `src/kernels/cpu/pool.cpp` — `set_thread_ideal_cpu()` через Windows `SetThreadIdealProcessorEx` для предпочтительной привязки потоков `ExpertPool` к физическим ядрам.
* Сборка `build-9800x3d-ltcg`: `Release`, `/O2 /Ob2 /GL /DNDEBUG` (LTCG), `CMAKE_CUDA_ARCHITECTURES=120`.

---

## 3. Замеры скорости (`basalt-bench`)

Стенд: `basalt-bench --model models/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt -t conv,struct,prose -p 16384 --seed 42 -r 2` (2 прогона: холодный + тёплый).

| Режим | `pp16384` (tok/s) | `tg conv` (tok/s) | `tg struct` (tok/s) | `tg prose` (tok/s) | Заметка |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **[1/3] Стоковый `v0.8.0` + дефолтные флаги** | `15 602 ± 5 012` *(run 1: 12 058)* | `288 ± 2` | `673 ± 3` | `232 ± 4` | 19.6 GiB |
| **[2/3] Стоковый `v0.8.0` + тюнинг RTX 5080/9800X3D** | **`21 163 ± 76`** *(+35.6%)* | **`319 ± 3`** *(+10.8%)* | **`723 ± 1`** *(+7.4%)* | **`259 ± 8`** *(+11.6%)* | `LOSSY`, 39.9 GiB |
| **[3/3] Нативный LTCG-форк (`2594a9f0c`) + тот же тюнинг** | `20 411 ± 71` *(+30.8%)* | **`319 ± 2`** *(+10.8%)* | `719 ± 6` *(+6.8%)* | **`260 ± 1`** *(+12.1%)* | `LOSSY`, на декоде наравне с `v0.8.0` |

> Основной прирост даёт тюнингованный профиль под RTX 5080 + 128 GB RAM (`+35.6%` на prefill 16K и `+7.4–12.1%` на декоде). Нативный C++-бинарник на базе `2594a9f0c` на генерации идёт вровень со стоковым релизом `v0.8.0` (`bb70ebecd4`) и на 3.5% уступает ему по `pp16384` из-за более старого апстрим-коммита базы.

---

## 4. Готовые пресеты и запуск

* Конфиг моделей: [presets/basalt_config.rtx5080-9800x3d.json](presets/basalt_config.rtx5080-9800x3d.json)
* Скрипт запуска: [presets/start-rtx5080.ps1](presets/start-rtx5080.ps1)
* Полное техническое описание: [docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md](docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md)

```powershell
.\presets\start-rtx5080.ps1
```
