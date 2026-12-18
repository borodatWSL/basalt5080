# Basalt — оптимизированный форк для десктопа (RTX 5080 16 GB + Ryzen 7 9800X3D + 128 GB RAM)

Оптимизированный **100% lossless** профиль конфигурации (без потери качества) и нативный C++/LTCG-форк движка **Basalt** для рабочей станции на **NVIDIA RTX 5080 (Blackwell `sm_120`)** и **AMD Ryzen 7 9800X3D (Zen 5 AVX-512)** под семейство моделей **Qwen4-35B-A3B** (и совместимые MoE).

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

## 2. За счёт чего достигнуто ускорение (100% Lossless)

### 2.1. Тюнинг конфигурации под 16 GB VRAM + 128 GB RAM + 9800X3D
1. **Предзагрузка PLE в ОЗУ (`--ple-io ram`):** при 128 GB DDR5 таблица n-gram PLE полностью загружается в оперативную память (`39.9 GiB` в памяти вместо `19.6 GiB` + случайных 4 KiB чтений с NVMe) — полностью lossless и убирает провал скорости на первом холодном prefill (`12 058` → `20 871 tok/s` на 16K).
2. **Пул воркеров под 8 физических ядер (`--pool-workers 7 --pool-affinity auto`):** 7 воркеров на физических ядрах Zen 5 + 1 ядро остаётся под управляющий поток и GPU-диспетчер.
3. **Гибридный prefill (`--prefill auto:32768 --prefill-cpu-share 0.5 --short-read 128`):** баланс вычислений длинного промпта между RTX 5080 и AVX-512 блоками 9800X3D.
4. **Длинный контекст и адаптация VRAM (`--kv int8 --max-context 524288 --kv-pool 163840 --vram-reserve-mib 400 --adapt-every 1 --adapt-swaps 96 --adapt-decay 0.85`):** до 512K контекста с динамическим пулом KV и сохранением профиля горячих экспертов.

### 2.2. Нативные C++-патчи и сборка под Zen 5 / Blackwell (`opt-rtx5080-9800x3d` + `main`)
* `src/kernels/cpu/nvfp4_avx512.cpp` — векторное AVX-512 декодирование шкал `UE4M3` без скалярной LUT-таблицы, `_mm_prefetch` (`ib + 4`, `_MM_HINT_T0`) и регистровый путь `if constexpr (R * NT <= 8)`.
* `include/basalt/platform/cpu.hpp`, `src/platform/cpu.cpp`, `src/kernels/cpu/pool.cpp` — `set_thread_ideal_cpu()` через Windows `SetThreadIdealProcessorEx` для предпочтительной привязки потоков `ExpertPool` к физическим ядрам.
* Сборка `build-9800x3d-ltcg`: `Release`, `/O2 /Ob2 /GL /DNDEBUG` (LTCG), `CMAKE_CUDA_ARCHITECTURES=120`.

---

## 3. Замеры скорости (`basalt-bench`, строгий Lossless)

Стенд: `basalt-bench --model models/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt -t conv,struct,prose -p 16384 --seed 42 -r 2` (2 прогона: холодный + тёплый, без плашки `LOSSY`).

| Режим | `pp16384` (tok/s) | `tg conv` (tok/s) | `tg struct` (tok/s) | `tg prose` (tok/s) | Заметка |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **[1] Стоковый `v0.8.0` + дефолтные флаги** | `15 602 ± 5 012` *(run 1: 12 058)* | `288 ± 2` | `673 ± 3` | `232 ± 4` | База, `19.6 GiB` |
| **[2] Стоковый `v0.8.0` + наш Lossless-тюнинг** | `20 312 ± 140` *(+30.2%)* | `307 ± 13` *(+6.6%)* | **`715 ± 3`** *(+6.2%)* | **`253 ± 1`** *(+9.1%)* | **100% Lossless**, `39.9 GiB` |
| **[3] Нативный LTCG-форк + наш Lossless-тюнинг** | **`20 937 ± 93`** *(+34.2%)* | **`316 ± 9`** *(+9.7%)* | `703 ± 1` *(+4.5%)* | `251 ± 4` *(+8.2%)* | **100% Lossless**, быстрее стока на `pp16384` и `conv` |

---

## 4. Опционально: как выжать ещё чуть больше скорости (`LOSSY`)

По умолчанию в пресете настроена **чистая 100% Lossless**-конфигурация, без каких-либо искажений распределения токенов. Если для чата/черновиков или текста важнее максимальный `tok/s` и допустима пометка `LOSSY` от `basalt-bench`, в секцию нужной модели в JSON можно добавить один параметр:

```json
"relaxed-drafting": 0.5
```

Это смягчает порог приёмки спекулятивных токенов драфтера и на тех же замерах даёт дополнительный прирост:
* `pp16384`: до **`21 163 ± 76 tok/s`**
* `tg conv`: **`319 ± 3 tok/s`**
* `tg struct`: **`723 ± 1 tok/s`**
* `tg prose`: **`259–260 tok/s`**

*(Для строгого кода, JSON и точной логики этот параметр рекомендуется **не** включать).*

---

## 5. Готовые пресеты и запуск

* Конфиг моделей (100% Lossless): [presets/basalt_config.rtx5080-9800x3d.json](presets/basalt_config.rtx5080-9800x3d.json)
* Скрипт запуска: [presets/start-rtx5080.ps1](presets/start-rtx5080.ps1)
* Полное техническое описание: [docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md](docs/OPTIMIZATION_DESKTOP_RTX5080_9800X3D.md)

```powershell
.\presets\start-rtx5080.ps1
```
