# GELU на Ascend C

## Описание

Реализация exact GELU на языке Ascend C
для целевой архитектуры dav-2201.

Рассматриваются два варианта:
- Naive — обработка всего массива в UB.
- Tiled — обработка массива блоками TILE_SIZE.

## Формула

GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))

## Среда

- Ubuntu 22.04.5 LTS / WSL2
- CANN 9.2.0
- Bisheng Clang 15.0.5
- Ascend C Simulator
- Architecture: dav-2201
- Simulator mode: Serial
- Data type: float32
- UB: 192 KiB - 256 bytes

## Методика

- 3 warmup-запуска
- 11 измеряемых запусков
- медиана времени
- CPU reference: std::erf
- входные значения: [-4, 4]

## Результаты

Основные результаты находятся в data/.

Графики находятся в plots/.

Сырые логи экспериментов находятся в logs/.

## Сборка

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh

cmake -G Ninja \
  -S . \
  -B build \
  -DCMAKE_ASC_ARCHITECTURES=dav-2201 \
  -DCMAKE_ASC_RUN_MODE=sim \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build -j$(nproc)

cd build
./demo
cd ~


учше
exit





q

python3 scripts/plot_results.py
