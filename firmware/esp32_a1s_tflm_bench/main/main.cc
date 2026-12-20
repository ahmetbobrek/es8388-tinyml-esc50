/*
 * Purpose (Test 2 / Aşama 5 rig): measures one INT8 TFLite Micro model on the
 * ESP32-A1S with the fixed measurement settings (240 MHz, -O2, ESP-IDF 5.5.3,
 * esp-tflite-micro 1.4.4). The model comes from egitim/rastgele_model.py
 * (model_data.cc). For each tensor-arena placement - PSRAM (K-1, main
 * scenario) and internal RAM (comparison) - it reports:
 *   - arena bytes actually used (interpreter.arena_used_bytes())
 *   - Invoke() time over 50 runs after 5 warm-up runs (median/P95/min/max)
 * Runs yield with vTaskDelay(1) outside the timed region (task watchdog, see
 * ../esp32_a1s_model_bench Test 1b). Output uses the BENCH CSV format of
 * ../esp32_a1s_model_bench/tools/collect_bench.py.
 *
 * Result 2026-12-08 (logs/bench_tflm_logmel_b40_h20_d3_w32_*.csv): random-weight
 * DS-CNN, 49x40 log-Mel input, depth 3, width 32, 6098 deployed parameters,
 * 18 000 B .tflite. Arena 52 332 B. Invoke median 216.8 ms with the arena in
 * PSRAM vs 20.1 ms in internal RAM (10.8x); P95 and max within 0.01 % of the
 * median, no system error lines. App binary 296 560 B (~278 KB without model).
 */
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "model_data.h"
#include "sdkconfig.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {

constexpr int kWarmup = 5;
constexpr int kRuns = 50;
/* Slow models (large candidates in PSRAM take seconds per Invoke) would make a
 * 55-run measurement last many minutes. The first Invoke (always a warm-up)
 * decides the plan: <= kSlowUs -> 5 warm-up + 50 runs (as in Test 2);
 * > kSlowUs -> 1 warm-up + kSlowRuns runs. The run count is part of the BENCH
 * line, so the log always says how many runs the percentiles come from. */
constexpr uint32_t kSlowUs = 2000000;
constexpr int kSlowWarmup = 1;
constexpr int kSlowRuns = 5;
constexpr size_t kProbeArenaBytes = 1024 * 1024; /* generous; real use is reported */

float MeasureCpuMhz()
{
    const int64_t t0 = esp_timer_get_time();
    const uint32_t c0 = esp_cpu_get_cycle_count();
    while (esp_timer_get_time() - t0 < 100000) {
    }
    return static_cast<float>(esp_cpu_get_cycle_count() - c0) /
           static_cast<float>(esp_timer_get_time() - t0);
}

void PrintHeap()
{
    printf("INFO,internal_free,%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    printf("INFO,internal_largest,%u\n", (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    printf("INFO,psram_largest,%u\n", (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM));
}

/* Returns arena bytes used, or 0 on failure. */
size_t RunCase(const tflite::Model *model, tflite::MicroMutableOpResolver<8> &resolver,
               const char *location, uint32_t caps, size_t arena_bytes)
{
    uint8_t *arena = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, arena_bytes, caps | MALLOC_CAP_8BIT));
    if (arena == nullptr) {
        printf("ERROR,arena_alloc,%s,%u\n", location, (unsigned)arena_bytes);
        return 0;
    }
    size_t used = 0;
    {
        tflite::MicroInterpreter interpreter(model, resolver, arena, arena_bytes);
        if (interpreter.AllocateTensors() != kTfLiteOk) {
            printf("ERROR,allocate_tensors,%s\n", location);
        } else {
            used = interpreter.arena_used_bytes();
            TfLiteTensor *input = interpreter.input(0);
            for (size_t i = 0; i < input->bytes; ++i) {
                input->data.int8[i] = static_cast<int8_t>((i * 37 + 11) & 0x7f) - 64;
            }
            uint32_t samples[kRuns];
            int warmup = kWarmup;
            int runs = kRuns;
            for (int i = 0; i < warmup + runs; ++i) {
                const int64_t t0 = esp_timer_get_time();
                const TfLiteStatus status = interpreter.Invoke();
                const int64_t dt = esp_timer_get_time() - t0;
                vTaskDelay(1);
                if (status != kTfLiteOk) {
                    printf("ERROR,invoke,%s\n", location);
                    used = 0;
                    break;
                }
                if (i == 0 && dt > kSlowUs) {
                    warmup = kSlowWarmup;
                    runs = kSlowRuns;
                }
                if (i >= warmup) {
                    samples[i - warmup] = static_cast<uint32_t>(dt);
                }
            }
            if (used != 0) {
                std::sort(samples, samples + runs);
                printf("BENCH,1,invoke_us,%s,%u,%d,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n",
                       location, (unsigned)used, runs, samples[runs / 2],
                       samples[runs * 95 / 100 - 1], samples[0], samples[runs - 1]);
                printf("INFO,output_shape,%d,%d\n", interpreter.output(0)->dims->data[0],
                       interpreter.output(0)->dims->data[1]);
            }
        }
    }
    heap_caps_free(arena);
    return used;
}

}  // namespace

extern "C" void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(500));
    printf("BENCH_START,test2\n");
    printf("INFO,model,%s\n", g_model_id);
    printf("INFO,model_bytes,%u\n", g_model_len);
    printf("INFO,cpu_mhz_config,%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("INFO,cpu_mhz_measured,%.2f\n", MeasureCpuMhz());
#if CONFIG_COMPILER_OPTIMIZATION_PERF
    printf("INFO,optimization,O2_perf\n");
#else
    printf("INFO,optimization,not_perf\n");
#endif
    PrintHeap();

    const tflite::Model *model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("ERROR,schema,%" PRIu32 "\n", model->version());
        printf("BENCH_DONE\n");
        return;
    }
    static tflite::MicroMutableOpResolver<8> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddMean();
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddQuantize();
    resolver.AddDequantize();

    printf("CSV_HEADER,round,test,location,arena_bytes,runs,median,p95,min,max\n");
    const size_t used = RunCase(model, resolver, "psram", MALLOC_CAP_SPIRAM, kProbeArenaBytes);
    if (used != 0) {
        /* Internal RAM gets the measured size plus a small margin. */
        RunCase(model, resolver, "internal", MALLOC_CAP_INTERNAL, used + 1024);
    }
    PrintHeap();
    printf("BENCH_DONE\n");
    fflush(stdout);
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}
