/*
 * Purpose (makale 4.7): son yapılandırmanın (logmel_b32_h20_d4_w128, eğitilmiş INT8, tohum 0) kartta
 * uçtan uca ölçümü ve bilgisayar–kart eşdeğerliği. Sabit ayarlar: 240 MHz, -O2 (PERF), ESP-IDF 5.5.3,
 * esp-tflite-micro 1.4.4, esp-dsp 1.8.2, tensör arenası dahili RAM'de.
 *
 * Hat (1 s pencere, 16 000 int16 örnek -> karar):
 *   ölçek -> Hann (400) -> 512'ye sıfır doldurma -> FFT 512 (esp-dsp) -> güç (257 kutu) -> seyrek HTK Mel
 *   (32 bant) -> ln(x + eps) -> bant başına normalizasyon (son modelin .norm.npz değerleri) ->
 *   INT8 giriş nicemlemesi (modelin giriş ölçeği/sıfır noktası) -> TFLM Invoke -> INT8 çıkış.
 * Öznitelik kodu ../esp32_a1s_feature_bench/main/main.c ile aynıdır (Python referansıyla doğrulanmış).
 * Tablolar, test pencereleri ve bilgisayarın beklenen çıkışları main/e2e_tables.h'den gelir
 * (egitim/kart_son_model.py üretir).
 *
 * Çıktı satırları (egitim/kart_son_model.py okur):
 *   INFO,...                     yapılandırma, bellek
 *   EQ,i,sinif,kart_argmax,pc_argmax,giris_farkli,giris_max_fark,cikis_max_fark
 *   BENCH,e2e,<ad>,runs,median_us,p95_us,min_us,max_us   (ad: oznitelik, invoke, toplam)
 *   MEM,...                      arena, tamponlar, yığın, en düşük boş heap
 */
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "dsps_fft2r.h"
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
#include "e2e_tables.h"

namespace {

constexpr int kFrame = 400;
constexpr int kNfft = 512;
constexpr int kBins = 257;
constexpr int kWarmup = 10;
constexpr int kRuns = 1000;
constexpr size_t kProbeArenaBytes = 512 * 1024;

int16_t *s_audio;   /* 16 000 örnek: kartta I2S tamponunun yerini tutar (dahili RAM) */
float *s_fft;       /* 2 * NFFT */
float *s_power;     /* NBINS */
uint32_t s_times[3][kRuns];

/* 49 x 32 log-Mel, normalize edilmiş ve doğrudan modelin INT8 girişine yazılmış. */
void Extract(const int16_t *x, int8_t *q, float in_scale, int in_zero)
{
    const float inv_scale = 1.0f / 32768.0f;
    const float inv_in = 1.0f / in_scale;
    float logmel[E2E_BANDS];
    for (int f = 0; f < E2E_FRAMES; ++f) {
        const int16_t *s = x + f * E2E_HOP;
        for (int i = 0; i < kFrame; ++i) {
            s_fft[2 * i] = static_cast<float>(s[i]) * inv_scale * kWindow[i];
            s_fft[2 * i + 1] = 0.0f;
        }
        memset(&s_fft[2 * kFrame], 0, sizeof(float) * 2 * (kNfft - kFrame));
        dsps_fft2r_fc32(s_fft, kNfft);
        dsps_bit_rev_fc32(s_fft, kNfft);
        for (int k = 0; k < kBins; ++k) {
            const float re = s_fft[2 * k], im = s_fft[2 * k + 1];
            s_power[k] = re * re + im * im;
        }
        const float *w = kMelW;
        for (int b = 0; b < E2E_BANDS; ++b) {
            const float *p = s_power + kMelStart[b];
            float acc = 0.0f;
            for (int j = 0; j < kMelLen[b]; ++j) acc += p[j] * w[j];
            w += kMelLen[b];
            logmel[b] = logf(acc + kEps);
        }
        int8_t *o = q + f * E2E_BANDS;
        for (int b = 0; b < E2E_BANDS; ++b) {
            const float v = (logmel[b] - kNormMean[b]) * kNormInv[b];
            const long r = lrintf(v * inv_in) + in_zero;
            o[b] = static_cast<int8_t>(r > 127 ? 127 : (r < -128 ? -128 : r));
        }
    }
}

int Argmax(const int8_t *v, int n)
{
    int a = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[a]) a = i;
    return a;
}

void Summary(const char *name, uint32_t *t)
{
    std::sort(t, t + kRuns);
    printf("BENCH,e2e,%s,%d,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%" PRIu32 "\n", name, kRuns, t[kRuns / 2],
           t[kRuns * 95 / 100 - 1], t[0], t[kRuns - 1]);
}

float MeasureCpuMhz()
{
    const int64_t t0 = esp_timer_get_time();
    const uint32_t c0 = esp_cpu_get_cycle_count();
    while (esp_timer_get_time() - t0 < 100000) {
    }
    return static_cast<float>(esp_cpu_get_cycle_count() - c0) / static_cast<float>(esp_timer_get_time() - t0);
}

unsigned FreeInternal() { return heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT); }

}  // namespace

extern "C" void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(500));
    printf("BENCH_START,son_model\n");
    printf("INFO,model,%s\n", g_model_id);
    printf("INFO,model_bytes,%u\n", g_model_len);
    printf("INFO,cpu_mhz_config,%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("INFO,cpu_mhz_measured,%.2f\n", MeasureCpuMhz());
#if CONFIG_COMPILER_OPTIMIZATION_PERF
    printf("INFO,optimization,O2_perf\n");
#else
    printf("INFO,optimization,not_perf\n");
#endif
    const unsigned free0 = FreeInternal();
    printf("INFO,internal_free_start,%u\n", free0);
    printf("INFO,internal_largest_start,%u\n",
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));

    const tflite::Model *model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("ERROR,schema\nBENCH_DONE\n");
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

    /* 1) Arena boyutu: PSRAM'de bol alanla ölç, sonra dahili RAM'e tam boyutla (+1 KiB) yerleştir. */
    size_t used = 0;
    {
        uint8_t *probe = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, kProbeArenaBytes, MALLOC_CAP_SPIRAM));
        if (probe == nullptr) {
            printf("ERROR,probe_alloc\nBENCH_DONE\n");
            return;
        }
        {
            tflite::MicroInterpreter p(model, resolver, probe, kProbeArenaBytes);
            if (p.AllocateTensors() == kTfLiteOk) used = p.arena_used_bytes();
        }
        heap_caps_free(probe);
    }
    if (used == 0) {
        printf("ERROR,allocate_tensors_probe\nBENCH_DONE\n");
        return;
    }
    const size_t arena_bytes = used + 1024;
    uint8_t *arena = static_cast<uint8_t *>(
        heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    s_audio = static_cast<int16_t *>(heap_caps_malloc(sizeof(int16_t) * E2E_WINDOW, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    s_fft = static_cast<float *>(heap_caps_aligned_alloc(16, sizeof(float) * 2 * kNfft, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    s_power = static_cast<float *>(heap_caps_malloc(sizeof(float) * kBins, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (!arena || !s_audio || !s_fft || !s_power) {
        printf("ERROR,alloc,arena=%d,audio=%d,fft=%d,power=%d\nBENCH_DONE\n", arena != nullptr, s_audio != nullptr,
               s_fft != nullptr, s_power != nullptr);
        return;
    }
    if (dsps_fft2r_init_fc32(nullptr, kNfft) != ESP_OK) {
        printf("ERROR,fft_init\nBENCH_DONE\n");
        return;
    }
    static tflite::MicroInterpreter interpreter(model, resolver, arena, arena_bytes);
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("ERROR,allocate_tensors\nBENCH_DONE\n");
        return;
    }
    TfLiteTensor *in = interpreter.input(0);
    TfLiteTensor *out = interpreter.output(0);
    const float in_scale = in->params.scale;
    const int in_zero = in->params.zero_point;
    printf("INFO,input,%d,%.9g,%d\n", (int)in->bytes, in_scale, in_zero);
    printf("INFO,output,%d,%.9g,%d\n", (int)out->bytes, out->params.scale, (int)out->params.zero_point);
    if ((int)in->bytes != E2E_FRAMES * E2E_BANDS || (int)out->bytes != E2E_CLASSES ||
        fabsf(in_scale - kInScale) > 1e-9f || in_zero != kInZero) {
        printf("ERROR,io_mismatch\nBENCH_DONE\n");
        return;
    }
    const unsigned free1 = FreeInternal();
    printf("MEM,arena_used,%u\n", (unsigned)interpreter.arena_used_bytes());
    printf("MEM,arena_alloc,%u\n", (unsigned)arena_bytes);
    printf("MEM,buffers,%u\n", (unsigned)(sizeof(int16_t) * E2E_WINDOW + sizeof(float) * (2 * kNfft + kBins)));
    printf("MEM,internal_free_after_alloc,%u\n", free1);
    printf("MEM,internal_used_by_pipeline,%u\n", free0 - free1);

    /* 2) Eşdeğerlik: her test penceresi bir kez; bilgisayarın INT8 girişi ve çıkışıyla karşılaştırılır. */
    printf("CSV_HEADER,EQ,i,class,board_argmax,pc_argmax,input_diff_count,input_max_diff,output_max_diff\n");
    int agree = 0;
    for (int i = 0; i < E2E_N; ++i) {
        memcpy(s_audio, kWindows[i], sizeof(int16_t) * E2E_WINDOW);
        Extract(s_audio, in->data.int8, in_scale, in_zero);
        int dcount = 0, dmax = 0;
        for (int j = 0; j < E2E_FRAMES * E2E_BANDS; ++j) {
            const int d = abs(in->data.int8[j] - kPcInput[i][j]);
            dcount += d != 0;
            dmax = std::max(dmax, d);
        }
        if (interpreter.Invoke() != kTfLiteOk) {
            printf("ERROR,invoke\nBENCH_DONE\n");
            return;
        }
        int omax = 0;
        for (int c = 0; c < E2E_CLASSES; ++c) omax = std::max(omax, abs(out->data.int8[c] - kPcOutput[i][c]));
        const int a = Argmax(out->data.int8, E2E_CLASSES);
        agree += a == kPcArgmax[i];
        printf("EQ,%d,%d,%d,%d,%d,%d,%d\n", i, kClass[i], a, kPcArgmax[i], dcount, dmax, omax);
        vTaskDelay(1);
    }
    printf("INFO,eq_agree,%d,%d\n", agree, E2E_N);

    /* 3) Zamanlama: 10 ısınma + 1000 ölçüm, pencereler sırayla; ses kopyası zamanlamanın dışında. */
    int k = 0;
    for (int r = 0; r < kWarmup + kRuns; ++r) {
        memcpy(s_audio, kWindows[r % E2E_N], sizeof(int16_t) * E2E_WINDOW);
        const int64_t t0 = esp_timer_get_time();
        Extract(s_audio, in->data.int8, in_scale, in_zero);
        const int64_t t1 = esp_timer_get_time();
        interpreter.Invoke();
        volatile int a = Argmax(out->data.int8, E2E_CLASSES);
        (void)a;
        const int64_t t2 = esp_timer_get_time();
        vTaskDelay(1);
        if (r >= kWarmup) {
            s_times[0][k] = static_cast<uint32_t>(t1 - t0);
            s_times[1][k] = static_cast<uint32_t>(t2 - t1);
            s_times[2][k] = static_cast<uint32_t>(t2 - t0);
            ++k;
        }
    }
    printf("CSV_HEADER,BENCH,e2e,name,runs,median_us,p95_us,min_us,max_us\n");
    Summary("oznitelik", s_times[0]);
    Summary("invoke", s_times[1]);
    Summary("toplam", s_times[2]);

    printf("MEM,stack_high_water_bytes,%u\n", (unsigned)uxTaskGetStackHighWaterMark(nullptr));
    printf("MEM,stack_size,%d\n", CONFIG_ESP_MAIN_TASK_STACK_SIZE);
    printf("MEM,internal_min_free_ever,%u\n",
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    printf("BENCH_DONE\n");
    fflush(stdout);
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
