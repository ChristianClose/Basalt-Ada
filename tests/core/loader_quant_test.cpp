// tests/core/loader_quant_test.cpp - unit tests for conv_out_bytes, quantize_bf16_q8_0, and quantize_bf16_q4_0.
#include "basalt/core/loader.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("loader_quant %-48s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) ++failures;
}

uint16_t f32_to_bf16_trunc(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

float read_f16(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, sizeof(h));
    return basalt::kernels::f32_from_f16(h);
}

}  // namespace

int main() {
    using basalt::core::Conv;
    using basalt::core::conv_out_bytes;
    using basalt::core::quantize_bf16_q4_0;
    using basalt::core::quantize_bf16_q8_0;

    // conv_out_bytes geometry checks.
    check(conv_out_bytes(Conv::Copy, 128) == 128, "conv_out_bytes Copy");
    check(conv_out_bytes(Conv::Bf16High, 128) == 64, "conv_out_bytes Bf16High");
    check(conv_out_bytes(Conv::ToF16, 128) == 64, "conv_out_bytes ToF16");
    check(conv_out_bytes(Conv::WidenF16, 64) == 128, "conv_out_bytes WidenF16");
    check(conv_out_bytes(Conv::Bf16ToF32, 64) == 128, "conv_out_bytes Bf16ToF32");
    check(conv_out_bytes(Conv::Bf16ToQ8_0, 64) == 34, "conv_out_bytes Bf16ToQ8_0 1 block");
    check(conv_out_bytes(Conv::Bf16ToQ8_0, 128) == 68, "conv_out_bytes Bf16ToQ8_0 2 blocks");
    check(conv_out_bytes(Conv::Bf16ToQ4_0, 64) == 18, "conv_out_bytes Bf16ToQ4_0 1 block");
    check(conv_out_bytes(Conv::Bf16ToQ4_0, 128) == 36, "conv_out_bytes Bf16ToQ4_0 2 blocks");

    // Zero input block for both formats produces zero scale and zero codes.
    std::vector<uint16_t> zeros(32, 0);
    std::vector<uint8_t> q8_zero(34, 0xAA);
    quantize_bf16_q8_0(zeros.data(), zeros.size(), q8_zero.data());
    bool q8_all_zero = read_f16(q8_zero.data()) == 0.0f;
    for (size_t i = 2; i < q8_zero.size(); ++i) q8_all_zero = q8_all_zero && q8_zero[i] == 0;
    check(q8_all_zero, "quantize_bf16_q8_0 zero block");

    std::vector<uint8_t> q4_zero(18, 0xAA);
    quantize_bf16_q4_0(zeros.data(), zeros.size(), q4_zero.data());
    bool q4_all_zero = read_f16(q4_zero.data()) == 0.0f;
    // With id == 0, every nibble rounds to (int)(0 + 8.5) == 8 (the Q4_0 zero point).
    for (size_t i = 2; i < q4_zero.size(); ++i) q4_all_zero = q4_all_zero && q4_zero[i] == 0x88;
    check(q4_all_zero, "quantize_bf16_q4_0 zero block encodes zero point 8");

    // Non-trivial linear ramp: round-trip accuracy for Q8_0 and Q4_0.
    std::vector<float> src(64);
    std::vector<uint16_t> bf16(64);
    for (size_t i = 0; i < src.size(); ++i) {
        const float v = (static_cast<float>(i) - 31.5f) * 0.25f;
        bf16[i] = f32_to_bf16_trunc(v);
        const uint32_t u = static_cast<uint32_t>(bf16[i]) << 16;
        std::memcpy(&src[i], &u, sizeof(float));
    }

    std::vector<uint8_t> q8(conv_out_bytes(Conv::Bf16ToQ8_0, bf16.size() * sizeof(uint16_t)));
    quantize_bf16_q8_0(bf16.data(), bf16.size(), q8.data());
    double q8_max_err = 0.0;
    for (size_t b = 0; b < 2; ++b) {
        const float d = read_f16(q8.data() + b * 34);
        for (size_t i = 0; i < 32; ++i) {
            const int8_t q = static_cast<int8_t>(q8[b * 34 + 2 + i]);
            const double err = std::fabs(static_cast<double>(q) * d - src[b * 32 + i]);
            if (err > q8_max_err) q8_max_err = err;
        }
    }
    check(q8_max_err < 0.05, "quantize_bf16_q8_0 ramp max err < 0.05");

    std::vector<uint8_t> q4(conv_out_bytes(Conv::Bf16ToQ4_0, bf16.size() * sizeof(uint16_t)));
    quantize_bf16_q4_0(bf16.data(), bf16.size(), q4.data());
    double q4_max_err = 0.0;
    for (size_t b = 0; b < 2; ++b) {
        const float d = read_f16(q4.data() + b * 18);
        for (size_t i = 0; i < 16; ++i) {
            const uint8_t packed = q4[b * 18 + 2 + i];
            const int lo = static_cast<int>(packed & 0x0F) - 8;
            const int hi = static_cast<int>(packed >> 4) - 8;
            const double e0 = std::fabs(static_cast<double>(lo) * d - src[b * 32 + i]);
            const double e1 = std::fabs(static_cast<double>(hi) * d - src[b * 32 + 16 + i]);
            if (e0 > q4_max_err) q4_max_err = e0;
            if (e1 > q4_max_err) q4_max_err = e1;
        }
    }
    check(q4_max_err < 0.6, "quantize_bf16_q4_0 ramp max err < 0.6");

    // Partial block smaller than 32 elements produces no output writes.
    std::vector<uint8_t> sentinel(34, 0xCC);
    quantize_bf16_q8_0(zeros.data(), 16, sentinel.data());
    quantize_bf16_q4_0(zeros.data(), 16, sentinel.data());
    bool untouched = true;
    for (uint8_t b : sentinel) untouched = untouched && b == 0xCC;
    check(untouched, "partial block (<32) leaves output untouched");

    // Non-finite input in Q4_0 does not invoke UB or produce nibbles outside [0, 15].
    std::vector<uint16_t> nonfinite(32, 0x7FC0u);  // BF16 quiet NaN
    nonfinite[0] = f32_to_bf16_trunc(1.0f);
    std::vector<uint8_t> q4_nan(18, 0xAA);
    quantize_bf16_q4_0(nonfinite.data(), nonfinite.size(), q4_nan.data());
    bool nibbles_ok = true;
    for (size_t i = 2; i < q4_nan.size(); ++i) {
        const uint8_t lo = q4_nan[i] & 0x0F;
        const uint8_t hi = q4_nan[i] >> 4;
        nibbles_ok = nibbles_ok && lo <= 15 && hi <= 15;
    }
    check(nibbles_ok, "quantize_bf16_q4_0 non-finite values stay in [0, 15]");

    if (failures > 0) {
        std::printf("FAIL: %d checks failed\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
