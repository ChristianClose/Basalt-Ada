// src/artifact/dequant.cpp - the `basalt-dequant` CLI (dequantize a GGUF tensor and dump F32).
// The dequantizers themselves are header-only in include/basalt/artifact/dequant.hpp.
#include "basalt/artifact/dequant.hpp"

#ifdef DEQUANT_SELFTEST
namespace {

constexpr uint32_t kTypeQ5_0 = 6;
constexpr uint32_t kTypeQ3_K = 11;
constexpr uint32_t kTypeQ4_K = 12;
constexpr uint32_t kTypeQ5_K = 13;
constexpr uint32_t kTypeQ6_K = 14;
constexpr uint32_t kTypeIQ4_NL = 20;
constexpr uint32_t kTypeIQ4_XS = 23;
constexpr uint32_t kTypeQ2_0 = 42;

constexpr uint64_t kQ2_0BlockElems = 64;
constexpr uint64_t kQ2_0BlockBytes = 18;
constexpr int kMaxSpotCheckTensors = 8;
constexpr uint64_t kChecksumWindowBlocks = 64;
constexpr int kMaxViolationPrints = 4;
constexpr int kRefFirstElems = 8;
constexpr int kSuperBlockElems = 256;
constexpr int kLegacyBlockElems = 32;

struct SelftestQuantSpec {
    uint32_t type;
    int block_bytes;
    int block_elems;
    void (*dequant)(const uint8_t*, float*);
};

constexpr SelftestQuantSpec kSelftestSpecs[] = {
    {kTypeQ5_0, 22, kLegacyBlockElems, basalt::dequantize_q5_0},
    {kTypeIQ4_NL, 18, kLegacyBlockElems, basalt::dequantize_iq4_nl},
    {kTypeQ3_K, 110, kSuperBlockElems, basalt::dequantize_q3_K},
    {kTypeQ4_K, 144, kSuperBlockElems, basalt::dequantize_q4_K},
    {kTypeQ5_K, 176, kSuperBlockElems, basalt::dequantize_q5_K},
    {kTypeQ6_K, 210, kSuperBlockElems, basalt::dequantize_q6_K},
    {kTypeIQ4_XS, 136, kSuperBlockElems, basalt::dequantize_iq4_xs},
};

const SelftestQuantSpec* find_selftest_spec(uint32_t type) {
    for (const auto& spec : kSelftestSpecs)
        if (spec.type == type) return &spec;
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: dequant <file.gguf>\n");
        return 2;
    }
    try {
        basalt::GgufFile g(argv[1]);
        const uint64_t payload = g.file_size() - g.data_start();
        auto safe_elements = [](const basalt::TensorInfo& t) -> uint64_t {
            uint64_t n = 1;
            for (uint64_t d : t.shape) {
                if (d != 0 && n > (std::numeric_limits<uint64_t>::max)() / d)
                    throw std::runtime_error("tensor '" + t.name + "' element count overflow");
                n *= d;
            }
            return n;
        };
        auto check_bounds = [&](const basalt::TensorInfo& t, uint64_t nb, uint64_t bsz) {
            if (t.offset > payload || nb > (payload - t.offset) / bsz)
                throw std::runtime_error("tensor '" + t.name + "' extends past end of file");
        };
        int checked = 0, bad = 0;
        for (const auto& t : g.tensors()) {
            if (t.type != kTypeQ2_0) continue; // Q2_0 only for now
            if (checked >= kMaxSpotCheckTensors) break;
            const uint64_t nblocks = safe_elements(t) / kQ2_0BlockElems;
            check_bounds(t, nblocks, kQ2_0BlockBytes);
            const uint8_t* base = g.tensor_data(t);
            for (uint64_t b = 0; b < nblocks && b < kChecksumWindowBlocks; ++b) {
                const uint8_t* blk = base + b * kQ2_0BlockBytes;
                float out[kQ2_0BlockElems];
                basalt::dequantize_q2_0(blk, out);
                const float d = basalt::fp16_to_fp32(basalt::read_u16(blk));
                // STRUCTURAL INVARIANT: every value must be exactly one of {-d, 0, d, 2d}.
                for (uint64_t j = 0; j < kQ2_0BlockElems; ++j) {
                    const float v = out[j];
                    const bool ok = (v == -d) || (v == 0.0f) || (v == d) || (v == 2.0f * d) || (d == 0.0f);
                    if (!ok) {
                        ++bad;
                        if (bad < kMaxViolationPrints)
                            std::printf("  VIOLATION %s block %llu elem %llu: v=%g d=%g\n", t.name.c_str(),
                                        (unsigned long long)b, (unsigned long long)j, v, d);
                    }
                }
            }
            if (checked == 0) {
                // A folded checksum over the FIRST window of blocks, for cross-checking against the Python
                // implementation on identical bytes. A single implementation being self-consistent
                // proves little - two disagreeing is what finds bugs.
                double sum = 0, sumabs = 0;
                for (uint64_t b = 0; b < nblocks && b < kChecksumWindowBlocks; ++b) {
                    float out[kQ2_0BlockElems];
                    basalt::dequantize_q2_0(base + b * kQ2_0BlockBytes, out);
                    for (uint64_t j = 0; j < kQ2_0BlockElems; ++j) {
                        sum += out[j];
                        sumabs += std::fabs(out[j]);
                    }
                }
                std::printf("  CHECKSUM %s sum=%.10g sumabs=%.10g\n", t.name.c_str(), sum, sumabs);
            }
            ++checked;
        }
        // Cross-check on the same block window gguf-py is given, stopping after IQ4_XS.
        for (const auto& t : g.tensors()) {
            const SelftestQuantSpec* spec = find_selftest_spec(t.type);
            if (!spec) continue;
            const uint64_t nb = safe_elements(t) / (uint64_t)spec->block_elems;
            check_bounds(t, nb, (uint64_t)spec->block_bytes);
            const uint8_t* base = g.tensor_data(t);
            double sum = 0, sumabs = 0;
            for (uint64_t b = 0; b < nb && b < kChecksumWindowBlocks; ++b) {
                float out[kSuperBlockElems];
                spec->dequant(base + b * (uint64_t)spec->block_bytes, out);
                for (int j = 0; j < spec->block_elems; ++j) {
                    sum += out[j];
                    sumabs += std::fabs(out[j]);
                }
            }
            std::printf("  CHECKSUM %s %s sum=%.10g sumabs=%.10g\n", t.type_name(), t.name.c_str(), sum,
                        sumabs);
            if (nb > 0) {
                float f8[kSuperBlockElems];
                spec->dequant(base, f8);
                std::printf("  REF first8:");
                for (int j = 0; j < kRefFirstElems; ++j) std::printf(" %.6g", f8[j]);
                std::printf("\n");
            }
            if (t.type == kTypeIQ4_XS) break; // stop after the first IQ4_XS tensor
        }
        std::printf("%s\n  Q2_0 tensors spot-checked: %d\n  symbolic invariant violations: %d -> %s\n",
                    argv[1], checked, bad, bad ? "FAIL" : "PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif
