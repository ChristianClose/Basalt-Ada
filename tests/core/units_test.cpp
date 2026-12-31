// tests/core/units_test.cpp - checks for binary byte-unit constants and conversions in basalt/units.hpp.
#include "basalt/units.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("units %-48s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) ++failures;
}

void check_near(double got, double want, const char* what) {
    const bool ok = std::fabs(got - want) <= 1e-12;
    std::printf("units %-48s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got %.17g want %.17g\n", got, want);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace basalt::units;

    static_assert(kBytesPerKiB == 1024ull);
    static_assert(kBytesPerMiB == 1024ull * 1024ull);
    static_assert(kBytesPerGiB == 1024ull * 1024ull * 1024ull);
    static_assert(kib_to_bytes(3) == 3072ull);
    static_assert(mib_to_bytes(2) == 2097152ull);
    static_assert(gib_to_bytes(4) == 4294967296ull);

    check(kBytesPerKiBF == 1024.0, "KiB float matches integer");
    check(kBytesPerMiBF == 1048576.0, "MiB float matches integer");
    check(kBytesPerGiBF == 1073741824.0, "GiB float matches integer");

    check_near(to_kib(uint64_t{2048}), 2.0, "to_kib(2048) == 2.0");
    check_near(to_mib(uint64_t{1572864}), 1.5, "to_mib(1.5 MiB) == 1.5");
    check_near(to_gib(uint64_t{2684354560ull}), 2.5, "to_gib(2.5 GiB) == 2.5");
    check_near(to_gib(int64_t{0}), 0.0, "to_gib(0) == 0.0");
    check_near(to_gib(int64_t{-1073741824LL}), -1.0, "to_gib(-1 GiB) == -1.0");
    check_near(bytes_to_kib(512.0), 0.5, "bytes_to_kib(512.0) == 0.5");
    check_near(bytes_to_mib(524288.0), 0.5, "bytes_to_mib(524288.0) == 0.5");
    check_near(bytes_to_gib(536870912.0), 0.5, "bytes_to_gib(536870912.0) == 0.5");

    check(kib_to_bytes(0) == 0, "kib_to_bytes(0) == 0");
    check(mib_to_bytes(64) == (64ull << 20), "mib_to_bytes(64) == 64 << 20");
    check(gib_to_bytes(16) == (16ull << 30), "gib_to_bytes(16) == 16 << 30");

    // Round-trip consistency.
    for (uint64_t g : {0ull, 1ull, 7ull, 128ull}) {
        check_near(to_gib(gib_to_bytes(g)), static_cast<double>(g), "to_gib(gib_to_bytes(g)) round-trips");
    }

    if (failures > 0) {
        std::printf("FAIL: %d checks failed\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
