// include/basalt/units.hpp - binary byte-unit constants and conversions shared across the engine.
#pragma once

#include <cstdint>

namespace basalt::units {

inline constexpr uint64_t kBytesPerKiB = 1ull << 10;
inline constexpr uint64_t kBytesPerMiB = 1ull << 20;
inline constexpr uint64_t kBytesPerGiB = 1ull << 30;

inline constexpr double kBytesPerKiBF = static_cast<double>(kBytesPerKiB);
inline constexpr double kBytesPerMiBF = static_cast<double>(kBytesPerMiB);
inline constexpr double kBytesPerGiBF = static_cast<double>(kBytesPerGiB);

constexpr double bytes_to_kib(double bytes) { return bytes / kBytesPerKiBF; }
constexpr double bytes_to_mib(double bytes) { return bytes / kBytesPerMiBF; }
constexpr double bytes_to_gib(double bytes) { return bytes / kBytesPerGiBF; }

template <typename T>
constexpr double to_kib(T bytes) { return static_cast<double>(bytes) / kBytesPerKiBF; }

template <typename T>
constexpr double to_mib(T bytes) { return static_cast<double>(bytes) / kBytesPerMiBF; }

template <typename T>
constexpr double to_gib(T bytes) { return static_cast<double>(bytes) / kBytesPerGiBF; }

constexpr uint64_t kib_to_bytes(uint64_t kib) { return kib * kBytesPerKiB; }
constexpr uint64_t mib_to_bytes(uint64_t mib) { return mib * kBytesPerMiB; }
constexpr uint64_t gib_to_bytes(uint64_t gib) { return gib * kBytesPerGiB; }

}  // namespace basalt::units
