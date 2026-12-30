// H3-Combo extension for the pinned Tela 0.6.1 synchronous H3 packer.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace h3_combo {
struct Variation {
  std::uint64_t seed;
  unsigned percent;
};

// Scoped to one synchronous render, never stored in the resident model.
inline thread_local Variation variation{};

inline void slerp(std::vector<float>& a, const std::vector<float>& b, double t) {
  if (a.empty()) return;
  double aa = 0, bb = 0, ab = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    aa += x * x;
    bb += y * y;
    ab += x * y;
  }
  const double cosine = aa && bb ? std::clamp(ab / std::sqrt(aa * bb), -1., 1.) : 1.;
  double u = 1. - t, v = t;
  if (std::abs(cosine) < 0.9995) {
    const double theta = std::acos(cosine), scale = 1. / std::sin(theta);
    u = std::sin((1. - t) * theta) * scale;
    v = std::sin(t * theta) * scale;
  }
  for (std::size_t i = 0; i < a.size(); ++i)
    a[i] = static_cast<float>(u * a[i] + v * b[i]);
}
}  // namespace h3_combo
