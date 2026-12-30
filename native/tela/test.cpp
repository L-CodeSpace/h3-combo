#include "slerp.h"
#include <array>
#include <cassert>
#include <chrono>
#include <iostream>
#include <numbers>
#include <numeric>
// PACKER

double cosine(const std::vector<float>& x, const std::vector<float>& y) {
  auto dot = [](const auto& a, const auto& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
  };
  return dot(x, y) / std::sqrt(dot(x, x) * dot(y, y));
}

int main() {
  for (unsigned stream : {0u, 1u, 4u}) {
    constexpr unsigned n = 24 * 37 * 48 * 80;
    auto a = base_normal(n, 42, stream), b = base_normal(n, 999, stream);
    h3_combo::variation = {999, 0};
    assert(normal(n, 42, stream) == a);
    h3_combo::variation = {999, 100};
    assert(normal(n, 42, stream) == b);
    for (unsigned p : {10u, 50u, 90u}) {
      h3_combo::variation = {999, p};
      auto start = std::chrono::steady_clock::now();
      auto mixed = normal(n, 42, stream);
      auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
      const double c = cosine(a, mixed);
      std::cout << stream << " " << p << "% cos=" << c << " ms=" << ms.count() << '\n';
      assert(std::abs(c - std::cos(p * .01 * std::acos(cosine(a, b)))) < .003);
      assert(normal(n, 42, stream) == mixed);
    }
  }
}
