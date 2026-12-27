// The indexer's filtered long-context selections (decode and prompt pass)
// against the dense IndexerScores + TopK: same keys, same order, also when
// thousands of keys tie at the pivot. Keys whose heads all clamp score exactly
// 0, so a pivot at 0 ties most of the context (issue #2302). Decode also runs
// as the 4-row verification trees. Synthetic keys; never loads the model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

constexpr int kDim = 128, kHeads = 4, kTopK = 2048;
constexpr int kKeys = 140001, kRows = 4;  // more than one 131,072-key bitmap
constexpr std::int32_t kUnwritten = 0x5EADBEEF;
constexpr std::size_t kScoreFloats = (std::size_t{256} << 20) / sizeof(float);

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}
#define HIPC(x) Check((x), #x)

template<typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  HIPC(hipMalloc(&p, n * sizeof(T)));
  return p;
}

template<typename T>
void Up(T* d, const std::vector<T>& h) {
  HIPC(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}

template<typename T>
std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n);
  HIPC(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

/// Host reference FloatToFp8E4m3 matching device FloatToFp8E4m3.
std::uint8_t HostFloatToFp8E4m3(float x) {
  if (!(std::fabs(x) >= 0.015625f))
    return 0u;
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t sgn = (u >> 24) & 0x80u;
  const float ax = std::fmin(std::fabs(x), 448.0f);
  std::uint32_t au = 0;
  std::memcpy(&au, &ax, sizeof(au));
  const std::uint32_t lsb = (au >> 20) & 1u;
  au += 0x0007FFFFu + lsb;
  if (au > 0x43E00000u)
    au = 0x43E00000u;
  const int e4 = static_cast<int>((au >> 23) & 0xFFu) - 120;
  if (e4 <= 0)
    return 0u;
  const std::uint32_t m3 = (au >> 20) & 7u;
  const std::uint32_t mag =
      std::min<std::uint32_t>(0x7Eu, (static_cast<std::uint32_t>(e4) << 3) | m3);
  return static_cast<std::uint8_t>(sgn | mag);
}

struct Case {
  const char* name;
  int positive;       // keys with distinct scores above 0
  int zero;           // keys scoring exactly 0; the rest score below 0
  bool runs = false;  // neighbouring keys score alike
};

/// The k highest scores' indices (lower index first among equals), ascending.
std::vector<std::int32_t> HostTopK(const float* score, int n) {
  std::vector<std::int32_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  if (n > kTopK) {
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(),
                      [&](std::int32_t a, std::int32_t b) {
                        return score[a] != score[b] ? score[a] > score[b]
                                                    : a < b;
                      });
    ids.resize(kTopK);
    std::sort(ids.begin(), ids.end());
  }
  return ids;
}

/// TopK of one to nine rows from position pos0, with and without the scratch
/// that lets decode split a row, against HostTopK.
int CheckTopK(hipStream_t stream, float* score, std::int32_t* sel,
              std::int32_t* count) {
  int failures = 0;
  std::uint32_t state = 1;
  const auto next = [&] {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (const int pos0 : {2047, 2048, 4090, 4095, 4096, 6143, 9000, 16384, 33001,
                         131070, 131072, 139000}) {
    for (const int rows : {1, 4, 9}) {
      for (const int levels : {1 << 20, 3000, 7, 1}) {  // distinct scores
        const int ld = (pos0 + rows + 3) & ~3;
        std::vector<float> h(static_cast<std::size_t>(ld) * rows);
        for (int t = 0; t < rows; ++t)
          for (int i = 0; i < ld; ++i)
            h[static_cast<std::size_t>(t) * ld + i] =
                i > pos0 + t
                    ? -INFINITY
                    : static_cast<float>(static_cast<int>(next() % levels) -
                                         levels / 2) *
                          (i / 700 % 5 == 0 ? 8.0f : 1.0f);
        Up(score, h);
        const std::size_t used = (h.size() + 3) & ~std::size_t{3};
        for (void* scratch :
             {static_cast<void*>(nullptr), static_cast<void*>(score + used)}) {
          if (scratch != nullptr && rows > 8)
            continue;
          Up(sel,
             std::vector<std::int32_t>(std::size_t(rows) * kTopK, kUnwritten));
          hipk::TopK(stream, score, ld, pos0, rows, kTopK, sel, count, scratch);
          HIPC(hipStreamSynchronize(stream));
          const auto got = Down(sel, std::size_t(rows) * kTopK);
          const auto got_count = Down(count, rows);
          bool ok = true;
          for (int t = 0; t < rows; ++t) {
            const auto want =
                HostTopK(&h[static_cast<std::size_t>(t) * ld], pos0 + t + 1);
            ok = ok && got_count[t] == static_cast<int>(want.size()) &&
                 std::equal(want.begin(), want.end(), &got[t * kTopK]);
          }
          if (!ok)
            std::printf("TopK pos0 %d, %d rows, %d levels, scratch %d: FAIL\n",
                        pos0, rows, levels, scratch != nullptr);
          failures += !ok;
        }
      }
    }
  }
  std::printf("TopK against a host sort: %d failures\n", failures);
  return failures;
}

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIPC(hipStreamCreate(&stream));
  auto* q = DevAlloc<float>(kRows * kHeads * kDim);
  auto* w = DevAlloc<float>(kRows * kHeads);
  auto* keys = DevAlloc<std::uint8_t>(std::size_t{kKeys} * kDim);
  auto* score = DevAlloc<float>(kScoreFloats);
  auto* sel = DevAlloc<std::int32_t>(9 * kTopK);
  auto* count = DevAlloc<std::int32_t>(9);

  // Head 0 adds max(key[0], 0), head 1 subtracts max(key[1], 0).
  std::vector<float> hq(kRows * kHeads * kDim, 0.0f), hw(kRows * kHeads, 0.0f);
  for (int t = 0; t < kRows; ++t) {
    hq[(t * kHeads + 0) * kDim + 0] = 1.0f;
    hq[(t * kHeads + 1) * kDim + 1] = 1.0f;
    hw[t * kHeads + 0] = 1.0f;
    hw[t * kHeads + 1] = -1.0f;
  }
  Up(q, hq);
  Up(w, hw);
  // Key i's place in a fixed permutation decides its class.
  std::vector<int> place(kKeys);
  for (int i = 0; i < kKeys; ++i)
    place[i] = static_cast<int>(std::int64_t{i} * 7919 % kKeys);

  int failures = CheckTopK(stream, score, sel, count);
  const int pos0 = kKeys - kRows;
  // The selection keeps up to 16,384 candidates in registers and reads them
  // again for every pass beyond that.
  const Case cases[] = {
      {"no ties at the pivot", 20000, 30000},
      {"one tie taken", 2047, kKeys - 2047},
      {"most of the context tied", 1500, kKeys - 1500},
      {"every key tied", 0, kKeys},
      {"4000 ties", 1000, 4000},
      {"5000 ties", 1000, 5000},
      {"5000 ties, 100 above", 100, 5000},
      {"pivot below 0", 500, 1000},
      {"runs of keys", 20000, 30000, true},
      {"runs, 5000 ties", 1000, 5000, true},
  };
  for (const Case& c : cases) {
    std::vector<std::uint8_t> hk(std::size_t{kKeys} * kDim, 0);
    for (int i = 0; i < kKeys; ++i) {
      const int p = c.runs ? (i + 9000) % kKeys : place[i];
      // Distinct normal FP8 E4M3FN values in [2^-6 .. 256] (12 octaves x 8
      // mantissa steps = 96 distinct magnitudes across dim slots 0, 2..15).
      const int step = p % 96;
      const float v = std::ldexp(1.0f + (step % 8) / 8.0f, (step / 8) - 5);
      if (p < c.positive) {
        hk[std::size_t(i) * kDim] = HostFloatToFp8E4m3(v);
        const int extra = (p / 96) % 14;
        if (extra > 0)
          hk[std::size_t(i) * kDim + 2 + extra] = HostFloatToFp8E4m3(1.0f);
      } else if (p >= c.positive + c.zero) {
        hk[std::size_t(i) * kDim + 1] = HostFloatToFp8E4m3(v);
      }
    }
    HIPC(hipMemcpy(keys, hk.data(), hk.size() * sizeof(std::uint8_t),
                   hipMemcpyHostToDevice));
    const int ld = (kKeys + 3) & ~3;
    const auto reset = [&] {
      Up(sel, std::vector<std::int32_t>(kRows * kTopK, kUnwritten));
      Up(count, std::vector<std::int32_t>(kRows, kUnwritten));
    };
    // Mode 0: rows in sequence, also as a prompt pass; 1 and 2: the trees.
    for (const int mode : {0, 1, 2}) {
      reset();
      hipk::IndexerScores(stream, q, w, 1.0f, keys, kKeys, pos0, kRows, score,
                          ld, mode);
      hipk::TopK(stream, score, ld, pos0, kRows, kTopK, sel, count, nullptr);
      HIPC(hipStreamSynchronize(stream));
      const auto want_sel = Down(sel, kRows * kTopK);
      const auto want_count = Down(count, kRows);
      for (const bool prompt : {false, true}) {
        if (prompt && mode != 0)
          continue;
        reset();
        const bool done =
            prompt ? hipk::IndexerTopKFiltered(stream, q, w, 1.0f, keys, kKeys,
                                               pos0, kRows, kTopK, score,
                                               kScoreFloats, sel, count)
                   : hipk::IndexerTopKDecodeFiltered(
                         stream, q, w, 1.0f, keys, kKeys, pos0, kRows, kTopK,
                         score, kScoreFloats, sel, count, mode);
        HIPC(hipStreamSynchronize(stream));
        const auto got_sel = Down(sel, kRows * kTopK);
        const auto got_count = Down(count, kRows);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < got_sel.size(); ++i)
          diff += got_sel[i] != want_sel[i];
        bool ok = done && diff == 0 && got_count == want_count;
        for (int n : want_count)
          ok = ok && n == kTopK;
        std::printf("%-26s %-6s: done %d, %zu ids differ, count %d%s\n", c.name,
                    prompt      ? "prompt"
                    : mode == 0 ? "decode"
                    : mode == 1 ? "tree 1"
                                : "tree 2",
                    done, diff, got_count[0], ok ? "" : "  FAIL");
        failures += !ok;
      }
    }
  }
  for (void* p : {static_cast<void*>(q), static_cast<void*>(w),
                  static_cast<void*>(keys), static_cast<void*>(score),
                  static_cast<void*>(sel), static_cast<void*>(count)})
    HIPC(hipFree(p));
  HIPC(hipStreamDestroy(stream));
  std::printf(failures != 0 ? "FAIL: %d cases\n" : "PASS\n", failures);
  return failures != 0;
}
