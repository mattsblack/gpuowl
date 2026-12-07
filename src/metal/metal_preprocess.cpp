#include "metal_preprocess.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <csignal>
#include <sys/wait.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>

namespace fs = std::filesystem;

// Pre-include header fed to `clang -E` to map OpenCL C tokens before macro expansion
static const char* OPENCL_PRE_H = R"pre(
#define METAL_BACKEND 1
#define OVERLOAD
#define __global device
#define global device
#define __local threadgroup
#define local threadgroup
#define __constant constant
#define restrict __restrict
#define __restrict__ __restrict
#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
#define memory_order_relaxed 0
#define memory_order_acquire 1
#define memory_order_release 2
#define memory_scope_device 0

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880f
#endif
#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440f
#endif
#ifndef M_SQRT1_2_F
#define M_SQRT1_2_F 0.70710678118654752440f
#endif

#define get_local_id(d)            ((uint)(_mtl_wi.lid))
#define get_group_id(d)            ((uint)((d) == 0 ? _mtl_wi.gid0 : _mtl_wi.gid1))
#define get_local_size(d)          ((uint)((d) == 0 ? _mtl_wi.lsz0 : 1u))
#define get_enqueued_local_size(d) get_local_size(d)
#define get_global_id(d)           ((uint)(_mtl_wi.ggid0))
#define get_global_size(d)         ((uint)(_mtl_wi.gsz0))
#define get_num_groups(d)          ((uint)(_mtl_wi.numg0))

#define barrier(flags)             ocl_barrier(flags)
#define mem_fence(flags)           ocl_mem_fence(flags)
#define read_mem_fence(flags)      ocl_mem_fence(flags)
#define write_mem_fence(flags)     ocl_mem_fence(flags)
#define atomic_work_item_fence(flags, order, scope) ocl_atomic_fence(flags)

#define atomic_store(p, v)                        ocl_atomic_store(p, v)
#define atomic_store_explicit(p, v, order, scope) ocl_atomic_store(p, v)
#define atomic_load_explicit(p, order, scope)     ocl_atomic_load(p)
#define atomic_add(p, v)                          ocl_atomic_add(p, v)
#define atomic_max(p, v)                          ocl_atomic_max(p, v)
#define atomic_cmpxchg(p, cmp, val)               ocl_atomic_cmpxchg(p, cmp, val)
)pre";

// Real MSL runtime header prepended to the final Metal translation unit
static const char* OPENCL_COMPAT_METAL_H = R"msl(
#include <metal_stdlib>
using namespace metal;

struct _MtlWorkItem {
  uint lid;
  uint gid0;
  uint gid1;
  uint lsz0;
  uint gsz0;
  uint ggid0;
  uint numg0;
};

inline void ocl_barrier(int flags) {
  if (flags & 2) {
    threadgroup_barrier(mem_flags::mem_device);
  } else {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void ocl_mem_fence(int flags) {
  if (flags & 2) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  } else if (flags & 1) {
    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);
  }
}

inline void ocl_atomic_fence(int) {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

inline void ocl_atomic_store(device atomic_uint* p, uint v) {
  atomic_store_explicit(p, v, memory_order_relaxed);
}
inline void ocl_atomic_store(device uint* p, uint v) {
  atomic_store_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline void ocl_atomic_store(device int* p, int v) {
  atomic_store_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

inline uint ocl_atomic_load(const device atomic_uint* p) {
  return atomic_load_explicit(p, memory_order_relaxed);
}
inline uint ocl_atomic_load(const device uint* p) {
  return atomic_load_explicit(reinterpret_cast<const device atomic_uint*>(p), memory_order_relaxed);
}

inline uint ocl_atomic_add(device uint* p, uint v) {
  return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline int ocl_atomic_add(device int* p, int v) {
  return atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

inline uint ocl_atomic_max(device uint* p, uint v) {
  return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(p), v, memory_order_relaxed);
}
inline int ocl_atomic_max(device int* p, int v) {
  return atomic_fetch_max_explicit(reinterpret_cast<device atomic_int*>(p), v, memory_order_relaxed);
}

inline int ocl_atomic_cmpxchg(threadgroup int* p, int cmp, int val) {
  atomic_compare_exchange_weak_explicit(
      reinterpret_cast<threadgroup atomic_int*>(p), &cmp, val, memory_order_relaxed, memory_order_relaxed);
  return cmp;
}

inline uint  mul_hi(uint a, uint b)   { return mulhi(a, b); }
inline int   mul_hi(int a, int b)     { return mulhi(a, b); }
inline ulong mul_hi(ulong a, ulong b) { return mulhi(a, b); }
inline long  mul_hi(long a, long b)   { return mulhi(a, b); }
inline uint  mad_hi(uint a, uint b, uint c) { return mulhi(a, b) + c; }

template <typename Src> inline uint2  as_uint2(Src v)  { return as_type<uint2>(v); }
template <typename Src> inline int2   as_int2(Src v)   { return as_type<int2>(v); }
template <typename Src> inline int4   as_int4(Src v)   { return as_type<int4>(v); }
template <typename Src> inline ulong  as_ulong(Src v)  { return as_type<ulong>(v); }
template <typename Src> inline long   as_long(Src v)   { return as_type<long>(v); }
template <typename Src> inline ulong2 as_ulong2(Src v) { return as_type<ulong2>(v); }
template <typename Src> inline float  as_float(Src v)  { return as_type<float>(v); }
template <typename Src> inline int    as_int(Src v)    { return as_type<int>(v); }
template <typename Src> inline uint   as_uint(Src v)   { return as_type<uint>(v); }
)msl";

static constexpr std::string_view trimView(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return sv;
}

static constexpr bool nextLine(std::string_view& cursor, std::string_view& outLine) noexcept {
  if (cursor.empty()) return false;
  const size_t nl = cursor.find('\n');
  if (nl == std::string_view::npos) {
    outLine = cursor;
    cursor = {};
  } else {
    outLine = cursor.substr(0, nl);
    cursor.remove_prefix(nl + 1);
  }
  if (outLine.ends_with('\r')) outLine.remove_suffix(1);
  return true;
}

template <typename Int>
static void appendInt(std::string& out, Int value) {
  std::array<char, 24> buf{};
  const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), value);
  if (ec == std::errc{}) {
    out.append(buf.data(), static_cast<size_t>(ptr - buf.data()));
  }
}

static void replaceAll(std::string& s, std::string_view from, std::string_view to) {
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

// Pre-clean raw .cl text before clang -E
static std::string preCleanOpenCL(std::string_view src) {
  static constexpr std::array<std::pair<std::string_view, std::string_view>, 7> kLineRewrites = {{
      {"__has_builtin(__builtin_nontemporal_load)",  "0"},
      {"__has_builtin(__builtin_nontemporal_store)", "0"},
      {"void local *",                               "local void *"},
      {"void global *",                              "global void *"},
      {".a[0]",                                      ".a.x"},
      {".a[1]",                                      ".a.y"},
      {"union { uint2 a;",                           "union { struct { uint x, y; } a;"},
  }};

  std::string out;
  out.reserve(src.size() + 256);

  std::string scratch; // Reused only on lines that actually match a rewrite rule
  std::string_view cursor = src;
  std::string_view line;

  while (nextLine(cursor, line)) {
    const size_t first = line.find_first_not_of(" \t");
    if (first != std::string_view::npos) {
      const std::string_view trimmed = line.substr(first);
      if (trimmed.starts_with("#pragma OPENCL") || trimmed.starts_with("#pragma clang diagnostic")) {
        out.push_back('\n');
        continue;
      }
      if (trimmed.starts_with("#define OVERLOAD ")) {
        out.append("#define OVERLOAD\n");
        continue;
      }
      if (trimmed.starts_with("#define KERNEL(x)")) {
        out.append("#define KERNEL(x) __MTL_KERNEL__(x) void\n");
        continue;
      }
      if (trimmed.starts_with("#define assert(")) {
        out.append("#define assert(condition)\n");
        continue;
      }
      if (trimmed.starts_with("kernel void ")) {
        out.append("__MTL_KERNEL__(64) void ");
        out.append(trimmed.substr(12));
        out.push_back('\n');
        continue;
      }
      if (trimmed.starts_with("kernel __attribute__")) {
        if (const size_t vpos = line.find("void "); vpos != std::string_view::npos) {
          out.append("__MTL_KERNEL__(64) ");
          out.append(line.substr(vpos));
          out.push_back('\n');
          continue;
        }
      }
    }

    const bool needsRewrite = std::ranges::any_of(
        kLineRewrites, [&](const auto& rule) { return line.find(rule.first) != std::string_view::npos; });

    if (!needsRewrite) [[likely]] {
      out.append(line);
      out.push_back('\n');
    } else {
      scratch.assign(line);
      for (const auto& [from, to] : kLineRewrites) {
        replaceAll(scratch, from, to);
      }
      out.append(scratch);
      out.push_back('\n');
    }
  }
  return out;
}

// Simple recursive-descent constant integer evaluator for KERNEL(expr) after macro expansion
namespace {
  using StringViewSet = std::unordered_set<std::string_view>;
  
  struct ConstEval {
  std::string_view s;
  size_t p{0};
  void skipWs() { while (p < s.size() && std::isspace((unsigned char)s[p])) ++p; }
  int64_t parsePrimary() {
    skipWs();
    if (p < s.size() && s[p] == '(') {
      ++p;
      int64_t v = parseTernary();
      skipWs();
      if (p < s.size() && s[p] == ')') ++p;
      return v;
    }
    if (p < s.size() && (s[p] == '+' || s[p] == '-' || s[p] == '~' || s[p] == '!')) {
      char op = s[p++];
      int64_t v = parsePrimary();
      return op == '-' ? -v : op == '~' ? ~v : op == '!' ? !v : v;
    }
    int64_t val = 0;
    if (p + 2 < s.size() && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
      p += 2;
      while (p < s.size() && std::isxdigit((unsigned char)s[p])) {
        char c = s[p++];
        val = (val << 4) | (std::isdigit((unsigned char)c) ? c - '0' : (std::tolower((unsigned char)c) - 'a' + 10));
      }
    } else {
      while (p < s.size() && std::isdigit((unsigned char)s[p])) { val = val * 10 + (s[p++] - '0'); }
    }
    while (p < s.size() && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) ++p;
    return val;
  }
  int64_t parseMul() {
    int64_t v = parsePrimary();
    while (true) {
      skipWs();
      if (p < s.size() && (s[p] == '*' || s[p] == '/' || s[p] == '%')) {
        char op = s[p++];
        int64_t r = parsePrimary();
        v = (op == '*') ? (v * r) : (op == '/') ? (r ? v / r : 0) : (r ? v % r : 0);
      } else break;
    }
    return v;
  }
  int64_t parseAdd() {
    int64_t v = parseMul();
    while (true) {
      skipWs();
      if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
        char op = s[p++];
        int64_t r = parseMul();
        v = (op == '+') ? (v + r) : (v - r);
      } else break;
    }
    return v;
  }
  int64_t parseShift() {
    int64_t v = parseAdd();
    while (true) {
      skipWs();
      if (p + 1 < s.size() && s[p] == '<' && s[p + 1] == '<') { p += 2; v <<= parseAdd(); }
      else if (p + 1 < s.size() && s[p] == '>' && s[p + 1] == '>') { p += 2; v >>= parseAdd(); }
      else break;
    }
    return v;
  }
  int64_t parseCmp() {
    int64_t v = parseShift();
    while (true) {
      skipWs();
      if (p + 1 < s.size() && s[p] == '<' && s[p + 1] == '=') { p += 2; v = v <= parseShift(); }
      else if (p + 1 < s.size() && s[p] == '>' && s[p + 1] == '=') { p += 2; v = v >= parseShift(); }
      else if (p + 1 < s.size() && s[p] == '=' && s[p + 1] == '=') { p += 2; v = v == parseShift(); }
      else if (p + 1 < s.size() && s[p] == '!' && s[p + 1] == '=') { p += 2; v = v != parseShift(); }
      else if (p < s.size() && s[p] == '<' && (p + 1 == s.size() || s[p + 1] != '<')) { ++p; v = v < parseShift(); }
      else if (p < s.size() && s[p] == '>' && (p + 1 == s.size() || s[p + 1] != '>')) { ++p; v = v > parseShift(); }
      else break;
    }
    return v;
  }
  int64_t parseTernary() {
    int64_t c = parseCmp();
    skipWs();
    if (p < s.size() && s[p] == '?') {
      ++p;
      int64_t t = parseTernary();
      skipWs();
      if (p < s.size() && s[p] == ':') ++p;
      int64_t f = parseTernary();
      return c ? t : f;
    }
    return c;
  }
};

static int evalConstExpr(std::string_view expr) {
  ConstEval ev{expr, 0};
  int64_t v = ev.parseTernary();
  return v > 0 ? int(v) : 256;
}

static bool isIdentChar(char c) {
  return std::isalnum((unsigned char)c) || c == '_';
}

// Convert OpenCL vector casts `(ulong2)(a, b)` -> `ulong2(a, b)` and double literals `1.0` -> `1.0f`
static std::string cleanTokensForMSL(const std::string& s) {
  static constexpr std::array<std::string_view, 12> vecTypes = {
    "float2", "int2", "uint2", "long2", "ulong2", "int4", "uint4",
    "Word2", "T2", "F2", "GF31", "GF61"
  };

  std::string out;
  out.reserve(s.size() + 256);
  size_t i = 0, n = s.size();

  while (i < n) {
    if (s[i] == '#' && (i == 0 || s[i - 1] == '\n')) {
      while (i < n && s[i] != '\n') out += s[i++];
      continue;
    }
    if (s[i] == '"') {
      out += s[i++];
      while (i < n && s[i] != '"') { if (s[i] == '\\' && i + 1 < n) out += s[i++]; out += s[i++]; }
      if (i < n) out += s[i++];
      continue;
    }
    // Check `(VecType)(` or `(VecType){`
    if (s[i] == '(') {
      size_t j = i + 1;
      while (j < n && s[j] == ' ') ++j;
      size_t idStart = j;
      while (j < n && isIdentChar(s[j])) ++j;
      std::string_view name(s.data() + idStart, j - idStart);
      while (j < n && s[j] == ' ') ++j;
      if (!name.empty() && j < n && s[j] == ')' && std::ranges::find(vecTypes, name) != vecTypes.end()) {
        size_t after = j + 1;
        while (after < n && s[after] == ' ') ++after;
        if (after < n && s[after] == '(') {
          out.append(name);
          i = after;
          continue;
        }
        if (after < n && s[after] == '{') {
          out.append(name);
          out += '(';
          i = after + 1;
          int depth = 1;
          while (i < n && depth > 0) {
            if (s[i] == '{') { ++depth; out += s[i++]; }
            else if (s[i] == '}') {
              --depth;
              out += (depth == 0) ? ')' : '}';
              ++i;
            } else {
              out += s[i++];
            }
          }
          continue;
        }
      }
    }
    // Leading-dot float literal `.5` -> `.5f`
    if (s[i] == '.' && i + 1 < n && std::isdigit((unsigned char)s[i + 1]) &&
        (i == 0 || (!isIdentChar(s[i - 1]) && s[i - 1] != '.'))) {
      size_t start = i++;
      while (i < n && std::isdigit((unsigned char)s[i])) ++i;
      if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
        while (i < n && std::isdigit((unsigned char)s[i])) ++i;
      }
      size_t sufStart = i;
      while (i < n && isIdentChar(s[i])) ++i;
      out.append(s, start, i - start);
      if (i == sufStart) out += 'f';
      continue;
    }
    // Numeric literals starting with a digit: append 'f' to unsuffixed floats
    if (std::isdigit((unsigned char)s[i]) && (i == 0 || !isIdentChar(s[i - 1]))) {
      size_t start = i;
      if (i + 1 < n && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
        i += 2;
        bool isHexFloat = false;
        while (i < n && (std::isxdigit((unsigned char)s[i]) || s[i] == '.')) {
          if (s[i] == '.') isHexFloat = true;
          ++i;
        }
        if (i < n && (s[i] == 'p' || s[i] == 'P')) {
          isHexFloat = true;
          ++i;
          if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        size_t sufStart = i;
        while (i < n && isIdentChar(s[i])) ++i;
        out.append(s, start, i - start);
        if (isHexFloat && i == sufStart) out += 'f';
        continue;
      } else {
        bool isFloat = false;
        while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        if (i < n && s[i] == '.' && (i + 1 < n && (std::isdigit((unsigned char)s[i + 1]) || !isIdentChar(s[i + 1])))) {
          isFloat = true;
          ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
          isFloat = true;
          ++i;
          if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
          while (i < n && std::isdigit((unsigned char)s[i])) ++i;
        }
        size_t sufStart = i;
        while (i < n && isIdentChar(s[i])) ++i;
        out.append(s, start, i - start);
        if (isFloat && i == sufStart) out += 'f';
        continue;
      }
    }
    out += s[i++];
  }

  replaceAll(out, "constant const ", "constant ");
  replaceAll(out, "const constant ", "constant ");
  replaceAll(out, "volatile threadgroup ", "threadgroup ");
  replaceAll(out, "threadgroup volatile ", "threadgroup ");
  return out;
}


static bool containsIdentifier(std::string_view body, std::string_view ident) {
  size_t pos = 0;
  while ((pos = body.find(ident, pos)) != std::string_view::npos) {
    bool leftOk  = (pos == 0) || !isIdentChar(body[pos - 1]);
    bool rightOk = (pos + ident.size() >= body.size()) || !isIdentChar(body[pos + ident.size()]);
    if (leftOk && rightOk) return true;
    pos += ident.size();
  }
  return false;
}

static bool callsFunction(std::string_view body, std::string_view fn) {
  size_t pos = 0;
  while ((pos = body.find(fn, pos)) != std::string_view::npos) {
    bool leftOk = (pos == 0) || (!isIdentChar(body[pos - 1]) && body[pos - 1] != '.' && body[pos - 1] != '>');
    size_t after = pos + fn.size();
    bool rightOk = (after >= body.size()) || !isIdentChar(body[after]);
    if (leftOk && rightOk) {
      while (after < body.size() && std::isspace((unsigned char)body[after])) ++after;
      if (after < body.size() && body[after] == '(') return true;
    }
    pos += fn.size();
  }
  return false;
}

// Qualify unqualified local pointer declarations `int4 *pu = ...` and casts `(int4 *)u` inside bodies
static std::string qualifyBodyPointers(std::string_view sv,
                                       const StringViewSet& pointerTypedefs) {
  static constexpr std::array<std::string_view, 19> skipWords = {
      "return", "else", "case", "goto", "break", "continue",
      "if", "for", "while", "do", "switch",
      "device", "threadgroup", "constant", "thread",
      "typedef", "struct", "union", "enum"
  };

  std::string out;
  out.reserve(sv.size() + 128);
  size_t i = 0, n = sv.size();
  bool atStmtStart = true;

  while (i < n) {
    if (std::isspace((unsigned char)sv[i])) {
      out += sv[i++];
      continue;
    }
    if (sv[i] == '"') {
      atStmtStart = false;
      out += sv[i++];
      while (i < n && sv[i] != '"') { if (sv[i] == '\\' && i + 1 < n) out += sv[i++]; out += sv[i++]; }
      if (i < n) out += sv[i++];
      continue;
    }
    if (sv[i] == '#' && (i == 0 || sv[i - 1] == '\n')) {
      while (i < n && sv[i] != '\n') out += sv[i++];
      atStmtStart = true;
      continue;
    }
    if (sv[i] == ';' || sv[i] == '{' || sv[i] == '}') {
      out += sv[i++];
      atStmtStart = true;
      continue;
    }

    // 1. Check C-style pointer cast `(TypeTokens *)` -> `(thread TypeTokens *)`
    if (sv[i] == '(') {
      size_t j = i + 1;
      while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      bool hasAddrSpace = false;
      int identCount = 0;
      while (j < n && isIdentChar(sv[j]) && !std::isdigit((unsigned char)sv[j])) {
        size_t ws = j;
        while (j < n && isIdentChar(sv[j])) ++j;
        std::string_view tok(sv.data() + ws, j - ws);
        if (tok == "device" || tok == "threadgroup" || tok == "constant" || tok == "thread" ||
            pointerTypedefs.contains(tok)) {
          hasAddrSpace = true;
        }
        ++identCount;
        while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      }
      if (identCount > 0 && j < n && sv[j] == '*') {
        size_t k = j + 1;
        while (k < n && std::isspace((unsigned char)sv[k])) ++k;
        if (k + 5 <= n && sv.substr(k).starts_with("const") && (k + 5 == n || !isIdentChar(sv[k + 5]))) {
          k += 5;
          while (k < n && std::isspace((unsigned char)sv[k])) ++k;
        }
        if (k < n && sv[k] == ')') {
          if (!hasAddrSpace) {
            out += "(thread ";
            size_t afterOpen = i + 1;
            while (afterOpen < n && std::isspace((unsigned char)sv[afterOpen])) ++afterOpen;
            out.append(sv.substr(afterOpen, k - afterOpen + 1));
          } else {
            out.append(sv.substr(i, k - i + 1));
          }
          i = k + 1;
          atStmtStart = false;
          continue;
        }
      }
      out += sv[i++];
      atStmtStart = false;
      continue;
    }

    // 2. Check statement-start local pointer variable declaration `Type *var` -> `thread Type *var`
    if (atStmtStart && isIdentChar(sv[i]) && !std::isdigit((unsigned char)sv[i])) {
      size_t j = i;
      bool bad = false;
      int identCount = 0;
      while (j < n && isIdentChar(sv[j]) && !std::isdigit((unsigned char)sv[j])) {
        size_t ws = j;
        while (j < n && isIdentChar(sv[j])) ++j;
        std::string_view tok(sv.data() + ws, j - ws);
        if (std::ranges::find(skipWords, tok) != skipWords.end() || pointerTypedefs.contains(tok)) {
          bad = true;
          break;
        }
        ++identCount;
        while (j < n && std::isspace((unsigned char)sv[j])) ++j;
      }
      if (!bad && identCount > 0 && j < n && sv[j] == '*' && (j + 1 >= n || sv[j + 1] != '=')) {
        size_t k = j + 1;
        while (k < n && (std::isspace((unsigned char)sv[k]) || sv[k] == '*')) ++k;
        if (k < n && isIdentChar(sv[k]) && !std::isdigit((unsigned char)sv[k])) {
          while (k < n && isIdentChar(sv[k])) ++k;
          while (k < n && std::isspace((unsigned char)sv[k])) ++k;
          if (k < n && (sv[k] == '=' || sv[k] == ';' || sv[k] == ',' || sv[k] == '[')) {
            out += "thread ";
            out.append(sv.substr(i, j - i));
            i = j;
            atStmtStart = false;
            continue;
          }
        }
      }
    }

    if (isIdentChar(sv[i])) {
      size_t start = i;
      while (i < n && isIdentChar(sv[i])) ++i;
      std::string_view tok(sv.data() + start, i - start);
      out.append(tok);
      atStmtStart = (tok == "else");
      continue;
    }

    out += sv[i++];
    atStmtStart = false;
  }
  return out;
}

static std::string rewriteCallsInRange(std::string_view sv, const StringViewSet& needsWi) {
  std::string out;
  out.reserve(sv.size() + 64);
  size_t i = 0, n = sv.size();
  while (i < n) {
    if (sv[i] == '"') {
      out += sv[i++];
      while (i < n && sv[i] != '"') { if (sv[i] == '\\' && i + 1 < n) out += sv[i++]; out += sv[i++]; }
      if (i < n) out += sv[i++];
      continue;
    }
    if (isIdentChar(sv[i]) && !std::isdigit(static_cast<unsigned char>(sv[i]))) {
      const bool memberAccess = (i > 0 && (sv[i - 1] == '.' || sv[i - 1] == '>'));
      const size_t start = i;
      while (i < n && isIdentChar(sv[i])) ++i;
      const std::string_view ident = sv.substr(start, i - start);
      if (!memberAccess && needsWi.contains(ident)) {
        size_t j = i;
        while (j < n && std::isspace(static_cast<unsigned char>(sv[j]))) ++j;
        if (j < n && sv[j] == '(') {
          const size_t openP = j;
          int depth = 1;
          ++j;
          while (j < n && depth > 0) {
            if (sv[j] == '"') { ++j; while (j < n && sv[j] != '"') { if (sv[j] == '\\') ++j; ++j; } }
            else if (sv[j] == '(') ++depth;
            else if (sv[j] == ')') --depth;
            ++j;
          }
          const size_t closeP = j - 1;
          const std::string inner = rewriteCallsInRange(sv.substr(openP + 1, closeP - openP - 1), needsWi);
          out.append(ident);
          if (trimView(inner).empty()) {
            out.append("(_mtl_wi)");
          } else {
            out.push_back('(');
            out.append(inner);
            out.append(", _mtl_wi)");
          }
          i = j;
          continue;
        }
      }
      out.append(ident);
      continue;
    }
    out += sv[i++];
  }
  return out;
}

struct TopItem {
  enum Kind { RAW, PROTO, FUNC, KERNEL } kind{RAW};
  std::string_view rawText;
  std::string_view prefix;
  std::string_view name;
  std::string_view params;
  std::string_view body;
  int wgSize{256};
};

static std::vector<std::string_view> splitParams(std::string_view params) {
  std::vector<std::string_view> res;
  const std::string_view t = trimView(params);
  if (t.empty() || t == "void") return res;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < params.size(); ++i) {
    if (params[i] == '(') ++depth;
    else if (params[i] == ')') --depth;
    else if (params[i] == ',' && depth == 0) {
      res.push_back(trimView(params.substr(start, i - start)));
      start = i + 1;
    }
  }
  res.push_back(trimView(params.substr(start)));
  return res;
}

} // namespace

static MetalTranslatedProgram translateFlatC(const std::string& flatSrc) {
  const std::string s = cleanTokensForMSL(flatSrc);
  const std::string_view sv(s);
  std::vector<TopItem> items;
  StringViewSet pointerTypedefs;

  size_t i = 0, n = sv.size();
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(sv[i]))) ++i;
    if (i >= n) break;

    if (sv[i] == '#') {
      const size_t start = i;
      while (i < n && sv[i] != '\n') ++i;
      if (i < n) ++i;
      items.push_back({TopItem::RAW, sv.substr(start, i - start), {}, {}, {}, {}, 0});
      continue;
    }

    const size_t stmtStart = i;
    int braceDepth = 0, parenDepth = 0;
    size_t topOpenBrace = std::string_view::npos, topCloseBrace = std::string_view::npos;

    while (i < n) {
      const char c = sv[i];
      if (c == '"') {
        ++i;
        while (i < n && sv[i] != '"') { if (sv[i] == '\\') ++i; ++i; }
        if (i < n) ++i;
        continue;
      }
      if (c == '(') ++parenDepth;
      else if (c == ')') --parenDepth;
      else if (c == '{') {
        if (braceDepth == 0) topOpenBrace = i;
        ++braceDepth;
      } else if (c == '}') {
        --braceDepth;
        if (braceDepth == 0) {
          topCloseBrace = i;
          size_t k = i + 1;
          while (k < n && std::isspace(static_cast<unsigned char>(sv[k]))) ++k;
          i = (k < n && sv[k] == ';') ? (k + 1) : (i + 1);
          break;
        }
      } else if (c == ';' && braceDepth == 0 && parenDepth == 0) {
        ++i;
        break;
      }
      ++i;
    }

    const std::string_view chunk = sv.substr(stmtStart, i - stmtStart);

    if (topOpenBrace != std::string_view::npos && topCloseBrace != std::string_view::npos) {
      size_t back = topOpenBrace;
      while (back > stmtStart && std::isspace(static_cast<unsigned char>(sv[back - 1]))) --back;
      if (back > stmtStart && sv[back - 1] == ')') {
        const size_t closeP = back - 1;
        int pd = 1;
        size_t openP = closeP;
        while (openP > stmtStart && pd > 0) {
          --openP;
          if (sv[openP] == ')') ++pd;
          else if (sv[openP] == '(') --pd;
        }
        if (pd == 0) {
          size_t nameEnd = openP;
          while (nameEnd > stmtStart && std::isspace(static_cast<unsigned char>(sv[nameEnd - 1]))) --nameEnd;
          size_t nameStart = nameEnd;
          while (nameStart > stmtStart && isIdentChar(sv[nameStart - 1])) --nameStart;

          const std::string_view fnName = sv.substr(nameStart, nameEnd - nameStart);
          const std::string_view prefix = trimView(sv.substr(stmtStart, nameStart - stmtStart));
          const std::string_view params = sv.substr(openP + 1, closeP - openP - 1);
          const std::string_view body   = sv.substr(topOpenBrace + 1, topCloseBrace - topOpenBrace - 1);

          if (const size_t km = prefix.find("__MTL_KERNEL__("); km != std::string_view::npos) {
            const size_t exprStart = km + 15;
            int kd = 1;
            size_t kp = exprStart;
            while (kp < prefix.size() && kd > 0) {
              if (prefix[kp] == '(') ++kd;
              else if (prefix[kp] == ')') --kd;
              ++kp;
            }
            const int wg = evalConstExpr(prefix.substr(exprStart, kp - 1 - exprStart));
            items.push_back({TopItem::KERNEL, {}, prefix, fnName, params, body, wg});
            continue;
          } else if (!fnName.empty()) {
            items.push_back({TopItem::FUNC, {}, prefix, fnName, params, body, 0});
            continue;
          }
        }
      }
    } else {
      const std::string_view tc = trimView(chunk);
      if (tc.starts_with("typedef ") && tc.find('{') == std::string_view::npos && tc.find('*') != std::string_view::npos) {
        size_t endId = tc.size() - 1;
        while (endId > 0 && std::isspace(static_cast<unsigned char>(tc[endId - 1]))) --endId;
        size_t startId = endId;
        while (startId > 0 && isIdentChar(tc[startId - 1])) --startId;
        if (endId > startId) {
          pointerTypedefs.insert(tc.substr(startId, endId - startId));
        }
      } else if (!tc.starts_with("typedef ") && !tc.starts_with("struct ") &&
                 !tc.starts_with("union ") && !tc.starts_with("enum ") &&
                 tc.ends_with(");")) {
        const size_t closeP = tc.size() - 2;
        int pd = 1;
        size_t openP = closeP;
        while (openP > 0 && pd > 0) {
          --openP;
          if (tc[openP] == ')') ++pd;
          else if (tc[openP] == '(') --pd;
        }
        if (pd == 0) {
          size_t nameEnd = openP;
          while (nameEnd > 0 && std::isspace(static_cast<unsigned char>(tc[nameEnd - 1]))) --nameEnd;
          size_t nameStart = nameEnd;
          while (nameStart > 0 && isIdentChar(tc[nameStart - 1])) --nameStart;
          const std::string_view fnName = tc.substr(nameStart, nameEnd - nameStart);
          if (!fnName.empty()) {
            const std::string_view prefix = trimView(tc.substr(0, nameStart));
            const std::string_view params = tc.substr(openP + 1, closeP - openP - 1);
            items.push_back({TopItem::PROTO, {}, prefix, fnName, params, {}, 0});
            continue;
          }
        }
      }
    }

    items.push_back({TopItem::RAW, chunk, {}, {}, {}, {}, 0});
  }

  // Fixed-point pass: find all helper functions that transitively use _mtl_wi
  StringViewSet needsWi;
  for (const auto& it : items) {
    if (it.kind == TopItem::FUNC && containsIdentifier(it.body, "_mtl_wi")) {
      needsWi.insert(it.name);
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto& it : items) {
      if (it.kind == TopItem::FUNC && !needsWi.contains(it.name)) {
        for (std::string_view callee : needsWi) {
          if (callsFunction(it.body, callee)) {
            needsWi.insert(it.name);
            changed = true;
            break;
          }
        }
      }
    }
  }

  auto needsThreadQualifier = [&](std::string_view decl) -> bool {
    if (decl.find('*') == std::string_view::npos) return false;
    if (containsIdentifier(decl, "device") || containsIdentifier(decl, "threadgroup") ||
        containsIdentifier(decl, "constant") || containsIdentifier(decl, "thread")) {
      return false;
    }
    return std::ranges::none_of(pointerTypedefs, [&](std::string_view pt) {
      return containsIdentifier(decl, pt);
    });
  };

  auto appendHelperReturn = [&](std::string_view pref, std::string& dst) {
    if (needsThreadQualifier(pref)) dst.append("thread ");
    dst.append(pref);
  };

  auto appendHelperParams = [&](std::string_view rawParams, bool addWi, std::string& dst) {
    const auto plist = splitParams(rawParams);
    for (size_t idx = 0; idx < plist.size(); ++idx) {
      if (idx > 0) dst.append(", ");
      const std::string_view decl = plist[idx];
      if (needsThreadQualifier(decl)) dst.append("thread ");
      dst.append(decl);
    }
    if (addWi) {
      if (!plist.empty()) dst.append(", ");
      dst.append("const thread _MtlWorkItem& _mtl_wi");
    }
  };

  MetalTranslatedProgram result;
  std::string& out = result.mslSource;
  const std::string_view compatHdr(OPENCL_COMPAT_METAL_H);
  out.reserve(compatHdr.size() + s.size() + s.size() / 4 + 1024);
  out.append(compatHdr);
  out.push_back('\n');

  std::string kparams;
  std::string kprologue;
  kparams.reserve(512);
  kprologue.reserve(256);

  for (const auto& it : items) {
    if (it.kind == TopItem::RAW) {
      out.append(it.rawText);
      if (!it.rawText.ends_with('\n')) out.push_back('\n');
    } else if (it.kind == TopItem::PROTO) {
      appendHelperReturn(it.prefix, out);
      out.push_back(' ');
      out.append(it.name);
      out.push_back('(');
      appendHelperParams(it.params, needsWi.contains(it.name), out);
      out.append(");\n");
    } else if (it.kind == TopItem::FUNC) {
      const bool addWi = needsWi.contains(it.name);
      appendHelperReturn(it.prefix, out);
      out.push_back(' ');
      out.append(it.name);
      out.push_back('(');
      appendHelperParams(it.params, addWi, out);
      out.append(") {");
      std::string b = qualifyBodyPointers(it.body, pointerTypedefs);
      if (addWi) b = rewriteCallsInRange(b, needsWi);
      out.append(b);
      out.append("}\n");
    } else if (it.kind == TopItem::KERNEL) {
      const std::string kernelName(it.name);
      result.kernelWgSizes[kernelName] = it.wgSize;

      const auto plist = splitParams(it.params);
      uint64_t bufMask = 0;
      kparams.clear();
      kprologue.clear();

      for (size_t idx = 0; idx < plist.size(); ++idx) {
        if (idx > 0) kparams.append(", ");
        const std::string_view decl = plist[idx];

        size_t nameEnd = decl.size();
        while (nameEnd > 0 && std::isspace(static_cast<unsigned char>(decl[nameEnd - 1]))) --nameEnd;
        size_t nameStart = nameEnd;
        while (nameStart > 0 && isIdentChar(decl[nameStart - 1])) --nameStart;
        const std::string_view pname = decl.substr(nameStart, nameEnd - nameStart);
        std::string_view ptype = trimView(decl.substr(0, nameStart));

        bool isPtr = (decl.find('*') != std::string_view::npos);
        if (!isPtr) {
          isPtr = std::ranges::any_of(pointerTypedefs, [&](std::string_view pt) {
            return containsIdentifier(ptype, pt);
          });
        }

        if (isPtr) {
          bufMask |= (1ULL << idx);
          if (!containsIdentifier(decl, "device") && !containsIdentifier(decl, "constant") &&
              decl.find('*') != std::string_view::npos) {
            kparams.append("device ");
          }
          kparams.append(decl);
          kparams.append(" [[buffer(");
          appendInt(kparams, idx);
          kparams.append(")]]");
        } else {
          if (ptype.starts_with("const ")) ptype = trimView(ptype.substr(6));
          kparams.append("constant ");
          kparams.append(ptype);
          kparams.append("& _karg_");
          kparams.append(pname);
          kparams.append(" [[buffer(");
          appendInt(kparams, idx);
          kparams.append(")]]");

          kprologue.append("  ");
          kprologue.append(ptype);
          kprologue.push_back(' ');
          kprologue.append(pname);
          kprologue.append(" = _karg_");
          kprologue.append(pname);
          kprologue.append(";\n");
        }
      }

      result.kernelBufMasks[kernelName] = bufMask;
      if (!plist.empty()) kparams.append(", ");
      kparams.append(
          "uint2 _mtl_lid [[thread_position_in_threadgroup]], "
          "uint2 _mtl_gid [[threadgroup_position_in_grid]], "
          "uint2 _mtl_lsz [[threads_per_threadgroup]], "
          "uint2 _mtl_ggid [[thread_position_in_grid]], "
          "uint2 _mtl_gsz [[threads_per_grid]], "
          "uint2 _mtl_numg [[threadgroups_per_grid]]");

      std::string b = qualifyBodyPointers(it.body, pointerTypedefs);
      b = rewriteCallsInRange(b, needsWi);

      out.append("[[max_total_threads_per_threadgroup(");
      appendInt(out, it.wgSize);
      out.append(")]]\nkernel void ");
      out.append(it.name);
      out.push_back('(');
      out.append(kparams);
      out.append(") {\n"
                 "  const _MtlWorkItem _mtl_wi = {_mtl_lid.x, _mtl_gid.x, _mtl_gid.y, _mtl_lsz.x, _mtl_gsz.x, _mtl_ggid.x, _mtl_numg.x};\n");
      out.append(kprologue);
      out.append(b);
      out.append("\n}\n");
    }
  }

  return result;
}

static std::string readFileToString(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = f.tellg();
  if (sz <= 0) return {};
  std::string buf(static_cast<size_t>(sz), '\0');
  f.seekg(0, std::ios::beg);
  f.read(buf.data(), sz);
  buf.resize(static_cast<size_t>(f.gcount()));
  return buf;
}

MetalTranslatedProgram compileOpenCLToMSL(
    const std::string& mainSource,
    const std::string& options,
    const std::vector<std::pair<std::string, std::string>>& headers)
{
  static std::mutex dirMutex;
  static fs::path baseDir;
  static std::atomic<uint64_t> jobId{0};

  {
    static std::once_flag cltCheckOnce;
    std::call_once(cltCheckOnce, [] {
      if (std::system("/usr/bin/xcode-select -p >/dev/null 2>&1") != 0) {
        fprintf(stderr,
                "\nError: Apple Command Line Tools (clang) are required to run the Metal build of PRPLL.\n"
                "Install them by running:\n\n"
                "    xcode-select --install\n\n"
                "Then run PRPLL again.\n");
        std::exit(1);
      }
    });
    std::lock_guard<std::mutex> lk(dirMutex);
    if (baseDir.empty()) {
      baseDir = fs::temp_directory_path() / ("prpll_mtl_" + std::to_string(getpid()));
      fs::create_directories(baseDir);
      std::ofstream pre(baseDir / "opencl_pre.h");
      pre << OPENCL_PRE_H;
    }
    for (const auto& [hName, hSrc] : headers) {
      fs::path hp = baseDir / hName;
      if (!fs::exists(hp)) {
        fs::create_directories(hp.parent_path());
        std::ofstream hf(hp);
        hf << preCleanOpenCL(hSrc);
      }
    }
  }

  uint64_t id = ++jobId;
  fs::path inFile  = baseDir / ("in_" + std::to_string(id) + ".c");
  fs::path outFile = baseDir / ("out_" + std::to_string(id) + ".i");
  fs::path errFile = baseDir / ("err_" + std::to_string(id) + ".txt");

  {
    std::ofstream inf(inFile);
    inf << preCleanOpenCL(mainSource);
  }

  const std::string baseDirStr = baseDir.string();
  const std::string prePathStr = (baseDir / "opencl_pre.h").string();
  const std::string inPathStr  = inFile.string();
  const std::string outPathStr = outFile.string();
  const std::string errPathStr = errFile.string();

  std::string cmd;
  cmd.reserve(256 + baseDirStr.size() + prePathStr.size() + options.size() +
              inPathStr.size() + outPathStr.size() + errPathStr.size());
  cmd.append("/usr/bin/clang -E -P -x c -nostdinc -w "
             "-U__SIZEOF_INT128__ -DNO_INT128=1 -DMETAL_BACKEND=1 -DNO_ASM=1 -I\"");
  cmd.append(baseDirStr);
  cmd.append("\" -include \"");
  cmd.append(prePathStr);
  cmd.append("\" ");

  // Split `options` on whitespace using string_view
  std::string_view opt = options;
  while (!opt.empty()) {
    while (!opt.empty() && std::isspace(static_cast<unsigned char>(opt.front()))) {
      opt.remove_prefix(1);
    }
    if (opt.empty()) break;
    size_t end = 0;
    while (end < opt.size() && !std::isspace(static_cast<unsigned char>(opt[end]))) {
      ++end;
    }
    const std::string_view tok = opt.substr(0, end);
    opt.remove_prefix(end);
    if (tok.starts_with("-D")) {
      cmd.push_back('\'');
      cmd.append(tok);
      cmd.append("' ");
    }
  }

  cmd.push_back('"');
  cmd.append(inPathStr);
  cmd.append("\" -o \"");
  cmd.append(outPathStr);
  cmd.append("\" 2>\"");
  cmd.append(errPathStr);
  cmd.push_back('"');

  const int rc = std::system(cmd.c_str());
  if (rc != 0 && ((WIFSIGNALED(rc) && WTERMSIG(rc) == SIGINT) ||
                  (WIFEXITED(rc) && WEXITSTATUS(rc) == 130))) {
    std::error_code ec;
    fs::remove(inFile, ec);
    fs::remove(outFile, ec);
    fs::remove(errFile, ec);
    std::raise(SIGINT);
    throw std::runtime_error("Interrupted by SIGINT");
  }

  std::string preprocessed;
  if (rc == 0) {
    preprocessed = readFileToString(outFile);
  } else {
    std::string errText = readFileToString(errFile);
    std::error_code ec;
    fs::remove(inFile, ec);
    fs::remove(outFile, ec);
    fs::remove(errFile, ec);
    throw std::runtime_error("clang -E preprocessing failed:\n" + errText);
  }

  return translateFlatC(preprocessed);
}