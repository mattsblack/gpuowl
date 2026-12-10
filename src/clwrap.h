// Copyright Mihai Preda.

#pragma once

#ifdef CUDA_BACKEND
#include "tinycuda.h"
#elif defined(METAL_BACKEND)
#include "tinymetal.h"
#else
#include "tinycl.h"
#endif

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>
#include <utility>
#include <string>
#include <string_view>
#include <vector>
#include <memory>
#if __has_include(<source_location>)
#include <source_location>
#endif

using cl_queue = cl_command_queue;

void release(cl_context context);
void release(cl_kernel k);
void release(cl_mem buf);
void release(cl_program program);
void release(cl_queue queue);
void release(cl_event event);
void release(cl_graph graph);

template<typename T>
struct Deleter {
  using pointer = T;
  void operator()(T t) const { release(t); }
};

namespace std {
template<> struct default_delete<cl_context> : public Deleter<cl_context> {};
template<> struct default_delete<cl_kernel> : public Deleter<cl_kernel> {};
template<> struct default_delete<cl_mem> : public Deleter<cl_mem> {};
template<> struct default_delete<cl_program> : public Deleter<cl_program> {};
template<> struct default_delete<cl_queue> : public Deleter<cl_queue> {};
template<> struct default_delete<cl_event> : public Deleter<cl_event> {};
template<> struct default_delete<cl_graph> : public Deleter<cl_graph> {};
}

template<typename T> using Holder = std::unique_ptr<T, Deleter<T> >;

using QueueHolder = std::unique_ptr<cl_queue>;
using KernelHolder = std::unique_ptr<cl_kernel>;
using EventHolder = std::unique_ptr<cl_event>;
using GraphHolder = std::unique_ptr<cl_graph>;
using Program = std::unique_ptr<cl_program>;

// Concept ensuring buffers only hold DMA-safe, trivially copyable value types.
// Allow trivially copyable types and standard-layout std::pair of trivially copyable types
// (gpuowl defines double2, float2, uint2, ulong2 as std::pair).
template <typename T>
struct IsDeviceElement : std::bool_constant<std::is_trivially_copyable_v<T>> {};

template <typename A, typename B>
struct IsDeviceElement<std::pair<A, B>> : std::bool_constant<std::is_trivially_copyable_v<A> && std::is_trivially_copyable_v<B> && sizeof(std::pair<A, B>) == sizeof(A) + sizeof(B)> {};
template <typename T>
concept DeviceElement = !std::is_const_v<T> && !std::is_volatile_v<T> && !std::is_reference_v<T> && IsDeviceElement<T>::value;

#ifndef CL_MEM_HOST_WRITE_ONLY
#define CL_MEM_HOST_WRITE_ONLY         (1u << 7)
#define CL_MEM_HOST_READ_ONLY          (1u << 8)
#define CL_MEM_HOST_NO_ACCESS          (1u << 9)
#endif

#ifndef CL_MAP_READ
#define CL_MAP_READ                    (1u << 0)
#define CL_MAP_WRITE                   (1u << 1)
#endif

#ifndef CL_MAP_WRITE_INVALIDATE_REGION
#define CL_MAP_WRITE_INVALIDATE_REGION (1u << 2)
#endif
enum class BufMode : unsigned {
  ReadWrite,          // Device R/W, Host R/W (legacy default, e.g. bufTrue)
  DeviceOnly,         // Device R/W, CL_MEM_HOST_NO_ACCESS (bufData, bufAux, bufCheck, bufCarry, buf1..3)
  DeviceHostRead,     // Device R/W (supports atomics), CL_MEM_HOST_READ_ONLY (bufSumOut, bufStageSum, bufROE, bufStatsCarry)
  ReadOnlyDevice,     // Device R-only, CL_MEM_HOST_NO_ACCESS (bufTrig*, bufConstWeights, bufWeights)
  ReadOnlyUpload,     // Device R-only, CL_MEM_HOST_WRITE_ONLY
  WriteOnlyReadback,  // Device W-only, CL_MEM_HOST_READ_ONLY
  PinnedStaging,      // Page-locked host RAM (CL_MEM_ALLOC_HOST_PTR)
};

constexpr bool isHostReadable(BufMode mode) noexcept {
  using enum BufMode;
  return mode == ReadWrite || mode == DeviceHostRead || mode == WriteOnlyReadback || mode == PinnedStaging;
}

constexpr bool isHostWritable(BufMode mode) noexcept {
  using enum BufMode;
  return mode == ReadWrite || mode == ReadOnlyUpload || mode == PinnedStaging;
}

constexpr bool isHostNoAccess(BufMode mode) noexcept {
  using enum BufMode;
  return mode == DeviceOnly || mode == ReadOnlyDevice;
}

constexpr unsigned bufModeToClFlags(BufMode mode, bool hasInitHostPtr = false) noexcept {
  using enum BufMode;
  unsigned flags = 0;
  switch (mode) {
    case ReadWrite:         flags = CL_MEM_READ_WRITE; break;
    case DeviceOnly:        flags = CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS; break;
    case DeviceHostRead:    flags = CL_MEM_READ_WRITE | CL_MEM_HOST_READ_ONLY; break;
    case ReadOnlyDevice:    flags = CL_MEM_READ_ONLY  | CL_MEM_HOST_NO_ACCESS; break;
    case ReadOnlyUpload:    flags = CL_MEM_READ_ONLY  | CL_MEM_HOST_WRITE_ONLY; break;
    case WriteOnlyReadback: flags = CL_MEM_WRITE_ONLY | CL_MEM_HOST_READ_ONLY; break;
    case PinnedStaging:     flags = CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR; break;
  }
  if (hasInitHostPtr) {
    flags |= CL_MEM_COPY_HOST_PTR;
  }
  return flags;
}

// Compile-time checked flag generator for template call sites.
template <BufMode Mode, bool HasInitData = false>
consteval cl_mem_flags clFlagsFor() noexcept {
  return bufModeToClFlags(Mode, HasInitData);
}

// Designated-initializer descriptor to avoid swapped offset/size arguments.
struct CopyDesc {
  size_t srcOffsetBytes = 0;
  size_t dstOffsetBytes = 0;
  size_t bytes          = 0;
};

class Context;

std::string getUUID(int seqId);

std::string errMes(int err);
void check(int err, const char *file, int line, const char *func, string_view mes);

#define CHECK1(err) do { int _e = (err); if (_e != CL_SUCCESS) [[unlikely]] { check(_e, __FILE__, __LINE__, __func__, #err); } } while (0)
#define CHECK2(err, mes) do { int _e = (err); if (_e != CL_SUCCESS) [[unlikely]] { check(_e, __FILE__, __LINE__, __func__, mes); } } while (0)

vector<cl_device_id> getAllDeviceIDs();
string getShortInfo(cl_device_id device);

string getDeviceName(cl_device_id id);
string getBoardName(cl_device_id id);
float getGpuRamGB(cl_device_id id);

// Get GPU free memory in bytes.
u64 getFreeMem(cl_device_id id);
bool hasFreeMemInfo(cl_device_id id);
bool isAmdGpu(cl_device_id id);
bool isNvidiaGpu(cl_device_id id);
bool hasFP64(cl_device_id id);
bool isRusticl(cl_device_id id);
u32 getNvidiaComputeCapability(cl_device_id id);
u32 getMaxWorkGroupSize(cl_device_id id);
u64 getLocalMemSize(cl_device_id id);
// The global memory cache (the L2) in bytes; 0 if the device does not say, or reports less than 1MB (an L1, as ROCm does).
u64 getL2CacheSize(cl_device_id id);
// AMD only (cl_amd_device_attribute_query); 0 when not available (e.g. not AMD, or an older driver).
u32 getAmdSimdPerComputeUnit(cl_device_id id);
u32 getAmdWavefrontWidth(cl_device_id id);
// CDNA2/CDNA3 (gfx90a, gfx94x/gfx95x): natively wave64 like gfx906, but with a "back-off" barrier that
// does not wait for outstanding LDS traffic -- see amdFastBarrierUnsafe.
bool isAmdCdna2Plus(cl_device_id id);
// True if a bare s_barrier (what -use FAST_BARRIER turns bar() into) cannot be trusted to wait for LDS on
// this device: false for non-AMD, true when the compiled wavefront isn't 64 (RDNA under ROCm's OpenCL
// compiler always picks 32, even though the hardware supports 64 too) or the device is CDNA2/CDNA3.
bool amdFastBarrierUnsafe(cl_device_id id);
string getDriverVersion(cl_device_id id);
string getDriverVersionByPos(int pos);

string getBdfFromDevice(cl_device_id id);

cl_context createContext(cl_device_id id);

string getBuildLog(cl_program program, cl_device_id deviceId);

Program loadBinary(cl_context context, cl_device_id deviceId, string_view fileName);
Program loadBinaryBytes(cl_context context, cl_device_id deviceId, const string& bytes, string_view name);
string getBinary(cl_program program);
Program loadSource(cl_context context, const string& source);
bool hasAmdBcastBuiltins(cl_context context, cl_device_id deviceId);
cl_kernel loadKernel(cl_program program, const char *name);
void saveBinary(cl_program program, string_view fileName);

template<typename T>
void setArg(cl_kernel k, int pos, const T &value, const string& name) {
  CHECK2(clSetKernelArg(k, pos, sizeof(value), &value), name + '[' + to_string(pos) + "] size " + to_string(sizeof(value)));
}

/*
template<>
void setArg<int>(cl_kernel k, int pos, const int &value, const string& name);
*/

cl_mem makeBuf_(cl_context context, unsigned kind, size_t size, const void *ptr = nullptr);
// Backend primitives implemented in clwrap.cpp, clwrap_cuda.cpp, and clwrap_metal.mm.
template <BufMode Mode = BufMode::ReadWrite>
[[nodiscard]] inline cl_mem makeBuf(cl_context context, size_t size, const void* initPtr = nullptr) {
  if (initPtr != nullptr) {
    return makeBuf_(context, clFlagsFor<Mode, true>(), size, initPtr);
  }
  return makeBuf_(context, clFlagsFor<Mode, false>(), size, nullptr);
}
[[nodiscard]] inline cl_mem makeBuf(cl_context context, size_t size, BufMode mode, const void* initPtr = nullptr) {
  return makeBuf_(context, bufModeToClFlags(mode, initPtr != nullptr), size, initPtr);
}
// Map, for reading and writing, a CL_MEM_ALLOC_HOST_PTR buffer's host memory, waiting for the map to complete; and unmap it
void* mapBuf(cl_queue q, cl_mem buf, size_t size);
// New overload supporting explicit map flags (e.g. CL_MAP_WRITE_INVALIDATE_REGION) and byte offset:
[[nodiscard]] void* mapBuf(cl_command_queue q, cl_mem buf, size_t bytes, cl_map_flags mapFlags, size_t offsetBytes = 0, bool blocking = true);
void unmapBuf(cl_command_queue q, cl_mem buf, void* ptr);
cl_queue makeQueue(cl_device_id d, cl_context c, bool enableProfile);

void flush(cl_queue q);
void finish(cl_queue q);

EventHolder run(cl_queue queue, cl_kernel kernel, size_t groupSizeX, size_t workSizeX, size_t workSizeY,
                vector<cl_event>&& waits, const string &name, bool genEvent);

EventHolder read(cl_queue queue, vector<cl_event>&& waits,
                 bool blocking, cl_mem buf, size_t size, void *data, bool genEvent);

EventHolder write(cl_queue queue, vector<cl_event>&& waits,
                  bool blocking, cl_mem buf, size_t size, const void *data, bool genEvent);

EventHolder copyBuf(cl_queue queue, vector<cl_event>&& waits, const cl_mem src, cl_mem dst, size_t size, bool genEvent);
void copyBufOffset(cl_command_queue queue, cl_mem src, cl_mem dst, CopyDesc desc);

// RAII page-locked host staging buffer backed by CL_MEM_ALLOC_HOST_PTR.
// Intentionally excluded from GPU VRAM AllocTrac since memory lives in pinned host RAM.
template <DeviceElement T>
class PinnedHostBuffer {
  static constexpr size_t kPinnedAlign = std::max<size_t>(alignof(T), 16);

  cl_mem mem_   = nullptr;
  size_t count_ = 0;

 public:
  class MappedView {
    cl_command_queue queue_ = nullptr;
    cl_mem           mem_   = nullptr;
    T*               ptr_   = nullptr;
    size_t           count_ = 0;

   public:
    MappedView(cl_command_queue queue, cl_mem mem, T* ptr, size_t count) noexcept
        : queue_(queue), mem_(mem), ptr_(ptr), count_(count) {
      assert(ptr_ == nullptr || (reinterpret_cast<std::uintptr_t>(ptr_) % kPinnedAlign == 0));
    }

    MappedView(const MappedView&)            = delete;
    MappedView& operator=(const MappedView&) = delete;

    MappedView(MappedView&& other) noexcept
        : queue_(std::exchange(other.queue_, nullptr)),
          mem_(std::exchange(other.mem_, nullptr)),
          ptr_(std::exchange(other.ptr_, nullptr)),
          count_(std::exchange(other.count_, 0)) {}

    MappedView& operator=(MappedView&& other) noexcept {
      if (this != &other) {
        unmap();
        queue_ = std::exchange(other.queue_, nullptr);
        mem_   = std::exchange(other.mem_, nullptr);
        ptr_   = std::exchange(other.ptr_, nullptr);
        count_ = std::exchange(other.count_, 0);
      }
      return *this;
    }

    ~MappedView() { 
      try {
        unmap();
      } catch (...) {
        // Ignore errors from unmap
      }
    }

    void unmap() {
      if (ptr_ && mem_ && queue_) {
        unmapBuf(queue_, mem_, std::exchange(ptr_, nullptr));
      }
    }

    // Offset-0 page-locked allocations are at least 64-byte aligned, enabling SIMD vectorization.
    [[nodiscard]] T* data() noexcept {
      return ptr_ ? std::assume_aligned<kPinnedAlign>(ptr_) : nullptr;
    }
    [[nodiscard]] const T* data() const noexcept {
      return ptr_ ? std::assume_aligned<kPinnedAlign>(ptr_) : nullptr;
    }

    [[nodiscard]] std::span<T> span() noexcept { return {data(), count_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data(), count_}; }
    [[nodiscard]] std::span<const std::byte> asBytes() const noexcept {
      return std::as_bytes(span());
    }
    [[nodiscard]] std::span<std::byte> asWritableBytes() noexcept {
      return std::as_writable_bytes(span());
    }

    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t byteSize() const noexcept { return count_ * sizeof(T); }
    [[nodiscard]] T& operator[](size_t i) noexcept { return data()[i]; }
    [[nodiscard]] const T& operator[](size_t i) const noexcept { return data()[i]; }
  };

  PinnedHostBuffer() = default;

  PinnedHostBuffer(cl_context context, size_t count) : count_(count) {
    if (count_ > 0) {
      mem_ = makeBuf<BufMode::PinnedStaging>(context, count_ * sizeof(T));
    }
  }

  ~PinnedHostBuffer() { reset(); }

  PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
      : mem_(std::exchange(other.mem_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      mem_   = std::exchange(other.mem_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (mem_) {
      clReleaseMemObject(std::exchange(mem_, nullptr));
    }
    count_ = 0;
  }

  // Reallocates only when growing; marked [[unlikely]] because steady-state runs reuse capacity.
  void ensureSize(cl_context context, size_t neededCount) {
    if (neededCount > count_) [[unlikely]] {
      reset();
      count_ = neededCount;
      mem_   = makeBuf<BufMode::PinnedStaging>(context, count_ * sizeof(T));
    }
  }

  [[nodiscard]] cl_mem get() const noexcept { return mem_; }
  [[nodiscard]] size_t size() const noexcept { return count_; }
  [[nodiscard]] size_t byteSize() const noexcept { return count_ * sizeof(T); }
  [[nodiscard]] explicit operator bool() const noexcept { return mem_ != nullptr; }

  [[nodiscard("Keep MappedView alive while accessing pinned memory")]]
  MappedView mapRead(cl_command_queue queue, size_t count = 0) const {
    const size_t n = (count == 0) ? count_ : count;
    assert(n <= count_);
    void* p = mapBuf(queue, mem_, n * sizeof(T), CL_MAP_READ, 0, true);
    return MappedView{queue, mem_, static_cast<T*>(p), n};
  }

  [[nodiscard("Keep MappedView alive while accessing pinned memory")]]
  MappedView mapWrite(cl_command_queue queue, size_t count = 0) const {
    const size_t n = (count == 0) ? count_ : count;
    assert(n <= count_);
    void* p = mapBuf(queue, mem_, n * sizeof(T), CL_MAP_WRITE_INVALIDATE_REGION, 0, true);
    return MappedView{queue, mem_, static_cast<T*>(p), n};
  }

  // Device -> Pinned -> span<T> (works on CL_MEM_HOST_NO_ACCESS device buffers).
  void readFromDevice(cl_command_queue queue, cl_mem devBuf, std::span<T> out,
                      size_t devElemOffset = 0) const {
    if (out.empty()) [[unlikely]] return;
    assert(out.size() <= count_);
    const size_t bytes = out.size_bytes();
    copyBufOffset(queue, devBuf, mem_, CopyDesc{
        .srcOffsetBytes = devElemOffset * sizeof(T),
        .dstOffsetBytes = 0,
        .bytes          = bytes,
    });
    auto view = mapRead(queue, out.size());
    std::memcpy(out.data(), view.data(), bytes);
  }

  // Convenience overload resizing std::vector<T>
  void readFromDevice(cl_command_queue queue, cl_mem devBuf, std::vector<T>& out,
                      size_t elemCount, size_t devElemOffset = 0) const {
    out.resize(elemCount);
    readFromDevice(queue, devBuf, std::span<T>{out}, devElemOffset);
  }

  // span<const T> -> Pinned -> Device (works on CL_MEM_HOST_NO_ACCESS device buffers).
  void writeToDevice(cl_command_queue queue, cl_mem devBuf, std::span<const T> src,
                     size_t devElemOffset = 0) const {
    if (src.empty()) [[unlikely]] return;
    assert(src.size() <= count_);
    const size_t bytes = src.size_bytes();
    {
      auto view = mapWrite(queue, src.size());
      std::memcpy(view.data(), src.data(), bytes);
    }  // Explicitly unmapped before DMA begins.
    copyBufOffset(queue, mem_, devBuf, CopyDesc{
        .srcOffsetBytes = 0,
        .dstOffsetBytes = devElemOffset * sizeof(T),
        .bytes          = bytes,
    });
  }
};

EventHolder fillBuf(cl_queue q, vector<cl_event>&& waits, cl_mem buf, const void *pat, size_t patSize, size_t size, bool genEvent);

EventHolder enqueueMarker(cl_queue q);
EventHolder enqueueMarkerWithWaits(cl_queue q, vector<cl_event>&& waits);

void waitForEvents(vector<cl_event>&& waits);


int getKernelNumArgs(cl_kernel k);
int getWorkGroupSize(cl_kernel k, cl_device_id device, const char *name);
int getKernelMaxWorkGroupSize(cl_kernel k, cl_device_id device, const char *name);
std::string getKernelArgName(cl_kernel k, int pos);

cl_device_id getDevice(u32 argsDevId);

// Returns the 3 intervals: queued, submit, run
std::array<i64, 3> getEventNanos(cl_event event);

// The command execution status: a state (CL_QUEUED..CL_COMPLETE), or, when the command terminated
// abnormally, the negative error code that terminated it.  Signed: as u32 an error compares equal to
// nothing and a waiter polling for CL_COMPLETE never stops.
int getEventInfo(cl_event event);

cl_context getQueueContext(cl_command_queue q);

// A compiled kernel's resource use, as it limits occupancy
struct KernelResources {
  int regs;            // registers per thread (AMD: VGPRs), -1 if unknown
  int localBytes;      // local memory per thread, i.e. spilled registers (AMD: scratch)
  int sharedBytes;     // static shared memory per block (AMD: LDS per workgroup)
  int threads;         // threads per block
};

#ifndef CUDA_BACKEND
// AMD: a kernel's resources from the runtime's clGetKernelInfoAMD.  regs is -1 if the runtime doesn't have it.
KernelResources amdKernelResources(cl_kernel k, cl_device_id id);
// Whether the runtime has clGetKernelInfoAMD
bool amdHasKernelInfo(cl_device_id id);
// Whether the OpenCL compiler applies amdgpu_waves_per_eu, with which Gpu::amdRegisterOption caps a kernel's VGPRs (probed once)
bool amdHonorsRegisterLimits(cl_context context, cl_device_id id);

// AMD: what limits the waves per SIMD (EU) that a kernel's VGPRs and LDS allow
struct AmdSimdLimits {
  int vgprs;           // VGPRs per lane of a SIMD
  int granule;         // VGPR allocation unit
  int maxRegs;         // most VGPRs per lane for one wave
  int maxWaves;        // waves per SIMD
  int simdPerCU;
  int waveSize;
  int ldsPerCU;
};
AmdSimdLimits amdSimdLimits(cl_device_id id);
#endif

#ifdef CUDA_BACKEND
// Set L1 cache configuration - 4 possibilities
void cudaSetL1Config(int x);

// Set L2 cache persistence for multiple read-only buffers on the given stream.
// Computes the address span covering all buffers and sets a single access policy window.
// Buffers that are nullptr or zero-size are skipped.
void cudaSetL2Persistent(cl_command_queue q, const std::vector<cl_mem>& buffers);

// Reserve a fraction (0-100%) of the device's max persisting L2 cache size for the current context.
// Without this call the driver uses its own (usually small) default, which limits how much of an
// access-policy window's "persisting" hint actually takes effect.
void cudaSetL2PersistLimit(int pct);
void cudaResetL2ForTune();

// Limit the registers of one kernel of a built program: maxRegs > 0 is a maximum register count, otherwise minBlocks > 0 is the
// launch bounds minimum blocks per SM.  smemSpill lets ptxas spill registers to shared memory.  The program's module is rebuilt from
// its PTX.  Returns false on failure.
bool cudaSetKernelRegLimit(cl_program prog, const char* kernelName, int maxRegs, int minBlocks, bool smemSpill);

KernelResources cudaKernelResources(cl_kernel k);

// The current device's per-SM limits
struct CudaSmLimits {
  int regsPerSM;
  int regsPerBlock;
  int maxThreadsPerSM;
  int maxBlocksPerSM;
  int sharedPerSM;
  int reservedSharedPerBlock;
  int maxPersistingL2;          // bytes, 0 if the device has no persisting L2 (before sm_80)
};
CudaSmLimits cudaSmLimits();
#endif


