// Copyright (C) Mihai Preda.

#pragma once

#include "clwrap.h"
#include "AllocTrac.h"
#include "Context.h"
#include "Queue.h"

#include <cassert>
#include <memory>
#include <span>
#include <utility>
#include <vector>

class TimeInfo;

template <DeviceElement T, BufMode Mode = BufMode::ReadWrite>
class Buffer {
private:
  std::unique_ptr<cl_mem> ptr;

public:
  using value_type = T;
  static constexpr BufMode kMode = Mode;

  const size_t size{};

private:
  AllocTrac allocTrac;

  Queue* queue;
  TimeInfo* tInfo;

  Buffer(cl_context context, TimeInfo* tInfo, Queue* queue, size_t size, unsigned flags, const T* initPtr = nullptr)
    : ptr{size == 0 ? nullptr : makeBuf_(context, flags, size * sizeof(T), initPtr)}
    , size{size}
    , allocTrac(size * sizeof(T), context)
    , queue{queue}
    , tInfo{tInfo}
  {}

  void fill(T value, size_t sizeOrFull = 0) requires (Mode != BufMode::ReadOnlyDevice && Mode != BufMode::ReadOnlyUpload) {
    assert(sizeOrFull <= size);
    auto fillSize = sizeOrFull ? sizeOrFull : size;
    queue->fillBuf(get(), value, fillSize * sizeof(T), tInfo);
  }

public:
  // Host-initialized buffer (accepts std::vector<T>&&, const std::vector<T>&, std::array, or std::span).
  // Uses clFlagsFor<Mode, true>(), e.g. CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS | CL_MEM_COPY_HOST_PTR for ReadOnlyBuffer.
  Buffer(const Context* context, std::span<const T> data)
    : Buffer(context->get(), nullptr /* no time info */, nullptr /* no queue */, data.size(),
             clFlagsFor<Mode, true>(), data.data())
  {}

  // Empty device buffer with compile-time BufMode flags.
  Buffer(TimeInfo* tInfo, Queue* queue, size_t size)
    : Buffer(queue->clContext(), tInfo, queue, size, clFlagsFor<Mode, false>())
  {}

  Buffer(Buffer&& rhs) noexcept = default;

  Buffer& operator=(Buffer&& rhs) noexcept {
    assert(size == rhs.size);
    std::swap(ptr, rhs.ptr);
    return *this;
  }

  [[nodiscard]] cl_mem get() const noexcept { return ptr.get(); }

  void read(T* out, size_t readSize) const requires (isHostReadable(Mode)) {
    assert(readSize && readSize <= size);
    queue->readSync(get(), readSize * sizeof(T), out, tInfo);
  }

  // sync read without memory alloc
  void read(std::vector<T>& v) const requires (isHostReadable(Mode)) {
    read(v.data(), v.size());
  }

  // sync read into span without memory alloc
  void read(std::span<T> out) const requires (isHostReadable(Mode)) {
    read(out.data(), out.size());
  }

  // sync read
  [[nodiscard]] std::vector<T> read(size_t sizeOrFull = 0) const requires (isHostReadable(Mode)) {
    auto readSize = sizeOrFull ? sizeOrFull : size;
    std::vector<T> ret(readSize);
    read(ret);
    return ret;
  }

  void readAsync(std::vector<T>& out, size_t sizeOrFull = 0) const requires (isHostReadable(Mode)) {
    auto readSize = sizeOrFull ? sizeOrFull : size;
    assert(readSize <= size);
    out.resize(readSize);
    queue->readAsync(get(), readSize * sizeof(T), out.data(), tInfo);
  }

  // Keeps const std::vector<T>& so braced calls like bufTrue.write({1}) continue working.
  void write(const std::vector<T>& vect) requires (isHostWritable(Mode)) {
    queue->write(get(), vect, tInfo);
  }

  // Pinned-staging transfers (valid for CL_MEM_HOST_NO_ACCESS buffers such as DeviceBuffer).
  void readViaStaging(PinnedHostBuffer<T>& staging, std::span<T> out, size_t elemOffset = 0) const {
    assert(elemOffset + out.size() <= size);
    queue->readViaStaging(get(), staging, out, elemOffset);
  }

  void readViaStaging(PinnedHostBuffer<T>& staging, std::vector<T>& out, size_t count = 0, size_t elemOffset = 0) const {
    const size_t n = (count == 0) ? (size - elemOffset) : count;
    out.resize(n);
    readViaStaging(staging, std::span<T>{out}, elemOffset);
  }

  void writeViaStaging(PinnedHostBuffer<T>& staging, std::span<const T> in, size_t elemOffset = 0) requires (Mode != BufMode::ReadOnlyDevice && Mode != BufMode::ReadOnlyUpload) {
    assert(elemOffset + in.size() <= size);
    queue->writeViaStaging(get(), staging, in, elemOffset);
  }

  [[nodiscard("Keep MappedView alive while reading staged device data")]]
  typename PinnedHostBuffer<T>::MappedView mapReadViaStaging(PinnedHostBuffer<T>& staging, size_t count = 0, size_t elemOffset = 0) const {
    const size_t n = (count == 0) ? (size - elemOffset) : count;
    assert(elemOffset + n <= size);
    return queue->mapReadViaStaging(get(), staging, n, elemOffset);
  }

  void zero(size_t sizeOrFull = 0) requires (Mode != BufMode::ReadOnlyDevice && Mode != BufMode::ReadOnlyUpload) {
    fill(0, sizeOrFull);
  }

  void set(T value) requires (Mode != BufMode::ReadOnlyDevice && Mode != BufMode::ReadOnlyUpload) {
    zero();
    fill(value, 1);
  }

  // device-side copy (works across any SrcMode -> non-read-only destination)
  template <BufMode SrcMode>
  void operator<<(const Buffer<T, SrcMode>& rhs) requires (Mode != BufMode::ReadOnlyDevice && Mode != BufMode::ReadOnlyUpload) {
    assert(size == rhs.size);
    queue->copyBuf(rhs.get(), get(), size * sizeof(T), tInfo);
  }
};

// Semantic buffer aliases
template <DeviceElement T> using DeviceBuffer         = Buffer<T, BufMode::DeviceOnly>;
template <DeviceElement T> using HostReadBuffer       = Buffer<T, BufMode::DeviceHostRead>;
template <DeviceElement T> using ReadOnlyBuffer       = Buffer<T, BufMode::ReadOnlyDevice>;
template <DeviceElement T> using ReadOnlyUploadBuffer = Buffer<T, BufMode::ReadOnlyUpload>;
template <DeviceElement T> using ReadbackBuffer       = Buffer<T, BufMode::WriteOnlyReadback>;

// Page-locked host memory: a CL_MEM_ALLOC_HOST_PTR buffer, mapped for its lifetime.  The GPU's copy engine writes it directly,
// so a read into it on a queue of its own runs while the kernels go on (see Gpu::startStageRead).
template <DeviceElement T>
class HostBuffer {
  std::unique_ptr<cl_mem> buf;
  cl_queue queue;
  T* ptr;

public:
  const size_t size;

  HostBuffer(const Queue& q, size_t size)
    : buf{makeBuf<BufMode::PinnedStaging>(q.clContext(), size * sizeof(T))}
    , queue{q.get()}
    , ptr{static_cast<T*>(mapBuf(queue, buf.get(), size * sizeof(T)))}
    , size{size}
  {}

  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;

  ~HostBuffer() {
    // The queue may still be reading into it.  A destructor must not throw: a failing GPU is reported elsewhere.
    try {
      unmapBuf(queue, buf.get(), ptr);
      finish(queue);
    } catch (...) {}
  }

  [[nodiscard]] T* data() const noexcept { return ptr; }
  [[nodiscard]] std::span<T> span() const noexcept { return {ptr, size}; }
};