#ifndef ARRAY_CUDA_CUH
#define ARRAY_CUDA_CUH

#include "cudaTypeDef.cuh"
#include "errors.h"
#include <cstddef>
#include <limits>
#include <utility>

/** One contiguous device allocation. The host owns it and kernels use devPtr().
 *  Construction allocates exactly the requested number of uninitialized
 * elements. */
template <class T> class DeviceArray {
public:
  DeviceArray() = default;
  explicit DeviceArray(size_t n) { reserveDiscard(n); }

  static DeviceArray fromHost(const PinnedVector<T>& host) {
    DeviceArray result(host.size());
    result.copyFromHost(host.data());
    return result;
  }

  /** Ready for first use on any stream, including nonblocking solver streams.
   */
  static DeviceArray zeroed(size_t n) {
    DeviceArray result(n);
    if (n) {
      result.setZero();
      cudaErrChk(cudaStreamSynchronize(0));
    }
    return result;
  }

  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  DeviceArray(DeviceArray&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)) {}
  DeviceArray& operator=(DeviceArray&& other) noexcept {
    if (this != &other) {
      (void)clear();
      size_ = other.size_;
      ptr_ = other.exchangeAllocation();
    }
    return *this;
  }
  ~DeviceArray() { (void)clear(); }

  T* devPtr() { return ptr_; }
  const T* devPtr() const { return ptr_; }
  size_t size() const { return size_; }
  size_t bytes() const { return size_ * sizeof(T); }

  /** Hand off the current allocation, optionally taking ownership of another.
   *  The cell sorter exchanges its scratch allocation with a live SoA field. */
  T* exchangeAllocation(T* replacement = nullptr, size_t count = 0) noexcept {
    size_ = count;
    return std::exchange(ptr_, replacement);
  }

  // Owners of several resources can finish cleanup before reporting an error.
  [[nodiscard]] cudaError_t clear() noexcept {
    return ptr_ ? cudaFree(exchangeAllocation()) : cudaSuccess;
  }
  void free() { cudaErrChk(clear()); }

  // A positive request returns zero if it cannot be allocated. Budget
  // calculations can then try a smaller count without throwing.
  static size_t allocationSize(size_t n, double factor) noexcept {
    size_t capacity = n;
    if (factor > 1.0) {
      const double scaled = n * factor;
      if (scaled >= static_cast<double>(std::numeric_limits<size_t>::max()))
        return 0;
      capacity = static_cast<size_t>(scaled);
    }
    return capacity <= std::numeric_limits<size_t>::max() / sizeof(T) ? capacity
                                                                      : 0;
  }

  /** Scratch growth discards previous contents and releases them before
   * allocating. A caller can request headroom to amortize subsequent growth. */
  void reserveDiscard(size_t n, double factor = 1.0) {
    if (n <= size_)
      return;
    const size_t capacity = allocationSize(n, factor);
    if (!capacity)
      diagnostics::throwLengthError("Device array exceeds addressable memory");
    free();
    T* next = nullptr;
    cudaErrChk(cudaMalloc(&next, capacity * sizeof(T)));
    ptr_ = next;
    size_ = capacity;
  }

  void setZero(cudaStream_t stream = 0) {
    if (size_)
      cudaErrChk(cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), stream));
  }
  void copyFromHost(const T* host) {
    if (size_)
      cudaErrChk(
          cudaMemcpy(ptr_, host, size_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  void copyToHost(T* host) const {
    if (size_)
      cudaErrChk(
          cudaMemcpy(host, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
  }
  // The host buffer must stay valid until the stream completes the copy.
  void copyFromHostAsync(const T* host, cudaStream_t stream) {
    if (size_)
      cudaErrChk(cudaMemcpyAsync(ptr_, host, size_ * sizeof(T),
                                 cudaMemcpyHostToDevice, stream));
  }
  void copyToHostAsync(T* host, cudaStream_t stream) const {
    if (size_)
      cudaErrChk(cudaMemcpyAsync(host, ptr_, size_ * sizeof(T),
                                 cudaMemcpyDeviceToHost, stream));
  }

private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
};

#endif
