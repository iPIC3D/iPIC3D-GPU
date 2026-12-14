#ifndef GPU_FIELD_ARRAY_CUH
#define GPU_FIELD_ARRAY_CUH

#include "GPUBlas.cuh"
#include "arrayCUDA.cuh"
#include <array>

/** Zero-initialized solver storage with row-major extents, outermost first.
 *  The shape stays fixed until the field is moved, swapped or freed. */
template <typename T, size_t Rank>
class GPUFieldArray : private DeviceArray<T> {
  static_assert(Rank == 3 || Rank == 4);
  using Storage = DeviceArray<T>;
  std::array<size_t, Rank> dims_{};

public:
  GPUFieldArray() = default;
  template <class... Sizes>
  explicit GPUFieldArray(size_t outer, Sizes... inner)
      : dims_{outer, static_cast<size_t>(inner)...} {
    static_assert(sizeof...(inner) + 1 == Rank,
                  "Expected one extent per dimension");
    size_t count = 1;
    for (size_t dim : dims_) {
      if (dim && count > std::numeric_limits<size_t>::max() / dim)
        throw std::length_error(
            "GPU field dimensions exceed addressable memory");
      count *= dim;
    }
    Storage::operator=(Storage::zeroed(count));
  }

  using Storage::bytes;
  using Storage::copyFromHost;
  using Storage::copyFromHostAsync;
  using Storage::copyToHost;
  using Storage::copyToHostAsync;
  using Storage::devPtr;
  using Storage::size;

  void free() {
    Storage::free();
    dims_ = {};
  }
  void swap(GPUFieldArray& other) noexcept { std::swap(*this, other); }
  size_t dim1() const { return dims_[0]; }
  size_t dim2() const { return dims_[1]; }
  size_t dim3() const { return dims_[2]; }
  size_t dim4() const {
    static_assert(Rank >= 4);
    return dims_[3];
  }

  T* speciesPtr(size_t species) {
    static_assert(Rank == 4);
    return this->devPtr() + species * dim2() * dim3() * dim4();
  }
  void setAll(T value, cudaStream_t stream = 0) {
    gpuEqValue(this->devPtr(), value, this->size(), stream);
  }
};

using GPUFieldArray3 = GPUFieldArray<cudaSolverType, 3>;
using GPUFieldArray4 = GPUFieldArray<cudaSolverType, 4>;

/** Krylov transfers are stream-ordered, including on the default stream. */
template <class T> class GPUKrylovVectorImpl : private DeviceArray<T> {
  using Storage = DeviceArray<T>;

public:
  GPUKrylovVectorImpl() = default;
  explicit GPUKrylovVectorImpl(size_t n) : Storage(Storage::zeroed(n)) {}
  using Storage::devPtr;
  using Storage::free;
  using Storage::setZero;
  using Storage::size;

  void copyFromHost(const T* host, cudaStream_t stream = 0) {
    this->copyFromHostAsync(host, stream);
  }
  void copyToHost(T* host, cudaStream_t stream = 0) const {
    this->copyToHostAsync(host, stream);
  }
};
using GPUKrylovVector = GPUKrylovVectorImpl<cudaSolverType>;

#endif
