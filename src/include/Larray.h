/* iPIC3D was originally developed by Stefano Markidis and Giovanni Lapenta.
 * This release was contributed by Alec Johnson and Ivy Bo Peng.
 * Publications that use results from iPIC3D need to properly cite
 * 'S. Markidis, G. Lapenta, and Rizwan-uddin. "Multi-scale simulations of
 * plasma with iPIC3D." Mathematics and Computers in Simulation 80.7 (2010):
 * 1509-1519.'
 *
 *        Copyright 2015 KTH Royal Institute of Technology
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef LARRAY_H
#define LARRAY_H

#include "Alloc.h" // for ALIGNED
#include "asserts.h"
#include "errors.h"
#include "ipicdefs.h" // DVECWIDTH
#include "ipicmath.h" // for pow2roundup
#include "string.h"   // for memcpy
#include <climits>

// linear array (e.g. of particles)
//
// This basically extends aligned_vector(type),
// and the interface should be maintained in line with std::vector.
// Unfortunately, the mechanisms that C++ provides for extending
// the interface of a class are deficient, particularly in
// the case of templates.  Also, by avoiding implementation
// via inheritance from std::vector we also can specify the
// code at the lowest level, which is important for this
// performance-critical class.
//
template <class type> class Larray {
protected: // members
  static constexpr int num_elem_in_block = 8;
  static_assert(num_elem_in_block % DVECWIDTH == 0);
  type* list;
  int _size;     // number of particles in list
  int _capacity; // maximum number of particles
private:
  void check_index(int i) const {
#ifdef CHECK_BOUNDS
    assert_le(0, i);
    assert_lt(i, _size);
#endif
  }

public: // access on list
  int size() const { return _size; }
  int capacity() const { return _capacity; }
  static constexpr int maxCapacity =
      INT_MAX / num_elem_in_block * num_elem_in_block;
  static constexpr int roundedCapacity(int n) {
    if (n < 0 || n > maxCapacity)
      diagnostics::throwLengthError(
          "Aligned array capacity exceeds the supported range");
    return n ? ((n - 1) / num_elem_in_block + 1) * num_elem_in_block : 0;
  }

public: // operations
  type& back() { return list[_size - 1]; }
  void pop_back() {
    assert(_size > 0);
    _size--;
  }
  void clear() { _size = 0; }
  void setSize(int size) { _size = size; }

  type* getList() { return list; }
  // this modifies std::vector::resize() by not initializing added elements
  // void resize(int newsize, value_type val = value_type())
  void resize(int newsize) {
    if (newsize <= _size) {
      _size = newsize;
    } else {
      reserve(newsize);
      _size = newsize;
    }
  }
  // unsafe version that assumes sufficient capacity
  // (extends std::vector)
  void fast_push_back(const type& element) {
    // remove this assertion to make this fast but unsafe
    assert_ge(_size, _capacity);
    list[_size] = element;
    _size++;
  }
  void push_back(const type& element) {
    if (__builtin_expect(_size >= _capacity, false)) {
      if (_size == maxCapacity)
        diagnostics::throwLengthError("Aligned array is full");
      reserve(_size > INT_MAX / 2 ? maxCapacity : pow2roundup(_size + 1));
    }
    list[_size] = element;
    _size++;
  }
  inline const type& operator[](int i) const {
    check_index(i);
    ALIGNED(list);
    return list[i];
  }
  inline type& operator[](int i) {
    check_index(i);
    ALIGNED(list);
    return list[i];
  }
  // this extends std::vector
  void delete_element(int i) {
    // works even for last particle,
    // though pop would be faster in that case.
    //
    // why doesn't this compile?
    // this->operator[i] = list[--_size];
    check_index(i);
    ALIGNED(list);
    list[i] = list[--_size];
  }

public: // memory
  ~Larray() { AlignedFree(list); }
  Larray() : list(0), _size(0), _capacity(0) {}
  Larray(int requested_size) : list(0), _size(0), _capacity(0) {
    if (requested_size > 0)
      reserve(requested_size);
  }
  // exchange content of this class with content of x
  void swap(Larray<type>& x) {
    // could do this with std::swap if willing to include
    // <utility> (since C++11) or <algorithm> (until C++11):
    //
    // std::swap(list,x.list);
    // std::swap(_size,x._size);
    // std::swap(_capacity,x._capacity);
    //
    type* tmp_list = list;
    int tmp_size = _size;
    int tmp_capacity = _capacity;
    list = x.list;
    _size = x._size;
    _capacity = x._capacity;
    x.list = tmp_list;
    x._size = tmp_size;
    x._capacity = tmp_capacity;
  }
  // request capacity to be at least newcapacity without deleting elements
  //
  // to bring this into conformity with std::vector, this should
  // be change so as never to shrink the capacity.
  virtual void reserve(int newcapacity) {
    // ignore request if requested size is too small
    if (_size > newcapacity)
      return;

    // The unregistered array keeps a minimum of one block.
    newcapacity = roundedCapacity(newcapacity ? newcapacity : 1);
    if (newcapacity != _capacity) {
      _capacity = newcapacity;
      type* oldList = list;
      list = AlignedAlloc(type, _capacity);
      if (_size > 0)
        memcpy(list, oldList, sizeof(type) * _size);
      AlignedFree(oldList);
    }
  }
  // should rename this function as shrink_to_fit to conform to std::vector.
  void realloc_if_smaller_than(int required_max_size) {
    if (_size < required_max_size)
      reserve(required_max_size);
  }
  void shrink() {
    // shrink _capacity by a factor of two if elements will fit.
    int proposed_size = pow2rounddown(_capacity / 2);
    if (_size <= proposed_size && proposed_size < _capacity) {
      reserve(proposed_size);
    }
  }
};

template <class type> class LarrayRegistered : public Larray<type> {

public:
  ~LarrayRegistered() {
    if (this->list) {
      AlignedFreePinned(this->list);
      this->list = nullptr;
    }
  }

  // Grow-only reserve for pinned memory.
  // cudaHostAlloc / cudaFreeHost are very expensive (~100+ ms for multi-million
  // element buffers), so we never shrink capacity — only reallocate when the
  // requested size exceeds the current capacity.
  void reserve(int newcapacity) override {
    if (newcapacity <= this->_capacity)
      return;

    newcapacity = this->roundedCapacity(newcapacity);
    this->_capacity = newcapacity;
    type* oldList = this->list;
    this->list = AlignedAllocPinned(type, this->_capacity);
    if (this->_size > 0 && oldList)
      memcpy(this->list, oldList, sizeof(type) * this->_size);
    if (oldList)
      AlignedFreePinned(oldList);
  }
};

#endif // LARRAY_H
