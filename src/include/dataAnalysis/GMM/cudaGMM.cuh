#ifndef CUDA_GMM_CUH
#define CUDA_GMM_CUH

#include "Profiler.h"
#include "arrayCUDA.cuh"
#include "cudaGMMUtility.cuh"
#include "cudaGMMkernel.cuh"
#include "cudaTypeDef.cuh"
#include "dataAnalysis/dataAnalysisConfig.cuh"
#include "errors.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>

namespace cudaGMMWeight {

/** Points per thread of the M-step statistics. */
inline constexpr int kStatisticsPointsPerThread = 4;
/** Most blocks of the M-step statistics of a fit (a grid stride beyond):
 *  enough to fill a large GPU on the largest histograms. */
inline constexpr int kMaxStatisticsBlocks = 256;

using cudaGMMWeightKernel::kGMMThreads;

/** Page-locked scratch for transfers, including contiguous bool flags.
 *  Growth discards the old values before allocating the replacement. */
template <typename V> class PinnedBuffer {
public:
  PinnedBuffer() = default;
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  ~PinnedBuffer() { release(); }

  void reserve(size_t count) {
    if (count <= capacity)
      return;
    const size_t size = DAConfig::grownCapacity(count);
    release();
    data = PinnedAllocator<V>{}.allocate(size);
    capacity = size;
  }
  V* get() const { return data; }
  V& operator[](size_t i) const { return data[i]; }

private:
  void release() {
    if (data)
      PinnedAllocator<V>{}.deallocate(data, capacity);
    data = nullptr;
    capacity = 0;
  }
  V* data = nullptr;
  size_t capacity = 0;
};

/**
 * @brief Gaussian mixtures fitted by expectation-maximisation to weighted
 * points, on the GPU: one or several fits at once, each on its own range of
 * the points, with the same settings and number of components. One EM
 * iteration of all the fits is three kernels (E step, M-step statistics,
 * M-step finalize, which also decides the convergence and the pruning of
 * each fit) and one host synchronisation; the buffers grow only.
 */
template <typename T, int dataDim, typename U = int> class GMM {

private:
  cudaStream_t GMMStream; // the caller's: all the work of the fit runs on it

  // The descriptor is uploaded for each batch. Its pointers refer to the
  // caller's device arrays, which must live until initGMM returns.
  using Points = GMMDataMultiDim<T, dataDim, U>;
  PinnedVector<Points> points;
  DeviceArray<Points> dataDevice{1};

  // Fit f has the points [fitOffset[f],
  // fitOffset[f + 1]) and the components [f K, (f + 1) K) of the arrays
  int numFits = 0, numComponents = 0; // K
  bool normalize = false; // the points divided by the scale of their fit
  cudaGMMWeightKernel::GMMControl<T> control{};
  int numEStepBlocks = 0, numStatisticsBlocks = 0;

  // on device, per fit and component
  DeviceArray<bool> activeCUDA;            // the active components
  DeviceArray<T> logWeightCUDA;            // log(weight)
  DeviceArray<T> meanCUDA;                 // dataDim per component
  DeviceArray<T> coVarianceCUDA;           // dataDim^2 per component
  DeviceArray<T> coVarianceDecomposedCUDA; // Cholesky factors
  DeviceArray<T> normalizerCUDA;           // log normalisation
  // on device, per fit: its phase (kFitRunning, ...), its EM state, its
  // scale, its first point and its first statistics block (both + 1, the
  // ends)
  DeviceArray<int> phaseCUDA;
  DeviceArray<cudaGMMWeightKernel::GMMFitState<T>> stateCUDA;
  DeviceArray<T> scaleCUDA;
  DeviceArray<int> fitOffsetCUDA;
  DeviceArray<int> fitStatisticsBlockCUDA;
  // the blocks of the E step (fit and first point) and of the statistics
  DeviceArray<int> eStepBlockFitCUDA, eStepBlockFirstCUDA;
  DeviceArray<int> statisticsBlockFitCUDA;
  // M-step block sums, (numComponents * kMStepStatistics + 1) per block
  DeviceArray<T> partialCUDA;
  // per point: responsibilities (numComponents * numData), h log p(x)
  DeviceArray<T> gammaCUDA;
  DeviceArray<T> weightedLogLikelihoodCUDA;

  // pinned, the initial values and the results of the fits
  PinnedBuffer<bool> active;
  PinnedBuffer<T> logWeight;
  PinnedBuffer<T> mean;
  PinnedBuffer<T> coVariance;
  PinnedBuffer<int> phase;
  PinnedBuffer<cudaGMMWeightKernel::GMMFitState<T>> state;
  PinnedBuffer<T> scale;
  // the block tables, page-locked: copied to the device
  PinnedVector<int> fitOffset, fitStatisticsBlock;
  PinnedVector<int> eStepFit, eStepFirst, statisticsFit;

public:
  /** Writable batch view in physical units. Fill all components, scales
   *  and interior offsets before initGMM consumes the view in place. */
  struct InitialValues {
    int* offsets;
    T *weight, *mean, *coVariance, *scale;
  };

  __host__ InitialValues prepareBatch(const GMMParam_t<T>& param,
                                      const Points& data, int fits) {
    const int K = param.numComponents;
    const int numData = data.getNumData();
    if (fits < 1)
      diagnostics::throwInvalidArgument("GMM: no fit");
    if (K < 1 || K > kGMMThreads)
      diagnostics::throwInvalidArgument(
          "GMM: component count must be between 1 and the block size");
    if (numData < 1)
      diagnostics::throwInvalidArgument("GMM: no point to fit");
    // the int indices of the responsibilities and of the components
    if ((size_t)K * numData > INT_MAX ||
        (size_t)fits * K * dataDim * dataDim > INT_MAX)
      diagnostics::throwInvalidArgument(
          "GMM: more than INT_MAX responsibilities or coVariance elements");
    if (param.maxIteration < 1)
      diagnostics::throwInvalidArgument("GMM: 1 EM iteration at least");
    numFits = fits;
    numComponents = K;
    normalize = param.normalize;
    control = {.maxIteration = param.maxIteration,
               .threshold = param.threshold,
               .checkCovariance = param.checkCovariance,
               .minVariance = param.minVariance,
               .minPivot = param.minPivot(),
               .prune = param.prune,
               .pruneThreshold = param.pruneThreshold};

    points.assign(1, data);
    fitOffset.assign(fits + 1, -1);
    fitOffset.front() = 0;
    fitOffset.back() = numData;
    const size_t slots = (size_t)fits * K;
    logWeight.reserve(slots);
    mean.reserve(slots * dataDim);
    coVariance.reserve(slots * dataDim * dataDim);
    scale.reserve(fits);
    return {fitOffset.data(), logWeight.get(), mean.get(), coVariance.get(),
            scale.get()};
  }

private:
  void uploadBatch() {
    const int K = numComponents;
    if (points.empty())
      diagnostics::throwInvalidArgument("GMM: prepare a batch before fitting");
    const int numData = points.front().getNumData();
    if (fitOffset.front() != 0 || fitOffset.back() != numData ||
        !std::is_sorted(fitOffset.begin(), fitOffset.end()))
      diagnostics::throwInvalidArgument(
          "GMM: the fits must cover the points, in order");
    const size_t slots = (size_t)numFits * K;
    auto finite = [](const T* values, size_t count) {
      return std::all_of(values, values + count,
                         [](T x) { return std::isfinite(x); });
    };
    if (!finite(mean.get(), slots * dataDim) ||
        !finite(coVariance.get(), slots * dataDim * dataDim))
      diagnostics::throwInvalidArgument(
          "GMM: non-finite initial means or coVariances");
    // One E-step block per kGMMThreads points, and the same statistics
    // blocks as when launching each fit alone.
    eStepFit.clear();
    eStepFirst.clear();
    statisticsFit.clear();
    fitStatisticsBlock.assign(numFits + 1, 0);
    bool validScales = true;
    for (int f = 0; f < numFits; f++) {
      const int points = fitOffset[f + 1] - fitOffset[f];
      if (normalize && points > 0)
        validScales &= scale[f] > 0 && std::isfinite(scale[f]);
      for (size_t n = fitOffset[f]; n < (size_t)fitOffset[f + 1];
           n += kGMMThreads) {
        eStepFit.push_back(f);
        eStepFirst.push_back((int)n);
      }
      fitStatisticsBlock[f] = (int)statisticsFit.size();
      const int blocks =
          points > 0 ? std::min(getGridSize(points, kStatisticsPointsPerThread *
                                                        kGMMThreads),
                                kMaxStatisticsBlocks)
                     : 0;
      statisticsFit.insert(statisticsFit.end(), blocks, f);
    }
    fitStatisticsBlock[numFits] = (int)statisticsFit.size();
    if (!validScales)
      diagnostics::throwInvalidArgument(
          "GMM: a positive finite scale per fit with points");
    numEStepBlocks = (int)eStepFit.size();
    numStatisticsBlocks = (int)statisticsFit.size();

    auto reserve = [](auto& buffer, size_t count) {
      if (count > buffer.size())
        buffer.reserveDiscard(DAConfig::grownCapacity(count));
    };
    reserve(activeCUDA, slots);
    reserve(logWeightCUDA, slots);
    reserve(normalizerCUDA, slots);
    reserve(meanCUDA, slots * dataDim);
    reserve(coVarianceCUDA, slots * dataDim * dataDim);
    reserve(coVarianceDecomposedCUDA, slots * dataDim * dataDim);
    reserve(phaseCUDA, numFits);
    reserve(stateCUDA, numFits);
    reserve(scaleCUDA, numFits);
    reserve(fitOffsetCUDA, numFits + 1);
    reserve(fitStatisticsBlockCUDA, numFits + 1);
    reserve(eStepBlockFitCUDA, numEStepBlocks);
    reserve(eStepBlockFirstCUDA, numEStepBlocks);
    reserve(statisticsBlockFitCUDA, numStatisticsBlocks);
    reserve(partialCUDA,
            (size_t)numStatisticsBlocks *
                (K * cudaGMMWeightKernel::kMStepStatistics<dataDim> + 1));
    reserve(gammaCUDA, (size_t)K * numData);
    reserve(weightedLogLikelihoodCUDA, numData);
    active.reserve(slots);
    phase.reserve(numFits);
    state.reserve(numFits);

    // the initial components in the units of the fit, the weights as logs;
    // the scale 1 without normalize and for a fit without points (done at
    // once: it gives its initial components back)
    for (int f = 0; f < numFits; f++) {
      const bool hasPoints = fitOffset[f + 1] > fitOffset[f];
      if (!hasPoints || !normalize)
        scale[f] = T(1);
      const T s = scale[f];
      for (int i = f * K * dataDim; i < (f + 1) * K * dataDim; i++)
        mean[i] /= s;
      for (int i = f * K * dataDim * dataDim;
           i < (f + 1) * K * dataDim * dataDim; i++)
        coVariance[i] /= s * s;
      for (int i = f * K; i < (f + 1) * K; i++)
        logWeight[i] = log(logWeight[i]);
      phase[f] = hasPoints ? cudaGMMWeightKernel::kFitRunning
                           : cudaGMMWeightKernel::kFitDone;
      state[f] = {-INFINITY, -INFINITY, 0, 0, 0};
    }

    auto upload = [&](auto* device, const auto* host, size_t count) {
      cudaErrChk(cudaMemcpyAsync(device, host, sizeof(*host) * count,
                                 cudaMemcpyHostToDevice, GMMStream));
    };
    cudaErrChk(cudaMemsetAsync(activeCUDA.devPtr(), true, sizeof(bool) * slots,
                               GMMStream)); // all active
    upload(logWeightCUDA.devPtr(), logWeight.get(), slots);
    upload(meanCUDA.devPtr(), mean.get(), slots * dataDim);
    upload(coVarianceCUDA.devPtr(), coVariance.get(),
           slots * dataDim * dataDim);
    upload(phaseCUDA.devPtr(), phase.get(), numFits);
    upload(stateCUDA.devPtr(), state.get(), numFits);
    upload(scaleCUDA.devPtr(), scale.get(), numFits);
    upload(fitOffsetCUDA.devPtr(), fitOffset.data(), numFits + 1);
    upload(fitStatisticsBlockCUDA.devPtr(), fitStatisticsBlock.data(),
           numFits + 1);
    upload(eStepBlockFitCUDA.devPtr(), eStepFit.data(), numEStepBlocks);
    upload(eStepBlockFirstCUDA.devPtr(), eStepFirst.data(), numEStepBlocks);
    upload(statisticsBlockFitCUDA.devPtr(), statisticsFit.data(),
           numStatisticsBlocks);

    dataDevice.copyFromHostAsync(points.data(), GMMStream);
    if (normalize)
      cudaGMMWeightKernel::normalizePointsKernel<T, dataDim, U, false>
          <<<numEStepBlocks, kGMMThreads, 0, GMMStream>>>(
              dataDevice.devPtr(), fitOffsetCUDA.devPtr(),
              eStepBlockFitCUDA.devPtr(), eStepBlockFirstCUDA.devPtr(),
              scaleCUDA.devPtr());

    // the first E step needs the factor of the initial coVariance
    cudaGMMWeightKernel::factorCoVarianceKernel<T, dataDim>
        <<<numFits, K, 0, GMMStream>>>(
            coVarianceCUDA.devPtr(), coVarianceDecomposedCUDA.devPtr(),
            normalizerCUDA.devPtr(), K, activeCUDA.devPtr(), phaseCUDA.devPtr(),
            control);
    cudaErrChk(cudaGetLastError());
  }

public:
  /** @param stream the stream of the fit, ordered after the work that
   *  produced the points */
  __host__ explicit GMM(cudaStream_t stream) : GMMStream(stream) {}

  GMM(const GMM&) = delete;
  GMM& operator=(const GMM&) = delete;

  /** Run the EM of all the fits until each is done (mStepFinalizeKernel:
   *  at most maxIteration + 1 steps), then give the points back in their
   *  units (storeResult gives the fits in them). */
  __host__ void initGMM() {
    uploadBatch();
    for (int steps = 0; steps <= control.maxIteration; steps++) {
      if (std::all_of(phase.get(), phase.get() + numFits,
                      [](int p) { return p == cudaGMMWeightKernel::kFitDone; }))
        break;
      profiling::Range step(profiling::Region::GMMIteration, steps);
      emStep();
      cudaErrChk(cudaMemcpyAsync(phase.get(), phaseCUDA.devPtr(),
                                 sizeof(int) * numFits, cudaMemcpyDeviceToHost,
                                 GMMStream));
      cudaErrChk(cudaStreamSynchronize(GMMStream));
    }

    // the points back in their units (multiplied back, up to rounding)
    if (normalize) {
      cudaGMMWeightKernel::normalizePointsKernel<T, dataDim, U, true>
          <<<numEStepBlocks, kGMMThreads, 0, GMMStream>>>(
              dataDevice.devPtr(), fitOffsetCUDA.devPtr(),
              eStepBlockFitCUDA.devPtr(), eStepBlockFirstCUDA.devPtr(),
              scaleCUDA.devPtr());
      cudaErrChk(cudaGetLastError());
    }

    // the results of all the fits, in the units of the fits
    const size_t slots = (size_t)numFits * numComponents;
    auto download = [&](auto* host, const auto* device, size_t count) {
      cudaErrChk(cudaMemcpyAsync(host, device, sizeof(*host) * count,
                                 cudaMemcpyDeviceToHost, GMMStream));
    };
    download(active.get(), activeCUDA.devPtr(), slots);
    download(logWeight.get(), logWeightCUDA.devPtr(), slots);
    download(mean.get(), meanCUDA.devPtr(), slots * dataDim);
    download(coVariance.get(), coVarianceCUDA.devPtr(),
             slots * dataDim * dataDim);
    download(state.get(), stateCUDA.devPtr(), numFits);
    cudaErrChk(cudaStreamSynchronize(GMMStream));
    points.clear(); // the batch is consumed, retain the pinned storage
  }

  /** A fit of the last initGMM: its components (whether each is active, not
   *  pruned, and their weights, not their logs), its EM steps, and the
   *  log-likelihood of the parameters before its last M step, in the units
   *  of the points (the means and the coVariances of the normalised points
   *  multiplied by scale and scale^2, their density scale^dataDim times
   *  larger). */
  __host__ void storeResult(GMMResult<T, dataDim>& result, int fit) const {
    const int K = numComponents;
    if (!points.empty() || result.numComponents != K || fit < 0 ||
        fit >= numFits)
      diagnostics::throwInvalidArgument(
          "GMM: expected a completed fit and a matching result size");
    const auto& fitState = state[fit];
    result.convergeStep = fitState.step;
    const T s = scale[fit];
    T logLikelihood = fitState.logLikelihood;
    if (normalize)
      logLikelihood -= fitState.totalWeight * dataDim * log(s);
    if (std::isnan(logLikelihood))
      std::cerr << "[!]GMM: LogLikelihood is NaN!"
                << " GMM step: " << fitState.step << std::endl;
    result.logLikelihoodFinal = logLikelihood;

    for (int k = 0; k < K; k++) {
      result.active[k] = active[fit * K + k];
      result.weight[k] = exp(logWeight[fit * K + k]);
    }
    for (int i = 0; i < K * dataDim; i++)
      result.mean[i] = mean[fit * K * dataDim + i] * s;
    for (int i = 0; i < K * dataDim * dataDim; i++)
      result.coVariance[i] =
          coVariance[fit * K * dataDim * dataDim + i] * (s * s);
  }

private:
  /**
   * One EM iteration of the fits that run: responsibilities (E step), the
   * moments of the points per component, the new parameters and the
   * convergence (M step); asynchronous.
   */
  void emStep() {
    const int K = numComponents;
    cudaGMMWeightKernel::
        eStepKernel<<<numEStepBlocks, kGMMThreads, 0, GMMStream>>>(
            dataDevice.devPtr(), fitOffsetCUDA.devPtr(),
            eStepBlockFitCUDA.devPtr(), eStepBlockFirstCUDA.devPtr(),
            phaseCUDA.devPtr(), logWeightCUDA.devPtr(), meanCUDA.devPtr(),
            coVarianceDecomposedCUDA.devPtr(), normalizerCUDA.devPtr(), K,
            activeCUDA.devPtr(), gammaCUDA.devPtr(),
            weightedLogLikelihoodCUDA.devPtr());

    cudaGMMWeightKernel::mStepStatisticsKernel<<<numStatisticsBlocks,
                                                 kGMMThreads, 0, GMMStream>>>(
        dataDevice.devPtr(), fitOffsetCUDA.devPtr(),
        statisticsBlockFitCUDA.devPtr(), fitStatisticsBlockCUDA.devPtr(),
        phaseCUDA.devPtr(), gammaCUDA.devPtr(),
        weightedLogLikelihoodCUDA.devPtr(), meanCUDA.devPtr(), K,
        activeCUDA.devPtr(), partialCUDA.devPtr());

    const int width = K * cudaGMMWeightKernel::kMStepStatistics<dataDim> + 1;
    cudaGMMWeightKernel::mStepFinalizeKernel<T, dataDim>
        <<<numFits, kGMMThreads, width * sizeof(T), GMMStream>>>(
            partialCUDA.devPtr(), fitStatisticsBlockCUDA.devPtr(),
            phaseCUDA.devPtr(), stateCUDA.devPtr(), logWeightCUDA.devPtr(),
            meanCUDA.devPtr(), coVarianceCUDA.devPtr(),
            coVarianceDecomposedCUDA.devPtr(), normalizerCUDA.devPtr(), K,
            activeCUDA.devPtr(), control);
    cudaErrChk(cudaGetLastError());
  }
};

} // namespace cudaGMMWeight

#endif // CUDA_GMM_CUH
