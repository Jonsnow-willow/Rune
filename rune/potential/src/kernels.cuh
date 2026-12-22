#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Runtime-sized, row-major native evaluator. No PyTorch runtime is required.
namespace mobius_native {
// Positions and neighbor searches use double. Edge vectors and model
// tensors use Real. GPUMD accumulates the final outputs in double.
#ifdef MOBIUS_FP32
using Real = float;
#else
using Real = double;
#endif
// A bare double literal promotes a single-precision expression to FP64, which
// on consumer hardware costs far more than the precision is worth. The model
// math therefore uses these typed constants instead of writing the literals.
constexpr Real kZero = 0.0, kOne = 1.0, kTwo = 2.0, kFour = 4.0, kHalf = 0.5;
constexpr Real kTiny = 1.0e-12;
__device__ __forceinline__ Real warp_sum(Real value) {
  for (int offset = 32 / 2; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

// One thread per channel. Only reduce when every warp is complete and
// contributes to a single destination, including on the last edge.
__device__ __forceinline__ void add_over_channels(Real* dst, Real value, int channels) {
  if (channels % 32 == 0) {
    value = warp_sum(value);
    if (threadIdx.x % 32 != 0) return;
  }
  atomicAdd(dst, value);
}

inline void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void launch_check() { cuda_check(cudaGetLastError()); }
inline int checked_work_size(size_t count) {
  // This correctness baseline uses 32-bit CUDA indexing. Leave room for
  // launch-grid rounding and reject oversized workloads before multiplication.
  if (count > size_t(std::numeric_limits<int>::max() - 255))
    throw std::runtime_error("Möbius workload exceeds the native 32-bit indexing limit");
  return static_cast<int>(count);
}

enum class Init { zero, uninitialized };

struct ScratchStats {
  size_t allocations = 0, reuses = 0, frees = 0;
  size_t live_bytes = 0, cached_bytes = 0, peak_live_bytes = 0;
  size_t peak_reserved_bytes = 0;
  size_t zero_calls = 0, zero_bytes = 0;
};

// A model owns its scratch allocations; tensor aliases return an allocation
// only when their last shared owner dies. All users enqueue work on CUDA's
// default stream, so an idle allocation can be reused without synchronizing.
// This is deliberately not a process-global or multi-stream allocator.
class ScratchPool {
  struct Block {
    void* pointer;
    size_t bytes, epoch;
    bool leased;
  };
  std::vector<Block> blocks_;
  ScratchStats stats_;
  size_t epoch_ = 0;

  void free_idle(bool all) noexcept {
    for (size_t i = 0; i < blocks_.size();) {
      const Block& block = blocks_[i];
      if (!block.leased && (all || block.epoch != epoch_)) {
        cudaFree(block.pointer);
        stats_.cached_bytes -= block.bytes;
        ++stats_.frees;
        blocks_.erase(blocks_.begin() + i);
      } else ++i;
    }
  }

public:
  ScratchPool() = default;
  ScratchPool(const ScratchPool&) = delete;
  ScratchPool& operator=(const ScratchPool&) = delete;
  ~ScratchPool() {
    for (const Block& block : blocks_) cudaFree(block.pointer);
  }
  void begin() { ++epoch_; }
  // Retain only the working set used by the latest computation. Changed
  // neighbor counts therefore cannot leave an unbounded history of sizes.
  void finish() noexcept {
    free_idle(false);
    static const bool report = [] {
      const char* value = std::getenv("RUNE_MOBIUS_SCRATCH_STATS");
      return value && value[0] == '1';
    }();
    if (report)
      std::fprintf(stderr, "Möbius scratch step %zu peak_live=%zu peak_reserved=%zu cached=%zu allocations=%zu frees=%zu\n",
                   epoch_, stats_.peak_live_bytes, stats_.peak_reserved_bytes,
                   stats_.cached_bytes, stats_.allocations, stats_.frees);
  }
  const ScratchStats& stats() const { return stats_; }
  void record_zero(size_t bytes) { ++stats_.zero_calls; stats_.zero_bytes += bytes; }

  void* acquire(size_t bytes) {
    if (!bytes) return nullptr;
    size_t best = blocks_.size();
    for (size_t i = 0; i < blocks_.size(); ++i) {
      const Block& block = blocks_[i];
      if (!block.leased && block.bytes >= bytes &&
          block.bytes - bytes <= bytes / 64 + 256 &&
          (best == blocks_.size() || block.bytes < blocks_[best].bytes)) best = i;
    }
    if (best != blocks_.size()) {
      Block& block = blocks_[best];
      block.leased = true; block.epoch = epoch_;
      stats_.cached_bytes -= block.bytes;
      stats_.live_bytes += block.bytes;
      if (stats_.live_bytes > stats_.peak_live_bytes) stats_.peak_live_bytes = stats_.live_bytes;
      ++stats_.reuses;
      return block.pointer;
    }
    void* pointer = nullptr;
    size_t capacity = bytes;
#ifdef MOBIUS_FP32
    // Edge counts fluctuate between MD steps. Leave half the pool's
    // 1/64 reuse margin for growth and half for shrinkage, so small
    // changes don't force a synchronizing cudaFree at the end of a step.
    if (bytes >= (1u << 20) && bytes <= std::numeric_limits<size_t>::max() - bytes / 128)
      capacity += bytes / 128;
#endif
    cudaError_t status = cudaMalloc(&pointer, capacity);
    if (status == cudaErrorMemoryAllocation) {
      // Cached buffers from other sizes must not cause an otherwise viable
      // workload to fail. Keep live aliases, release idle blocks, then retry.
      cudaGetLastError();
      free_idle(true);
      capacity = bytes;
      status = cudaMalloc(&pointer, capacity);
    }
    cuda_check(status);
    try { blocks_.push_back({pointer, capacity, epoch_, true}); }
    catch (...) { cudaFree(pointer); throw; }
    ++stats_.allocations;
    stats_.live_bytes += capacity;
    // Only a new allocation can increase the sum of leased and idle bytes.
    const size_t reserved = stats_.live_bytes + stats_.cached_bytes;
    if (reserved > stats_.peak_reserved_bytes) stats_.peak_reserved_bytes = reserved;
    if (stats_.live_bytes > stats_.peak_live_bytes) stats_.peak_live_bytes = stats_.live_bytes;
    return pointer;
  }
  void release(void* pointer) noexcept {
    if (!pointer) return;
    for (Block& block : blocks_) if (block.pointer == pointer) {
      block.leased = false;
      stats_.live_bytes -= block.bytes;
      stats_.cached_bytes += block.bytes;
      return;
    }
  }
};

inline std::shared_ptr<ScratchPool>& active_scratch_pool() {
  static thread_local std::shared_ptr<ScratchPool> pool;
  return pool;
}

class ScratchScope {
  std::shared_ptr<ScratchPool> pool_, previous_;
public:
  explicit ScratchScope(std::shared_ptr<ScratchPool> pool)
      : pool_(std::move(pool)), previous_(active_scratch_pool()) {
    if (pool_) pool_->begin();
    active_scratch_pool() = pool_;
  }
  ScratchScope(const ScratchScope&) = delete;
  ScratchScope& operator=(const ScratchScope&) = delete;
  ~ScratchScope() {
    if (pool_) pool_->finish();
    active_scratch_pool() = previous_;
  }
};

// Thrust's scan also needs transient storage. Use the same lifetime rules as
// tensors instead of letting its default allocator call cudaMalloc every step.
class ScratchAllocator {
  std::shared_ptr<ScratchPool> pool_;
public:
  using value_type = char;
  explicit ScratchAllocator(std::shared_ptr<ScratchPool> pool) : pool_(std::move(pool)) {}
  char* allocate(std::ptrdiff_t bytes) {
    if (bytes < 0) throw std::runtime_error("Negative scratch allocation");
    return static_cast<char*>(pool_->acquire(static_cast<size_t>(bytes)));
  }
  void deallocate(char* pointer, size_t) { pool_->release(pointer); }
};

template <class T> class Buffer {
  std::shared_ptr<T> storage_;
  size_t count_ = 0;
public:
  Buffer() = default;
  explicit Buffer(size_t n, Init init = Init::zero) { resize(n, init); }
  void resize(size_t n, Init init = Init::zero) {
    if (n == count_) return;
    if (n > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::runtime_error("Buffer allocation size overflow");
    storage_.reset(); count_ = 0;
    if (n) {
      const auto pool = active_scratch_pool();
      if (pool) {
        T* ptr = static_cast<T*>(pool->acquire(n * sizeof(T)));
        storage_ = std::shared_ptr<T>(ptr, [pool](T* p) { pool->release(p); });
      } else {
        T* ptr = nullptr;
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        storage_ = std::shared_ptr<T>(ptr, [](T* p) { cudaFree(p); });
      }
      if (init == Init::zero) {
        cuda_check(cudaMemset(storage_.get(), 0, n * sizeof(T)));
        if (pool) pool->record_zero(n * sizeof(T));
      }
    }
    count_ = n;
  }
  T* data() const { return storage_.get(); }
  size_t size() const { return count_; }
  void assign(const std::vector<T>& host) {
    resize(host.size(), Init::uninitialized);
    if (count_) cuda_check(cudaMemcpy(data(), host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
  }
};
struct Tensor {
  int rows = 0, cols = 0;
  Buffer<Real> values;
#ifdef MOBIUS_FP32
  // Optional packed layout for immutable projection or descriptor weights.
  Buffer<Real> transposed;
#endif
  Tensor() = default;
  Tensor(int r, int c, Init init = Init::zero) : rows(r), cols(c) {
    if (r < 0 || c < 0) throw std::runtime_error("Negative tensor dimension");
    values.resize(checked_work_size(static_cast<size_t>(r) * c), init);
  }
  Real* data() const { return values.data(); }
  size_t size() const { return values.size(); }
};
#ifdef MOBIUS_FP32
void prepare_projection(Tensor& weight);
#endif
// A power-of-two grid keeps the fractional knot coordinates exact in FP32.
// Titan needs this resolution for short Ti-O distances in rattled SrTiO3.
constexpr int gate_intervals = 4096;
struct DescriptorSpline {
  Tensor coefficients;
  Buffer<int> valid_intervals;
};
struct GateSpline {
  Tensor coefficients, probe_weight;
  int probe_channels = 0;
};
// Default capacity of one tiled Titan gate buffer.
constexpr int angular_tile=131072;
struct Model {
  Buffer<double2> zbl_constants;
  bool use_splines = false, tile_gates = false, stream_harmonics = true;
  int angular_tile_edges = angular_tile;
  bool stream_scalar = true, replay_radial = true;
  // Spline rows are indexed by ordered pairs in the active element set.
  std::vector<int> spline_types;
  Buffer<int> spline_slots, gate_limits;
  std::map<std::string,GateSpline> splines;
  DescriptorSpline radial_spline, angular_spline;
  std::vector<std::string> elements;
  std::map<std::string, int> ints;
  std::map<std::string, double> reals;
  std::map<std::string, Tensor> tensors;
  int i(const std::string& key) const { return ints.at(key); }
  double r(const std::string& key) const { return reals.at(key); }
  const Tensor& t(const std::string& key) const { return tensors.at(key); }
  bool passes_angular_states() const { return i("state_l_max") > 0 && i("message_layers") > 0; }
};
struct Edges {
#ifdef MOBIUS_FP32
  // For single-image messages, reverse[e] is the packed edge j -> i
  // corresponding to i -> j. Its row order also indexes incoming forces.
  Buffer<int> reverse;
  // Opt-in Earth walk borrows cached candidate rows for this call only.
  const int *candidate_rows=nullptr,*candidate_neighbors=nullptr;
  const double* positions=nullptr;
  Buffer<double> sorted_positions;
  double3 lengths{};
#endif
  // Non-owning map to GPUMD indices, valid through this compute call.
  const int* output_index = nullptr;
  int atoms = 0, count = 0;
  bool spline = false;
  Buffer<int> spline_pair; // Empty for one species, where every edge uses slot zero.
  // Edges are contiguous by center; offsets has atoms+1 entries.
  Buffer<int> center, neighbor, types, offsets;
  Tensor vectors; // [directed edges, 3], includes the actual periodic image shift
  Tensor message_cutoff, message_cutoff_derivative; // Shared by every message layer.
};

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias = Tensor(),
              const Tensor& residual = Tensor());
Tensor linear_backward(const Tensor& dy, const Tensor& weight);
Tensor linear_activate(const Tensor& x, const Tensor& weight, const Tensor& bias,
                       int kind, Tensor& preactivation);
Tensor activate_backward(const Tensor& x, const Tensor& dy, int kind);
Tensor norm(const Tensor& x, const Tensor& weight, Real eps);
Tensor norm_backward(const Tensor& x, const Tensor& dy, const Tensor& weight, Real eps);
Tensor add(const Tensor& a, const Tensor& b);
void add_inplace(Tensor& target, const Tensor& source);
Tensor concat(const std::vector<Tensor>& parts);
Tensor slice(const Tensor& x, int start, int width);
Tensor gather(const Tensor& x, const Buffer<int>& indices, int count);
Tensor scatter_sum(const Tensor& x, const Buffer<int>& indices, int rows);

struct LocalCache;
struct ReadoutCache;
Tensor local_forward(const Model&, const Edges&, const Tensor& q, std::shared_ptr<LocalCache>&);
Tensor local_backward(const Model&, const LocalCache&, const Tensor& dh);
Tensor readout_forward(const Model&, const Edges&, const Tensor& h, std::shared_ptr<ReadoutCache>&);
Tensor readout_backward(const Model&, const Edges&, const ReadoutCache&);

struct DescriptorCache;
struct DescriptorState {
  Tensor q, moments, harmonics;
  std::shared_ptr<DescriptorCache> cache;
};
// Derive coordinate-gradient polynomial tables once, without changing weights.
void prepare_descriptor_model(Model&);
DescriptorState descriptor_forward(const Model&, const Edges&);
void descriptor_backward(const Model&, const Edges&, const DescriptorState&,
                         const Tensor& dq, const Tensor& dmom, const Tensor& dY,
                         Tensor& edge_gradient);

#ifdef MOBIUS_FP32
DescriptorState earth_forward(const Model&,const Edges&,int* invalid);
void earth_backward(const Model&,const Edges&,const DescriptorState&,const Tensor& dq,
    const Tensor& energy,double* potential,double* force,double* virial,bool total);
// Both the descriptor and every angular message layer use this predicate.
inline bool streams_harmonics(const Model& model, const Edges& edges) {
  return model.tile_gates && model.stream_harmonics && edges.spline &&
         model.passes_angular_states() && model.i("state_l_max")==4 &&
         model.i("angular_channels")==32;
}
void generate_harmonics_tile(const Model&,const Edges&,int first,int rows,Tensor& harmonics);
void add_harmonics_tile_gradient(const Model&,const Edges&,int first,int rows,
    const Tensor& dharmonics,Tensor& edge_gradient);
constexpr int spline_samples = 4*gate_intervals+1;
// Validate exactly the interval used by the forward and reverse lookups.
__device__ inline int gate_interval(const Real* v, Real rc, Real& t) {
  Real r=sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
  Real u=fmaxf(0.f,(rc-r)*(Real(gate_intervals)/rc));
  int i=min(int(u),gate_intervals-1);
  t=fminf(1.f,u-i);
  return i;
}
// Rows run inward from the cutoff. The stored slopes are d/distance.
__device__ inline float gate_spline_value(float4 p,float t,float rc) {
  return p.x-(rc/gate_intervals)*t*(p.y+t*(p.z+t*p.w));
}
__device__ inline float gate_spline_slope(float4 p,float t) {
  return p.y+t*(2.f*p.z+t*3.f*p.w);
}
void fit_spline(Real cutoff, const Tensor& values, const Tensor& slopes,
                Tensor& table, int slot, int* invalid);
void prepare_descriptor_splines(Model&, const std::vector<int>& pairs);
// A tile contains 256 angular logits per edge, overwritten by their
// derivatives before reuse. When retained, group gates use global edge indices.
void angular_gate_tile(const GateSpline&,Real rc,const Edges&,int first,int rows,
    const Tensor& direction,const Tensor& harmonics,Tensor& group,Tensor& angular,
    bool reconstruct,bool local_harmonics=false);
void angular_gate_tile_backward(const GateSpline&,Real rc,const Edges&,int first,int rows,
    const Tensor& direction,const Tensor& harmonics,const Tensor& group,const Tensor& angular,
    Tensor& radial,Tensor& ddirection,Tensor& dharmonics,bool local_harmonics=false);
void prepare_gate_splines(Model&, const std::vector<int>& pairs);
// Stream eight spline gates for the tiled Titan scalar aggregation.
Tensor scalar_spline_aggregate(const Model&, const std::string&, const Edges&,
                               const Tensor& values);
void scalar_spline_aggregate_backward(const Model&, const std::string&, const Edges&,
                                      const Tensor& values, const Tensor& dsum,
                                      Tensor& dcutoff, Tensor& dvalues, Tensor& radial);
#endif
struct EdgeGeometry {
  Tensor features, cutoff, unit, basis_derivative, cutoff_derivative;
};
EdgeGeometry edge_geometry(const Model&, const std::string& prefix, const Edges&);
void edge_geometry_backward(const Edges&, const EdgeGeometry&, const Tensor& d_features,
                            const Tensor& d_cutoff, const Tensor& d_unit, Tensor& d_vectors);
Tensor scalar_aggregate(const Edges&, const Tensor& gate_logits, const Tensor& cutoff,
                        const Tensor& atom_values);
void scalar_aggregate_backward(const Edges&, Tensor& logits, const Tensor& cutoff,
                              const Tensor& values, const Tensor& d_sum,
                              Tensor& d_cutoff, Tensor& d_values);
// Aggregation backward consumes group and angular gates, replacing them
// with their derivatives for edge_gates_backward. Each cache is single-use.
// The hidden activations and their adjoints are scratch tiles.
struct EdgeGates {
  Tensor pre, group, angular;
};
EdgeGates edge_gates(const Model&, const std::string&, const Edges&, const Tensor& features,
                     const Tensor& direction = {}, const Tensor& harmonics = {});
Tensor edge_gates_backward(const Model&, const std::string&, const Edges&, const EdgeGates&,
    const Tensor& direction = {},
    const Tensor& harmonics = {}, Tensor* ddirection = nullptr, Tensor* dharmonics = nullptr);

// Probe columns follow the hidden channels within each direction gate input row.
void write_probes(const Edges&, int first, int rows, int channels, int order,
    const Tensor& direction, const Tensor& harmonics, Real* probes, int stride,
    bool local_harmonics=false);
void backward_probes(const Edges&, int first, int rows, int channels, int order,
    const Tensor& direction, const Tensor& harmonics, const Real* probes, int stride,
    Tensor& ddirection, Tensor& dharmonics,bool local_harmonics=false);

struct MessageCache;
Tensor message_forward(const Model&, const std::string& prefix, const Edges&,
                       const Tensor& hidden, std::shared_ptr<MessageCache>&);
Tensor message_backward(const Model&, const std::string& prefix, const Edges&,
                        MessageCache&, const Tensor& dh, Tensor& edge_gradient);
struct EquivariantCache;
Tensor direction_forward(const Model&, const Tensor& moments);
Tensor direction_backward(const Model&, const Tensor& d_direction);
struct LocalEquivariantCache;
Tensor local_equivariant_forward(const Model&, const Tensor& hidden, const Tensor& moments,
                                 std::shared_ptr<LocalEquivariantCache>&, Tensor* direction = nullptr);
// Return the raw angular-moment gradient. The residual hidden gradient is dh.
Tensor local_equivariant_backward(const Model&, const LocalEquivariantCache&, const Tensor& dh,
                                  const Tensor* downstream_direction = nullptr);
void equivariant_forward(const Model&, const std::string& prefix, const Edges&,
                         const Tensor& h, const Tensor& direction, const Tensor& harmonics, const Tensor& moments,
                         Tensor& new_h, Tensor& new_direction, std::shared_ptr<EquivariantCache>&, bool recompute);
void equivariant_backward(const Model&, const std::string& prefix, const Edges&,
                          EquivariantCache&, const Tensor& dh, Tensor& d_direction,
                          Tensor& previous_dh,
                          Tensor& d_harmonics, Tensor& edge_gradient, Tensor& probe_gradient);

// Force and total virial are energy derivatives. The atomic partition returned
// here is not a validated heat-current/HNEMD partition for multi-hop models.
void prepare_zbl(Model&);
void add_zbl(const Model&, const Edges&, Tensor& atomic_energy, Tensor& edge_gradient);
void accumulate_outputs(const Edges&, const Tensor& energy, const Tensor& edge_gradient,
                        double* gpumd_energy, double* gpumd_force, double* gpumd_virial,
                        bool total_virial=false);
} // namespace mobius_native
