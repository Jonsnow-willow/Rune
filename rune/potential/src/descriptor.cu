// Descriptor values and their analytical coordinate derivatives.
// Sparse polynomials are exported from the Python descriptor, keeping the
// NEP-style raw moment metric separate from the normalized direction states.
#include "kernels.cuh"
#include <cmath>
#include <algorithm>
#include <type_traits>
#include <cstdlib>

namespace mobius_native {

struct DescriptorCache {
  Tensor angular_radial, radial_derivative, angular_derivative;
};

namespace {
constexpr int threads = 128;
constexpr Real pi = 3.1415926535897932384626433832795;

__device__ Real power(Real x, int exponent) {
  Real value = kOne;
  // The published basis has degree at most four. Higher orders keep the tail.
  #pragma unroll
  for (int k=0;k<4;++k) if (k<exponent) value*=x;
  for (int k=4;k<exponent;++k) value*=x;
  return value;
}

__device__ void angular_component(
    int component, const Real* terms, const Real* offsets,
    const Real* unit, Real& value, Real* derivative) {
  value = kZero;
  derivative[0] = derivative[1] = derivative[2] = kZero;
  for (int t = int(offsets[component]); t < int(offsets[component + 1]); ++t) {
    const Real* term = terms + t * 5;
    int exponents[3] = {int(term[2]), int(term[3]), int(term[4])};
    Real monomial = term[1];
    for (int axis = 0; axis < 3; ++axis) monomial *= power(unit[axis], exponents[axis]);
    value += monomial;
    for (int axis = 0; axis < 3; ++axis) {
      if (!exponents[axis]) continue;
      Real gradient = term[1] * exponents[axis];
      for (int other = 0; other < 3; ++other)
        gradient *= power(unit[other], exponents[other] - int(other == axis));
      derivative[axis] += gradient;
    }
  }
}

#ifdef MOBIUS_FP32
#include "earth_descriptor.cuh"
#endif

template<typename Consume>
__device__ __forceinline__ void radial_basis(Real distance, Real cutoff, int count, Consume consume) {
  const Real shift = distance / cutoff - kOne;
  const Real x = kTwo * shift * shift - kOne;
  const Real dx = kFour * shift / cutoff;
  const Real fc = kHalf * cos(pi * distance / cutoff) + kHalf;
  const Real dfc = -kHalf * pi / cutoff * sin(pi * distance / cutoff);
  Real previous = kOne, current = x;
  Real dprevious = kZero, dcurrent = dx;
  for (int k = 0; k < count; ++k) {
    Real polynomial, dpolynomial;
    if (k == 0) { polynomial = kOne; dpolynomial = kZero; }
    else if (k == 1) { polynomial = current; dpolynomial = dcurrent; }
    else {
      polynomial = kTwo * x * current - previous;
      dpolynomial = kTwo * dx * current + kTwo * x * dcurrent - dprevious;
      previous = current; current = polynomial;
      dprevious = dcurrent; dcurrent = dpolynomial;
    }
    consume(k, polynomial+kOne, fc, dpolynomial*fc+(polynomial+kOne)*dfc);
  }
}

__device__ __forceinline__ void radial_channel(
    Real distance, Real cutoff, const Real* coefficients, int count,
    Real& value, Real& derivative) {
  value = derivative = kZero;
  if (distance >= cutoff) return;
  radial_basis(distance, cutoff, count, [&](int k, Real p, Real fc, Real slope) {
    value += coefficients[k]*kHalf*p*fc;
    derivative += coefficients[k]*kHalf*slope;
  });
}

// A warp evaluates one polynomial on 32 rows. The padded tile transposes
// between warp-uniform polynomial order and contiguous global memory.
constexpr int tile_rows = 32, tile_threads = 256;
constexpr int tile_cols = 4 * (4 + 2);  // l_max = 4
constexpr int tile_stride = tile_cols + 1;
template<bool tiled>
__global__ void basis_kernel(
    int edge_count, int components, const Real* vectors,
    const Real* terms, const Real* offsets, Real* basis) {
  __shared__ Real tile[tiled ? tile_rows : 1][tile_stride];
  int first = blockIdx.x * tile_rows;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int lane = threadIdx.x % tile_rows;
  if (tiled) components = tile_cols;
  int edge = tiled ? first + lane : index / components;
  if (edge < edge_count) {
    const Real* vector = vectors + 3 * edge;
    Real inverse = kOne / fmax(sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]), kTiny);
    Real unit[3] = {vector[0] * inverse, vector[1] * inverse, vector[2] * inverse};
    int start = tiled ? threadIdx.x / tile_rows : index % components;
    int step = tiled ? blockDim.x / tile_rows : components;
    for (int component = start; component < components; component += step) {
      Real value, derivative[3];
      angular_component(component, terms, offsets, unit, value, derivative);
      if (tiled) tile[lane][component] = value;
      else basis[index] = value;
    }
  }
  if (tiled) {
    __syncthreads();
    for (int k=threadIdx.x; k<tile_rows*tile_cols; k+=blockDim.x)
      if (first+k/tile_cols < edge_count) basis[first*tile_cols+k]=tile[k/tile_cols][k%tile_cols];
  }
}

#ifdef MOBIUS_FP32
// For a fixed species pair the entire learned Chebyshev sum, including
// the descriptor cutoff, is a function of distance alone.
__global__ void sample_descriptor(int channels, int count, Real cutoff,
    const Real* coefficients, Real* values, Real* slopes) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= spline_samples * channels) return;
  Real r = cutoff * (kOne - Real(i / channels) / (spline_samples - 1));
  radial_channel(r, cutoff, coefficients + (i % channels) * count, count, values[i], slopes[i]);
}
#endif

#ifdef MOBIUS_FP32
// Pack [pair, channel, term] as [pair, term, channel] once at load time.
// Fold in the same factor of 1/2 used by radial_channel.
template<int channels,int terms>
__global__ void pack_radial(int size, const Real* source, Real* packed) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=size) return;
  int pair=k/(channels*terms), channel=k%channels, term=k/channels%terms;
  packed[k]=source[(pair*channels+channel)*terms+term]*kHalf;
}

// One thread builds the basis and its derivative for one edge. Then
// adjacent threads contract adjacent channels using the shared basis.
template<int channels,int terms>
__global__ void direct_radial(int edges,int types_count,int qdim,Real cutoff,
    const int* center,const int* neighbor,const int* types,const Real* vectors,
    const Real* coefficients,Real* q,Real* radial,Real* derivatives) {
  constexpr int rows=threads;
  __shared__ Real values[terms][rows], slopes[terms][rows];
  __shared__ int pairs[rows];
  __shared__ Real cutoffs[rows];
  int lane=threadIdx.x, first=blockIdx.x*rows, edge=first+lane;
  if (edge<edges) {
    const Real* v=vectors+3*edge;
    Real distance=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    pairs[lane]=-1;
    if (distance<cutoff) {
      pairs[lane]=types[center[edge]]*types_count+types[neighbor[edge]];
      radial_basis(distance,cutoff,terms,[&](int k, Real p, Real fc, Real slope) {
        values[k][lane]=p;
        cutoffs[lane]=fc;
        slopes[k][lane]=slope;
      });
    }
  }
  __syncthreads();
  #pragma unroll 1
  for (int j=lane;j<rows*channels;j+=rows) {
    int r=j/channels,c=j%channels;
    if (first+r>=edges) break;
    Real value=0,deriv=0;
    if (pairs[r]>=0) {
      const Real* coeff=coefficients+pairs[r]*channels*terms+c;
      #pragma unroll
      for (int k=0;k<terms;++k) {
        Real w=coeff[k*channels];
        value+=w*values[k][r]*cutoffs[r];
        deriv+=w*slopes[k][r];
      }
    }
    int index=first*channels+j;
    derivatives[index]=deriv;
    if (radial) radial[index]=value;
    if (q) atomicAdd(q+center[first+r]*qdim+c,value);
  }
}
#endif

template<int width, int terms>
__global__ void radial_kernel(
    int edge_count, int channels, int basis_count, int type_count, int qdim,
    Real cutoff, const int* center, const int* neighbor, const int* types,
    const Real* vectors, const Real* coefficients, Real* q,
    Real* radial, Real* radial_derivative, const Real* table,
    const int* valid_intervals, const int* spline_pair) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (width) {
    channels = width;
    basis_count = terms;
  }
  if (index >= edge_count * channels) return;
  int edge = index / channels, channel = index % channels;
  const Real* vector = vectors + 3 * edge;
  Real distance = sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
  Real value, derivative;
#ifdef MOBIUS_FP32
  Real u = fmaxf(0.f, (cutoff - distance) * (Real(gate_intervals) / cutoff));
  int interval = min(int(u), gate_intervals - 1);
  const int slot = spline_pair ? spline_pair[edge] : 0;
  if (valid_intervals && interval < valid_intervals[slot]) {
    int row = slot * gate_intervals + interval;
    float4 p = reinterpret_cast<const float4*>(table)[row * channels + channel];
    Real t = fminf(1.f, u - interval);
    value = p.x - (cutoff / gate_intervals) * t * (p.y + t * (p.z + t * p.w));
    derivative = p.y + t * (2.f * p.z + t * 3.f * p.w);
  } else
#endif
  {
    int pair = types[center[edge]] * type_count + types[neighbor[edge]];
    radial_channel(distance, cutoff, coefficients + (pair * channels + channel) * basis_count,
                   basis_count, value, derivative);
  }
  if (radial_derivative) radial_derivative[index] = derivative;
  if (radial) radial[index] = value;
  if (q) atomicAdd(q + center[edge] * qdim + channel, value);
}

__global__ void moments_kernel(
    int atoms, int channels, int components, const int* edge_offsets,
    const Real* radial, const Real* basis, Real* moments) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= atoms * channels * components) return;
  int atom = index / (channels * components);
  int channel = (index / components) % channels, component = index % components;
  // Edges are contiguous by center. Accumulate each raw moment in a register,
  // rather than issuing a contended global atomic for every neighbor. Adjacent
  // component threads read adjacent basis values and write adjacent moments.
  Real value = kZero;
  for (int edge = edge_offsets[atom]; edge < edge_offsets[atom + 1]; ++edge)
    value += radial[edge * channels + channel] * basis[edge * components + component];
  moments[index] = value;
}

#ifdef MOBIUS_FP32
// One block per center. Each warp evaluates one component for 32 edges,
// then each output thread contracts its channel with that basis in order.
// A padded shared stride avoids bank conflicts during the contraction.
template<bool harmonics,bool earth=false>
__global__ void local_moments(const int* offsets, const Real* vectors,
    const Real* terms, const Real* starts, const Real* radial, Real* moments,
    int eq_components, const Real* scale, Real* output) {
  constexpr int channels=9, components=24, width=32;
  __shared__ Real basis[components][width+1];
  __shared__ Real weights[channels][width+1];
  int i=blockIdx.x, tid=threadIdx.x, lane=tid%32;
  int channel=tid/components, component=tid%components;
  Real sum=0;
  for (int first=offsets[i]; first<offsets[i+1]; first+=width) {
    int count=min(width,offsets[i+1]-first);
    if (lane<count) {
      const Real* v=vectors+3*(first+lane);
      Real inverse=kOne/fmax(sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]),kTiny);
      Real unit[3]={v[0]*inverse,v[1]*inverse,v[2]*inverse};
      for (int c=tid/32;c<components;c+=blockDim.x/32) {
        Real value, derivative[3];
        if constexpr (earth) earth_angular_component<false>(c,unit,value,derivative);
        else angular_component(c,terms,starts,unit,value,derivative);
        basis[c][lane]=value;
      }
    }
    for (int k=tid;k<count*channels;k+=blockDim.x)
      weights[k%channels][k/channels]=radial[first*channels+k];
    __syncthreads();
    if (harmonics) {
      for (int k=tid;k<count*eq_components;k+=blockDim.x)
        output[first*eq_components+k]=basis[k%eq_components][k/eq_components]*scale[k%eq_components];
    }
    if (tid<channels*components) {
      #pragma unroll 8
      for (int k=0;k<count;++k) sum+=weights[channel][k]*basis[component][k];
    }
    __syncthreads();
  }
  if (tid<channels*components) moments[i*channels*components+tid]=sum;
}
#endif

// A warp evaluates a single invariant across 32 atom/channel rows.
// The padded tile keeps the polynomial indices uniform within each warp.
template<bool tiled,bool earth=false>
__global__ void invariant_kernel(
    int atoms, int channels, int components, int outputs, int radial_channels,
    int qdim, const Real* terms, const Real* offsets,
    const Real* moments, Real* q) {
  __shared__ Real tile[tile_rows][tile_stride];
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int first=blockIdx.x*tile_rows, lane=threadIdx.x%tile_rows;
  if (tiled) {
    for (int k=threadIdx.x;k<tile_rows*tile_cols;k+=blockDim.x)
      if (first+k/tile_cols<atoms*channels)
        tile[k/tile_cols][k%tile_cols]=moments[first*tile_cols+k];
    __syncthreads();
  }
  int i=tiled ? first+lane : (index/(channels*outputs))*channels+index%channels;
  if (i>=atoms*channels) return;
  int atom=i/channels, channel=i%channels;
  int output=tiled ? threadIdx.x/tile_rows : (index/channels)%outputs;
  const Real* row=tiled ? tile[lane] : moments+i*components;
  Real value = kZero;
#ifdef MOBIUS_FP32
  if constexpr (earth) value=earth_invariant(output,row);
  else
#endif
  for (int t = int(offsets[output]); t < int(offsets[output + 1]); ++t) {
    const Real* term = terms + 7 * t;
    Real monomial = term[1];
    #pragma unroll
    for (int k=0;k<4;++k)
      if (k<int(term[2])) monomial *= row[int(term[3+k])];
    value += monomial;
  }
  q[atom * qdim + radial_channels + output * channels + channel] = value;
}

__global__ void harmonics_kernel(
    int edges, int components, int eq_components, const Real* basis,
    const Real* scale, Real* harmonics) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= edges * eq_components) return;
  int edge = index / eq_components, component = index % eq_components;
  harmonics[index] = basis[edge * components + component] * scale[component];
}

#ifdef MOBIUS_FP32
// One warp per edge. Only the first 24 lanes evaluate basis components.
// The backward pass contracts one completed layer's harmonic adjoints
// immediately, using the same normalized-vector Jacobian as the descriptor.
template<bool backward>
__global__ void harmonic_tile_kernel(int rows,const Real* vectors,const Real* terms,
    const Real* offsets,const Real* scale,Real* harmonics,const Real* dharmonics,
    Real* edge_gradient) {
  constexpr int components=24;
  const int edge=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  const int component=threadIdx.x%32;
  if (edge>=rows) return;
  const Real* v=vectors+3*edge;
  Real inverse=kOne/fmax(sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]),kTiny);
  Real unit[3]={v[0]*inverse,v[1]*inverse,v[2]*inverse};
  Real value, derivative[3]={};
  if (component<components) {
    angular_component(component,terms,offsets,unit,value,derivative);
    const int index=edge*components+component;
    if (!backward) harmonics[index]=value*scale[component];
    else {
      const Real weight=dharmonics[index]*scale[component];
      for (int axis=0;axis<3;++axis) derivative[axis]*=weight;
    }
  }
  if (backward) {
    for (int axis=0;axis<3;++axis) derivative[axis]=warp_sum(derivative[axis]);
    if (!component) {
      Real projection=unit[0]*derivative[0]+unit[1]*derivative[1]+unit[2]*derivative[2];
      for (int axis=0;axis<3;++axis)
        edge_gradient[3*edge+axis]+=inverse*(derivative[axis]-projection*unit[axis]);
    }
  }
}
#endif

__device__ Real moment_gradient(int component, int channels, const Real* row,
    const Real* terms, const Real* offsets, const Real* dq, Real value) {
  for (int t = int(offsets[component]); t < int(offsets[component + 1]); ++t) {
    const Real* term = terms + 6 * t;
    int output = int(term[0]), degree = int(term[2]);
    Real product = term[1] * dq[output * channels];
    #pragma unroll
    for (int k=0;k<3;++k)
      if (k<degree) product *= row[int(term[3+k])];
    value += product;
  }
  return value;
}

template<bool tiled,bool earth=false>
__global__ void moment_gradient_kernel(
    int atoms, int channels, int components, int radial_channels, int qdim,
    const Real* terms, const Real* offsets, const Real* moments,
    const Real* dq, const Real* direct, Real* gradient) {
  if (!tiled) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= atoms * channels * components) return;
    int i=index/components;
    gradient[index]=moment_gradient(index%components,channels,moments+i*components,
        terms,offsets,dq+(i/channels)*qdim+radial_channels+i%channels,direct ? direct[index] : kZero);
    return;
  }
  __shared__ Real tile[tile_rows][tile_stride];
  __shared__ Real result[tile_rows][tile_stride];
  int first=blockIdx.x*tile_rows;
  for (int k=threadIdx.x;k<tile_rows*tile_cols;k+=blockDim.x)
    if (first+k/tile_cols < atoms*channels) tile[k/tile_cols][k%tile_cols]=moments[first*tile_cols+k];
  __syncthreads();
  int lane=threadIdx.x%tile_rows, i=first+lane;
  if (i<atoms*channels) {
    const Real* grad=dq+(i/channels)*qdim+radial_channels+i%channels;
    for (int c=threadIdx.x/tile_rows;c<tile_cols;c+=blockDim.x/tile_rows) {
#ifdef MOBIUS_FP32
      if constexpr (earth) {
        Real value=earth_moment_gradient(c,tile[lane],grad);
        result[lane][c]=direct ? value+direct[i*tile_cols+c] : value;
      }
      else
#endif
      result[lane][c]=moment_gradient(c,channels,tile[lane],terms,offsets,grad,
                                     direct ? direct[i*tile_cols+c] : kZero);
    }
  }
  __syncthreads();
  for (int k=threadIdx.x;k<tile_rows*tile_cols;k+=blockDim.x)
    if (first+k/tile_cols < atoms*channels) gradient[first*tile_cols+k]=result[k/tile_cols][k%tile_cols];
}

template<int fixed_channels>
__global__ void geometry_gradient_kernel(
    int edges, int radial_channels, int angular_channels, int components,
    int eq_components, int qdim, const int* center, const Real* vectors,
    const Real* radial_derivative, const Real* angular_radial,
    const Real* angular_derivative, const Real* moment_gradient,
    const Real* dq, const Real* dY, const Real* scale,
    const Real* terms, const Real* offsets, Real* edge_gradient) {
  int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edges) return;
  if (fixed_channels) angular_channels = fixed_channels;
  int atom = center[edge];
  const Real* vector = vectors + 3 * edge;
  Real inverse = kOne / fmax(sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]), kTiny);
  Real unit[3] = {vector[0] * inverse, vector[1] * inverse, vector[2] * inverse};
  Real radial_gradient = kZero, unit_gradient[3] = {kZero, kZero, kZero};
  for (int channel = 0; channel < radial_channels; ++channel)
    radial_gradient += dq[atom * qdim + channel] * radial_derivative[edge * radial_channels + channel];
  for (int component = 0; component < components; ++component) {
    Real value, derivative[3];
    angular_component(component, terms, offsets, unit, value, derivative);
    Real angular_weight = kZero, radial_weight = kZero;
    for (int channel = 0; channel < angular_channels; ++channel) {
      Real weight = moment_gradient[(atom * angular_channels + channel) * components + component];
      angular_weight += weight * angular_radial[edge * angular_channels + channel];
      radial_weight += weight * angular_derivative[edge * angular_channels + channel];
    }
    radial_gradient += radial_weight * value;
    if (dY && component < eq_components)
      angular_weight += dY[edge * eq_components + component] * scale[component];
    for (int axis = 0; axis < 3; ++axis) unit_gradient[axis] += angular_weight * derivative[axis];
  }
  Real projection = unit[0] * unit_gradient[0] + unit[1] * unit_gradient[1] + unit[2] * unit_gradient[2];
  for (int axis = 0; axis < 3; ++axis)
    edge_gradient[3 * edge + axis] += radial_gradient * unit[axis] + inverse * (unit_gradient[axis] - projection * unit[axis]);
}

#ifdef MOBIUS_FP32
// The moment adjoint is shared by all edges of a center. This kernel loads
// it once per block and keeps each edge's 9 radial values and slopes in registers.
template<bool angular_state>
__global__ void earth_geometry_gradient(const int* offsets,const Real* vectors,
    const Real* radial_derivative,const Real* angular_radial,const Real* angular_derivative,
    const Real* moment_gradient,const Real* dq,Real* edge_gradient,
    const Real* dY,const Real* scale) {
  __shared__ Real weights[9*24], dq_radial[13];
  const int atom=blockIdx.x;
  for (int i=threadIdx.x;i<9*24;i+=blockDim.x)
    weights[i]=moment_gradient[size_t(atom)*9*24+i];
  if (threadIdx.x<13) dq_radial[threadIdx.x]=dq[size_t(atom)*103+threadIdx.x];
  __syncthreads();
  for (int edge=offsets[atom]+threadIdx.x;edge<offsets[atom+1];edge+=blockDim.x) {
    const Real* v=vectors+size_t(edge)*3;
    Real inverse=kOne/fmax(sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]),kTiny);
    Real unit[3]={v[0]*inverse,v[1]*inverse,v[2]*inverse};
    Real radial_gradient=0.f, angular_gradient[3]={}, radial[9], slopes[9];
    #pragma unroll
    for (int channel=0;channel<13;++channel)
      radial_gradient+=dq_radial[channel]*radial_derivative[size_t(edge)*13+channel];
    #pragma unroll
    for (int channel=0;channel<9;++channel) {
      radial[channel]=angular_radial[size_t(edge)*9+channel];
      slopes[channel]=angular_derivative[size_t(edge)*9+channel];
    }
    // Every active lane is on the same component. Keeping this loop
    // rolled avoids retaining hundreds of polynomial temporaries.
    #pragma unroll 1
    for (int component=0;component<24;++component) {
      Real value, derivative[3];
      earth_angular_component<true>(component,unit,value,derivative);
      Real angular_weight=0.f, radial_weight=0.f;
      #pragma unroll
      for (int channel=0;channel<9;++channel) {
        Real weight=weights[channel*24+component];
        angular_weight+=weight*radial[channel];
        radial_weight+=weight*slopes[channel];
      }
      radial_gradient+=radial_weight*value;
      if constexpr (angular_state)
        angular_weight+=dY[size_t(edge)*24+component]*scale[component];
      #pragma unroll
      for (int axis=0;axis<3;++axis) angular_gradient[axis]+=angular_weight*derivative[axis];
    }
    Real projection=unit[0]*angular_gradient[0]+unit[1]*angular_gradient[1]+unit[2]*angular_gradient[2];
    #pragma unroll
    for (int axis=0;axis<3;++axis)
      edge_gradient[size_t(edge)*3+axis]+=radial_gradient*unit[axis]+
          inverse*(angular_gradient[axis]-projection*unit[axis]);
  }
}
#endif

#ifdef MOBIUS_FP32
#include "earth_walk.cuh"
EarthWalk earth_walk(const Model& m,const Edges& e) {
  const bool zbl=m.i("zbl_enabled");
  return {e.atoms,m.i("n_types"),e.candidate_rows,e.candidate_neighbors,e.types.data(),
          e.output_index,e.positions,e.lengths,float(m.r("rcut_radial")),float(m.r("rcut_angular")),
          m.t("descriptor.radial.c_table").transposed.data(),
          m.t("descriptor.angular.c_table").transposed.data(),
          zbl ? m.zbl_constants.data() : nullptr,
          zbl ? m.t("zbl.universal_coefficients").data() : nullptr,
          m.r("zbl_rc_inner"),m.r("zbl_rc_outer")};
}
#endif
int blocks(int count) { return (count + threads - 1) / threads; }
}  // namespace

#ifdef MOBIUS_FP32
DescriptorState earth_forward(const Model& m,const Edges& e,int* invalid) {
  DescriptorState s;
  s.q=Tensor(e.atoms,103);
  s.moments=Tensor(e.atoms,216,Init::uninitialized);
  walk_forward<<<e.atoms,128>>>(earth_walk(m,e),s.q.data(),s.moments.data(),invalid,
      m.i("max_neighbors_radial"),m.i("max_neighbors_angular"));
  invariant_kernel<true,true><<<(e.atoms*9+tile_rows-1)/tile_rows,tile_rows*10>>>(
      e.atoms,9,24,10,13,103,nullptr,nullptr,s.moments.data(),s.q.data());
  launch_check();
  return s;
}

void earth_backward(const Model& m,const Edges& e,const DescriptorState& s,const Tensor& dq,
    const Tensor& energy,double* potential,double* force,double* virial,bool total) {
  Tensor gradient(e.atoms,216,Init::uninitialized);
  moment_gradient_kernel<true,true><<<(e.atoms*9+tile_rows-1)/tile_rows,tile_threads>>>(
      e.atoms,9,24,13,103,nullptr,nullptr,s.moments.data(),dq.data(),nullptr,gradient.data());
  auto launch=[&](auto mode) {
    walk_backward<decltype(mode)::value><<<(e.atoms+3)/4,128>>>(earth_walk(m,e),dq.data(),
        gradient.data(),energy.data(),potential,force,virial);
  };
  if(total) launch(std::true_type{});
  else launch(std::false_type{});
  launch_check();
}

void prepare_descriptor_splines(Model& m, const std::vector<int>& pairs) {
  auto build = [&](const std::string& name) {
    int channels = m.i("n_desc_" + name), count = m.i("k_max_" + name);
    Real cutoff = m.r("rcut_" + name);
    const auto& weights = m.t("descriptor." + name + ".c_table");
    Tensor values(spline_samples, channels, Init::uninitialized);
    Tensor slopes(spline_samples, channels, Init::uninitialized);
    DescriptorSpline spline;
    spline.coefficients = Tensor(pairs.size() * gate_intervals, 4 * channels, Init::uninitialized);
    spline.valid_intervals.assign(std::vector<int>(pairs.size(), gate_intervals));
    for (size_t slot = 0; slot < pairs.size(); ++slot) {
      sample_descriptor<<<blocks(values.size()), threads>>>(channels, count, cutoff,
          weights.data() + pairs[slot] * channels * count, values.data(), slopes.data());
      launch_check();
      fit_spline(cutoff, values, slopes, spline.coefficients, slot, spline.valid_intervals.data());
    }
    return spline;
  };
  m.radial_spline = build("radial");
  m.angular_spline = build("angular");
}
#endif

void prepare_descriptor_model(Model& model) {
#ifdef MOBIUS_FP32
  if (model.i("n_desc_radial")==13 && model.i("n_desc_angular")==9 &&
      model.i("k_max_radial")==17 && model.i("k_max_angular")==13) {
    auto& radial=model.tensors.at("descriptor.radial.c_table");
    auto& angular=model.tensors.at("descriptor.angular.c_table");
    radial.transposed.resize(radial.size(),Init::uninitialized);
    angular.transposed.resize(angular.size(),Init::uninitialized);
    pack_radial<13,17><<<blocks(radial.size()),threads>>>(
        radial.size(),radial.data(),radial.transposed.data());
    pack_radial<9,13><<<blocks(angular.size()),threads>>>(
        angular.size(),angular.data(),angular.transposed.data());
    launch_check();
  }
#endif
  // Differentiate the exported invariant polynomials once at model loading.
  // The original tables and all learned weights stay unchanged. Grouping by
  // destination component preserves each component's original term order.
  // Validate the row partitions before any kernel uses them as indices.
  auto validated_terms = [&](const std::string& name) {
    const Tensor& offsets=model.t("desc."+name+"_offsets");
    const Tensor& terms=model.t("desc."+name+"_terms");
    std::vector<Real> starts(offsets.size()), rows(terms.size());
    cuda_check(cudaMemcpy(starts.data(),offsets.data(),offsets.size()*sizeof(Real),cudaMemcpyDeviceToHost));
    if (!rows.empty())
      cuda_check(cudaMemcpy(rows.data(),terms.data(),terms.size()*sizeof(Real),cudaMemcpyDeviceToHost));
    if (starts.front()!=0 || double(starts.back())!=terms.rows)
      throw std::runtime_error("Invalid descriptor polynomial offsets");
    for (size_t i=1;i<starts.size();++i) {
      const double end=starts[i];
      if (!std::isfinite(end) || end<starts[i-1] || end>terms.rows || end!=std::floor(end))
        throw std::runtime_error("Invalid descriptor polynomial offsets");
      for (int t=int(starts[i-1]);t<int(end);++t)
        if (rows[t*terms.cols]!=Real(i-1))
          throw std::runtime_error("Invalid descriptor polynomial offsets");
    }
    return rows;
  };
  validated_terms("basis");
  const Tensor& original = model.t("desc.invariant_terms");
  int order = model.i("l_max"), outputs = model.i("num_L");
  if (original.cols != 7 || order < 1 || order > 8 || outputs < 1)
    throw std::runtime_error("Invalid descriptor invariant table dimensions");
  int components = order * (order + 2);
  const auto host = validated_terms("invariant");
  auto index = [](Real value, int lower, int upper) {
    if (!std::isfinite(value) || value < lower || value >= upper || value != std::floor(value))
      throw std::runtime_error("Invalid descriptor invariant polynomial index");
    return static_cast<int>(value);
  };
  std::vector<std::vector<Real>> grouped(components);
  for (int t = 0; t < original.rows; ++t) {
    const Real* term = host.data() + 7 * t;
    int output = index(term[0], 0, outputs), degree = index(term[2], 1, 5);
    if (!std::isfinite(term[1]))
      throw std::runtime_error("Invalid descriptor invariant polynomial coefficient");
    int factors[4] = {};
    for (int k = 0; k < degree; ++k) factors[k] = index(term[3 + k], 0, components);
    for (int k = 0; k < degree; ++k) {
      // Repeated factors intentionally remain separate derivative terms. This
      // retains the original arithmetic order instead of combining powers.
      Real derivative[6] = {Real(output), term[1], Real(degree - 1), kZero, kZero, kZero};
      int next = 3;
      for (int other = 0; other < degree; ++other)
        if (other != k) derivative[next++] = Real(factors[other]);
      auto& destination = grouped[factors[k]];
      destination.insert(destination.end(), derivative, derivative + 6);
    }
  }
  std::vector<Real> terms, offsets(components + 1, kZero);
  for (int component = 0; component < components; ++component) {
    terms.insert(terms.end(), grouped[component].begin(), grouped[component].end());
    offsets[component + 1] = Real(terms.size() / 6);
  }
  int term_count = checked_work_size(terms.size()) / 6;
  Tensor derivative_terms(term_count, 6, Init::uninitialized);
  Tensor derivative_offsets(1, components + 1, Init::uninitialized);
  derivative_terms.values.assign(terms);
  derivative_offsets.values.assign(offsets);
  model.tensors["desc.invariant_derivative_terms"] = std::move(derivative_terms);
  model.tensors["desc.invariant_derivative_offsets"] = std::move(derivative_offsets);
#ifdef MOBIUS_FP32
  // The marker is derived from the model tables rather than trusted as an
  // exported parameter. Custom basis/invariants keep the generic kernels.
  model.tensors.erase("desc.earth_native_specialized");
  const char* option=std::getenv(model.i("message_layers") ?
      "RUNE_MOBIUS_MESSAGE_DESCRIPTOR" : "RUNE_MOBIUS_EARTH_DESCRIPTOR");
  if ((!option || std::string(option)!="0") &&
      (model.i("state_l_max")==0 || (model.passes_angular_states() && model.i("state_l_max")==4)) &&
      order==4 && outputs==10 &&
      model.i("n_desc_radial")==13 && model.i("n_desc_angular")==9 &&
      model.i("input_dim")==103 && earth_polynomials_match(model))
    model.tensors.emplace("desc.earth_native_specialized",Tensor{});
#endif
}

#ifdef MOBIUS_FP32
void generate_harmonics_tile(const Model& model,const Edges& edges,int first,int rows,
    Tensor& harmonics) {
  harmonic_tile_kernel<false><<<blocks(rows*32),threads>>>(rows,edges.vectors.data()+size_t(first)*3,
      model.t("desc.basis_terms").data(),model.t("desc.basis_offsets").data(),
      model.t("desc.orthonormal_scale").data(),harmonics.data(),nullptr,nullptr);
  launch_check();
}

void add_harmonics_tile_gradient(const Model& model,const Edges& edges,int first,int rows,
    const Tensor& dharmonics,Tensor& edge_gradient) {
  harmonic_tile_kernel<true><<<blocks(rows*32),threads>>>(rows,edges.vectors.data()+size_t(first)*3,
      model.t("desc.basis_terms").data(),model.t("desc.basis_offsets").data(),
      model.t("desc.orthonormal_scale").data(),nullptr,dharmonics.data(),
      edge_gradient.data()+size_t(first)*3);
  launch_check();
}
#endif

DescriptorState descriptor_forward(const Model& model, const Edges& edges) {
  int nr = model.i("n_desc_radial"), na = model.i("n_desc_angular");
  int order = model.i("l_max"), components = order * (order + 2);
  int eq_order = model.i("state_l_max");
  int eq_components = model.passes_angular_states() ? eq_order * (eq_order + 2) : 0;
#ifdef MOBIUS_FP32
  // Message passes regenerate these normalized harmonics per edge tile.
  if (streams_harmonics(model,edges)) eq_components=0;
#endif
  int outputs = model.i("num_L"), qdim = model.i("input_dim");
  // The forward radial launch still spans all edges during tiled replay,
  // even though no full derivative tensor is allocated in that mode.
  checked_work_size(size_t(edges.count) * nr);
  checked_work_size(size_t(edges.atoms) * na * components);
  checked_work_size(size_t(edges.atoms) * na * outputs);
  DescriptorState state;
  // Radial descriptors are atomic sums and must start at zero. Raw moments
  // are written in full by the segmented kernel, including empty centers.
  state.q = Tensor(edges.atoms, qdim);
  state.moments = Tensor(edges.atoms, na * components, Init::uninitialized);
  state.harmonics = Tensor(edges.count, eq_components, Init::uninitialized);
  state.cache = std::make_shared<DescriptorCache>();
  auto& cache = *state.cache;
  // Emit scaled harmonics directly from the shared basis for angular messages.
  const bool fused=sizeof(Real)==sizeof(float) && components==tile_cols && na==9;
  Tensor basis(fused ? 0 : edges.count, components, Init::uninitialized);
  cache.angular_radial = Tensor(edges.count, na, Init::uninitialized);
  const bool replay=model.tile_gates && edges.spline && model.passes_angular_states() &&
      nr==13 && na==9 && model.i("k_max_radial")==17 && model.i("k_max_angular")==13;
  if (!replay) {
    cache.radial_derivative = Tensor(edges.count, nr, Init::uninitialized);
    cache.angular_derivative = Tensor(edges.count, na, Init::uninitialized);
  }
  if (edges.count) {
    auto launch_basis = [&](auto tag) {
      constexpr bool tiled=decltype(tag)::value;
      int grid=tiled ? (edges.count+tile_rows-1)/tile_rows : blocks(edges.count * components);
      basis_kernel<tiled><<<grid, tiled ? tile_threads : threads>>>(
        edges.count, components, edges.vectors.data(), model.t("desc.basis_terms").data(),
        model.t("desc.basis_offsets").data(), basis.data());
    };
    if (!fused) {
      if (sizeof(Real)==sizeof(float) && components==tile_cols) launch_basis(std::true_type{});
      else launch_basis(std::false_type{});
    }
    // Fix both channel and polynomial counts for the published weights.
    auto launch_radial = [&](auto tag) {
      constexpr bool fixed=decltype(tag)::value;
#ifdef MOBIUS_FP32
      if (fixed && !edges.spline) {
        direct_radial<13,17><<<blocks(edges.count),threads>>>(edges.count,model.i("n_types"),qdim,
            model.r("rcut_radial"),edges.center.data(),edges.neighbor.data(),edges.types.data(),
            edges.vectors.data(),model.t("descriptor.radial.c_table").transposed.data(),state.q.data(),
            nullptr,cache.radial_derivative.data());
        direct_radial<9,13><<<blocks(edges.count),threads>>>(edges.count,model.i("n_types"),qdim,
            model.r("rcut_angular"),edges.center.data(),edges.neighbor.data(),edges.types.data(),
            edges.vectors.data(),model.t("descriptor.angular.c_table").transposed.data(),nullptr,
            cache.angular_radial.data(),cache.angular_derivative.data());
        return;
      }
#endif
      radial_kernel<fixed ? 13 : 0, fixed ? 17 : 0><<<blocks(edges.count * nr), threads>>>(
          edges.count, nr, model.i("k_max_radial"), model.i("n_types"), qdim,
          model.r("rcut_radial"), edges.center.data(), edges.neighbor.data(), edges.types.data(),
          edges.vectors.data(), model.t("descriptor.radial.c_table").data(), state.q.data(),
          nullptr, cache.radial_derivative.data(), model.radial_spline.coefficients.data(),
          edges.spline ? model.radial_spline.valid_intervals.data() : nullptr, edges.spline_pair.data());
      radial_kernel<fixed ? 9 : 0, fixed ? 13 : 0><<<blocks(edges.count * na), threads>>>(
          edges.count, na, model.i("k_max_angular"), model.i("n_types"), qdim,
          model.r("rcut_angular"), edges.center.data(), edges.neighbor.data(), edges.types.data(),
          edges.vectors.data(), model.t("descriptor.angular.c_table").data(), nullptr,
          cache.angular_radial.data(), cache.angular_derivative.data(), model.angular_spline.coefficients.data(),
          edges.spline ? model.angular_spline.valid_intervals.data() : nullptr, edges.spline_pair.data());
    };
    if (sizeof(Real)==sizeof(float) && nr==13 && na==9 &&
        model.i("k_max_radial")==17 && model.i("k_max_angular")==13)
      launch_radial(std::true_type{});
    else launch_radial(std::false_type{});
    if (eq_components && !fused)
      harmonics_kernel<<<blocks(edges.count * eq_components), threads>>>(
          edges.count, components, eq_components, basis.data(),
          model.t("desc.orthonormal_scale").data(), state.harmonics.data());
    launch_check();
  }
  if (edges.atoms) {
#ifdef MOBIUS_FP32
    if (fused) {
      auto launch=[&](auto tag) {
        local_moments<decltype(tag)::value><<<edges.atoms,256>>>(edges.offsets.data(),edges.vectors.data(),
            model.t("desc.basis_terms").data(),model.t("desc.basis_offsets").data(),
            cache.angular_radial.data(),state.moments.data(),eq_components,
            model.t("desc.orthonormal_scale").data(),state.harmonics.data());
      };
      if (earth_descriptor_enabled(model)) {
        if (eq_components)
          local_moments<true,true><<<edges.atoms,256>>>(edges.offsets.data(),edges.vectors.data(),
              nullptr,nullptr,cache.angular_radial.data(),state.moments.data(),eq_components,
              model.t("desc.orthonormal_scale").data(),state.harmonics.data());
        else
          local_moments<false,true><<<edges.atoms,256>>>(edges.offsets.data(),edges.vectors.data(),
              nullptr,nullptr,cache.angular_radial.data(),state.moments.data(),0,nullptr,nullptr);
      } else if (eq_components) launch(std::true_type{});
      else launch(std::false_type{});
    } else
#endif
    {
      moments_kernel<<<blocks(edges.atoms * na * components), threads>>>(
          edges.atoms, na, components, edges.offsets.data(), cache.angular_radial.data(),
          basis.data(), state.moments.data());
    }
    auto invariants = [&](auto tag) {
      constexpr bool tiled=decltype(tag)::value;
      int grid=tiled ? (edges.atoms*na+tile_rows-1)/tile_rows : blocks(edges.atoms*na*outputs);
      invariant_kernel<tiled><<<grid, tiled ? tile_rows*outputs : threads>>>(
        edges.atoms, na, components, outputs, nr, qdim,
        model.t("desc.invariant_terms").data(), model.t("desc.invariant_offsets").data(),
        state.moments.data(), state.q.data());
    };
#ifdef MOBIUS_FP32
    if (earth_descriptor_enabled(model))
      invariant_kernel<true,true><<<(edges.atoms*na+tile_rows-1)/tile_rows,
          tile_rows*outputs>>>(edges.atoms,na,components,outputs,nr,qdim,nullptr,nullptr,
                              state.moments.data(),state.q.data());
    else
#endif
    if (sizeof(Real)==sizeof(float) && components==tile_cols && outputs==10)
      invariants(std::true_type{});
    else invariants(std::false_type{});
    launch_check();
  }
  // Once moments have been assembled, the angular radial values have no
  // readers until descriptor_backward. Recompute them alongside the slopes
  // there, allowing the scratch pool to reclaim this allocation meanwhile.
  if (replay && model.replay_radial) cache.angular_radial=Tensor();
  return state;
}

void descriptor_backward(
    const Model& model, const Edges& edges, const DescriptorState& state,
    const Tensor& dq, const Tensor& dmom, const Tensor& dY, Tensor& edge_gradient) {
  if (!edges.count) return;
  int nr = model.i("n_desc_radial"), na = model.i("n_desc_angular");
  int order = model.i("l_max"), components = order * (order + 2);
  int eq_order = model.i("state_l_max");
  int eq_components = model.passes_angular_states() ? eq_order * (eq_order + 2) : 0;
  int qdim = model.i("input_dim");
  const auto& cache = *state.cache;
  Tensor gradient(edges.atoms, na * components, Init::uninitialized);
  auto launch_moment_gradient = [&](auto tag) {
    constexpr bool tiled=decltype(tag)::value;
    int grid=tiled ? (edges.atoms * na+tile_rows-1)/tile_rows : blocks(edges.atoms * na * components);
    moment_gradient_kernel<tiled><<<grid, tiled ? tile_threads : threads>>>(
      edges.atoms, na, components, nr, qdim,
      model.t("desc.invariant_derivative_terms").data(),
      model.t("desc.invariant_derivative_offsets").data(), state.moments.data(), dq.data(),
      dmom.size() ? dmom.data() : nullptr, gradient.data());
  };
#ifdef MOBIUS_FP32
  if (earth_descriptor_enabled(model)) {
    moment_gradient_kernel<true,true><<<(edges.atoms*na+tile_rows-1)/tile_rows,tile_threads>>>(
        edges.atoms,na,components,nr,qdim,nullptr,nullptr,state.moments.data(),
        dq.data(),dmom.data(),gradient.data());
    launch_check();
    if (cache.radial_derivative.size()) {
      auto geometry=[&](auto tag) {
        earth_geometry_gradient<decltype(tag)::value><<<edges.atoms,threads>>>(
            edges.offsets.data(),edges.vectors.data(),cache.radial_derivative.data(),
            cache.angular_radial.data(),cache.angular_derivative.data(),gradient.data(),
            dq.data(),edge_gradient.data(),dY.data(),
            dY.size() ? model.t("desc.orthonormal_scale").data() : nullptr);
      };
      if (dY.size()) geometry(std::true_type{});
      else geometry(std::false_type{});
      launch_check();
      return;
    }
  } else
#endif
  if (sizeof(Real)==sizeof(float) && components==tile_cols) launch_moment_gradient(std::true_type{});
  else launch_moment_gradient(std::false_type{});
  // Regenerate spline derivatives in bounded tiles, using the same
  // interval validation and direct fallback as the forward descriptors.
  const bool replay=!cache.radial_derivative.size();
  const int tile=replay ? std::min(edges.count,131072) : edges.count;
  const bool replay_values=replay && !cache.angular_radial.size();
  Tensor dr=cache.radial_derivative, da=cache.angular_derivative, angular;
  if (replay_values) angular=Tensor(tile,na,Init::uninitialized);
  if (replay) {
    dr=Tensor(tile,nr,Init::uninitialized);
    da=Tensor(tile,na,Init::uninitialized);
  }
  for (int first=0;first<edges.count;first+=tile) {
    int rows=std::min(tile,edges.count-first);
    const Real* vectors=edges.vectors.data()+size_t(first)*3;
    const int* center=edges.center.data()+first;
    if (replay) {
      const int* pairs=edges.spline_pair.size() ? edges.spline_pair.data()+first : nullptr;
      const int* neighbor=edges.neighbor.data()+first;
      radial_kernel<13,17><<<blocks(rows*nr),threads>>>(rows,nr,17,model.i("n_types"),qdim,
          model.r("rcut_radial"),center,neighbor,edges.types.data(),vectors,
          model.t("descriptor.radial.c_table").data(),nullptr,nullptr,dr.data(),
          model.radial_spline.coefficients.data(),model.radial_spline.valid_intervals.data(),pairs);
      radial_kernel<9,13><<<blocks(rows*na),threads>>>(rows,na,13,model.i("n_types"),qdim,
          model.r("rcut_angular"),center,neighbor,edges.types.data(),vectors,
          model.t("descriptor.angular.c_table").data(),nullptr,angular.data(),da.data(),
          model.angular_spline.coefficients.data(),model.angular_spline.valid_intervals.data(),pairs);
    }
    auto launch = [&](auto tag) {
      constexpr int width = decltype(tag)::value;
      geometry_gradient_kernel<width><<<blocks(rows), threads>>>(
          rows,nr,na,components,eq_components,qdim,center,vectors,dr.data(),
          replay_values ? angular.data() : cache.angular_radial.data()+size_t(first)*na,
          da.data(),gradient.data(),dq.data(),
          dY.size() ? dY.data()+size_t(first)*eq_components : nullptr,
          model.t("desc.orthonormal_scale").data(),model.t("desc.basis_terms").data(),
          model.t("desc.basis_offsets").data(),edge_gradient.data()+size_t(first)*3);
    };
    if (na==9) launch(std::integral_constant<int,9>{});
    else launch(std::integral_constant<int,0>{});
  }
  launch_check();
}

}  // namespace mobius_native
