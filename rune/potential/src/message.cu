// Scalar messages and their geometric adjoints. Parameter gradients are not
// needed in MD; all node and edge derivatives are retained.
#include "kernels.cuh"
#include <cmath>
#include <type_traits>

namespace mobius_native {
namespace {
constexpr int threads = 128;
int blocks(size_t n) { return int((n + threads - 1) / threads); }

// Spline slopes already include the sigmoid derivative. Keep the outer
// cutoff explicit so its near-boundary precision is unchanged.
__device__ Real gate_value(Real x,bool folded) {
  if (folded) return x;
  return x >= 0 ? kOne / (kOne + exp(-x)) : exp(x) / (kOne + exp(x));
}

__global__ void gather_kernel(int count, int width, const int* index,
                              const Real* x, Real* y) {
  size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < size_t(count) * width) y[k] = x[size_t(index[k / width]) * width + k % width];
}

__global__ void scatter_kernel(int count, int width, const int* index,
                               const Real* x, Real* y) {
  size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < size_t(count) * width)
    atomicAdd(y + size_t(index[k / width]) * width + k % width, x[k]);
}

__global__ void geometry_kernel(int count, int basis, int pair, int elements,
    Real rc, const int* center, const int* neighbor, const int* types,
    const Real* vectors, const Real* embedding, Real* features,
    const Real* cutoff, Real* unit, Real* derivatives, const Real* cutoff_derivative) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= count) return;
  const Real* v = vectors + 3 * e;
  Real r = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  Real safe = fmax(r, Real(kTiny));
  for (int a=0; a<3; ++a) unit[3*e+a] = v[a] / safe;
  const Real fc = cutoff[e], dfc = cutoff_derivative[e];
  // Descriptor edges may extend beyond the message cutoff. Bound the
  // recurrence before multiplying by the zero cutoff and its derivative.
  const Real u = fmin(r,rc)/rc-kOne;
  Real x = kTwo*u*u-kOne;
  Real dx = kFour*u/rc;
  Real prev = kOne, curr = x, dprev = kZero, dcurr = dx;
  for (int b=0; b<basis; ++b) {
    Real t, dt;
    if (b == 0) { t = kOne; dt = kZero; }
    else if (b == 1) { t = curr; dt = dcurr; }
    else {
      t = kTwo*x*curr-prev;
      dt = kTwo*dx*curr+kTwo*x*dcurr-dprev;
      prev=curr; curr=t; dprev=dcurr; dcurr=dt;
    }
    features[size_t(e)*(basis+pair)+b] = kHalf*(t+kOne)*fc;
    derivatives[size_t(e)*basis+b] = kHalf*(dt*fc+(t+kOne)*dfc);
  }
  int pair_index = types[center[e]]*elements+types[neighbor[e]];
  for (int p=0; p<pair; ++p)
    features[size_t(e)*(basis+pair)+basis+p] = embedding[size_t(pair_index)*pair+p];
}

__global__ void geometry_backward_kernel(int count, int basis, int feature_width,
    const Real* vectors, const Real* unit, const Real* basis_derivative,
    const Real* cutoff_derivative, const Real* dfeatures,
    const Real* dcutoff, const Real* dunit, Real* dvectors) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= count) return;
  Real radial = dcutoff[e] * cutoff_derivative[e];
  // A spline contracts the gate adjoints directly into dE/dr.
  if (!basis) radial += dfeatures[e];
  for (int b=0; b<basis; ++b)
    radial += dfeatures[size_t(e)*feature_width+b]*basis_derivative[size_t(e)*basis+b];
  // Equivariant layers route all angular derivatives through harmonics.
  // The remaining contribution is radial and needs no unit-vector buffer.
  if (!dunit) {
    const Real* v=vectors+3*e;
    Real r=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    if (r>kZero)
      for (int a=0;a<3;++a) dvectors[3*e+a]+=radial*(v[a]/r);
    return;
  }
  Real r2=kZero, dot=kZero;
  for (int a=0; a<3; ++a) {
    r2 += vectors[3*e+a]*vectors[3*e+a];
    dot += dunit[3*e+a]*unit[3*e+a];
  }
  Real r=sqrt(r2), safe=fmax(r,Real(kTiny));
  for (int a=0; a<3; ++a) {
    // clamp_min only affects the denominator of r_hat, not |r| in the basis.
    Real angular = dunit[3*e+a]/safe;
    if (r >= kTiny) angular -= unit[3*e+a]*dot/r;
    Real dr = r > kZero ? vectors[3*e+a]/r : kZero;
    dvectors[3*e+a] += radial*dr+angular;
  }
}

// Edges are grouped by center. Each thread owns one output channel,
// including the zero sum for centers without neighbors.
__global__ void scalar_forward_kernel(bool folded, int atoms, int width, int groups,
    const int* offsets, const int* neighbor, const Real* logits,
    const Real* cutoff, const Real* values, Real* sum) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (k >= size_t(atoms)*width) return;
  int i=k/width, c=k%width, g=c/(width/groups);
  Real value=kZero;
  for (int e=offsets[i]; e<offsets[i+1]; ++e)
    value += cutoff[e]*gate_value(logits[size_t(e)*groups+g],folded)*values[size_t(neighbor[e])*width+c];
  sum[k]=value;
}

// One warp per center. Load the eight gates once per neighbor
// and broadcast the factors to lanes holding consecutive channels.
__global__ void scalar_forward_256(bool folded, int atoms,const int* offsets,const int* neighbor,
    const Real* logits,const Real* cutoff,const Real* values,Real* sum) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
  if (i>=atoms) return;
  Real accum[8]={};
  for (int e=offsets[i];e<offsets[i+1];++e) {
    const Real factor=cutoff[e]*gate_value(logits[8*e+lane%8],folded);
    const size_t base=size_t(neighbor[e])*256+lane;
    #pragma unroll
    for (int g=0;g<8;++g)
      accum[g]+=__shfl_sync(0xffffffffu,factor,g)*values[base+32*g];
  }
  #pragma unroll
  for (int g=0;g<8;++g) sum[size_t(i)*256+32*g+lane]=accum[g];
}

// Wide groups use a warp to load consecutive channels and reduce the dot
// product. Small groups keep one thread per logit.
__global__ void scalar_backward_kernel(bool folded, int count, int width, int groups, bool wide,
    const int* center, const int* neighbor, Real* logits,
    const Real* cutoff, const Real* values, const Real* dsum,
    Real* dcutoff, Real* dvalues) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (wide) k /= 32;
  if (k >= size_t(count)*groups) return;
  int e=k/groups, g=k%groups, gw=width/groups;
  int lane=wide ? threadIdx.x%32 : 0;
  // Only the writer reads this gate. Broadcast it before overwriting it.
  Real s=lane ? kZero : gate_value(logits[k],folded), dot=kZero;
  if (wide) s=__shfl_sync(0xffffffffu,s,0);
  for (int c=g*gw+lane; c<(g+1)*gw; c+=wide ? 32 : 1) {
    Real grad=dsum[size_t(center[e])*width+c];
    dot += grad*values[size_t(neighbor[e])*width+c];
    atomicAdd(dvalues+size_t(neighbor[e])*width+c, grad*cutoff[e]*s);
  }
  if (wide) {
    dot=warp_sum(dot);
    if (lane) return;
  }
  logits[k]=folded ? dot*cutoff[e] : dot*cutoff[e]*s*(kOne-s);
  atomicAdd(dcutoff+e,dot*s);
}

// Each warp handles one 256-channel edge. A group of 32 channels
// occupies eight lanes with vector atomics, or one warp with scalar ones.
#if defined(MOBIUS_FP32) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
constexpr int group_lanes=8;
#else
constexpr int group_lanes=32;
#endif

__device__ __forceinline__ Real group_gradient(const Real* grad,const Real* value,
    Real* dst,Real fc,Real gate,int channel) {
#if defined(MOBIUS_FP32) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  const float4 a=reinterpret_cast<const float4*>(grad)[channel];
  const float4 b=reinterpret_cast<const float4*>(value)[channel];
  atomicAdd(reinterpret_cast<float4*>(dst)+channel,
            make_float4(a.x*fc*gate,a.y*fc*gate,a.z*fc*gate,a.w*fc*gate));
  Real dot=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
#else
  atomicAdd(dst+channel,grad[channel]*fc*gate);
  Real dot=grad[channel]*value[channel];
#endif
  for (int d=group_lanes/2;d;d/=2)
    dot+=__shfl_down_sync(0xffffffffu,dot,d,group_lanes);
  return dot;
}

// Only the first lane of each group holds a complete dot product.
__device__ __forceinline__ Real sum_groups(Real value) {
  for (int d=16;d>=group_lanes;d/=2) value+=__shfl_down_sync(0xffffffffu,value,d);
  return value;
}

#ifdef MOBIUS_FP32
// Read incoming spline gates once per destination and accumulate its
// 256 gradients in registers. All lanes reduce each group so lanes 0..7
// can write the eight gate derivatives together, in original edge order.
__global__ void reverse_scalar(int atoms,const int* offsets,const int* neighbor,const int* reverse,
    float* logits,const float* cutoff,const float* __restrict__ values,const float* __restrict__ dsum,
    float* dcutoff,float* dvalues) {
  const int j=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;
  if (j>=atoms) return;
  const size_t dst=size_t(j)*256+lane;
  float sum[8]={};
  for (int k=offsets[j];k<offsets[j+1];++k) {
    const int e=reverse[k];
    const size_t src=size_t(neighbor[k])*256+lane;
    const float fc=cutoff[k],s=lane<8 ? logits[size_t(e)*8+lane] : 0.f;
    float df=0.f,dl=0.f;
    #pragma unroll
    for (int g=0;g<8;++g) {
      float gate=__shfl_sync(0xffffffffu,s,g);
      float grad=dsum[src+g*32];
      float dot=grad*values[dst+g*32];
      sum[g]+=grad*fc*gate;
      df+=dot*gate;
      for (int d=16;d;d/=2) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
      if (lane==g) dl=dot*fc;
    }
    if (lane<8) logits[size_t(e)*8+lane]=dl;
    df=warp_sum(df);
    if (!lane) dcutoff[e]=df;
  }
  #pragma unroll
  for (int g=0;g<8;++g) dvalues[dst+32*g]=sum[g];
}
#endif

__global__ void scalar_backward_256(bool folded, int count,const int* center,const int* neighbor,
    Real* logits,const Real* cutoff,const Real* values,const Real* dsum,
    Real* dcutoff,Real* dvalues) {
  const int e=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (e>=count) return;
  const int lane=threadIdx.x%32;
  const size_t i=size_t(center[e])*256, j=size_t(neighbor[e])*256;
  const Real fc=cutoff[e];
  const Real gate=lane<8 ? gate_value(logits[8*e+lane],folded) : kZero;
  // Finish reading the gates before overwriting them with gradients.
  __syncwarp();
  Real total=0;
  #pragma unroll
  for (int k=0;k<8*group_lanes;k+=32) {
    const int g=(k+lane)/group_lanes;
    const Real s=__shfl_sync(0xffffffffu,gate,g);
    const Real dot=group_gradient(dsum+i,values+j,dvalues+j,fc,s,k+lane);
    if (lane%group_lanes==0) logits[8*e+g]=folded ? dot*fc : dot*fc*s*(kOne-s);
    total+=dot*s;
  }
  total=sum_groups(total);
  if (!lane) dcutoff[e]=total;
}

__global__ void vector_forward_kernel(bool folded, int atoms, int channels, const int* offsets,
    const int* neighbor, const Real* logits, const Real* cutoff,
    const Real* source, const Real* unit, Real* sum) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (k >= size_t(atoms)*channels) return;
  int c=k%channels, i=k/channels;
  Real v[3]={};
  for (int e=offsets[i]; e<offsets[i+1]; ++e) {
    Real factor=cutoff[e]*gate_value(logits[size_t(e)*channels+c],folded)*
      source[size_t(neighbor[e])*channels+c];
    for (int a=0; a<3; ++a) v[a]+=factor*unit[3*e+a];
  }
  for (int a=0; a<3; ++a) sum[k*3+a]=v[a];
}

#ifdef MOBIUS_FP32
// Titan has eight scalar groups of 32 channels. These gates depend only on
// the element pair and distance, so regenerate them within scalar aggregation.
struct ScalarSpline {
  const float4* table;
  const int* pair;
  const float* vectors;
  const float* cutoff;
  float rc;

  __device__ const float4* row(int e,float& t) const {
    const int interval=gate_interval(vectors+size_t(e)*3,rc,t);
    const int pair_index=pair ? pair[e] : 0;
    return table+size_t(pair_index*gate_intervals+interval)*264;
  }
};

ScalarSpline scalar_spline(const Model& m,const std::string& p,const Edges& e) {
  return {reinterpret_cast<const float4*>(m.splines.at(p).coefficients.data()),
          e.spline_pair.data(),e.vectors.data(),e.message_cutoff.data(),
          float(m.r("message_cutoff"))};
}

__global__ void stream_scalar_forward(ScalarSpline spline,int atoms,const int* offsets,
    const int* neighbor,const float* values,float* sum) {
  const int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  const int lane=threadIdx.x%32;
  if (i>=atoms) return;
  float accum[8]={};
  for (int e=offsets[i];e<offsets[i+1];++e) {
    float t;
    const float4* row=spline.row(e,t);
    const float factor=lane<8 ? spline.cutoff[e]*gate_spline_value(row[lane],t,spline.rc) : 0.f;
    const size_t j=size_t(neighbor[e])*256+lane;
    #pragma unroll
    for (int group=0;group<8;++group)
      accum[group]+=__shfl_sync(0xffffffffu,factor,group)*values[j+32*group];
  }
  #pragma unroll
  for (int group=0;group<8;++group) sum[size_t(i)*256+32*group+lane]=accum[group];
}

__global__ void stream_scalar_backward(ScalarSpline spline,int count,const int* center,
    const int* neighbor,const float* values,const float* dsum,
    float* dcutoff,float* dvalues,float* radial) {
  const int e=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  const int lane=threadIdx.x%32;
  if (e>=count) return;
  float t;
  const float4* row=spline.row(e,t);
  float gate=0.f,slope=0.f;
  if (lane<8) {
    const float4 p=row[lane];
    gate=gate_spline_value(p,t,spline.rc);
    slope=gate_spline_slope(p,t);
  }
  const float fc=spline.cutoff[e];
  const size_t i=size_t(center[e])*256,j=size_t(neighbor[e])*256;
  float df=0.f,dr=0.f;
  #pragma unroll
  for (int k=0;k<8*group_lanes;k+=32) {
    const int group=(k+lane)/group_lanes;
    const float value=__shfl_sync(0xffffffffu,gate,group);
    const float derivative=__shfl_sync(0xffffffffu,slope,group);
    const float dot=group_gradient(dsum+i,values+j,dvalues+j,fc,value,k+lane);
    df+=dot*value;
    dr+=dot*fc*derivative;
  }
  df=sum_groups(df);
  dr=sum_groups(dr);
  if (!lane) {
    dcutoff[e]=df;
    radial[e]=dr;
  }
}

// Scalar-state spline models with eight groups of 32 scalar channels and
// 32 vector channels. Each warp reads one row (8 scalar + 32 vector gates)
// directly from the ordered-pair table. No per-edge logits survive the pass.
struct MessageSpline {
  const float4* table;
  const int* pair;
  const float* vectors;
  const float* cutoff;
  const float* derivative;
  float rc;

  __device__ const float4* row(int e, float& t,int directed) const {
    int i=gate_interval(vectors+3*e,rc,t);
    return table+size_t((pair ? pair[directed]*gate_intervals : 0)+i)*40;
  }
  __device__ float direction(int e,float* unit) const {
    const float* v=vectors+3*e;
    float r=sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    for (int a=0;a<3;++a) unit[a]=v[a]/fmaxf(r,kTiny);
    return r;
  }
};

MessageSpline message_spline(const Model& m,const std::string& p,const Edges& e) {
  return {reinterpret_cast<const float4*>(m.splines.at(p).coefficients.data()),
          e.spline_pair.data(),e.vectors.data(),e.message_cutoff.data(),
          e.message_cutoff_derivative.data(),float(m.r("message_cutoff"))};
}

__global__ void stream_messages(MessageSpline spline,int atoms,const int* offsets,
    const int* neighbor,const float* values,const float* source,
    float* scalar,float* vector) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
  if (i>=atoms) return;
  float sums[8]={}, v[3]={};
  for (int e=offsets[i];e<offsets[i+1];++e) {
    float t;
    const float4* row=spline.row(e,t,e);
    float unit[3];
    spline.direction(e,unit);
    float fc=spline.cutoff[e];
    float scale=lane<8 ? fc*gate_spline_value(row[lane],t,spline.rc) : 0.f;
    int j=neighbor[e];
    float factor=fc*gate_spline_value(row[8+lane],t,spline.rc)*source[size_t(j)*32+lane];
    #pragma unroll
    for (int g=0;g<8;++g)
      sums[g]+=__shfl_sync(0xffffffffu,scale,g)*values[size_t(j)*256+32*g+lane];
    for (int a=0;a<3;++a) v[a]+=factor*unit[a];
  }
  #pragma unroll
  for (int g=0;g<8;++g) scalar[size_t(i)*256+32*g+lane]=sums[g];
  for (int a=0;a<3;++a) vector[(size_t(i)*32+lane)*3+a]=v[a];
}

// In reverse mode a warp owns node j and walks j -> i in packed order.
// The gate belongs to i -> j. Its unit vector is negated and its Cartesian
// gradient must be added to the original directed slot for atomic virials.
// Multi-image lists keep a warp per edge with atomic node accumulation.
template<bool reverse>
__global__ void stream_messages_backward(MessageSpline spline,int count,const int* index,
    const int* neighbor,const float* __restrict__ values,const float* __restrict__ source,
    const float* dscalar,const float* dvector,float* dvalues,float* dsource,
    float* dvectors,const int* mirror) {
  const int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
  if (id>=count) return;
  const size_t j=reverse ? id : neighbor[id];
  float sums[8]={}, src=0;
  const int end=reverse ? index[id+1] : id+1;
  for (int e=reverse ? index[id] : id; e<end; ++e) {
    const int target=reverse ? mirror[e] : e;
    const size_t i=reverse ? neighbor[e] : index[e];
    float t;
    const float4* row=spline.row(e,t,target);
    float unit[3], du[3];
    float r=spline.direction(e,unit);
    if (reverse) for (int a=0;a<3;++a) unit[a]=-unit[a];
    float fc=spline.cutoff[e], gate=0.f, slope=0.f;
    if (lane<8) {
      float4 p=row[lane];
      gate=gate_spline_value(p,t,spline.rc);
      slope=gate_spline_slope(p,t);
    }
    float4 p=row[8+lane];
    float s=gate_spline_value(p,t,spline.rc), value=source[j*32+lane], dot=0.f;
    for (int a=0;a<3;++a) {
      float d=dvector[(i*32+lane)*3+a];
      dot+=d*unit[a];
      du[a]=warp_sum(d*fc*s*value);
    }
    if (reverse) src+=fc*s*dot;
    else atomicAdd(dsource+j*32+lane,fc*s*dot);
    float dr=gate_spline_slope(p,t)*value*dot, df=s*value*dot;
    #pragma unroll
    for (int g=0;g<8;++g) {
      float grad=dscalar[i*256+32*g+lane];
      float f=__shfl_sync(0xffffffffu,gate,g);
      float ds=grad*values[j*256+32*g+lane];
      if (reverse) sums[g]+=grad*fc*f;
      else atomicAdd(dvalues+j*256+32*g+lane,grad*fc*f);
      dr+=ds*__shfl_sync(0xffffffffu,slope,g);
      df+=ds*f;
    }
    dr=warp_sum(dr);
    df=warp_sum(df);
    if (!lane) {
      // Project d(unit) onto the plane perpendicular to the edge, as in
      // geometry_backward_kernel. Only this warp updates this edge.
      float radial=fc*dr+df*spline.derivative[e];
      float proj=0.f;
      for (int a=0;a<3;++a) proj+=du[a]*unit[a];
      for (int a=0;a<3;++a) {
        if (r>=kTiny) {
          dvectors[3*target+a]+=radial*unit[a]+(du[a]-unit[a]*proj)/r;
        } else {
          float drdx=r>0.f ? spline.vectors[3*e+a]/r : 0.f;
          dvectors[3*target+a]+=(reverse ? -radial : radial)*drdx+du[a]/kTiny;
        }
      }
    }
  }
  if (reverse) {
    dsource[j*32+lane]=src;
    #pragma unroll
    for (int g=0;g<8;++g) dvalues[j*256+32*g+lane]=sums[g];
  }
}
#endif

__global__ void vector_mix_kernel(int atoms, int channels, bool transpose,
    const Real* x, const Real* weight, Real* y) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (channels==32 && sizeof(Real)==sizeof(float)) {
    // A warp mixes one Cartesian axis. Pad the shared weights so both
    // orientations have conflict-free channel reads.
    __shared__ Real tile[32][33];
    for (int idx=threadIdx.x;idx<1024;idx+=blockDim.x)
      tile[idx/32][idx%32]=weight[idx];
    __syncthreads();
    if (k>=size_t(atoms)*96) return;
    size_t row=k/96*96;
    int lane=threadIdx.x%32, axis=(k/32)%3;
    Real result=0;
    #pragma unroll
    for (int b=0;b<32;++b)
      result+=x[row+3*b+axis]*(transpose ? tile[b][lane] : tile[lane][b]);
    y[row+3*lane+axis]=result;
    return;
  }
  if (k >= size_t(atoms)*channels*3) return;
  int a=k%3, c=(k/3)%channels, i=k/(3*channels);
  Real sum=0;
  for(int b=0; b<channels; ++b)
    sum += x[(size_t(i)*channels+b)*3+a]*
      weight[transpose ? size_t(b)*channels+c : size_t(c)*channels+b];
  y[k]=sum;
}

__global__ void vector_norm_kernel(int atoms, int channels, const Real* mixed,
                                  Real* invariant) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k >= size_t(atoms)*channels) return;
  Real sum=0;
  for(int a=0;a<3;++a) sum+=mixed[3*k+a]*mixed[3*k+a];
  invariant[k]=sum;
}

__global__ void vector_norm_backward_kernel(size_t count, const Real* mixed,
    const Real* dinvariant, Real* dmixed) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k<count) dmixed[k]=kTwo*mixed[k]*dinvariant[k/3];
}

__global__ void vector_backward_kernel(bool folded, int count, int channels, const int* center,
    const int* neighbor, Real* __restrict__ logits, const Real* __restrict__ cutoff,
    const Real* __restrict__ source, const Real* __restrict__ unit, const Real* __restrict__ dsum,
    Real* dcutoff, Real* dsource, Real* dunit) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k >= size_t(count)*channels) return;
  int e=k/channels, c=k%channels;
  Real s=gate_value(logits[k],folded), value=source[size_t(neighbor[e])*channels+c], dot=0;
  for(int a=0;a<3;++a) {
    Real d=dsum[(size_t(center[e])*channels+c)*3+a];
    dot+=d*unit[3*e+a];
    // With one warp per edge, only lane zero writes each reduced gradient.
    if (channels==32) {
      Real sum=warp_sum(d*cutoff[e]*s*value);
      if (!c) dunit[3*e+a]=sum;
    } else add_over_channels(dunit+3*e+a, d*cutoff[e]*s*value, channels);
  }
  logits[k]=folded ? cutoff[e]*value*dot : cutoff[e]*value*dot*s*(kOne-s);
  if (channels==32) {
    Real sum=warp_sum(s*value*dot);
    if (!c) dcutoff[e]+=sum;
  } else add_over_channels(dcutoff+e,s*value*dot,channels);
  atomicAdd(dsource+size_t(neighbor[e])*channels+c,cutoff[e]*s*dot);
}
}  // namespace

Tensor gather(const Tensor& x, const Buffer<int>& index, int count) {
  Tensor y(count,x.cols,Init::uninitialized);
  if(y.size()) { gather_kernel<<<blocks(y.size()),threads>>>(count,x.cols,index.data(),x.data(),y.data()); launch_check(); }
  return y;
}

Tensor scatter_sum(const Tensor& x, const Buffer<int>& index, int rows) {
  // Scatter may leave rows untouched and accumulates every contribution.
  Tensor y(rows,x.cols);
  if(x.size()) { scatter_kernel<<<blocks(x.size()),threads>>>(x.rows,x.cols,index.data(),x.data(),y.data()); launch_check(); }
  return y;
}

EdgeGeometry edge_geometry(const Model& m, const std::string& prefix, const Edges& edges) {
  int basis=m.i("message_basis_size"), pair=m.i("pair_dim");
  if (edges.spline) basis=pair=0;
  EdgeGeometry g;
  g.features=Tensor(edges.count,basis+pair,Init::uninitialized);
  g.cutoff=edges.message_cutoff;
  g.unit=Tensor(edges.count,3,Init::uninitialized);
  g.basis_derivative=Tensor(edges.count,basis,Init::uninitialized);
  g.cutoff_derivative=edges.message_cutoff_derivative;
  if(edges.count) {
    geometry_kernel<<<blocks(edges.count),threads>>>(edges.count,basis,pair,m.i("n_types"),
      m.r("message_cutoff"),edges.center.data(),edges.neighbor.data(),edges.types.data(),
      edges.vectors.data(),m.t(prefix+".pair_embedding.weight").data(),g.features.data(),
      g.cutoff.data(),g.unit.data(),g.basis_derivative.data(),g.cutoff_derivative.data());
    launch_check();
  }
  return g;
}

void edge_geometry_backward(const Edges& e, const EdgeGeometry& g,
    const Tensor& dfeatures, const Tensor& dcutoff, const Tensor& dunit, Tensor& dvectors) {
  if(e.count) {
    geometry_backward_kernel<<<blocks(e.count),threads>>>(e.count,g.basis_derivative.cols,
      dfeatures.cols,e.vectors.data(),g.unit.data(),g.basis_derivative.data(),
      g.cutoff_derivative.data(),dfeatures.data(),dcutoff.data(),dunit.data(),dvectors.data());
    launch_check();
  }
}

Tensor scalar_aggregate(const Edges& e,const Tensor& logits,const Tensor& cutoff,
                        const Tensor& values) {
  Tensor sum(e.atoms,values.cols,e.count ? Init::uninitialized : Init::zero);
  if(e.count) {
    if (sizeof(Real)==sizeof(float) && values.cols==256 && logits.cols==8)
      scalar_forward_256<<<blocks(size_t(e.atoms)*32),threads>>>(e.spline,e.atoms,
          e.offsets.data(),e.neighbor.data(),logits.data(),cutoff.data(),values.data(),sum.data());
    else scalar_forward_kernel<<<blocks(sum.size()),threads>>>(e.spline,e.atoms,
        values.cols,logits.cols,e.offsets.data(),e.neighbor.data(),logits.data(),
        cutoff.data(),values.data(),sum.data());
    launch_check();
  }
  return sum;
}

void scalar_aggregate_backward(const Edges& e,Tensor& logits,const Tensor& cutoff,
    const Tensor& values,const Tensor& dsum,Tensor& dcutoff,Tensor& dvalues) {
  if(e.count) {
    if (values.cols==256 && logits.cols==8) {
#ifdef MOBIUS_FP32
      if (e.reverse.size() && e.spline) {
        reverse_scalar<<<blocks(size_t(e.atoms)*32),threads>>>(e.atoms,e.offsets.data(),
            e.neighbor.data(),e.reverse.data(),logits.data(),cutoff.data(),values.data(),
            dsum.data(),dcutoff.data(),dvalues.data());
        launch_check();
        return;
      }
#endif
      scalar_backward_256<<<blocks(size_t(e.count)*32),threads>>>(e.spline,e.count,
          e.center.data(),e.neighbor.data(),logits.data(),cutoff.data(),
          values.data(),dsum.data(),dcutoff.data(),dvalues.data());
      launch_check();
      return;
    }
    const bool wide=values.cols/logits.cols >= 16;
    const size_t work=logits.size()*(wide ? 32 : 1);
    scalar_backward_kernel<<<blocks(work),threads>>>(e.spline,e.count,values.cols,logits.cols,wide,
        e.center.data(),e.neighbor.data(),logits.data(),cutoff.data(),
        values.data(),dsum.data(),dcutoff.data(),dvalues.data());
    launch_check();
  }
}

#ifdef MOBIUS_FP32
Tensor scalar_spline_aggregate(const Model& m,const std::string& p,const Edges& e,
    const Tensor& values) {
  Tensor sum(e.atoms,values.cols,Init::uninitialized);
  if (e.atoms) {
    stream_scalar_forward<<<blocks(size_t(e.atoms)*32),threads>>>(scalar_spline(m,p,e),
        e.atoms,e.offsets.data(),e.neighbor.data(),values.data(),sum.data());
    launch_check();
  }
  return sum;
}

void scalar_spline_aggregate_backward(const Model& m,const std::string& p,const Edges& e,
    const Tensor& values,const Tensor& dsum,Tensor& dcutoff,Tensor& dvalues,Tensor& radial) {
  if (e.count) {
    stream_scalar_backward<<<blocks(size_t(e.count)*32),threads>>>(scalar_spline(m,p,e),
        e.count,e.center.data(),e.neighbor.data(),values.data(),dsum.data(),
        dcutoff.data(),dvalues.data(),radial.data());
    launch_check();
  }
}
#endif

struct MessageCache {
  EdgeGates gates;
  Tensor hidden,values,scalar_sum,source,mixed;
  Tensor update_pre;
  EdgeGeometry geometry;
#ifdef MOBIUS_FP32
  bool streamed=false;
#endif
};

Tensor message_forward(const Model& m,const std::string& p,const Edges& e,
    const Tensor& hidden,std::shared_ptr<MessageCache>& state) {
  state=std::make_shared<MessageCache>(); auto& c=*state;
  int channels=m.i("angular_channels"), activation=m.i("activation");
  Real eps=m.r("norm_eps");
  c.hidden=hidden;
  // With no edges the vector invariants are exactly zero; otherwise the norm
  // kernel writes every channel, including zeros for isolated atoms.
  Tensor invariants(e.atoms,channels,e.count ? Init::uninitialized : Init::zero);
  if(e.count) {
    Tensor normalized=norm(hidden,m.t(p+".input_norm.weight"),eps);
    c.values=linear(normalized,m.t(p+".value_projection.weight"));
    Tensor sum(e.atoms,channels*3,Init::uninitialized);
    if (channels) c.source=linear(normalized,m.t(p+".vector_source.weight"));
#ifdef MOBIUS_FP32
    c.streamed=e.spline && channels==32 && c.values.cols==256 && m.i("message_groups")==8;
    if (c.streamed) {
      c.scalar_sum=Tensor(e.atoms,256,Init::uninitialized);
      stream_messages<<<blocks(size_t(e.atoms)*32),threads>>>(message_spline(m,p,e),e.atoms,
          e.offsets.data(),e.neighbor.data(),c.values.data(),
          c.source.data(),c.scalar_sum.data(),sum.data());
      launch_check();
    } else
#endif
    {
      c.geometry=edge_geometry(m,p,e);
      c.gates=edge_gates(m,p,e,c.geometry.features);
      c.geometry.features=Tensor();
      c.scalar_sum=scalar_aggregate(e,c.gates.group,c.geometry.cutoff,c.values);
      if (channels) {
        vector_forward_kernel<<<blocks(size_t(e.atoms)*channels),threads>>>(e.spline,e.atoms,channels,
            e.offsets.data(),e.neighbor.data(),c.gates.angular.data(),c.geometry.cutoff.data(),
            c.source.data(),c.geometry.unit.data(),sum.data());
        launch_check();
      }
    }
    if (channels) {
      c.mixed=Tensor(e.atoms,channels*3,Init::uninitialized);
      vector_mix_kernel<<<blocks(sum.size()),threads>>>(e.atoms,channels,false,sum.data(),
          m.t(p+".vector_mix.weight").data(),c.mixed.data());
      launch_check();
      vector_norm_kernel<<<blocks(invariants.size()),threads>>>(e.atoms,channels,c.mixed.data(),invariants.data()); launch_check();
    }
  } else c.scalar_sum=Tensor(e.atoms,hidden.cols);
  Tensor update_active;
  {
    Tensor update_input=concat({norm(c.scalar_sum,m.t(p+".message_norm.weight"),eps),invariants});
    update_active=linear_activate(update_input,m.t(p+".update.0.weight"),
        m.t(p+".update.0.bias"),activation,c.update_pre);
  }
  return linear(update_active,m.t(p+".update.2.weight"),m.t(p+".update.2.bias"),hidden);
}

Tensor message_backward(const Model& m,const std::string& p,const Edges& e,
    MessageCache& c,const Tensor& dhidden,Tensor& dvectors) {
  // No edge means the update is position-independent and the hidden derivative
  // is exactly the residual identity (all parameter gradients are irrelevant).
  if(!e.count) return dhidden;
  int channels=m.i("angular_channels"), activation=m.i("activation");
  Real eps=m.r("norm_eps");
  Tensor dpre=activate_backward(c.update_pre,linear_backward(dhidden,m.t(p+".update.2.weight")),activation);
  Tensor dinput=linear_backward(dpre,m.t(p+".update.0.weight"));
  Tensor dsum=norm_backward(c.scalar_sum,slice(dinput,0,dhidden.cols),m.t(p+".message_norm.weight"),eps);
  Tensor dvalues(e.atoms,c.values.cols), dsource(e.atoms,channels);
  Tensor dvector(e.atoms,channels*3,Init::uninitialized);
  if (channels) {
    Tensor dinvariants=slice(dinput,dhidden.cols,channels);
    Tensor dmixed(e.atoms,channels*3,Init::uninitialized);
    vector_norm_backward_kernel<<<blocks(dmixed.size()),threads>>>(dmixed.size(),c.mixed.data(),
        dinvariants.data(),dmixed.data());
    launch_check();
    vector_mix_kernel<<<blocks(dvector.size()),threads>>>(e.atoms,channels,true,dmixed.data(),
        m.t(p+".vector_mix.weight").data(),dvector.data());
    launch_check();
  }
#ifdef MOBIUS_FP32
  if (c.streamed) {
    auto launch=[&](auto mode) {
      constexpr bool reverse=decltype(mode)::value;
      int count=reverse ? e.atoms : e.count;
      stream_messages_backward<reverse><<<blocks(size_t(count)*32),threads>>>(
          message_spline(m,p,e),count,reverse ? e.offsets.data() : e.center.data(),
          e.neighbor.data(),c.values.data(),c.source.data(),dsum.data(),dvector.data(),
          dvalues.data(),dsource.data(),dvectors.data(),e.reverse.data());
    };
    if (e.reverse.size()) launch(std::true_type{});
    else launch(std::false_type{});
    launch_check();
  } else
#endif
  {
    Tensor dcutoff(e.count,1), dunit(e.count,3);
    scalar_aggregate_backward(e,c.gates.group,c.geometry.cutoff,c.values,dsum,dcutoff,dvalues);
    if (channels) {
      vector_backward_kernel<<<blocks(c.gates.angular.size()),threads>>>(e.spline,e.count,channels,
          e.center.data(),e.neighbor.data(),c.gates.angular.data(),c.geometry.cutoff.data(),
          c.source.data(),c.geometry.unit.data(),dvector.data(),dcutoff.data(),dsource.data(),dunit.data());
      launch_check();
    }
    Tensor dfeatures=edge_gates_backward(m,p,e,c.gates);
    edge_geometry_backward(e,c.geometry,dfeatures,dcutoff,dunit,dvectors);
  }
  Tensor dnormalized=linear_backward(dvalues,m.t(p+".value_projection.weight"));
  if (channels) add_inplace(dnormalized,linear_backward(dsource,m.t(p+".vector_source.weight")));
  return add(dhidden,norm_backward(c.hidden,dnormalized,m.t(p+".input_norm.weight"),eps));
}
}  // namespace mobius_native
