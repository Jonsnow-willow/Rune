#include "kernels.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <type_traits>

namespace mobius_native {
namespace {
constexpr int threads = 128;
constexpr int warp_width = 32;
constexpr int rows_per_block = threads / warp_width;
static_assert(threads % warp_width == 0, "Möbius row reductions require complete warps");
void blas_check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Möbius cuBLAS failure: " + std::to_string(int(status)));
}
cublasHandle_t handle() {
  struct Handle {
    cublasHandle_t value;
    Handle() { blas_check(cublasCreate(&value)); }
    ~Handle() { cublasDestroy(value); }
  };
  static Handle h;
  return h.value;
}
void same_shape(const Tensor& a, const Tensor& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::runtime_error("Möbius tensor shape mismatch");
}
__global__ void bias_kernel(size_t size, int width, const Real* b, const Real* residual, Real* y) {
  size_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= size) return;
  const Real v = y[k] + b[k % width];
  y[k] = residual ? residual[k] + v : v;
}
__global__ void scale_kernel(size_t size, int width, const Real* x, const Real* w, Real* y) {
  size_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < size) y[k] = x[k] * w[k % width];
}
__global__ void add_kernel(size_t size, const Real* a, const Real* b, Real* y) {
  size_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < size) y[k] = a[k] + b[k];
}
__global__ void activation_kernel(size_t size, int width, int kind, Real* pre,
                                  const Real* bias, const Real* dy, Real* y, int stride) {
  size_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= size) return;
  Real v = pre[k];
  if (bias) {
    v += bias[k % width];
    pre[k] = v;
  }
  Real f, d;
  if (kind == 0) { f = tanh(v); d = kOne - f*f; }
  else if (kind == 1) {
    const Real s = kOne / (kOne + exp(-v));
    f = v*s; d = s + v*s*(kOne-s);
  } else {
    const Real c = kHalf * (kOne + erf(v * Real(0.7071067811865475244)));
    f = v*c; d = c + v*exp(-kHalf*v*v)*Real(0.39894228040143267794);
  }
  // Angular gate rows also contain the two probe vectors.
  const size_t h = stride == width ? k : (k / width) * stride + k % width;
  if (dy) y[k] = dy[h]*d;
  else y[h] = f;
}
// The per-atom energy reduction stays double in both builds, so it needs its
// own shuffle reduction rather than the working-precision one above.
__device__ __forceinline__ double warp_sum_double(double value) {
  for (int offset = warp_width / 2; offset; offset /= 2)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}
// Each complete warp owns one atom. Inactive channel lanes contribute zero.
template <bool backward, int fixed_width=0>
__global__ void norm_kernel(int rows, int width, const Real* x, const Real* dy,
                            const Real* weight, Real eps, Real* y, const Real* residual=nullptr) {
  if (fixed_width) width=fixed_width;
  const int row = blockIdx.x * rows_per_block + threadIdx.x / warp_width;
  const int lane = threadIdx.x % warp_width;
  // The decision is uniform within each warp, so all shuffle participants live.
  if (row >= rows) return;
  Real square = kZero, dot = kZero;
  for (int c=lane; c<width; c+=warp_width) {
    const Real v = x[row*width+c];
    square += v*v;
    if (backward) dot += v*weight[c]*dy[row*width+c];
  }
  square = warp_sum(square);
  if (backward) dot = warp_sum(dot);
  Real s = kZero;
  if (!lane) s = kOne/sqrt(square/width+eps);
  s = __shfl_sync(0xffffffffu, s, 0);
  if (backward) dot = __shfl_sync(0xffffffffu, dot, 0);
  for (int c=lane; c<width; c+=warp_width) {
    int k = row*width+c;
    Real value = backward ? s*weight[c]*dy[k] - x[k]*s*s*s*dot/width : x[k]*s*weight[c];
    y[k] = residual ? residual[k]+value : value;
  }
}
__global__ void copy_columns_kernel(int rows, int width, int src_width, int src_start,
                                    int dst_width, int dst_start,
                                    const Real* src, Real* dst) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < rows*width)
    dst[(k/width)*dst_width+dst_start+k%width] = src[(k/width)*src_width+src_start+k%width];
}
__global__ void embed_kernel(int n, int d, const int* types, const Real* weight, const Real* bias, Real* h) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k<n*d) h[k] = (h[k]+bias[k%d])+weight[types[k/d]*d+k%d];
}
// The native evaluator always needs dE/dh for conservative forces. Compute it
// together with E, without materializing normalized h or gathered head weights.
__global__ void readout_kernel(int n, int d, const int* types, const Real* h,
                               const Real* norm_weight, Real eps,
                               const Real* w, const Real* b, Real* e,
                               Real* dh) {
  const int i = blockIdx.x * rows_per_block + threadIdx.x / warp_width;
  const int lane = threadIdx.x % warp_width;
  if(i>=n) return;
  const int type = types[i];
  Real square = kZero, dot = kZero;
  for (int c=lane; c<d; c+=warp_width) {
    const Real value = h[i*d+c];
    square += value*value;
    dot += value*norm_weight[c]*w[type*d+c];
  }
  square = warp_sum(square);
  dot = warp_sum(dot);
  Real s = kZero;
  if (!lane) s = kOne/sqrt(square/d+eps);
  s = __shfl_sync(0xffffffffu, s, 0);
  dot = __shfl_sync(0xffffffffu, dot, 0);
  double energy = kZero;
  for (int c=lane; c<d; c+=warp_width) {
    const int k = i*d+c;
    const Real value = h[k], gamma = norm_weight[c], head = w[type*d+c];
    // Preserve the original per-channel multiplication order. Only the
    // channel-sum reduction order changes from the serial reference.
    energy += double((value*s*gamma)*head);
    dh[k] = s*gamma*head - value*s*s*s*dot/d;
  }
  energy = warp_sum_double(energy);
  if (!lane) e[i] = b[type]+Real(energy);
}
Tensor scale(const Tensor& x, const Tensor& w) {
  if(w.size()!=size_t(x.cols)) throw std::runtime_error("Möbius scale dimension mismatch");
  Tensor y(x.rows,x.cols,Init::uninitialized);
  if(y.size()) scale_kernel<<<(y.size()+threads-1)/threads,threads>>>(y.size(),x.cols,x.data(),w.data(),y.data());
  launch_check(); return y;
}
// Row-major X W^T (forward) or X W (backward). Explicit strides let
// scalar gates use just the hidden prefix of a direction gate input.
void project(int rows, const Tensor& w, const Real* x, int ldx, Real* y, int ldy,
             bool backward=false, Real beta=kZero) {
  const int out = backward ? w.cols : w.rows;
  const int inner = backward ? w.rows : w.cols;
  const Real one=kOne;
  const Real* weight=w.data();
  int stride=w.cols;
  auto op=backward ? CUBLAS_OP_N : CUBLAS_OP_T;
#ifdef MOBIUS_FP32
  if (!backward && w.transposed.size()) {
    weight=w.transposed.data();
    stride=w.rows;
    op=CUBLAS_OP_N;
  }
  auto gemm = cublasSgemm;
#else
  auto gemm = cublasDgemm;
#endif
  blas_check(gemm(handle(),op,CUBLAS_OP_N,out,rows,inner,
      &one,weight,stride,x,ldx,&beta,y,ldy));
}
} // namespace

#ifdef MOBIUS_FP32
// Keep both layouts of wide, immutable weights. This lets cuBLAS use
// non-transposed operands in both the forward and force passes.
void prepare_projection(Tensor& w) {
  if (w.rows<128 || w.cols<32) return;
  w.transposed.resize(w.size(),Init::uninitialized);
  const Real one=kOne, zero=kZero;
  blas_check(cublasSgeam(handle(),CUBLAS_OP_T,CUBLAS_OP_T,w.rows,w.cols,
      &one,w.data(),w.cols,&zero,w.data(),w.cols,w.transposed.data(),w.rows));
}
#endif

Tensor linear(const Tensor& x, const Tensor& w, const Tensor& b, const Tensor& residual) {
  if(residual.size() && (!b.size() || residual.rows!=x.rows || residual.cols!=w.rows))
    throw std::runtime_error("Möbius residual dimension mismatch");
  if(x.cols!=w.cols || (b.size() && b.size()!=size_t(w.rows)))
    throw std::runtime_error("Möbius linear dimension mismatch");
  // beta=0 makes GEMM overwrite every output element.
  Tensor y(x.rows,w.rows,Init::uninitialized);
  if(!y.size()) return y;
  project(x.rows,w,x.data(),x.cols,y.data(),y.cols);
  if(b.size()) bias_kernel<<<(y.size()+threads-1)/threads,threads>>>(y.size(),y.cols,b.data(),residual.data(),y.data());
  launch_check(); return y;
}
Tensor linear_backward(const Tensor& dy, const Tensor& w) {
  if(dy.cols!=w.rows) throw std::runtime_error("Möbius linear backward dimension mismatch");
  Tensor dx(dy.rows,w.cols,Init::uninitialized);
  if(!dx.size()) return dx;
  project(dy.rows,w,dy.data(),dy.cols,dx.data(),dx.cols,true);
  return dx;
}
// Add the bias once and save the biased input for the force pass while
// producing the activation. The GEMM output is private to this call.
Tensor linear_activate(const Tensor& x, const Tensor& w, const Tensor& bias,
                       int kind, Tensor& pre) {
  if(bias.size()!=size_t(w.rows)) throw std::runtime_error("Möbius bias dimension mismatch");
  pre=linear(x,w);
  Tensor y(pre.rows,pre.cols,Init::uninitialized);
  if(y.size()) activation_kernel<<<(y.size()+threads-1)/threads,threads>>>(
      y.size(),pre.cols,kind,pre.data(),bias.data(),nullptr,y.data(),pre.cols);
  launch_check(); return y;
}
Tensor activate_backward(const Tensor& x,const Tensor& dy,int kind) {
  same_shape(x,dy); Tensor y(x.rows,x.cols,Init::uninitialized);
  if(y.size()) activation_kernel<<<(y.size()+threads-1)/threads,threads>>>(
      y.size(),x.cols,kind,x.data(),nullptr,dy.data(),y.data(),x.cols);
  launch_check(); return y;
}
namespace {
// Reuse one bounded workspace for the edge MLP. Row counts and weights
// remain runtime values, including the final partial tile.
// Direct angular gates concatenate hidden features and probes. Keep
// their wider tiles smaller than the standalone spline probe tiles.
int direct_tile(int order) {
  if (sizeof(Real)!=sizeof(float)) return 16384;
  return order ? 40960 : 65536;
}
int grid(size_t n) { return int((n+threads-1)/threads); }
Real* row(const Tensor& x, int i) { return x.data()+size_t(i)*x.cols; }

struct GateWeights {
  const Tensor &edge, &bias, &group, &group_bias;
  const Tensor *angular, *angular_bias;
  int channels, order, activation, stride;

  GateWeights(const Model& m, const std::string& p)
    : edge(m.t(p+".edge_mlp.0.weight")), bias(m.t(p+".edge_mlp.0.bias")),
      group(m.t(p+".group_gate.weight")), group_bias(m.t(p+".group_gate.bias")),
      angular(nullptr), angular_bias(nullptr), channels(m.i("angular_channels")),
      order(m.i("state_l_max")), activation(m.i("activation")), stride(edge.rows) {
    if (channels) {
      const std::string gate=p+(order ? ".direction_gates" : ".vector_gate");
      angular=&m.t(gate+".weight");
      angular_bias=&m.t(gate+".bias");
      stride=angular->cols;
    }
  }
};

void gate_output(int rows, const Tensor& weight, const Tensor& bias,
                 const Tensor& hidden, Real* logits) {
  project(rows,weight,hidden.data(),hidden.cols,logits,weight.rows);
  const size_t n=size_t(rows)*weight.rows;
  bias_kernel<<<grid(n),threads>>>(n,weight.rows,bias.data(),nullptr,logits);
  launch_check();
}
} // namespace

#ifdef MOBIUS_FP32
#include "gate_spline.cuh"
#endif

EdgeGates edge_gates(const Model& m,const std::string& p,const Edges& e,
                     const Tensor& features,const Tensor& direction,const Tensor& harmonics) {
  const GateWeights w(m,p);
#ifdef MOBIUS_FP32
  if (e.spline) return spline_forward(m,p,e,w,direction,harmonics);
#endif
  const int width=w.edge.rows;
  const int edge_tile=direct_tile(w.order);
  EdgeGates gates;
  gates.pre=Tensor(e.count,width,Init::uninitialized);
  gates.group=Tensor(e.count,w.group.rows,Init::uninitialized);
  if (w.angular) gates.angular=Tensor(e.count,w.angular->rows,Init::uninitialized);
  Tensor hidden(std::min(edge_tile,e.count),w.stride,Init::uninitialized);
  for (int first=0; first<e.count; first+=edge_tile) {
    const int rows=std::min(edge_tile,e.count-first);
    const size_t n=size_t(rows)*width;
    Real* pre=row(gates.pre,first);
    project(rows,w.edge,row(features,first),features.cols,pre,width);
    activation_kernel<<<grid(n),threads>>>(n,width,w.activation,pre,w.bias.data(),
                                           nullptr,hidden.data(),w.stride);
    launch_check();
    gate_output(rows,w.group,w.group_bias,hidden,row(gates.group,first));
    if (w.order)
      write_probes(e,first,rows,w.channels,w.order,direction,harmonics,
                   hidden.data()+width,w.stride);
    if (w.angular)
      gate_output(rows,*w.angular,*w.angular_bias,hidden,row(gates.angular,first));
  }
  return gates;
}

Tensor edge_gates_backward(const Model& m,const std::string& p,const Edges& e,
    const EdgeGates& gates,
    const Tensor& direction,const Tensor& harmonics,Tensor* ddirection,Tensor* dharmonics) {
  const GateWeights w(m,p);
  const Tensor& dgroup=gates.group;
  const Tensor& dangular=gates.angular;
#ifdef MOBIUS_FP32
  if (e.spline)
    return spline_backward(m,p,e,w,dgroup,dangular,direction,harmonics,ddirection,dharmonics);
#endif
  const int width=w.edge.rows;
  const int edge_tile=direct_tile(w.order);
  Tensor dfeatures(e.count,w.edge.cols,Init::uninitialized);
  Tensor dh(std::min(edge_tile,e.count),w.stride,Init::uninitialized);
  Tensor dpre(dh.rows,width,Init::uninitialized);
  for (int first=0; first<e.count; first+=edge_tile) {
    const int rows=std::min(edge_tile,e.count-first);
    const size_t n=size_t(rows)*width;
    if (w.angular)
      project(rows,*w.angular,row(dangular,first),dangular.cols,dh.data(),w.stride,true);
    // Accumulate directly into the hidden prefix, leaving both probe adjoints intact.
    project(rows,w.group,row(dgroup,first),dgroup.cols,dh.data(),w.stride,true,
            w.angular ? kOne : kZero);
    activation_kernel<<<grid(n),threads>>>(n,width,w.activation,row(gates.pre,first),
                                           nullptr,dh.data(),dpre.data(),w.stride);
    launch_check();
    project(rows,w.edge,dpre.data(),width,row(dfeatures,first),dfeatures.cols,true);
    if (w.order)
      backward_probes(e,first,rows,w.channels,w.order,direction,harmonics,
                      dh.data()+width,w.stride,*ddirection,*dharmonics);
  }
  return dfeatures;
}

Tensor norm(const Tensor& x,const Tensor& w,Real eps) {
  if(w.size()!=size_t(x.cols) || !x.cols) throw std::runtime_error("Möbius norm dimension mismatch");
  Tensor y(x.rows,x.cols,Init::uninitialized);
  if(x.rows) norm_kernel<false><<<(x.rows+rows_per_block-1)/rows_per_block,threads>>>(x.rows,x.cols,x.data(),nullptr,w.data(),eps,y.data());
  launch_check(); return y;
}
Tensor norm_backward(const Tensor& x,const Tensor& dy,const Tensor& w,Real eps) {
  same_shape(x,dy);
  if(w.size()!=size_t(x.cols) || !x.cols) throw std::runtime_error("Möbius norm backward dimension mismatch");
  Tensor y(x.rows,x.cols,Init::uninitialized);
  if(x.rows) norm_kernel<true><<<(x.rows+rows_per_block-1)/rows_per_block,threads>>>(x.rows,x.cols,x.data(),dy.data(),w.data(),eps,y.data());
  launch_check(); return y;
}
Tensor add(const Tensor& a,const Tensor& b) {
  same_shape(a,b); Tensor y(a.rows,a.cols,Init::uninitialized);
  if(y.size()) add_kernel<<<(y.size()+threads-1)/threads,threads>>>(y.size(),a.data(),b.data(),y.data());
  launch_check(); return y;
}
void add_inplace(Tensor& a,const Tensor& b) {
  same_shape(a,b);
  if(a.size()) add_kernel<<<(a.size()+threads-1)/threads,threads>>>(a.size(),a.data(),b.data(),a.data());
  launch_check();
}
Tensor concat(const std::vector<Tensor>& parts) {
  if(parts.empty()) throw std::runtime_error("Möbius empty concatenation");
  int rows=parts[0].rows, width=0;
  for(const auto& p:parts) {
    if(p.rows!=rows) throw std::runtime_error("Möbius concat row mismatch");
    width+=p.cols;
  }
  Tensor y(rows,width,Init::uninitialized); int start=0;
  for(const auto& p:parts) {
    if(p.size()) copy_columns_kernel<<<(p.size()+threads-1)/threads,threads>>>(rows,p.cols,p.cols,0,width,start,p.data(),y.data());
    start+=p.cols;
  }
  launch_check(); return y;
}
Tensor slice(const Tensor& x,int start,int width) {
  if(start<0 || width<0 || start+width>x.cols) throw std::runtime_error("Möbius invalid slice");
  Tensor y(x.rows,width,Init::uninitialized);
  if(y.size()) copy_columns_kernel<<<(y.size()+threads-1)/threads,threads>>>(x.rows,width,x.cols,start,width,0,x.data(),y.data());
  launch_check(); return y;
}

namespace {
#ifdef MOBIUS_FP32
// Both W1 in the energy pass and W2^T in the force pass expand 256
// channels to 512. Fuse the SiLU operation into the FP32 matrix product
// to avoid writing and rereading the raw 512-channel projection.
// Tensor rows start on 16-byte boundaries and both strides are multiples of four.
struct alignas(16) LocalPack { float value[4]; };

// One warp per atom. Save only the inverse RMS used by the input projection.
__global__ void local_inverse_rms(int rows,const float* x,float eps,float* inverse_rms) {
  constexpr int width=256;
  int row=blockIdx.x*rows_per_block+threadIdx.x/warp_width;
  int lane=threadIdx.x%warp_width;
  if (row>=rows) return;
  float square=0.f;
  #pragma unroll
  for (int c=lane;c<width;c+=warp_width) {
    float v=x[size_t(row)*width+c];
    square+=v*v;
  }
  square=warp_sum(square);
  if (!lane) inverse_rms[row]=1.f/sqrtf(square/width+eps);
}

// Keep the values needed by both the reduction and the gradient in registers.
// The inverse RMS was saved in the energy pass.
__global__ void local_norm_backward(int rows,const float* x,const float* dy,
    const float* weight,const float* inverse_rms,const float* residual,float* y) {
  constexpr int width=256, items=width/warp_width;
  int row=blockIdx.x*rows_per_block+threadIdx.x/warp_width;
  int lane=threadIdx.x%warp_width;
  if (row>=rows) return;
  float input[items], gradient[items], gamma[items], dot=0.f;
  const size_t first=size_t(row)*width+lane;
  #pragma unroll
  for (int i=0;i<items;++i) {
    input[i]=x[first+i*warp_width];
    gradient[i]=dy[first+i*warp_width];
    gamma[i]=weight[lane+i*warp_width];
    dot+=input[i]*gamma[i]*gradient[i];
  }
  dot=warp_sum(dot);
  dot=__shfl_sync(0xffffffffu,dot,0);
  const float scale=inverse_rms[row];
  #pragma unroll
  for (int i=0;i<items;++i) {
    float value=scale*gamma[i]*gradient[i]-input[i]*scale*scale*scale*dot/width;
    y[first+i*warp_width]=residual[first+i*warp_width]+value;
  }
}

// Transpose the input through registers. Weights are already contiguous,
// so the next K slice can go directly from global to shared memory.
__device__ __forceinline__ void stage_weight(float* dst,const float* src) {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
      "r"((unsigned)__cvta_generic_to_shared(dst)),"l"(src) : "memory");
#else
  *reinterpret_cast<float4*>(dst)=*reinterpret_cast<const float4*>(src);
#endif
}

// Each thread accumulates 8 x 8 FP32 outputs. A 128 x 128 tile handles
// the W2 projections. For the W1 adjoint, a 64 x 256 tile lets one warp
// reduce all channels of each row without storing a global intermediate.
enum class EarthOp { expand_grad, contract, contract_grad };
template<EarthOp op>
__global__ void __launch_bounds__(256,2) earth_gemm(int n,const float* x,const float* w,
    const float* bias,const float* saved,float* out,const float* gamma=nullptr,
    const float* inverse_rms=nullptr,const float* residual=nullptr,const float* input=nullptr) {
  constexpr bool backward=op==EarthOp::expand_grad;
  constexpr bool contract=op==EarthOp::contract, norm_grad=op==EarthOp::contract_grad;
  constexpr int inner=backward ? 256 : 512, output=backward ? 512 : 256;
  constexpr int M=norm_grad ? 64 : 128,N=norm_grad ? 256 : 128;
  constexpr int K=norm_grad ? 8 : 16;
  __shared__ __align__(16) float a[2][K][M+4],b[2][K][N];
  const int t=threadIdx.x, i=blockIdx.y*M,j=blockIdx.x*N;
  const int u=norm_grad ? t/32*4 : t/16*4;
  const int v=norm_grad ? t%32*4 : t%16*4;
  constexpr int du=norm_grad ? 32 : 64,dv=norm_grad ? 128 : 64;
  float acc[8][8]={};

  // A block copies 256 four-float packs per iteration. Pad the transposed
  // input by one pack and zero-fill any rows beyond the end of the tile.
  auto stage=[&](int k,int slot) {
    #pragma unroll
    for(int h=0;h<N*K/1024;++h) {
      int z=t+h*256;
      stage_weight(&b[slot][z/(N/4)][z%(N/4)*4],w+(k+z/(N/4))*output+j+z%(N/4)*4);
    }
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    #pragma unroll
    for(int h=0;h<(M*K+1023)/1024;++h) {
      int r=t/(K/4)+h*(1024/K);
      if (r>=M) continue;
      LocalPack ax{};
      const int c=k+t%(K/4)*4;
      if (i+r<n) ax=*reinterpret_cast<const LocalPack*>(x+size_t(i+r)*inner+c);
      #pragma unroll
      for(int l=0;l<4;++l) a[slot][t%(K/4)*4+l][r]=ax.value[l];
    }
  };
  stage(0,0);
  #pragma unroll 2
  for(int k=0;k<inner;k+=K) {
    int slot=(k/K)&1;
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    // Publish the current tile and finish all reads of the other buffer
    // before reusing it. The next weight copy overlaps the current FMAs.
    __syncthreads();
    if(k+K<inner) stage(k+K,slot^1);
    #pragma unroll
    for(int l=0;l<K;l++) {
      float ar[8],br[8];
      #pragma unroll
      for(int m=0;m<8;m++) {
        ar[m]=a[slot][l][u+m%4+m/4*du];
        br[m]=b[slot][l][v+m%4+m/4*dv];
      }
      #pragma unroll
      for(int m=0;m<8;m++) {
        #pragma unroll
        for(int q=0;q<8;q++) acc[m][q]+=ar[m]*br[q];
      }
    }
  }
  #pragma unroll
  for (int m=0;m<8;m++) {
    int r=i+u+m%4+m/4*du;
    if(r>=n) continue;
    if constexpr(norm_grad) {
      // The row guard is warp-uniform here. Keep both four-channel packs
      // in registers across the reduction, then add the residual gradient.
      float dot=0.f;
      LocalPack values[2],weights[2];
      #pragma unroll
      for(int p=0;p<2;++p) {
        int c=v+p*128;
        values[p]=*reinterpret_cast<const LocalPack*>(input+size_t(r)*256+c);
        weights[p]=*reinterpret_cast<const LocalPack*>(gamma+c);
        for(int l=0;l<4;++l) dot+=values[p].value[l]*weights[p].value[l]*acc[m][4*p+l];
      }
      dot=warp_sum(dot);
      dot=__shfl_sync(0xffffffffu,dot,0);
      float s=inverse_rms[r];
      #pragma unroll
      for(int p=0;p<2;++p) {
        size_t idx=size_t(r)*256+v+p*128;
        LocalPack z=*reinterpret_cast<const LocalPack*>(residual+idx);
        for(int l=0;l<4;++l)
          z.value[l]+=s*weights[p].value[l]*acc[m][4*p+l]-values[p].value[l]*s*s*s*dot/256;
        *reinterpret_cast<LocalPack*>(out+idx)=z;
      }
    } else {
      #pragma unroll
      for (int q=0;q<8;q+=4) {
        int c=j+v+q/4*64;
        const size_t idx=size_t(r)*output+c;
        LocalPack z;
        LocalPack add=*reinterpret_cast<const LocalPack*>(backward ? saved+idx : bias+c);
        if constexpr (contract) {
          const LocalPack skip=*reinterpret_cast<const LocalPack*>(residual+idx);
          for(int l=0;l<4;++l) z.value[l]=skip.value[l]+(acc[m][q+l]+add.value[l]);
        } else {
          for(int l=0;l<4;++l) z.value[l]=acc[m][q+l]*add.value[l];
        }
        *reinterpret_cast<LocalPack*>(out+idx)=z;
      }
    }
  }
}

template<bool backward,bool fused_norm=false,bool contract=false>
__global__ void __launch_bounds__(256,2) expand_silu(int n,const float* x,const float* w,
    const float* bias,float* saved,float* out,const float* gamma=nullptr,
    const float* inverse_rms=nullptr,const float* residual=nullptr) {
  constexpr int inner=contract ? 512 : 256;
  constexpr int output=contract ? 256 : 512;
  // A 16 x 16 thread grid computes a 128 x 128 tile in K slices of 8.
  // Transpose the input in shared memory and pad its stride by one pack.
  __shared__ float a[8][132];
  __shared__ __align__(16) float b[8][128];
  int t=threadIdx.x, i=blockIdx.y*128,j=blockIdx.x*128;
  // Each thread owns four 4 x 4 quadrants separated by 64 rows/columns.
  int u=(t/16)*4,v=(t%16)*4;
  float acc[8][8]={};
  const int r=t/2;
  // Every pair of input-loading threads owns one row for all K slices.
  const float norm_scale=fused_norm && i+r<n ? inverse_rms[i+r] : 0.f;
  #pragma unroll 1
  for (int k=0;k<inner;k+=8) {
    // Two threads fetch a row of eight inputs. Each warp loads one
    // contiguous 128-channel row of weights.
    LocalPack ax{};
    const int c=k+t%2*4;
    if (i+r<n) ax=*reinterpret_cast<const LocalPack*>(x+size_t(i+r)*inner+c);
    if constexpr (fused_norm) {
      LocalPack weight=*reinterpret_cast<const LocalPack*>(gamma+c);
      #pragma unroll
      for (int l=0;l<4;++l) ax.value[l]=ax.value[l]*norm_scale*weight.value[l];
    }
    float4 bx=*reinterpret_cast<const float4*>(w+(k+t/32)*output+j+t%32*4);
    __syncthreads();
    #pragma unroll
    for (int l=0;l<4;l++) a[t%2*4+l][r]=ax.value[l];
    *reinterpret_cast<float4*>(&b[t/32][t%32*4])=bx;
    __syncthreads();
    #pragma unroll
    for (int l=0;l<8;l++) {
      float ar[8],br[8];
      #pragma unroll
      for (int m=0;m<8;m++) {
        ar[m]=a[l][u+m%4+m/4*64];
        br[m]=b[l][v+m%4+m/4*64];
      }
      #pragma unroll
      for (int m=0;m<8;m++) {
        #pragma unroll
        for (int q=0;q<8;q++) acc[m][q]+=ar[m]*br[q];
      }
    }
  }
  #pragma unroll
  for (int m=0;m<8;m++) {
    int r=i+u+m%4+m/4*64;
    // All threads have passed the last barrier, including the padded rows.
    if (r>=n) continue;
    #pragma unroll
    for (int q=0;q<8;q+=4) {
      int c=j+v+q/4*64;
      const size_t idx=size_t(r)*output+c;
      LocalPack z,d;
      LocalPack add=*reinterpret_cast<const LocalPack*>(backward?saved+idx:bias+c);
      if constexpr (contract) {
        const LocalPack skip=*reinterpret_cast<const LocalPack*>(residual+idx);
        #pragma unroll
        for (int l=0;l<4;++l) z.value[l]=skip.value[l]+(acc[m][q+l]+add.value[l]);
      } else {
        #pragma unroll
        for (int l=0;l<4;l++) {
          float y=acc[m][q+l],h=add.value[l];
          if (backward) {
            z.value[l]=y*h;
          } else {
            float p=y+h,s=1.f/(1.f+expf(-p));
            z.value[l]=p*s;
            d.value[l]=s+p*s*(1.f-s);
          }
        }
      }
      *reinterpret_cast<LocalPack*>(out+idx)=z;
      if constexpr (!backward && !contract) *reinterpret_cast<LocalPack*>(saved+idx)=d;
    }
  }
}
#endif

// Bound the lifetime of the wide intermediate to one atom tile. The
// SiLU derivatives survive until the force pass, but the other two buffers
// can be reused immediately on the same stream.
// 170 groups of 128 atoms, tuned on sm_120. The final tile can be partial.
constexpr int local_tile=21760;
// Measured crossovers on sm_120. Test the actual tile length, including tails.
constexpr int pipeline_rows=8192, fused_adjoint_rows=16384;
bool tiled_local(const Model& m) {
  return sizeof(Real)==sizeof(float) && m.i("hidden_dim")==256 &&
         m.i("ffn_dim")==512 && m.i("activation")==1;
}

// 0 preserves the original path, 1 fuses input normalization and caches
// its inverse RMS, and 2 also uses the custom contraction epilogue.
int local_nn_mode(const Model& m,int atoms) {
  // Moon and Titan share the local residual stack before message passing.
  if (!tiled_local(m) || (m.i("state_l_max")!=0 && !m.i("message_layers"))) return 0;
  const char* mode=std::getenv(m.i("message_layers") ?
      "RUNE_MOBIUS_MESSAGE_NN" : "RUNE_MOBIUS_EARTH_NN");
  if (mode && std::strcmp(mode,"0")==0) return 0;
  if (mode) return std::strcmp(mode,"2")==0 ? 2 : 1;
  return atoms>=local_tile ? 2 : 1;
}

// Cache the SiLU derivative during the forward pass instead of
// evaluating the exponential again when propagating forces.
template<bool backward>
__global__ void local_silu(int size, Real* saved, const Real* bias, Real* wide) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=size) return;
  if (backward) {
    wide[k]*=saved[k];
  } else {
    Real x=saved[k]+bias[k%512];
    Real s=kOne/(kOne+exp(-x));
    wide[k]=x*s;
    saved[k]=s+x*s*(kOne-s);
  }
}

template<bool backward>
Tensor local_block(const Model& m, const std::string& p, const Tensor& input,
                   Tensor& saved,Tensor& inverse_rms,int nn_mode,bool pipeline,
                   const Tensor& upstream = Tensor()) {
  constexpr int h=256, f=512;
  int n=input.rows;
  const auto& norm_weight=m.t(p+".norm.weight");
  const auto& w1=m.t(p+".ffn.0.weight");
  const auto& w2=m.t(p+".ffn.2.weight");
  const auto& b1=m.t(p+".ffn.0.bias");
  const auto& b2=m.t(p+".ffn.2.bias");
  const Real eps=m.r("norm_eps");
  Tensor out(n,h,Init::uninitialized);
  // In capacity mode regenerate SiLU derivatives from the block input.
  // The same tile is reused for all atoms in both passes.
  const bool replay=m.tile_gates && m.passes_angular_states();
  Tensor tile;
  if (replay) tile=Tensor(std::min(n,local_tile),f,Init::uninitialized);
  else if (!backward) saved=Tensor(n,f,Init::uninitialized);
  if (!backward && nn_mode) inverse_rms=Tensor(n,1,Init::uninitialized);
  // Only the fallback writes the 256-channel intermediate. A short final
  // tile may still need it even when all complete tiles use fused kernels.
  int narrow_rows=std::min(n,local_tile);
  if (backward ? pipeline : nn_mode!=0) {
    const int tail=n%local_tile;
    narrow_rows=tail<(backward ? fused_adjoint_rows : 128) ? tail : 0;
  }
  Tensor narrow(narrow_rows,h,Init::uninitialized);
  Tensor wide(std::min(n,local_tile),f,Init::uninitialized);
  for (int i=0;i<n;i+=local_tile) {
    int r=std::min(local_tile,n-i);
    int blocks=(r+rows_per_block-1)/rows_per_block;
    Real* derivative=replay ? tile.data() : row(saved,i);
    if (!backward || replay) {
#ifdef MOBIUS_FP32
      if (nn_mode && !backward)
        local_inverse_rms<<<blocks,threads>>>(r,row(input,i),eps,inverse_rms.data()+i);
      if (nn_mode && r>=128) {
        expand_silu<false,true><<<dim3(f/128,(r+127)/128),256>>>(
            r,row(input,i),w1.transposed.data(),b1.data(),derivative,wide.data(),
            norm_weight.data(),inverse_rms.data()+i);
      } else
#endif
      {
        norm_kernel<false,h><<<blocks,threads>>>(r,h,row(input,i),nullptr,norm_weight.data(),eps,narrow.data());
#ifdef MOBIUS_FP32
        if (r>=128) {
          expand_silu<false><<<dim3(f/128,(r+127)/128),256>>>(
              r,narrow.data(),w1.transposed.data(),b1.data(),derivative,wide.data());
        } else
#endif
        {
          project(r,w1,narrow.data(),h,derivative,f);
          local_silu<false><<<grid(r*f),threads>>>(r*f,derivative,b1.data(),wide.data());
        }
      }
    }
    if (!backward) {
#ifdef MOBIUS_FP32
      if (pipeline && nn_mode==2 && r>=pipeline_rows) {
        earth_gemm<EarthOp::contract><<<dim3(h/128,(r+127)/128),256>>>(r,wide.data(),
            w2.transposed.data(),b2.data(),nullptr,row(out,i),nullptr,nullptr,row(input,i));
      } else if (nn_mode==2 && r>=128) {
        expand_silu<false,false,true><<<dim3(h/128,(r+127)/128),256>>>(
            r,wide.data(),w2.transposed.data(),b2.data(),nullptr,row(out,i),
            nullptr,nullptr,row(input,i));
      } else
#endif
      {
        project(r,w2,wide.data(),f,row(out,i),h);
        bias_kernel<<<grid(r*h),threads>>>(r*h,h,b2.data(),row(input,i),row(out,i));
      }
    } else {
#ifdef MOBIUS_FP32
      if (pipeline && r>=pipeline_rows) {
        earth_gemm<EarthOp::expand_grad><<<dim3(f/128,(r+127)/128),256>>>(r,row(upstream,i),
            w2.data(),nullptr,derivative,wide.data());
      } else if (r>=128) {
        expand_silu<true><<<dim3(f/128,(r+127)/128),256>>>(
            r,row(upstream,i),w2.data(),nullptr,derivative,wide.data());
      } else
#endif
      {
        project(r,w2,row(upstream,i),h,wide.data(),f,true);
        local_silu<true><<<grid(r*f),threads>>>(r*f,derivative,nullptr,wide.data());
      }
#ifdef MOBIUS_FP32
      // The 64-row warp reduction needs a larger grid to amortize its cost.
      if (pipeline && r>=fused_adjoint_rows) {
        earth_gemm<EarthOp::contract_grad><<<dim3(1,(r+63)/64),256>>>(r,wide.data(),w1.data(),nullptr,nullptr,
            row(out,i),norm_weight.data(),inverse_rms.data()+i,row(upstream,i),row(input,i));
        launch_check();
        continue;
      }
#endif
      project(r,w1,wide.data(),f,narrow.data(),h,true);
#ifdef MOBIUS_FP32
      if (nn_mode) {
        local_norm_backward<<<blocks,threads>>>(r,row(input,i),narrow.data(),norm_weight.data(),
            inverse_rms.data()+i,row(upstream,i),row(out,i));
      } else
#endif
        norm_kernel<true,h><<<blocks,threads>>>(r,h,row(input,i),narrow.data(),norm_weight.data(),
                                               eps,row(out,i),row(upstream,i));
    }
    launch_check();
  }
  return out;
}
} // namespace

struct LocalCache {
  std::vector<Tensor> input, activation_cache, inverse_rms;
  int nn_mode=0;
  bool pipeline=false;
};
Tensor local_forward(const Model& m,const Edges& e,const Tensor& q,std::shared_ptr<LocalCache>& cache) {
  cache=std::make_shared<LocalCache>();
  cache->nn_mode=local_nn_mode(m,e.atoms);
  if (cache->nn_mode) {
    const char* option=std::getenv(m.i("message_layers") ?
        "RUNE_MOBIUS_MESSAGE_PIPELINE" : "RUNE_MOBIUS_EARTH_PIPELINE");
    cache->pipeline=!option || std::strcmp(option,"0")!=0;
  }
  Tensor h=linear(scale(q,m.t("q_scaler")),m.t("input_projection.weight"));
  if(h.size()) embed_kernel<<<grid(h.size()),threads>>>(h.rows,h.cols,e.types.data(),
      m.t("element_embedding.weight").data(),m.t("input_projection.bias").data(),h.data());
  launch_check();
  for(int b=0;b<m.i("blocks");++b) {
    std::string p="residual_blocks."+std::to_string(b);
    cache->input.push_back(h);
    if (tiled_local(m)) {
      cache->activation_cache.emplace_back();
      cache->inverse_rms.emplace_back();
      h=local_block<false>(m,p,h,cache->activation_cache.back(),cache->inverse_rms.back(),
                           cache->nn_mode,cache->pipeline);
      continue;
    }
    Tensor v=norm(h,m.t(p+".norm.weight"),m.r("norm_eps"));
    Tensor pre;
    Tensor active=linear_activate(v,m.t(p+".ffn.0.weight"),m.t(p+".ffn.0.bias"),m.i("activation"),pre);
    cache->activation_cache.push_back(pre);
    h=linear(active,m.t(p+".ffn.2.weight"),m.t(p+".ffn.2.bias"),h);
  }
  return h;
}
Tensor local_backward(const Model& m,const LocalCache& cache,const Tensor& upstream) {
  Tensor dh=upstream;
  for(int b=m.i("blocks")-1;b>=0;--b) {
    std::string p="residual_blocks."+std::to_string(b);
    if (tiled_local(m)) {
      Tensor saved=cache.activation_cache[b],inverse_rms=cache.inverse_rms[b];
      dh=local_block<true>(m,p,cache.input[b],saved,inverse_rms,cache.nn_mode,cache.pipeline,dh);
      continue;
    }
    Tensor d=linear_backward(dh,m.t(p+".ffn.2.weight"));
    d=activate_backward(cache.activation_cache[b],d,m.i("activation"));
    d=linear_backward(d,m.t(p+".ffn.0.weight"));
    dh=add(dh,norm_backward(cache.input[b],d,m.t(p+".norm.weight"),m.r("norm_eps")));
  }
  return scale(linear_backward(dh,m.t("input_projection.weight")),m.t("q_scaler"));
}
struct ReadoutCache { Tensor gradient; };
Tensor readout_forward(const Model& m,const Edges& e,const Tensor& h,std::shared_ptr<ReadoutCache>& cache) {
  if(m.t("output_norm.weight").size()!=size_t(h.cols) || !h.cols)
    throw std::runtime_error("Möbius norm dimension mismatch");
  cache=std::make_shared<ReadoutCache>();
  cache->gradient=Tensor(h.rows,h.cols,Init::uninitialized);
  Tensor energy(h.rows,1,Init::uninitialized);
  if(h.rows) readout_kernel<<<(h.rows+rows_per_block-1)/rows_per_block,threads>>>(h.rows,h.cols,e.types.data(),h.data(),m.t("output_norm.weight").data(),m.r("norm_eps"),m.t("energy_heads.weight").data(),m.t("energy_heads.bias").data(),energy.data(),cache->gradient.data());
  launch_check(); return energy;
}
Tensor readout_backward(const Model&,const Edges&,const ReadoutCache& cache) {
  return cache.gradient;
}
} // namespace mobius_native
