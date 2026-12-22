#include "kernels.cuh"
#include <cmath>
#include <algorithm>
#ifdef MOBIUS_FP32
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#endif

namespace mobius_native {
namespace {
#include "zbl.cuh"
constexpr int threads=128;
// The screening length and Coulomb prefactor depend only on the two species.
__global__ void zbl_pairs(int nt, const Real* numbers, double2* constants) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=nt*nt) return;
  double a=numbers[k/nt], b=numbers[k%nt];
  constants[k]=make_double2((pow(a,0.23)+pow(b,0.23))*2.134563,14.399645*a*b);
}

// Group the few short edges into full warps before evaluating the stiff
// exponential and switching terms. Keep the count on the device.
__global__ void select_zbl(int count, const Real* vectors, double outer2, int* list) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  if (e>=count) return;
  double x=vectors[3*e], y=vectors[3*e+1], z=vectors[3*e+2];
  if (x*x+y*y+z*z<=outer2) {
    int slot=atomicAdd(list,1);
    list[1+slot]=e;
  }
}

__global__ void zbl_kernel(int edges, int ntypes, bool flexible, double inner, double outer,
                           const int* center, const int* neighbor, const int* types,
                           const Real* vectors, const double2* constants, const int* list,
                           const Real* universal, const Real* pairs,
                           Real* energy, Real* gradient) {
  int edge=blockIdx.x*blockDim.x+threadIdx.x;
  if(edge>=(list ? list[0] : edges)) return;
  if(list) edge=list[1+edge];
  const int i=center[edge], j=neighbor[edge], ti=types[i], tj=types[j];
  // ZBL is a stiff short-range term evaluated per edge, so its arithmetic
  // stays double; only the tensors it reads and writes are working precision.
  const double x=vectors[3*edge],y=vectors[3*edge+1],z=vectors[3*edge+2];
  const double raw_r=sqrt(x*x+y*y+z*z), r=fmax(raw_r,1.e-12);
  const Real* coeff=universal;
  if(flexible) {
    int low=min(ti,tj), high=max(ti,tj);
    int pair=low*ntypes-low*(low-1)/2+high-low;
    const Real* p=pairs+10*pair;
    inner=p[0]; outer=p[1]; coeff=p+2;
  }
  if(r>=outer) return;
  Real contribution;
  const double dr=zbl_derivative(raw_r,r,inner,outer,coeff,constants[ti*ntypes+tj],contribution);
  atomicAdd(energy+i,contribution);
  gradient[3*edge]+=dr*x;
  gradient[3*edge+1]+=dr*y;
  gradient[3*edge+2]+=dr*z;
}
__global__ void energy_kernel(int n,const Real* energy,double* potential,const int* order) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) potential[order ? order[i] : i]+=double(energy[i]);
}
#ifdef MOBIUS_FP32
__global__ void count_incoming(int count,const int* neighbor,int* rows) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  if (e<count) atomicAdd(rows+neighbor[e],1);
}

__global__ void index_incoming(int count,const int* neighbor,int* rows,int* incoming) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  // Inclusive scan gives each row's exclusive end. Fill backwards so the
  // same counters become row starts, leaving rows[atoms] equal to count.
  if (e<count) incoming[atomicSub(rows+neighbor[e],1)-1]=e;
}

// A group owns one atom. Its outgoing edges are already contiguous by
// center. Gather the incoming gradients and virials using the original
// directed edge vectors, including any periodic image shifts.
template<int width,bool per_atom=true>
__global__ void gather_force(int atoms,const int* offsets,const int* rows,const int* incoming,
    const Real* vectors,const Real* gradient,double* forces,double* virial,const int* output_index) {
  int i=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;
  int lane=threadIdx.x%width;
  if (i>=atoms) return;
  constexpr int outputs=per_atom ? 12 : 3;
  double sum[outputs]={};
  for (int e=offsets[i]+lane;e<offsets[i+1];e+=width) {
    #pragma unroll
    for (int a=0;a<3;++a) sum[a]+=gradient[3*e+a];
  }
  for (int p=rows[i]+lane;p<rows[i+1];p+=width) {
    int e=incoming[p];
    #pragma unroll
    for (int a=0;a<3;++a) {
      sum[a]-=gradient[3*e+a];
      if constexpr (per_atom) {
        #pragma unroll
        for (int b=0;b<3;++b)
          sum[3+3*a+b]-=double(vectors[3*e+a]*gradient[3*e+b]);
      }
    }
  }
  // Only this group participates, including in a partly occupied warp.
  const unsigned mask=((1u<<width)-1)<<(threadIdx.x%32-lane);
  #pragma unroll
  for (int delta=width/2;delta;delta/=2) {
    #pragma unroll
    for (int k=0;k<outputs;++k)
      sum[k]+=__shfl_down_sync(mask,sum[k],delta,width);
  }
  if (!lane) {
    if (output_index) i=output_index[i];
    for (int a=0;a<3;++a) forces[a*atoms+i]+=sum[a];
    // Map row-major -r (x) g to GPUMD's xx,yy,zz,xy,xz,yz,yx,zx,zy.
    if constexpr (per_atom) {
      const int order[9]={0,4,8,1,2,5,3,6,7};
      for (int k=0;k<9;++k) virial[k*atoms+i]+=sum[3+order[k]];
    }
  }
}

// GPUMD still owns a zeroed 9 x N virial array. On explicitly permitted
// total-only steps, put each block's partial tensor into its own slot so
// the normal thermo reduction yields the total. Use contiguous edge loads
// and preserve per-edge FP32 products with double accumulation.
constexpr int virial_threads=256;
__global__ void reduce_total_virial(int edges,int atoms,const Real* vectors,
                                   const Real* gradient,double* virial) {
  constexpr int warps=virial_threads/32;
  __shared__ double partial[9][warps];
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
  const int a[9]={0,1,2,0,0,1,1,2,2};
  const int b[9]={0,1,2,1,2,2,0,0,1};
  double sum[9]={};
  for (size_t e=size_t(blockIdx.x)*blockDim.x+threadIdx.x;e<size_t(edges);
       e+=size_t(gridDim.x)*blockDim.x) {
    const Real* r=vectors+3*e;
    const Real* g=gradient+3*e;
    #pragma unroll
    for (int k=0;k<9;++k) sum[k]-=double(r[a[k]]*g[b[k]]);
  }
  #pragma unroll
  for (int k=0;k<9;++k) {
    #pragma unroll
    for (int delta=16;delta;delta/=2)
      sum[k]+=__shfl_down_sync(0xffffffffu,sum[k],delta);
    if (!lane) partial[k][warp]=sum[k];
  }
  __syncthreads();
  if (threadIdx.x<9) {
    const int k=threadIdx.x;
    double total=0.;
    #pragma unroll
    for (int w=0;w<warps;++w) total+=partial[k][w];
    virial[size_t(k)*atoms+blockIdx.x]+=total;
  }
}
#endif

template<bool per_atom=true>
__global__ void force_kernel(int edges,int n,const int* center,const int* neighbor,
                             const Real* vectors,const Real* gradient,
                             double* forces,double* virial,const int* output_index) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  if(e>=edges) return;
  int i=center[e],j=neighbor[e];
  if (output_index) { i=output_index[i]; j=output_index[j]; }
  for(int a=0;a<3;++a) {
    // Per-edge products stay in the working precision; the reduction over
    // edges into each atom's force is double in both builds.
    const double g=gradient[3*e+a];
    atomicAdd(forces+a*n+i,g);
    atomicAdd(forces+a*n+j,-g);
  }
  // GPUMD uses -r (x) g, the transpose of RUNE's atomic convention,
  // stored as xx,yy,zz,xy,xz,yz,yx,zx,zy in nine atom arrays.
  if constexpr (per_atom) {
    const int a[9]={0,1,2,0,0,1,1,2,2};
    const int b[9]={0,1,2,1,2,2,0,0,1};
    for(int k=0;k<9;++k)
      atomicAdd(virial+k*n+j,-double(vectors[3*e+a[k]]*gradient[3*e+b[k]]));
  }
}
} // namespace
void prepare_zbl(Model& m) {
  if (!m.i("zbl_enabled")) return;
  const int nt=m.i("n_types");
  m.zbl_constants.resize(nt*nt,Init::uninitialized);
  zbl_pairs<<<(nt*nt+threads-1)/threads,threads>>>(nt,m.t("zbl.atomic_numbers").data(),
      m.zbl_constants.data());
  launch_check();
}
void add_zbl(const Model& m,const Edges& e,Tensor& energy,Tensor& gradient) {
  if(!m.i("zbl_enabled") || !e.count) return;
  Buffer<int> list;
#ifdef MOBIUS_FP32
  // Flexible potentials supply separate outer radii for each pair.
  if (!m.i("zbl_flexible") && e.count>=4096) {
    list.resize(size_t(e.count)+1,Init::uninitialized);
    cuda_check(cudaMemset(list.data(),0,sizeof(int)));
    double outer=m.r("zbl_rc_outer");
    select_zbl<<<(e.count+threads-1)/threads,threads>>>(e.count,e.vectors.data(),
        outer*outer,list.data());
    launch_check();
  }
#endif
  zbl_kernel<<<(e.count+threads-1)/threads,threads>>>(e.count,m.i("n_types"),m.i("zbl_flexible"),
      m.r("zbl_rc_inner"),m.r("zbl_rc_outer"),e.center.data(),e.neighbor.data(),e.types.data(),
      e.vectors.data(),m.zbl_constants.data(),list.data(),m.t("zbl.universal_coefficients").data(),
      m.t("zbl.pair_parameters").data(),energy.data(),gradient.data());
  launch_check();
}
void accumulate_outputs(const Edges& e,const Tensor& energy,const Tensor& gradient,
                        double* potential,double* forces,double* virial,bool total_virial) {
  if(e.atoms) energy_kernel<<<(e.atoms+threads-1)/threads,threads>>>(e.atoms,energy.data(),potential,e.output_index);
#ifdef MOBIUS_FP32
  if (total_virial && e.count) {
    const int grid=std::min({e.atoms,1024,(e.count-1)/virial_threads+1});
    reduce_total_virial<<<grid,virial_threads>>>(e.count,e.atoms,e.vectors.data(),
        gradient.data(),virial);
    launch_check();
  }
  // Building the incoming CSR costs more than scattering on short lists.
  // Rebuild it from actual edges since equal counts can hide neighbor swaps.
  constexpr int gather_threshold=1<<18;
  if (e.count>=gather_threshold && e.count/e.atoms>=16 && active_scratch_pool()) {
    Buffer<int> rows=e.offsets, incoming=e.reverse;
    if (!incoming.size()) {
      rows=Buffer<int>(size_t(e.atoms)+1);
      incoming.resize(e.count,Init::uninitialized);
      int grid=(e.count+threads-1)/threads;
      count_incoming<<<grid,threads>>>(e.count,e.neighbor.data(),rows.data());
      launch_check();
      ScratchAllocator allocator(active_scratch_pool());
      thrust::inclusive_scan(thrust::cuda::par(allocator),rows.data(),rows.data()+e.atoms+1,rows.data());
      index_incoming<<<grid,threads>>>(e.count,e.neighbor.data(),rows.data(),incoming.data());
    }
    constexpr int width=8, per_block=threads/width;
    if (total_virial)
      gather_force<width,false><<<(e.atoms+per_block-1)/per_block,threads>>>(e.atoms,e.offsets.data(),
          rows.data(),incoming.data(),e.vectors.data(),gradient.data(),forces,virial,e.output_index);
    else
      gather_force<width><<<(e.atoms+per_block-1)/per_block,threads>>>(e.atoms,e.offsets.data(),
          rows.data(),incoming.data(),e.vectors.data(),gradient.data(),forces,virial,e.output_index);
    launch_check();
    return;
  }
#endif
  if(e.count) {
#ifdef MOBIUS_FP32
    if (total_virial)
      force_kernel<false><<<(e.count+threads-1)/threads,threads>>>(e.count,e.atoms,e.center.data(),
          e.neighbor.data(),e.vectors.data(),gradient.data(),forces,virial,e.output_index);
    else
#endif
      force_kernel<true><<<(e.count+threads-1)/threads,threads>>>(e.count,e.atoms,e.center.data(),
          e.neighbor.data(),e.vectors.data(),gradient.data(),forces,virial,e.output_index);
  }
  launch_check();
}
} // namespace mobius_native
