// Persistent angular channels: all m components of each angular order share
// channel maps and scalar gates. Store directions and their adjoints as
// [atom, component, channel] so adjacent channels access contiguous words.
// Descriptor moments retain their [atom, radial, component] layout.
#include "kernels.cuh"
#include <cmath>
#include <algorithm>
#include <type_traits>

namespace mobius_native {
namespace {
constexpr int threads=128;
int blocks(size_t n) { return int((n+threads-1)/threads); }

__global__ void encoder_kernel(int atoms,int radial,int channels,int source_m,
    int target_m,int order,const Real* source,const Real* scale,
    const Real* weight,Real* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1, start=order*order-1;
  if(k>=size_t(atoms)*channels*width) return;
  int angular=(k/channels)%width+start,c=k%channels,i=k/(width*channels);
  Real sum=0;
  for(int n=0;n<radial;++n)
    sum+=source[(size_t(i)*radial+n)*source_m+angular]*weight[size_t(c)*radial+n];
  target[(size_t(i)*target_m+angular)*channels+c]=sum*scale[angular];
}

__global__ void encoder_backward_kernel(int atoms,int radial,int channels,int source_m,
    int target_m,int order,const Real* dtarget,const Real* scale,
    const Real* weight,Real* dsource) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1,start=order*order-1;
  if(k>=size_t(atoms)*radial*width) return;
  int angular=k%width+start,n=(k/width)%radial,i=k/(width*radial);
  Real sum=0;
  for(int c=0;c<channels;++c)
    sum+=dtarget[(size_t(i)*target_m+angular)*channels+c]*weight[size_t(c)*radial+n];
  dsource[(size_t(i)*radial+n)*source_m+angular]=sum*scale[angular];
}

__global__ void direction_mix_kernel(int atoms,int channels,int components,int order,
    bool transpose,const Real* source,const Real* weight,Real* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1,start=order*order-1;
  // Transpose the forward channel matrix once per block. Padding avoids
  // bank conflicts when the warp reads a column of this shared tile.
  __shared__ Real tile[32][33];
  if (channels==32 && !transpose) {
    for (int idx=threadIdx.x; idx<32*32; idx+=blockDim.x)
      tile[idx/32][idx%32]=weight[idx];
    __syncthreads();
  }
  if(k>=size_t(atoms)*channels*width) return;
  int angular=(k/channels)%width+start,c=k%channels,i=k/(width*channels);
  Real sum=0;
  if (channels==32 && (!transpose || sizeof(Real)==sizeof(float))) {
    #pragma unroll
    for(int b=0;b<32;++b)
      sum+=source[(size_t(i)*components+angular)*32+b]*(transpose ? weight[b*32+c] : tile[c][b]);
  } else {
    for(int b=0;b<channels;++b)
      sum+=source[(size_t(i)*components+angular)*channels+b]*
        weight[transpose?size_t(b)*channels+c:size_t(c)*channels+b];
  }
  const size_t index=(size_t(i)*components+angular)*channels+c;
  // In reverse, add the transport gradient directly to the residual.
  if (transpose) target[index]+=sum;
  else target[index]=sum;
}

template<class Launch>
void four_orders(Launch launch) {
  launch(std::integral_constant<int,1>{});
  launch(std::integral_constant<int,2>{});
  launch(std::integral_constant<int,3>{});
  launch(std::integral_constant<int,4>{});
}

// Group equal orders to unroll the component loop and issue independent
// loads together. Other model shapes keep the runtime order loop.
template<int lanes=32,class Launch>
void launch_orders(int edges,int channels,int maximum,Launch launch,int batch=1) {
  constexpr int specialized_channels=lanes==16 ? 9 : 32;
  if (sizeof(Real)==sizeof(float) && channels==specialized_channels && maximum==4) {
    int grid=blocks(((size_t(edges)+batch-1)/batch)*lanes);
    four_orders([&](auto order) { launch(order,grid); });
  } else launch(std::integral_constant<int,0>{},blocks(size_t(edges)*maximum*channels));
}

template<int order>
__global__ void probes_kernel(int count,int channels,int maximum,int components,
    const int* __restrict__ center,const int* __restrict__ neighbor,
    const Real* __restrict__ direction,const Real* __restrict__ harmonics,
    Real* probes,int stride) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (order) { channels=32; maximum=4; components=24; }
  if(k>=size_t(count)*(order ? 1 : maximum)*channels) return;
  const int c=k%channels, l=order ? order : (k/channels)%maximum+1;
  const int e=order ? k/32 : k/(maximum*channels);
  Real pc=0,pn=0;
  for(int a=l*l-1;a<(l+1)*(l+1)-1;++a) {
    Real y=harmonics[size_t(e)*components+a];
    pc+=direction[(size_t(center[e])*components+a)*channels+c]*y;
    pn+=direction[(size_t(neighbor[e])*components+a)*channels+c]*y;
  }
  const int width=maximum*channels;
  const size_t out=size_t(e)*stride+(l-1)*channels+c;
  probes[out]=pc; probes[out+width]=(l%2?-kOne:kOne)*pn;
}

// Each lane owns a channel of one center and order. Accumulate all
// magnetic components in registers and write the residual just once.
template<int order>
__device__ void sum_direction_row(int i,int first,int last,const int* offsets,const int* neighbor,
    const Real* mixed,const Real* harmonics,const Real* logits,const Real* cutoff,
    const Real* direction,Real* target,int harmonic_first=0) {
  constexpr int width=2*order+1, start=order*order-1;
  const int c=threadIdx.x%32;
  const size_t out=(size_t(i)*24+start)*32+c;
  Real sum[width];
  #pragma unroll
  for (int m=0;m<width;++m) sum[m]=direction[out+32*m];
  for (int e=max(first,offsets[i]);e<min(last,offsets[i+1]);++e) {
    const size_t gate=size_t(e-first)*256+(order-1)*32+c;
    const Real a=tanh(logits[gate]), b=tanh(logits[gate+128]);
    const size_t in=(size_t(neighbor[e])*24+start)*32+c;
    #pragma unroll
    for (int m=0;m<width;++m)
      sum[m]+=cutoff[e]*(a*mixed[in+32*m]+b*harmonics[size_t(e-harmonic_first)*24+start+m]);
  }
  #pragma unroll
  for (int m=0;m<width;++m) target[out+32*m]=sum[m];
}


template<int order,bool tiled=false>
__global__ void direction_sum_kernel(int atoms,const int* offsets,const int* neighbor,
    const Real* mixed,const Real* harmonics,const Real* logits,const Real* cutoff,
    const Real* direction,Real* target,const int* center=nullptr,int first=0,int last=0,
    int harmonic_first=0) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (!tiled) {
    if (i<atoms) sum_direction_row<order>(i,0,offsets[i+1],offsets,neighbor,mixed,
                                        harmonics,logits,cutoff,direction,target);
    return;
  }
  // A tile may split a center. Continue its sum in edge order. Empty
  // centers retain the residual copied before the first launch.
  const int end=center[last-1]+1;
  for (i+=center[first];i<end;i+=gridDim.x*(blockDim.x/32))
    sum_direction_row<order>(i,first,last,offsets,neighbor,mixed,harmonics,logits,
                             cutoff,target,target,harmonic_first);
}

__global__ void direction_update_kernel(int count,int channels,int maximum,int components,
    const int* center,const int* neighbor,const Real* mixed,const Real* harmonics,
    const Real* logits,const Real* cutoff,Real* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(count)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,e=k/(maximum*channels);
  int angular_width=maximum*channels,offset=(l-1)*channels+c;
  const size_t index = size_t(e)*2*angular_width+offset;
  Real a=tanh(logits[index]);
  Real b=tanh(logits[index+angular_width]);
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    Real message=cutoff[e]*(a*mixed[(size_t(neighbor[e])*components+m)*channels+c]
      +b*harmonics[size_t(e)*components+m]);
    atomicAdd(target+(size_t(center[e])*components+m)*channels+c,message);
  }
}

__global__ void invariants_kernel(int atoms,int channels,int maximum,int components,
    const Real* direction,Real* invariants) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(atoms)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,i=k/(maximum*channels);
  Real sum=0;
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    Real v=direction[(size_t(i)*components+m)*channels+c]; sum+=v*v;
  }
  invariants[k]=sum;
}

template <bool Accumulate>
__global__ void invariants_backward_kernel(int atoms,int channels,int maximum,int components,
    const Real* direction,const Real* dinvariants,const Real* downstream,Real* result) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(atoms)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,i=k/(maximum*channels);
  const Real grad=dinvariants[k];
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    size_t index=(size_t(i)*components+m)*channels+c;
    if (Accumulate)
      result[index]=downstream[index]+kTwo*direction[index]*grad;
    else
      result[index]=kTwo*direction[index]*grad;
  }
}

template<int order>
__global__ void direction_update_backward_kernel(int count,int channels,int maximum,
    int components,const int* __restrict__ center,const int* __restrict__ neighbor,
    const Real* __restrict__ mixed,const Real* __restrict__ harmonics,
    Real* __restrict__ logits,const Real* __restrict__ cutoff,const Real* __restrict__ dtarget,
    Real* dmixed,Real* dharmonics,Real* dcutoff) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (order) { channels=32; maximum=4; components=24; }
  if(k>=size_t(count)*(order ? 1 : maximum)*channels) return;
  const int c=k%channels, l=order ? order : (k/channels)%maximum+1;
  const int e=order ? k/32 : k/(maximum*channels);
  int aw=maximum*channels,offset=(l-1)*channels+c;
  size_t ia=size_t(e)*2*aw+offset,ib=ia+aw;
  Real a=tanh(logits[ia]),b=tanh(logits[ib]),da=0,db=0;
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    size_t node=(size_t(neighbor[e])*components+m)*channels+c;
    size_t edge=size_t(e)*components+m;
    Real grad=dtarget[(size_t(center[e])*components+m)*channels+c];
    da+=grad*mixed[node]; db+=grad*harmonics[edge];
    atomicAdd(dmixed+node,cutoff[e]*a*grad);
    add_over_channels(dharmonics+edge,cutoff[e]*b*grad,channels);
  }
  logits[ia]=cutoff[e]*da*(kOne-a*a);
  logits[ib]=cutoff[e]*db*(kOne-b*b);
  add_over_channels(dcutoff+e,a*da+b*db,channels);
}

// Adjacent edges usually share a center. Each warp flushes its partial
// sum at a center change or the end of its batch, including partial tiles.
constexpr int probe_batch=4;
template<int order,int lanes,bool gather>
__global__ void probes_backward_kernel(int count,int channels,int maximum,int components,
    const int* __restrict__ center,const int* __restrict__ neighbor,
    const Real* __restrict__ direction,const Real* __restrict__ harmonics,
    const Real* __restrict__ probes,int stride,Real* ddirection,Real* dharmonics,const int* reverse,int base) {
  constexpr int batch=order ? probe_batch : 1;
  constexpr int width=order ? (2*order+1) : 1;
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (order) { channels=lanes==16 ? 9 : 32; maximum=4; components=24; }
  int c=order ? k%lanes : k%channels,l=order ? order : (k/channels)%maximum+1;
  int first=order ? k/lanes*batch : k/(maximum*channels);
  if (first>=count) return;
  int aw=maximum*channels, start=l*l-1;
  Real sum[width]={};
  for (int e=first; e<min(first+batch,count); ++e) {
    const size_t in_row=size_t(e)*stride+(l-1)*channels+c;
    Real dc=c<channels ? probes[in_row] : kZero;
    Real dn=c<channels ? probes[in_row+aw]*(l%2?-kOne:kOne) : kZero;
    // For j -> i in this tile, its neighbor contribution to i uses
    // (-1)^l Y_l(-r) = Y_l(r). Combine it with the center coefficient.
    // Cross-tile pairs scatter as usual. Each directed harmonic still
    // gets its own derivative from the uncombined coefficients.
    const int partner=gather ? reverse[e]-base : -1;
    const bool local=unsigned(partner)<unsigned(count);
    const Real combined=dc+(local && c<channels ? probes[size_t(partner)*stride+(l-1)*channels+c+aw] : kZero);
    bool flush=(e+1==first+batch || e+1==count || center[e]!=center[e+1]);
    for(int m=start;m<(l+1)*(l+1)-1;++m) {
      size_t ic=(size_t(center[e])*components+m)*channels+c;
      size_t in=(size_t(neighbor[e])*components+m)*channels+c;
      size_t iy=size_t(e)*components+m;
      if (order) {
        sum[m-start]+=combined*harmonics[iy];
        if (flush && c<channels) {
          atomicAdd(ddirection+ic,sum[m-start]);
          sum[m-start]=0;
        }
      } else atomicAdd(ddirection+ic,dc*harmonics[iy]);
      if(!local && c<channels) atomicAdd(ddirection+in,dn*harmonics[iy]);
      Real dy=c<channels ? dc*direction[ic]+dn*direction[in] : kZero;
      // A half warp owns all nine channels of a compact edge/order.
      // The seven extra lanes participate in the reduction with zeros.
      if (order && lanes==16) {
        unsigned mask=0xffffu << (threadIdx.x & 16);
        for (int delta=8; delta; delta/=2) dy+=__shfl_down_sync(mask,dy,delta,16);
        if (!c) dharmonics[iy]+=dy;
      } else if (order) {
        // Each edge and order is owned by one warp, even in the last batch.
        dy=warp_sum(dy);
        if (!c) dharmonics[iy]+=dy;
      } else add_over_channels(dharmonics+iy,dy,channels);
    }
  }
}
} // namespace

void write_probes(const Edges& e,int first,int rows,int channels,int order,
    const Tensor& direction,const Tensor& harmonics,Real* probes,int stride,bool local_harmonics) {
  launch_orders(rows,channels,order,[&](auto tag,int grid) {
    probes_kernel<decltype(tag)::value><<<grid,threads>>>(rows,channels,order,
        harmonics.cols,e.center.data()+first,e.neighbor.data()+first,direction.data(),
        harmonics.data()+size_t(local_harmonics ? 0 : first)*harmonics.cols,probes,stride);
  });
  launch_check();
}

void backward_probes(const Edges& e,int first,int rows,int channels,int order,
    const Tensor& direction,const Tensor& harmonics,const Real* probes,int stride,
    Tensor& ddirection,Tensor& dharmonics,bool local_harmonics) {
  const size_t offset=size_t(local_harmonics ? 0 : first)*harmonics.cols;
  auto launch=[&](auto width) {
    constexpr int lanes=decltype(width)::value;
    launch_orders<lanes>(rows,channels,order,[&](auto tag,int grid) {
      auto run=[&](auto mode,const int* reverse) {
        probes_backward_kernel<decltype(tag)::value,lanes,decltype(mode)::value>
            <<<grid,threads>>>(rows,channels,order,harmonics.cols,e.center.data()+first,
                e.neighbor.data()+first,direction.data(),harmonics.data()+offset,probes,
                stride,ddirection.data(),dharmonics.data()+offset,reverse,first);
      };
#ifdef MOBIUS_FP32
      if (e.reverse.size() && decltype(tag)::value)
        run(std::true_type{},e.reverse.data()+first);
      else
#endif
        run(std::false_type{},nullptr);
    },probe_batch);
  };
  if (channels==9) launch(std::integral_constant<int,16>{});
  else launch(std::integral_constant<int,32>{});
  launch_check();
}

Tensor direction_forward(const Model& m,const Tensor& moments) {
  int radial=m.i("n_desc_angular"),channels=m.i("angular_channels");
  int maximum=m.i("state_l_max"),source_m=moments.cols/radial;
  int target_m=maximum*(maximum+2);
  Tensor result(moments.rows,channels*target_m,Init::uninitialized);
  for(int l=1;l<=maximum;++l) if(moments.rows) {
    encoder_kernel<<<blocks(size_t(moments.rows)*channels*(2*l+1)),threads>>>(moments.rows,
      radial,channels,source_m,target_m,l,moments.data(),m.t("desc.orthonormal_scale").data(),
      m.t("direction_encoder.projections."+std::to_string(l-1)+".weight").data(),result.data());
    launch_check();
  }
  return result;
}

Tensor direction_backward(const Model& m,const Tensor& ddirection) {
  int radial=m.i("n_desc_angular"),channels=m.i("angular_channels");
  int maximum=m.i("state_l_max"),descriptor_l=m.i("l_max");
  int source_m=descriptor_l*(descriptor_l+2),target_m=maximum*(maximum+2);
  // Orders above state_l_max are absent from the direction encoder and
  // therefore have zero adjoints in the full descriptor moment tensor.
  Tensor result(ddirection.rows,radial*source_m,
    maximum==descriptor_l ? Init::uninitialized : Init::zero);
  for(int l=1;l<=maximum;++l) if(ddirection.rows) {
    encoder_backward_kernel<<<blocks(size_t(ddirection.rows)*radial*(2*l+1)),threads>>>(ddirection.rows,
      radial,channels,source_m,target_m,l,ddirection.data(),m.t("desc.orthonormal_scale").data(),
      m.t("direction_encoder.projections."+std::to_string(l-1)+".weight").data(),result.data());
    launch_check();
  }
  return result;
}

#ifdef MOBIUS_FP32
// Without angular messages only the squared norms of the projections
// leave this kernel. Recompute the projections from the saved descriptor
// moments on the force pass, avoiding two 24 x 32 tensors per atom.
template<int order, bool backward>
__global__ void local_projection(int atoms, const Real* moments, const Real* scale,
    const Real* weight, const Real* dinvariants, Real* output) {
  constexpr int start=order*order-1, width=2*order+1;
  __shared__ Real adjoint[threads/32][width][33];
  __shared__ Real projection[32*9];
  if (backward) {
    for (int k=threadIdx.x;k<32*9;k+=threads) projection[k]=weight[k];
    __syncthreads();
  }
  int warp=threadIdx.x/32;
  int atom=blockIdx.x*(blockDim.x/32)+warp;
  if (atom>=atoms) return;
  int lane=threadIdx.x%32;
  size_t index=(size_t(atom)*4+order-1)*32+lane;
  Real w[9], norm=0;
  #pragma unroll
  for (int n=0;n<9;++n) w[n]=weight[lane*9+n];
  #pragma unroll
  for (int m=start;m<start+width;++m) {
    Real v=0;
    #pragma unroll
    for (int n=0;n<9;++n) v+=moments[(size_t(atom)*9+n)*24+m]*w[n];
    v*=scale[m];
    if (backward) {
      adjoint[warp][m-start][lane]=kTwo*v*dinvariants[index];
    } else norm+=v*v;
  }
  if (backward) {
    __syncwarp();
    for (int j=lane;j<9*width;j+=32) {
      int n=j/width, m=j%width;
      Real sum=0;
      #pragma unroll
      for (int c=0;c<32;++c) sum+=adjoint[warp][m][c]*projection[c*9+n];
      output[(size_t(atom)*9+n)*24+start+m]=sum*scale[start+m];
    }
  }
  if (!backward) output[index]=norm;
}

template<bool backward>
void local_projections(const Model& model,const Tensor& moments,const Real* gradient,Real* out) {
  if (!moments.rows) return;
  auto launch=[&](auto tag) {
    constexpr int l=decltype(tag)::value;
    local_projection<l,backward><<<blocks(size_t(moments.rows)*32),threads>>>(moments.rows,
        moments.data(),model.t("desc.orthonormal_scale").data(),
        model.t("direction_encoder.projections."+std::to_string(l-1)+".weight").data(),
        gradient,out);
  };
  launch(std::integral_constant<int,1>{});
  launch(std::integral_constant<int,2>{});
  launch(std::integral_constant<int,3>{});
  launch(std::integral_constant<int,4>{});
  launch_check();
}
#endif

struct LocalEquivariantCache {
  Tensor direction, update_pre, moments;
};

Tensor local_equivariant_forward(const Model& model, const Tensor& hidden, const Tensor& moments,
                                 std::shared_ptr<LocalEquivariantCache>& state, Tensor* direction) {
  state = std::make_shared<LocalEquivariantCache>();
  const int channels = model.i("angular_channels");
  const int order = model.i("state_l_max");
  const int components = order * (order + 2);
  const int activation = model.i("activation");
  Tensor invariants(hidden.rows, order * channels, Init::uninitialized);
#ifdef MOBIUS_FP32
  if (!model.passes_angular_states() && channels==32 && order==4 &&
      model.i("n_desc_angular")==9 && model.i("l_max")==4) {
    state->moments=moments;
    local_projections<false>(model,moments,nullptr,invariants.data());
  } else
#endif
  if (invariants.size()) {
    state->direction = direction_forward(model, moments);
    if (direction) *direction = state->direction;
    invariants_kernel<<<blocks(invariants.size()), threads>>>(hidden.rows, channels, order,
        components, state->direction.data(), invariants.data());
    launch_check();
  }
  Tensor active = linear_activate(invariants, model.t("local_equivariant_update.update.0.weight"),
      model.t("local_equivariant_update.update.0.bias"), activation, state->update_pre);
  return linear(active, model.t("local_equivariant_update.update.2.weight"),
                model.t("local_equivariant_update.update.2.bias"), hidden);
}

Tensor local_equivariant_backward(const Model& model, const LocalEquivariantCache& state,
                                  const Tensor& dh, const Tensor* downstream_direction) {
  const int channels = model.i("angular_channels");
  const int order = model.i("state_l_max");
  const int components = order * (order + 2);
  const int activation = model.i("activation");
  Tensor dactive = linear_backward(dh, model.t("local_equivariant_update.update.2.weight"));
  Tensor dpre = activate_backward(state.update_pre, dactive, activation);
  Tensor dinvariants = linear_backward(dpre, model.t("local_equivariant_update.update.0.weight"));
#ifdef MOBIUS_FP32
  if (state.moments.size()) {
    Tensor result(state.moments.rows,state.moments.cols,Init::uninitialized);
    local_projections<true>(model,state.moments,dinvariants.data(),result.data());
    return result;
  }
#endif
  Tensor ddirection(state.direction.rows, state.direction.cols, Init::uninitialized);
  if (dinvariants.size()) {
    invariants_backward_kernel<false><<<blocks(dinvariants.size()), threads>>>(
        state.direction.rows, channels, order, components, state.direction.data(),
        dinvariants.data(), nullptr, ddirection.data());
    launch_check();
  }
  if (downstream_direction) add_inplace(ddirection,*downstream_direction);
  return direction_backward(model, ddirection);
}

// The compact probes consume scaled raw moments in component-major
// layout. Their adjoints bypass the encoder and join the moment gradient.
template<bool backward>
__global__ void pack_moments(int count,int width,const Real* scale,const Real* src,Real* dst) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=count) return;
  int a=k%24, n=(k/24)%width, i=k/(24*width);
  int packed=(i*24+a)*width+n;
  if (backward) dst[k]=src[packed]*scale[a];
  else dst[packed]=src[k]*scale[a];
}

struct EquivariantCache {
  Tensor hidden,probe_state,harmonics,mixed,new_direction;
  bool folded=false, recompute=false, tiled=false, streamed_scalar=false;
  EdgeGates gates;
  Tensor values,scalar_sum;
  Tensor update_pre;
  EdgeGeometry geometry;
};

void equivariant_forward(const Model& m,const std::string& p,const Edges& e,
    const Tensor& hidden,const Tensor& direction,const Tensor& harmonics,const Tensor& moments,
    Tensor& new_hidden,Tensor& new_direction,std::shared_ptr<EquivariantCache>& state,bool recompute) {
  state=std::make_shared<EquivariantCache>(); auto& c=*state;
  int channels=m.i("angular_channels"),maximum=m.i("state_l_max");
  int components=maximum*(maximum+2),aw=maximum*channels,activation=m.i("activation");
  Real eps=m.r("norm_eps");
  c.hidden=hidden; c.probe_state=direction; c.harmonics=harmonics;
  const bool segmented=channels==32 && maximum==4 && e.count;
  c.new_direction=segmented ? Tensor(direction.rows,direction.cols,Init::uninitialized)
                            : add(direction,Tensor(direction.rows,direction.cols));
  if(e.count) {
    Tensor normalized=norm(hidden,m.t(p+".input_norm.weight"),eps);
    c.mixed=Tensor(e.atoms,channels*components,Init::uninitialized);
    for(int l=1;l<=maximum;++l) {
      direction_mix_kernel<<<blocks(size_t(e.atoms)*channels*(2*l+1)),threads>>>(e.atoms,channels,
        components,l,false,direction.data(),m.t(p+".direction_mix."+std::to_string(l-1)+".weight").data(),c.mixed.data());
      launch_check();
    }
    c.tiled=m.tile_gates && e.spline && segmented;
    c.streamed_scalar=c.tiled && m.stream_scalar && hidden.cols==256 &&
        m.i("message_groups")==8;
    if (c.tiled) {
      c.geometry.cutoff=e.message_cutoff;
      c.geometry.cutoff_derivative=e.message_cutoff_derivative;
    } else c.geometry=edge_geometry(m,p,e);
    if (e.spline && m.splines.at(p).probe_channels!=channels) {
      c.folded=true;
      c.probe_state=Tensor(e.atoms,moments.cols,Init::uninitialized);
      pack_moments<false><<<blocks(moments.size()),threads>>>(moments.size(),m.i("n_desc_angular"),
          m.t("desc.orthonormal_scale").data(),moments.data(),c.probe_state.data());
      launch_check();
    }
#ifdef MOBIUS_FP32
    if (c.tiled) {
      const auto& spline=m.splines.at(p);
      // Keep the group count for locating angular gates in the spline table.
      c.gates.group=Tensor(c.streamed_scalar ? 0 : e.count,m.i("message_groups"),
                           Init::uninitialized);
      Tensor angular(std::min(m.angular_tile_edges,e.count),256,Init::uninitialized);
      const bool stream=streams_harmonics(m,e);
      Tensor harmonic_tile=stream ? Tensor(angular.rows,components,Init::uninitialized) : harmonics;
      cuda_check(cudaMemcpyAsync(c.new_direction.data(),direction.data(),direction.size()*sizeof(Real),
                                 cudaMemcpyDeviceToDevice));
      for (int first=0;first<e.count;first+=m.angular_tile_edges) {
        const int rows=std::min(m.angular_tile_edges,e.count-first);
        if (stream) generate_harmonics_tile(m,e,first,rows,harmonic_tile);
        angular_gate_tile(spline,m.r("message_cutoff"),e,first,rows,c.probe_state,
                          harmonic_tile,c.gates.group,angular,false,stream);
        // Estimate active centers from the mean number of edges per atom.
        // The grid stride handles unusually sparse tiles and empty centers
        // without copying the exact device-side center span to the host.
        const size_t centers=(size_t(rows)*e.atoms+e.count-1)/e.count;
        const size_t target=centers+std::max(size_t(32),centers/4);
        const int grid=blocks(std::min(target,size_t(std::min(e.atoms,8192)))*32);
        four_orders([&](auto order) {
          direction_sum_kernel<decltype(order)::value,true><<<grid,threads>>>(e.atoms,
              e.offsets.data(),e.neighbor.data(),c.mixed.data(),harmonic_tile.data(),
              angular.data(),c.geometry.cutoff.data(),direction.data(),c.new_direction.data(),
              e.center.data(),first,first+rows,stream ? first : 0);
        });
        launch_check();
      }
    } else
#endif
      c.gates=edge_gates(m,p,e,c.geometry.features,c.probe_state,harmonics);
    c.geometry.features=Tensor();
    c.values=linear(normalized,m.t(p+".value_projection.weight"));
#ifdef MOBIUS_FP32
    if (c.streamed_scalar) c.scalar_sum=scalar_spline_aggregate(m,p,e,c.values);
    else
#endif
      c.scalar_sum=scalar_aggregate(e,c.gates.group,c.geometry.cutoff,c.values);
    if (segmented && !c.tiled) {
      four_orders([&](auto order) {
        direction_sum_kernel<decltype(order)::value><<<blocks(size_t(e.atoms)*32),threads>>>(
            e.atoms,e.offsets.data(),e.neighbor.data(),c.mixed.data(),harmonics.data(),
            c.gates.angular.data(),c.geometry.cutoff.data(),direction.data(),c.new_direction.data());
      });
    } else if (!segmented) {
      direction_update_kernel<<<blocks(size_t(e.count)*aw),threads>>>(e.count,channels,maximum,components,
        e.center.data(),e.neighbor.data(),c.mixed.data(),harmonics.data(),c.gates.angular.data(),
        c.geometry.cutoff.data(),c.new_direction.data());
    }
    launch_check();
    // Rebuild these from saved node features after the next layer has
    // released its gate storage. The last layer is consumed immediately.
    if (recompute && !c.tiled) {
      c.recompute=true;
      c.gates=EdgeGates();
      c.geometry=EdgeGeometry();
    }
  } else c.scalar_sum=Tensor(e.atoms,hidden.cols);
  Tensor invariants(e.atoms,aw,Init::uninitialized);
  if(invariants.size()) {
    invariants_kernel<<<blocks(invariants.size()),threads>>>(e.atoms,channels,maximum,components,
      c.new_direction.data(),invariants.data()); launch_check();
  }
  Tensor update_active;
  {
    Tensor update_input=concat({norm(c.scalar_sum,m.t(p+".message_norm.weight"),eps),invariants});
    update_active=linear_activate(update_input,m.t(p+".update.0.weight"),
        m.t(p+".update.0.bias"),activation,c.update_pre);
  }
  new_hidden=linear(update_active,m.t(p+".update.2.weight"),m.t(p+".update.2.bias"),hidden);
  new_direction=c.new_direction;
}

void equivariant_backward(const Model& m,const std::string& p,const Edges& e,
    EquivariantCache& c,const Tensor& dhidden,Tensor& ddirection,
    Tensor& previous_dh,Tensor& dharmonics,Tensor& dvectors,Tensor& probe_gradient) {
  int channels=m.i("angular_channels"),maximum=m.i("state_l_max");
  int components=maximum*(maximum+2),aw=maximum*channels,activation=m.i("activation");
  Real eps=m.r("norm_eps");
  Tensor dpre=activate_backward(c.update_pre,linear_backward(dhidden,m.t(p+".update.2.weight")),activation);
  // Retire node-sized intermediates before allocating directional adjoints.
  c.update_pre=Tensor();
  Tensor dinput=linear_backward(dpre,m.t(p+".update.0.weight"));
  dpre=Tensor();
  Tensor dinvariants=slice(dinput,dhidden.cols,aw);
  // Each component reads its own downstream derivative before replacing it.
  if(dinvariants.size()) {
    invariants_backward_kernel<true><<<blocks(dinvariants.size()),threads>>>(e.atoms,channels,maximum,components,
      c.new_direction.data(),dinvariants.data(),ddirection.data(),ddirection.data()); launch_check();
  }
  dinvariants=Tensor();
  c.new_direction=Tensor();
  previous_dh=dhidden;
  if(!e.count) return;
  if (c.recompute) {
    c.geometry=edge_geometry(m,p,e);
    c.gates=edge_gates(m,p,e,c.geometry.features,c.probe_state,c.harmonics);
    c.geometry.features=Tensor();
  }
  Tensor dsum=norm_backward(c.scalar_sum,slice(dinput,0,dhidden.cols),m.t(p+".message_norm.weight"),eps);
  c.scalar_sum=Tensor();
  dinput=Tensor();
  Tensor dcutoff(e.count,1),dvalues(e.atoms,c.values.cols);
  Tensor dedge_input;
#ifdef MOBIUS_FP32
  if (c.streamed_scalar) {
    dedge_input=Tensor(e.count,1,Init::uninitialized);
    scalar_spline_aggregate_backward(m,p,e,c.values,dsum,dcutoff,dvalues,dedge_input);
  } else
#endif
    scalar_aggregate_backward(e,c.gates.group,c.geometry.cutoff,c.values,dsum,dcutoff,dvalues);
  dsum=Tensor();
  c.values=Tensor();
  Tensor dnormalized=linear_backward(dvalues,m.t(p+".value_projection.weight"));
  dvalues=Tensor();
  Tensor dmixed(e.atoms,channels*components);
  auto update=[&](int first,int rows,Tensor& angular,const Tensor& harmonics,
                  Tensor& dharmonics_tile,bool local_harmonics) {
    const size_t offset=size_t(local_harmonics ? 0 : first)*components;
    launch_orders(rows,channels,maximum,[&](auto tag,int grid) {
      direction_update_backward_kernel<decltype(tag)::value><<<grid,threads>>>(rows,channels,maximum,
          components,e.center.data()+first,e.neighbor.data()+first,c.mixed.data(),
          harmonics.data()+offset,angular.data(),c.geometry.cutoff.data()+first,
          ddirection.data(),dmixed.data(),dharmonics_tile.data()+offset,
          dcutoff.data()+first);
    });
    launch_check();
  };
  Tensor dprobes;
#ifdef MOBIUS_FP32
  if (c.tiled) {
    // Later tiles still read ddirection. Keep probe contributions separate
    // until every tile has finished, even for non-folded layers.
    dprobes=Tensor(e.atoms,c.probe_state.cols);
    if (!c.streamed_scalar) dedge_input=Tensor(e.count,1,Init::uninitialized);
    Tensor angular(std::min(m.angular_tile_edges,e.count),256,Init::uninitialized);
    const auto& spline=m.splines.at(p);
    const bool stream=streams_harmonics(m,e);
    Tensor harmonic_tile=stream ? Tensor(angular.rows,components,Init::uninitialized) : c.harmonics;
    Tensor harmonic_gradient=stream ? Tensor(angular.rows,components,Init::uninitialized) : dharmonics;
    for (int first=0;first<e.count;first+=m.angular_tile_edges) {
      const int rows=std::min(m.angular_tile_edges,e.count-first);
      if (stream) {
        generate_harmonics_tile(m,e,first,rows,harmonic_tile);
        cuda_check(cudaMemsetAsync(harmonic_gradient.data(),0,size_t(rows)*components*sizeof(Real)));
      }
      angular_gate_tile(spline,m.r("message_cutoff"),e,first,rows,c.probe_state,
                        harmonic_tile,c.gates.group,angular,true,stream);
      update(first,rows,angular,harmonic_tile,harmonic_gradient,stream);
      angular_gate_tile_backward(spline,m.r("message_cutoff"),e,first,rows,c.probe_state,
                                 harmonic_tile,c.gates.group,angular,dedge_input,dprobes,
                                 harmonic_gradient,stream);
      // Harmonics depend only on the edge vector. Convert this layer's
      // completed adjoints directly to Cartesian edge gradients.
      if (stream) add_harmonics_tile_gradient(m,e,first,rows,harmonic_gradient,dvectors);
    }
  } else
#endif
    update(0,e.count,c.gates.angular,c.harmonics,dharmonics,false);
  // Direction update has finished reading the residual gradient.
  for(int l=1;l<=maximum;++l) {
    direction_mix_kernel<<<blocks(size_t(e.atoms)*channels*(2*l+1)),threads>>>(e.atoms,channels,
      components,l,true,dmixed.data(),m.t(p+".direction_mix."+std::to_string(l-1)+".weight").data(),ddirection.data());
    launch_check();
  }
  if (!c.tiled) {
    dprobes=c.folded ? Tensor(e.atoms,c.probe_state.cols) : ddirection;
    dedge_input=edge_gates_backward(m,p,e,c.gates,
        c.probe_state,c.harmonics,&dprobes,&dharmonics);
  } else if (!c.folded) add_inplace(ddirection,dprobes);
  if (c.folded) {
    probe_gradient=Tensor(e.atoms,c.probe_state.cols,Init::uninitialized);
    pack_moments<true><<<blocks(probe_gradient.size()),threads>>>(probe_gradient.size(),m.i("n_desc_angular"),
        m.t("desc.orthonormal_scale").data(),dprobes.data(),probe_gradient.data());
    launch_check();
  }
  // Angular gradients reach edge vectors through the harmonics.
  edge_geometry_backward(e,c.geometry,dedge_input,dcutoff,Tensor(),dvectors);
  previous_dh=add(dhidden,norm_backward(c.hidden,dnormalized,m.t(p+".input_norm.weight"),eps));
}
} // namespace mobius_native
