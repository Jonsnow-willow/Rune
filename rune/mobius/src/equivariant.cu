// Persistent angular channels: all m components of each angular order share
// channel maps and scalar gates, exactly as in equivariant.py.
#include "kernels.cuh"
#include <cmath>

namespace mobius_native {
namespace {
constexpr int threads=128;
int blocks(size_t n) { return int((n+threads-1)/threads); }

__global__ void encoder_kernel(int atoms,int radial,int channels,int source_m,
    int target_m,int order,const double* source,const double* scale,
    const double* weight,double* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1, start=order*order-1;
  if(k>=size_t(atoms)*channels*width) return;
  int angular=k%width+start,c=(k/width)%channels,i=k/(width*channels);
  double sum=0;
  for(int n=0;n<radial;++n)
    sum+=source[(size_t(i)*radial+n)*source_m+angular]*weight[size_t(c)*radial+n];
  target[(size_t(i)*channels+c)*target_m+angular]=sum*scale[angular];
}

__global__ void encoder_backward_kernel(int atoms,int radial,int channels,int source_m,
    int target_m,int order,const double* dtarget,const double* scale,
    const double* weight,double* dsource) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1,start=order*order-1;
  if(k>=size_t(atoms)*radial*width) return;
  int angular=k%width+start,n=(k/width)%radial,i=k/(width*radial);
  double sum=0;
  for(int c=0;c<channels;++c)
    sum+=dtarget[(size_t(i)*channels+c)*target_m+angular]*weight[size_t(c)*radial+n];
  dsource[(size_t(i)*radial+n)*source_m+angular]=sum*scale[angular];
}

__global__ void direction_mix_kernel(int atoms,int channels,int components,int order,
    bool transpose,const double* source,const double* weight,double* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int width=2*order+1,start=order*order-1;
  if(k>=size_t(atoms)*channels*width) return;
  int angular=k%width+start,c=(k/width)%channels,i=k/(width*channels);
  double sum=0;
  for(int b=0;b<channels;++b)
    sum+=source[(size_t(i)*channels+b)*components+angular]*
      weight[transpose?size_t(b)*channels+c:size_t(c)*channels+b];
  target[(size_t(i)*channels+c)*components+angular]=sum;
}

__global__ void probes_kernel(int count,int channels,int maximum,int components,
    const int* center,const int* neighbor,const double* direction,const double* harmonics,
    double* pcenter,double* pneighbor) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(count)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,e=k/(maximum*channels);
  double pc=0,pn=0;
  for(int a=l*l-1;a<(l+1)*(l+1)-1;++a) {
    double y=harmonics[size_t(e)*components+a];
    pc+=direction[(size_t(center[e])*channels+c)*components+a]*y;
    pn+=direction[(size_t(neighbor[e])*channels+c)*components+a]*y;
  }
  pcenter[k]=pc; pneighbor[k]=(l%2?-1.0:1.0)*pn;
}

__global__ void direction_update_kernel(int count,int channels,int maximum,int components,
    const int* center,const int* neighbor,const double* mixed,const double* harmonics,
    const double* logits,int gate_width,const double* cutoff,double* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(count)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,e=k/(maximum*channels);
  int angular_width=maximum*channels,offset=(l-1)*channels+c;
  // Europe supplies the first-order injection from Moon; its gate tensor
  // consequently starts the injection block at order 2.
  const bool inject = l > 1 || gate_width == 2*angular_width;
  const size_t index = size_t(e)*gate_width+offset;
  double a=tanh(logits[index]);
  double b=inject ? tanh(logits[index+gate_width-angular_width]) : 0.0;
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    double message=cutoff[e]*(a*mixed[(size_t(neighbor[e])*channels+c)*components+m]
      +b*harmonics[size_t(e)*components+m]);
    atomicAdd(target+(size_t(center[e])*channels+c)*components+m,message);
  }
}

// Y_1 uses scale * (z,x,y). This is the linear map from a Moon vector into
// that basis and its transpose for propagating the force/virial adjoint.
template <bool Backward>
__global__ void cartesian_l1_kernel(size_t count,int components,const double* scale,
    const double* source,double* target) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (k>=count) return;
  const int component=k%3;
  const size_t angular=(k/3)*components+component;
  const size_t cartesian=(k/3)*3+(component+2)%3;
  if (Backward) target[cartesian]=scale[0]*source[angular];
  else target[angular]+=scale[0]*source[cartesian];
}

__global__ void invariants_kernel(int atoms,int channels,int maximum,int components,
    const double* direction,double* invariants,const double* l1_scale=nullptr) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(atoms)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,i=k/(maximum*channels);
  double sum=0;
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    double v=direction[(size_t(i)*channels+c)*components+m]; sum+=v*v;
  }
  invariants[k]=(l==1 && l1_scale) ? sum/(l1_scale[0]*l1_scale[0]) : sum;
}

template <bool Accumulate>
__global__ void invariants_backward_kernel(int atoms,int channels,int maximum,int components,
    const double* direction,const double* dinvariants,const double* downstream,double* result,
    const double* l1_scale=nullptr) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(atoms)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,i=k/(maximum*channels);
  const double grad=(l==1 && l1_scale) ? dinvariants[k]/(l1_scale[0]*l1_scale[0]) : dinvariants[k];
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    size_t index=(size_t(i)*channels+c)*components+m;
    if (Accumulate)
      result[index]=downstream[index]+2.0*direction[index]*grad;
    else
      result[index]=2.0*direction[index]*grad;
  }
}

__global__ void direction_update_backward_kernel(int count,int channels,int maximum,
    int components,const int* center,const int* neighbor,const double* mixed,
    const double* harmonics,const double* logits,int gate_width,const double* cutoff,const double* dtarget,
    double* dmixed,double* dharmonics,double* dlogits,double* dcutoff) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(count)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,e=k/(maximum*channels);
  int aw=maximum*channels,offset=(l-1)*channels+c;
  const bool inject=l>1 || gate_width==2*aw;
  size_t ia=size_t(e)*gate_width+offset,ib=ia+gate_width-aw;
  double a=tanh(logits[ia]),b=inject?tanh(logits[ib]):0.0,da=0,db=0;
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    size_t node=(size_t(neighbor[e])*channels+c)*components+m;
    size_t edge=size_t(e)*components+m;
    double grad=dtarget[(size_t(center[e])*channels+c)*components+m];
    da+=grad*mixed[node]; db+=grad*harmonics[edge];
    atomicAdd(dmixed+node,cutoff[e]*a*grad);
    if (inject) atomicAdd(dharmonics+edge,cutoff[e]*b*grad);
  }
  dlogits[ia]=cutoff[e]*da*(1.0-a*a);
  if (inject) dlogits[ib]=cutoff[e]*db*(1.0-b*b);
  atomicAdd(dcutoff+e,a*da+b*db);
}

__global__ void probes_backward_kernel(int count,int channels,int maximum,int components,
    const int* center,const int* neighbor,const double* direction,const double* harmonics,
    const double* dpcenter,const double* dpneighbor,double* ddirection,double* dharmonics) {
  size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k>=size_t(count)*maximum*channels) return;
  int c=k%channels,l=(k/channels)%maximum+1,e=k/(maximum*channels);
  double dc=dpcenter[k],dn=dpneighbor[k]*(l%2?-1.0:1.0);
  for(int m=l*l-1;m<(l+1)*(l+1)-1;++m) {
    size_t ic=(size_t(center[e])*channels+c)*components+m;
    size_t in=(size_t(neighbor[e])*channels+c)*components+m;
    size_t iy=size_t(e)*components+m;
    atomicAdd(ddirection+ic,dc*harmonics[iy]);
    atomicAdd(ddirection+in,dn*harmonics[iy]);
    atomicAdd(dharmonics+iy,dc*direction[ic]+dn*direction[in]);
  }
}
} // namespace

Tensor direction_forward(const Model& m,const Tensor& moments) {
  int radial=m.i("n_desc_angular"),channels=m.i("equivariant_channels");
  int maximum=m.i("equivariant_l_max"),source_m=moments.cols/radial;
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
  int radial=m.i("n_desc_angular"),channels=m.i("equivariant_channels");
  int maximum=m.i("equivariant_l_max"),descriptor_l=m.i("l_max");
  int source_m=descriptor_l*(descriptor_l+2),target_m=maximum*(maximum+2);
  // Orders above equivariant_l_max are absent from the direction encoder and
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

struct LocalEquivariantCache {
  Tensor direction, update_pre;
};

Tensor local_equivariant_forward(const Model& model, const Tensor& hidden, const Tensor& moments,
                                 std::shared_ptr<LocalEquivariantCache>& state, Tensor* direction) {
  state = std::make_shared<LocalEquivariantCache>();
  state->direction = direction_forward(model, moments);
  if (direction) *direction = state->direction;
  const int channels = model.i("equivariant_channels");
  const int order = model.i("equivariant_l_max");
  const int components = order * (order + 2);
  const int activation = model.i("activation");
  Tensor invariants(hidden.rows, order * channels, Init::uninitialized);
  if (invariants.size()) {
    invariants_kernel<<<blocks(invariants.size()), threads>>>(hidden.rows, channels, order,
        components, state->direction.data(), invariants.data());
    launch_check();
  }
  state->update_pre = linear(invariants, model.t("local_equivariant_update.update.0.weight"),
                             model.t("local_equivariant_update.update.0.bias"));
  Tensor active = activate(state->update_pre, activation);
  Tensor update = linear(active, model.t("local_equivariant_update.update.2.weight"),
                         model.t("local_equivariant_update.update.2.bias"));
  return add(hidden, update);
}

Tensor local_equivariant_backward(const Model& model, const LocalEquivariantCache& state,
                                  const Tensor& dh, const Tensor* downstream_direction) {
  const int channels = model.i("equivariant_channels");
  const int order = model.i("equivariant_l_max");
  const int components = order * (order + 2);
  const int activation = model.i("activation");
  Tensor dactive = linear_backward(dh, model.t("local_equivariant_update.update.2.weight"));
  Tensor dpre = activate_backward(state.update_pre, dactive, activation);
  Tensor dinvariants = linear_backward(dpre, model.t("local_equivariant_update.update.0.weight"));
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

struct EquivariantCache {
  Tensor hidden,direction,harmonics,mixed,new_direction;
  Tensor edge_pre,group_logits,values,direction_logits,scalar_sum;
  Tensor vector_logits, source;
  Tensor update_pre;
  EdgeGeometry geometry;
};

void equivariant_forward(const Model& m,const std::string& p,const Edges& e,
    const Tensor& hidden,const Tensor& direction,const Tensor& harmonics,
    Tensor& new_hidden,Tensor& new_direction,std::shared_ptr<EquivariantCache>& state) {
  state=std::make_shared<EquivariantCache>(); auto& c=*state;
  int channels=m.i("equivariant_channels"),maximum=m.i("equivariant_l_max");
  int components=maximum*(maximum+2),aw=maximum*channels,activation=m.i("activation");
  double eps=m.r("norm_eps");
  const bool europe=m.i("message_mode")==3;
  const double* l1_scale=europe ? m.t("desc.orthonormal_scale").data() : nullptr;
  c.hidden=hidden; c.direction=direction; c.harmonics=harmonics;
  c.new_direction=add(direction,Tensor(direction.rows,direction.cols));
  if(e.count) {
    Tensor normalized=norm(hidden,m.t(p+".input_norm.weight"),eps);
    c.mixed=Tensor(e.atoms,channels*components,Init::uninitialized);
    for(int l=1;l<=maximum;++l) {
      direction_mix_kernel<<<blocks(size_t(e.atoms)*channels*(2*l+1)),threads>>>(e.atoms,channels,
        components,l,false,direction.data(),m.t(p+".direction_mix."+std::to_string(l-1)+".weight").data(),c.mixed.data());
      launch_check();
    }
    Tensor pcenter(e.count,aw,Init::uninitialized),pneighbor(e.count,aw,Init::uninitialized);
    probes_kernel<<<blocks(pcenter.size()),threads>>>(e.count,channels,maximum,components,
      e.center.data(),e.neighbor.data(),direction.data(),harmonics.data(),pcenter.data(),pneighbor.data()); launch_check();
    c.geometry=edge_geometry(m,p,e);
    Tensor edge_input=c.geometry.features;
    if (!europe) {
      Tensor center_context=gather(linear(normalized,m.t(p+".center_context.weight")),e.center,e.count);
      Tensor neighbor_context=gather(linear(normalized,m.t(p+".neighbor_context.weight")),e.neighbor,e.count);
      edge_input=concat({edge_input,center_context,neighbor_context,pcenter,pneighbor});
    }
    c.geometry.features=Tensor();
    c.edge_pre=linear(edge_input,m.t(p+".edge_mlp.0.weight"),m.t(p+".edge_mlp.0.bias"));
    Tensor edge_hidden=activate(c.edge_pre,activation);
    c.group_logits=linear(edge_hidden,m.t(p+".group_gate.weight"),m.t(p+".group_gate.bias"));
    c.values=linear(normalized,m.t(p+".value_projection.weight"));
    c.scalar_sum=scalar_aggregate(e,c.group_logits,c.geometry.cutoff,c.values);
    if (europe) {
      c.vector_logits=linear(edge_hidden,m.t(p+".vector_gate.weight"),m.t(p+".vector_gate.bias"));
      c.source=linear(normalized,m.t(p+".vector_source.weight"));
      Tensor vector=vector_aggregate(e,c.vector_logits,c.geometry,c.source,m.t(p+".vector_mix.weight"));
      cartesian_l1_kernel<false><<<blocks(vector.size()),threads>>>(vector.size(),components,l1_scale,
          vector.data(),c.new_direction.data()); launch_check();
    }
    Tensor gate_input=europe ? concat({edge_hidden,pcenter,pneighbor}) : edge_hidden;
    c.direction_logits=linear(gate_input,m.t(p+".direction_gates.weight"),m.t(p+".direction_gates.bias"));
    direction_update_kernel<<<blocks(size_t(e.count)*aw),threads>>>(e.count,channels,maximum,components,
      e.center.data(),e.neighbor.data(),c.mixed.data(),harmonics.data(),c.direction_logits.data(),
      c.direction_logits.cols,c.geometry.cutoff.data(),c.new_direction.data()); launch_check();
  } else c.scalar_sum=Tensor(e.atoms,hidden.cols);
  Tensor invariants(e.atoms,aw,Init::uninitialized);
  if(invariants.size()) {
    invariants_kernel<<<blocks(invariants.size()),threads>>>(e.atoms,channels,maximum,components,
      c.new_direction.data(),invariants.data(),l1_scale); launch_check();
  }
  {
    Tensor shared_invariants=europe ? slice(invariants,0,channels) : invariants;
    Tensor update_input=concat({norm(c.scalar_sum,m.t(p+".message_norm.weight"),eps),shared_invariants});
    c.update_pre=linear(update_input,m.t(p+".update.0.weight"),m.t(p+".update.0.bias"));
    if (europe && maximum>1) {
      Tensor higher=slice(invariants,channels,aw-channels);
      add_inplace(c.update_pre,linear(higher,m.t(p+".higher_order_update.weight")));
    }
  }
  Tensor update_active=activate(c.update_pre,activation);
  new_hidden=add(hidden,linear(update_active,m.t(p+".update.2.weight"),m.t(p+".update.2.bias")));
  new_direction=c.new_direction;
}

void equivariant_backward(const Model& m,const std::string& p,const Edges& e,
    const EquivariantCache& c,const Tensor& dhidden,const Tensor& ddirection,
    Tensor& previous_dh,Tensor& previous_direction,Tensor& dharmonics,Tensor& dvectors) {
  int channels=m.i("equivariant_channels"),maximum=m.i("equivariant_l_max");
  int components=maximum*(maximum+2),aw=maximum*channels,activation=m.i("activation");
  int md=m.i("message_dim"),base=m.i("message_basis_size")+m.i("pair_dim");
  const bool europe=m.i("message_mode")==3;
  const double* l1_scale=europe ? m.t("desc.orthonormal_scale").data() : nullptr;
  double eps=m.r("norm_eps");
  Tensor dpre=activate_backward(c.update_pre,linear_backward(dhidden,m.t(p+".update.2.weight")),activation);
  Tensor dinput=linear_backward(dpre,m.t(p+".update.0.weight"));
  Tensor dinvariants=slice(dinput,dhidden.cols,europe ? channels : aw);
  if (europe && maximum>1)
    dinvariants=concat({dinvariants,linear_backward(dpre,m.t(p+".higher_order_update.weight"))});
  Tensor dnew_direction(ddirection.rows,ddirection.cols,Init::uninitialized);
  if(dinvariants.size()) {
    invariants_backward_kernel<true><<<blocks(dinvariants.size()),threads>>>(e.atoms,channels,maximum,components,
      c.new_direction.data(),dinvariants.data(),ddirection.data(),dnew_direction.data(),l1_scale); launch_check();
  }
  previous_direction=add(dnew_direction,Tensor(dnew_direction.rows,dnew_direction.cols));
  previous_dh=dhidden;
  if(!e.count) return;
  Tensor dsum=norm_backward(c.scalar_sum,slice(dinput,0,dhidden.cols),m.t(p+".message_norm.weight"),eps);
  Tensor dlogits(e.count,c.group_logits.cols,Init::uninitialized);
  Tensor dcutoff(e.count,1),dvalues(e.atoms,c.values.cols);
  scalar_aggregate_backward(e,c.group_logits,c.geometry.cutoff,c.values,dsum,dlogits,dcutoff,dvalues);
  Tensor dnormalized=linear_backward(dvalues,m.t(p+".value_projection.weight"));
  Tensor dedge_hidden=linear_backward(dlogits,m.t(p+".group_gate.weight"));
  Tensor ddirection_logits(e.count,c.direction_logits.cols,Init::uninitialized);
  Tensor dmixed(e.atoms,channels*components);
  direction_update_backward_kernel<<<blocks(size_t(e.count)*aw),threads>>>(e.count,channels,maximum,
    components,e.center.data(),e.neighbor.data(),c.mixed.data(),c.harmonics.data(),c.direction_logits.data(),
    c.direction_logits.cols,c.geometry.cutoff.data(),dnew_direction.data(),dmixed.data(),dharmonics.data(),
    ddirection_logits.data(),dcutoff.data());
  launch_check();
  Tensor dtransport(e.atoms,channels*components,Init::uninitialized);
  for(int l=1;l<=maximum;++l) {
    direction_mix_kernel<<<blocks(size_t(e.atoms)*channels*(2*l+1)),threads>>>(e.atoms,channels,
      components,l,true,dmixed.data(),m.t(p+".direction_mix."+std::to_string(l-1)+".weight").data(),dtransport.data());
    launch_check();
  }
  add_inplace(previous_direction,dtransport);
  Tensor dgate_input=linear_backward(ddirection_logits,m.t(p+".direction_gates.weight"));
  Tensor dunit(e.count,3);
  if (europe) {
    Tensor dvector(e.atoms,channels*3,Init::uninitialized);
    cartesian_l1_kernel<true><<<blocks(dvector.size()),threads>>>(dvector.size(),components,l1_scale,
        dnew_direction.data(),dvector.data()); launch_check();
    Tensor dvector_logits(e.count,channels,Init::uninitialized),dsource(e.atoms,channels);
    vector_aggregate_backward(e,c.vector_logits,c.geometry,c.source,m.t(p+".vector_mix.weight"),
        dvector,dvector_logits,dcutoff,dsource,dunit);
    add_inplace(dnormalized,linear_backward(dsource,m.t(p+".vector_source.weight")));
    add_inplace(dedge_hidden,linear_backward(dvector_logits,m.t(p+".vector_gate.weight")));
    add_inplace(dedge_hidden,slice(dgate_input,0,md));
  } else add_inplace(dedge_hidden,dgate_input);
  Tensor dedge_pre=activate_backward(c.edge_pre,dedge_hidden,activation);
  Tensor dedge_input=linear_backward(dedge_pre,m.t(p+".edge_mlp.0.weight"));
  if (!europe) {
    Tensor dc=scatter_sum(slice(dedge_input,base,md),e.center,e.atoms);
    Tensor dn=scatter_sum(slice(dedge_input,base+md,md),e.neighbor,e.atoms);
    add_inplace(dnormalized,linear_backward(dc,m.t(p+".center_context.weight")));
    add_inplace(dnormalized,linear_backward(dn,m.t(p+".neighbor_context.weight")));
  }
  const Tensor& dprobe_input=europe ? dgate_input : dedge_input;
  const int probe_offset=europe ? md : base+2*md;
  Tensor dpc=slice(dprobe_input,probe_offset,aw),dpn=slice(dprobe_input,probe_offset+aw,aw);
  probes_backward_kernel<<<blocks(size_t(e.count)*aw),threads>>>(e.count,channels,maximum,components,
    e.center.data(),e.neighbor.data(),c.direction.data(),c.harmonics.data(),dpc.data(),dpn.data(),
    previous_direction.data(),dharmonics.data()); launch_check();
  edge_geometry_backward(e,c.geometry,slice(dedge_input,0,base),dcutoff,dunit,dvectors);
  previous_dh=add(dhidden,norm_backward(c.hidden,dnormalized,m.t(p+".input_norm.weight"),eps));
}
} // namespace mobius_native
