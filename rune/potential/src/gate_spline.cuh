// Included by network.cu inside mobius_native for the optional FP32 path.
// At fixed element types the message MLP depends only on r. Titan's two
// direction probes enter linearly after that MLP and stay explicit.
namespace {
// The probe-only projection can use more rows per GEMM than the
// direct edge network, which also needs hidden and gradient buffers.
constexpr int probe_tile = 131072;
constexpr int intervals = gate_intervals;
constexpr int samples = spline_samples;

// Sample from the cutoff inward, so the known constant continuation
// outside the cutoff anchors the spline exactly.
__global__ void sample_radii(Real rc, Real* vectors, Real* fc, Real* dfc) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=samples) return;
  const Real pi=3.14159265358979323846f;
  Real r=rc*(1.f-Real(i)/(samples-1));
  vectors[3*i]=r;
  fc[i]=i ? .5f*(1.f+cosf(pi*r/rc)) : 0.f;
  dfc[i]=i ? -.5f*pi/rc*sinf(pi*r/rc) : 0.f;
}

// Interpolate analytical slopes at the endpoints and midpoint with a
// quadratic, then integrate it. Differencing nearby FP32 logit values
// instead would amplify their roundoff in the forces.
__global__ void integrate_slopes(int width, Real step, const Real* logits,
                                  const Real* slopes, float4* table) {
  int c=blockIdx.x*blockDim.x+threadIdx.x;
  if (c>=width) return;
  Real f=logits[c], compensation=0;
  for (int i=0; i<intervals; ++i) {
    const Real* s=slopes+4*i*width+c;
    Real b=s[0], mid=s[2*width], end=s[4*width];
    Real q=2.f*mid-1.5f*b-.5f*end;
    Real t=(2.f/3.f)*(b-2.f*mid+end);
    table[i*width+c]=make_float4(f,b,q,t);
    const Real increment=step*(b+q+t)-compensation;
    const Real next=f+increment;
    compensation=(next-f)-increment;
    f=next;
  }
}

// Quarter points are independent of the three slopes used for each
// interval. Keep the contiguous range from the cutoff to the first
// poorly resolved interval, across all gates and message layers.
__global__ void check_spline(int width, Real step, const float4* table,
    const Real* logits, const Real* slopes, int* invalid) {
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=samples*width) return;
  int j=k/width;
  int i=min(j/4,intervals-1);
  Real t=.25f*(j-4*i);
  float4 p=table[i*width+k%width];
  Real f=p.x+step*t*(p.y+t*(p.z+t*p.w));
  Real df=p.y+t*(2.f*p.z+t*3.f*p.w);
  if (!(fabsf(f-logits[k])<=1.e-4f*(1.f+fabsf(logits[k]))) ||
      !(fabsf(df-slopes[k])<=1.e-4f*(1.f+fabsf(slopes[k]))))
    atomicMin(invalid,max(0,(j-1)/4));
}

// Scalar gates and Moon's vector gates are radial all the way through
// sigmoid. Titan's direction gates still depend on the two live probes.
__global__ void activate_gate_samples(int width,int active,Real* values,Real* slopes) {
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=samples*width || k%width>=active) return;
  Real x=values[k], z=expf(-fabsf(x));
  Real s=(x>=0 ? 1.f : z)/(1.f+z);
  values[k]=s;
  slopes[k]*=s*(1.f-s);
}

// A warp shares the distance lookup. Backpropagation evaluates the same
// cubic's derivative while consuming the gate adjoints, without an edge
// tensor of derivatives.
template<bool backward,bool only_angular=false>
__global__ void lookup_gates(int count,int groups,int width,Real rc,
    const Real* vectors,const int* spline_pair,const float4* table,Real* group,Real* angular,Real* radial) {
  const int lane=threadIdx.x%32;
  const int e=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (e>=count) return;
  Real t, sum=0;
  int i=gate_interval(vectors+3*e,rc,t);
  const int row=(spline_pair ? spline_pair[e]*intervals : 0)+i;
  for (int c=lane+(only_angular ? groups : 0); c<width; c+=32) {
    float4 p=table[row*width+c];
    Real* x=c<groups ? group+size_t(e)*groups+c
                     : angular+size_t(e)*(width-groups)+(c-groups);
    if (backward) sum+=(*x)*gate_spline_slope(p,t);
    else *x=gate_spline_value(p,t,rc);
  }
  if (backward) {
    sum=warp_sum(sum);
    if (!lane) {
      // Scalar streaming has already formed its radial contribution.
      if (only_angular) radial[e]+=sum;
      else radial[e]=sum;
    }
  }
}
} // namespace

// Integrate derivatives and validate the interpolant against independent
// samples. The caller may share the shortest valid range across layers.
void fit_spline(Real rc,const Tensor& values,const Tensor& slopes,
                Tensor& table,int slot,int* invalid) {
  auto* coefficients=reinterpret_cast<float4*>(table.data())+size_t(slot)*intervals*values.cols;
  integrate_slopes<<<grid(values.cols),threads>>>(values.cols,-rc/intervals,
      values.data(),slopes.data(),coefficients);
  launch_check();
  check_spline<<<grid(values.size()),threads>>>(values.cols,-rc/intervals,
      coefficients,values.data(),slopes.data(),invalid+slot);
  launch_check();
}

// In the first block the channel encoder E_l and the edge contraction
// over magnetic components commute. Combine each center/neighbor slice
// of the probe projection with E_l once, before the per-edge products.
static Tensor fold_encoder(const Model& m, const Tensor& weight, int channels, int order, int compact) {
  Tensor result(weight.rows,2*order*compact,Init::uninitialized);
  for (int i=0; i<2*order; ++i) {
    const Tensor& encoder=m.t("direction_encoder.projections."+std::to_string(i%order)+".weight");
    project(weight.rows,encoder,weight.data()+i*channels,weight.cols,
            result.data()+i*compact,result.cols,true);
  }
  return result;
}

void prepare_gate_splines(Model& m,const std::vector<int>& pairs) {
  const Real rc=m.r("message_cutoff");
  Edges knots;
  knots.atoms=2;
  knots.count=samples;
  knots.center.resize(samples);
  knots.neighbor.assign(std::vector<int>(samples,1));
  knots.vectors=Tensor(samples,3);
  knots.message_cutoff=Tensor(samples,1);
  knots.message_cutoff_derivative=Tensor(samples,1);
  sample_radii<<<grid(samples),threads>>>(rc,knots.vectors.data(),
      knots.message_cutoff.data(),knots.message_cutoff_derivative.data());
  launch_check();
  m.gate_limits.assign(std::vector<int>(pairs.size(),intervals));
  std::map<std::string,GateSpline> tables;
  for (int layer=0; layer<m.i("message_layers"); ++layer) {
    const std::string p="message_blocks."+std::to_string(layer);
    const GateWeights w(m,p);
    auto& spline=tables[p];
    if (w.order) {
      spline.probe_weight=slice(*w.angular,w.edge.rows,w.stride-w.edge.rows);
      spline.probe_channels=w.channels;
      if (layer==0 && w.order==4 && w.channels==32 &&
          m.i("n_desc_angular")==9 && m.i("l_max")==4) {
        spline.probe_channels=9;
        spline.probe_weight=fold_encoder(m,spline.probe_weight,w.channels,w.order,spline.probe_channels);
      }
      prepare_projection(spline.probe_weight);
    }
    const int width=w.group.rows+(w.angular ? w.angular->rows : 0);
    spline.coefficients=Tensor(pairs.size()*intervals,4*width,Init::uninitialized);
    for (size_t slot=0; slot<pairs.size(); ++slot) {
      const int nt=m.i("n_types");
      knots.types.assign({pairs[slot]/nt,pairs[slot]%nt});
      EdgeGeometry g=edge_geometry(m,p,knots);
      Tensor pre;
      Tensor hidden=linear_activate(g.features,w.edge,w.bias,w.activation,pre);
      // The embedding is constant with respect to distance.
      Tensor dr=linear(g.basis_derivative,slice(w.edge,0,g.basis_derivative.cols));
      Tensor dh=activate_backward(pre,dr,w.activation);
      Tensor logits=linear(hidden,w.group,w.group_bias);
      Tensor slopes=linear(dh,w.group);
      if (w.angular) {
        Tensor radial=slice(*w.angular,0,w.edge.rows);
        logits=concat({logits,linear(hidden,radial,*w.angular_bias)});
        slopes=concat({slopes,linear(dh,radial)});
      }
      activate_gate_samples<<<grid(logits.size()),threads>>>(logits.cols,
          w.order ? w.group.rows : logits.cols,logits.data(),slopes.data());
      launch_check();
      fit_spline(rc,logits,slopes,spline.coefficients,slot,m.gate_limits.data());
    }
  }
  m.splines=std::move(tables);
}

namespace {
EdgeGates spline_forward(const Model& m,const std::string& p,const Edges& e,
    const GateWeights& w,const Tensor& direction,const Tensor& harmonics) {
  const auto& spline=m.splines.at(p);
  EdgeGates gates;
  gates.group=Tensor(e.count,w.group.rows,Init::uninitialized);
  if (w.order==4 && w.channels==32) {
    // Titan can exceed INT_MAX elements here. Lookup and order kernels use
    // size_t edge offsets, and GEMMs only see one bounded probe tile.
    gates.angular.rows=e.count;
    gates.angular.cols=w.angular->rows;
    gates.angular.values.resize(size_t(e.count)*gates.angular.cols,Init::uninitialized);
  } else if (w.angular) gates.angular=Tensor(e.count,w.angular->rows,Init::uninitialized);
  lookup_gates<false><<<grid(size_t(e.count)*32),threads>>>(e.count,gates.group.cols,
      gates.group.cols+gates.angular.cols,m.r("message_cutoff"),e.vectors.data(),e.spline_pair.data(),
      reinterpret_cast<const float4*>(spline.coefficients.data()),gates.group.data(),
      gates.angular.data(),nullptr);
  launch_check();
  if (w.order) {
    const Tensor& weight=spline.probe_weight;
    Tensor probes(std::min(probe_tile,e.count),weight.cols,Init::uninitialized);
    for (int first=0; first<e.count; first+=probe_tile) {
      int rows=std::min(probe_tile,e.count-first);
      write_probes(e,first,rows,spline.probe_channels,w.order,direction,harmonics,
                   probes.data(),probes.cols);
      project(rows,weight,probes.data(),probes.cols,row(gates.angular,first),
              gates.angular.cols,false,kOne);
    }
  }
  return gates;
}

Tensor spline_backward(const Model& m,const std::string& p,const Edges& e,
    const GateWeights& w,const Tensor& dgroup,const Tensor& dangular,
    const Tensor& direction,const Tensor& harmonics,Tensor* ddirection,Tensor* dharmonics) {
  const auto& spline=m.splines.at(p);
  Tensor radial(e.count,1,Init::uninitialized);
  lookup_gates<true><<<grid(size_t(e.count)*32),threads>>>(e.count,dgroup.cols,
      dgroup.cols+dangular.cols,m.r("message_cutoff"),e.vectors.data(),e.spline_pair.data(),
      reinterpret_cast<const float4*>(spline.coefficients.data()),dgroup.data(),
      dangular.data(),radial.data());
  launch_check();
  if (w.order) {
    const Tensor& weight=spline.probe_weight;
    Tensor dp(std::min(probe_tile,e.count),weight.cols,Init::uninitialized);
    for (int first=0; first<e.count; first+=probe_tile) {
      int rows=std::min(probe_tile,e.count-first);
      project(rows,weight,row(dangular,first),dangular.cols,dp.data(),dp.cols,true);
      backward_probes(e,first,rows,spline.probe_channels,w.order,direction,harmonics,
                      dp.data(),dp.cols,*ddirection,*dharmonics);
    }
  }
  return radial;
}
} // namespace

// When scalar aggregation streams its own gates, skip them here. Otherwise
// preserve their derivatives during reverse reconstruction.
void angular_gate_tile(const GateSpline& spline,Real rc,const Edges& e,int first,int rows,
    const Tensor& direction,const Tensor& harmonics,Tensor& group,Tensor& angular,
    bool reconstruct,bool local_harmonics) {
  const auto& weight=spline.probe_weight;
  const int* pairs=e.spline_pair.size() ? e.spline_pair.data()+first : nullptr;
  auto lookup=[&](auto tag) {
    lookup_gates<false,decltype(tag)::value><<<grid(size_t(rows)*32),threads>>>(
        rows,group.cols,group.cols+angular.cols,rc,row(e.vectors,first),pairs,
        reinterpret_cast<const float4*>(spline.coefficients.data()),group.size() ? row(group,first) : nullptr,
        angular.data(),nullptr);
    launch_check();
  };
  if (reconstruct || !group.size()) lookup(std::true_type{});
  else lookup(std::false_type{});
  Tensor probes(angular.rows,weight.cols,Init::uninitialized);
  write_probes(e,first,rows,spline.probe_channels,4,direction,harmonics,probes.data(),probes.cols,
               local_harmonics);
  project(rows,weight,probes.data(),probes.cols,angular.data(),angular.cols,false,kOne);
}

void angular_gate_tile_backward(const GateSpline& spline,Real rc,const Edges& e,int first,int rows,
    const Tensor& direction,const Tensor& harmonics,const Tensor& group,const Tensor& angular,
    Tensor& radial,Tensor& ddirection,Tensor& dharmonics,bool local_harmonics) {
  const auto& weight=spline.probe_weight;
  const int* pairs=e.spline_pair.size() ? e.spline_pair.data()+first : nullptr;
  auto lookup=[&](auto tag) {
    lookup_gates<true,decltype(tag)::value><<<grid(size_t(rows)*32),threads>>>(
        rows,group.cols,group.cols+angular.cols,rc,row(e.vectors,first),pairs,
        reinterpret_cast<const float4*>(spline.coefficients.data()),
        group.size() ? row(group,first) : nullptr,angular.data(),radial.data()+first);
  };
  if (group.size()) lookup(std::false_type{});
  else lookup(std::true_type{});
  launch_check();
  Tensor dp(angular.rows,weight.cols,Init::uninitialized);
  project(rows,weight,angular.data(),angular.cols,dp.data(),dp.cols,true);
  backward_probes(e,first,rows,spline.probe_channels,4,direction,harmonics,
                  dp.data(),dp.cols,ddirection,dharmonics,local_harmonics);
}
