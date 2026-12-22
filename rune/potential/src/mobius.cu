#include "mobius.cuh"
#include "force/neighbor.cuh"

#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace {
using namespace mobius_native;
constexpr int max_elements = 118;

// Every CSR row length is nonnegative. Saturate instead of allowing a
// large prefix to wrap into an apparently valid allocation size.
struct EdgeCountSum {
  __host__ __device__ int operator()(int a,int b) const {
    return a > INT_MAX-b ? INT_MAX : a+b;
  }
};

void require(bool condition, const std::string& reason) {
  if (!condition) throw std::runtime_error("Möbius: " + reason);
}

void expect(std::istream& in, const char* expected) {
  std::string actual;
  require(bool(in >> actual) && actual == expected,
          std::string("expected '") + expected + "' in model file");
}

void validate_architecture(const Model& model) {
  const std::set<std::string> fields={
      "n_desc_radial", "n_desc_angular", "k_max_radial", "k_max_angular", "l_max",
      "hidden_dim", "blocks", "ffn_dim", "message_layers", "message_dim", "pair_dim",
      "message_groups", "state_l_max", "angular_channels", "message_basis_size",
      "max_neighbors_radial", "max_neighbors_angular", "n_types", "num_L", "input_dim",
      "activation", "zbl_enabled", "zbl_flexible"};
  for (const auto& field : model.ints)
    require(fields.count(field.first), "unsupported integer field: "+field.first);
  for (const auto& key : fields)
    require(model.ints.count(key), "missing integer field: "+key);
  const int layers=model.i("message_layers"), order=model.i("state_l_max");
  const int channels=model.i("angular_channels");
  require(layers>=0 && order>=0 && order<=model.i("l_max") && channels>=0 && (!order || channels>0),
          "invalid message layers, state order or angular channels");
}

Model read_model(const char* path) {
  std::ifstream in(path);
  require(bool(in), std::string("cannot open ") + path);
  expect(in, "mobius");
  Model model;
  int count = 0;
  require(bool(in >> count) && count > 0 && count <= max_elements, "invalid element count");
  model.elements.resize(count);
  for (auto& element : model.elements) require(bool(in >> element), "missing element");
  require(std::set<std::string>(model.elements.begin(), model.elements.end()).size() ==
              model.elements.size(), "duplicate elements");
  expect(in, "ints");
  require(bool(in >> count) && count > 0 && count < 1000, "invalid integer metadata count");
  for (int n = 0; n < count; ++n) {
    std::string key; int value;
    require(bool(in >> key >> value), "invalid integer metadata");
    require(model.ints.emplace(key, value).second, "duplicate integer metadata");
  }
  validate_architecture(model);
  expect(in, "reals");
  require(bool(in >> count) && count > 0 && count < 1000, "invalid real metadata count");
  for (int n = 0; n < count; ++n) {
    std::string key; double value;
    require(bool(in >> key >> value) && std::isfinite(value), "invalid real metadata");
    require(model.reals.emplace(key, value).second, "duplicate real metadata");
  }
  const std::set<std::string> real_fields = {
      "rcut_radial", "rcut_angular", "message_cutoff", "norm_eps", "zbl_rc_inner", "zbl_rc_outer"};
  for (const auto& field : model.reals)
    require(real_fields.count(field.first), "unsupported real field: "+field.first);
  for (const auto& key : real_fields)
    require(model.reals.count(key), "missing real field: "+key);
  expect(in, "tensors");
  require(bool(in >> count) && count > 0 && count < 100000, "invalid tensor count");
  for (int n = 0; n < count; ++n) {
    std::string key; int rank;
    require(bool(in >> key >> rank) && rank >= 0 && rank <= 8, "invalid tensor rank");
    int rows = 1, cols = 1;
    size_t size = 1;
    for (int axis = 0; axis < rank; ++axis) {
      int dimension;
      require(bool(in >> dimension) && dimension >= 0, "invalid tensor dimension");
      require(dimension == 0 || size <= size_t(std::numeric_limits<int>::max()) / dimension,
              "tensor is too large");
      size *= dimension;
      if (axis == rank-1) cols = dimension; else rows *= dimension;
    }
    std::vector<Real> values(size);
    for (Real& value : values) {
      double parsed;
      require(bool(in >> parsed) && std::isfinite(parsed), "missing or nonfinite tensor values");
      require(std::abs(parsed) <= std::numeric_limits<Real>::max(),
              "tensor value outside working precision range");
      value = static_cast<Real>(parsed);
    }
    Tensor tensor(rows, cols, Init::uninitialized);
    tensor.values.assign(values);
    require(model.tensors.emplace(key, tensor).second, "duplicate tensor name");
  }
  expect(in, "END");
  std::string trailing;
  require(!(in >> trailing), "unexpected data after END");
  require(model.i("n_types") == int(model.elements.size()), "element count mismatch");
  for (const char* key : {"n_desc_radial", "n_desc_angular", "k_max_radial", "k_max_angular",
                          "num_L", "input_dim", "hidden_dim", "ffn_dim", "message_dim",
                          "pair_dim", "message_groups", "message_basis_size"})
    require(model.i(key) > 0, std::string("invalid ") + key);
  require(model.i("blocks") >= 0, "negative local block count");
  require(model.i("activation") >= 0 && model.i("activation") <= 2, "unsupported activation");
  require(model.i("l_max") >= 1 && model.i("l_max") <= 8, "unsupported angular order");
  require(!model.i("message_layers") || model.i("hidden_dim") % model.i("message_groups") == 0,
          "invalid message groups");
  require(model.r("rcut_radial") > 0 && model.r("rcut_angular") > 0 &&
              model.r("message_cutoff") > 0 && model.r("norm_eps") > 0,
          "cutoffs and normalization epsilon must be positive");
  require(model.r("message_cutoff") <= model.r("rcut_radial"), "message cutoff exceeds radial cutoff");
  require(model.i("max_neighbors_radial") > 0 && model.i("max_neighbors_angular") > 0,
          "invalid neighbor capacity");
  const int nt=model.i("n_types"), h=model.i("hidden_dim"), f=model.i("ffn_dim");
  const int nr=model.i("n_desc_radial"), na=model.i("n_desc_angular"), q=model.i("input_dim");
  const int l=model.i("l_max"), components=l*(l+2), ec=model.i("angular_channels");
  const int el=model.i("state_l_max"), md=model.i("message_dim");
  require(q == nr+na*model.i("num_L"), "descriptor dimension mismatch");
  std::set<std::string> expected_tensors = {"desc.basis_terms", "desc.invariant_terms"};
  auto shape = [&](const std::string& name, int rows, int cols) {
    expected_tensors.insert(name);
    const auto found=model.tensors.find(name);
    require(found!=model.tensors.end() && found->second.rows==rows && found->second.cols==cols,
            "missing or incorrectly shaped tensor '"+name+"'");
  };
  auto affine = [&](const std::string& name, int out, int in, bool bias=true) {
    shape(name+".weight",out,in);
    if (bias) shape(name+".bias",1,out);
#ifdef MOBIUS_FP32
    prepare_projection(model.tensors.at(name+".weight"));
#endif
  };
  shape("descriptor.radial.c_table",nt*nt*nr,model.i("k_max_radial"));
  shape("descriptor.angular.c_table",nt*nt*na,model.i("k_max_angular"));
  // The checkpoint contains the angular coefficients alongside the derived polynomial tables.
  shape("descriptor.angular.C3B",1,80); shape("descriptor.angular.C4B",1,5);
  shape("descriptor.angular.C5B",1,3); shape("descriptor.angular.C4B2",1,5);
  for (int order=1; order<=8; ++order)
    shape("descriptor.angular.Z"+std::to_string(order),order+1,order+1);
  shape("q_scaler",1,q); shape("element_embedding.weight",nt,h);
  affine("input_projection",h,q); shape("output_norm.weight",1,h);
  shape("energy_heads.weight",nt,h); shape("energy_heads.bias",1,nt);
  shape("desc.basis_offsets",1,components+1);
  shape("desc.invariant_offsets",1,model.i("num_L")+1);
  shape("desc.orthonormal_scale",1,components);
  require(model.t("desc.basis_terms").cols==5 && model.t("desc.invariant_terms").cols==7,
          "invalid descriptor polynomial tables");
  for (int b=0; b<model.i("blocks"); ++b) {
    const std::string p="residual_blocks."+std::to_string(b);
    shape(p+".norm.weight",1,h); affine(p+".ffn.0",f,h); affine(p+".ffn.2",h,f);
  }
  for (int order=0; order<el; ++order)
    affine("direction_encoder.projections."+std::to_string(order),ec,na,false);
  if (el>0) {
    checked_work_size(size_t(ec)*el*(el+2));
    affine("local_equivariant_update.update.0",md,ec*el);
    affine("local_equivariant_update.update.2",h,md);
  }
  for (int b=0; b<model.i("message_layers"); ++b) {
    const std::string p="message_blocks."+std::to_string(b);
    shape(p+".input_norm.weight",1,h); shape(p+".message_norm.weight",1,h);
    shape(p+".pair_embedding.weight",nt*nt,model.i("pair_dim"));
    affine(p+".edge_mlp.0",md,model.i("message_basis_size")+model.i("pair_dim"));
    affine(p+".group_gate",model.i("message_groups"),md);
    affine(p+".value_projection",h,h,false);
    const int invariant_width = el > 0 ? ec*el : ec;
    affine(p+".update.0",md,checked_work_size(size_t(h)+invariant_width));
    affine(p+".update.2",h,md);
    if (model.passes_angular_states()) {
      const int gate_width = 2*invariant_width;
      affine(p+".direction_gates",gate_width,checked_work_size(size_t(md)+gate_width));
      for (int order=0; order<el; ++order)
        affine(p+".direction_mix."+std::to_string(order),ec,ec,false);
    } else if (ec) {
      affine(p+".vector_gate",ec,md); affine(p+".vector_source",ec,h,false);
      affine(p+".vector_mix",ec,ec,false);
    }
  }
  if (model.i("zbl_enabled")) {
    shape("zbl.atomic_numbers",1,nt); shape("zbl.universal_coefficients",4,2);
    shape("zbl.pair_parameters",model.i("zbl_flexible")?nt*(nt+1)/2:0,10);
  }
  for (const auto& tensor : model.tensors)
    require(expected_tensors.count(tensor.first), "unexpected tensor '"+tensor.first+"' for model architecture");
  return model;
}

struct MessageCutoff {
  double radius;
  Real* value;
  Real* derivative;
};

// Use the original displacement before rounding the edge vector. Near the
// cutoff, float arithmetic can round 1 + cos(...) to zero while its derivative
// remains nonzero. Message normalization amplifies the resulting error.
__device__ void store_cutoff(MessageCutoff cutoff, int edge, double r2) {
  constexpr double pi = 3.141592653589793238462643383279502884;
  const double r = sqrt(r2), rc = cutoff.radius;
#ifdef MOBIUS_FP32
  // Evaluate the cosine cutoff as a squared half-angle. Subtract in
  // double before rounding so just-inside neighbors retain a small value.
  if (r>=rc) {
    cutoff.value[edge]=cutoff.derivative[edge]=0.f;
    return;
  }
  const double gap=rc-r;
  const double rate=pi/rc;
  float s,c;
  sincosf(float(0.5*rate*fmin(r,gap)),&s,&c);
  const float w=r<gap ? c : s;
  cutoff.value[edge]=w*w;
  cutoff.derivative[edge]=-float(rate)*s*c;
#else
  cutoff.value[edge] = r < rc ? 0.5 * cos(pi*r/rc) + 0.5 : 0.0;
  cutoff.derivative[edge] = r < rc ? -0.5*pi/rc*sin(pi*r/rc) : 0.0;
#endif
}

template<bool cooperative = false>
__device__ void record_edge(int i, int j, double x, double y, double z, double rc2,
                           bool writing, const int* offsets, int& count,
                           int* centers, int* neighbors, Real* vectors, MessageCutoff message,
                           int* invalid, bool candidate = true) {
  const double r2 = x*x + y*y + z*z;
  const bool inside = candidate && r2 < rc2;
  if (inside && r2 < 1.e-24) atomicExch(invalid, 1);
  const bool accepted = inside && r2 >= 1.e-24;
  int slot = count;
  if (cooperative) {
    // Compact this warp's accepted neighbors into the center's edge range.
    // All lanes maintain the same count for the next image.
    const unsigned mask = __ballot_sync(0xffffffffu, accepted);
    if (writing) slot += __popc(mask & ((1u << (threadIdx.x % 32)) - 1u));
    count = EdgeCountSum{}(count,__popc(mask));
  } else if (accepted) ++count;
  if (writing && accepted) {
    const int edge = offsets[i] + slot;
    if (centers) centers[edge] = i;
    neighbors[edge] = j;
    if (message.value) store_cutoff(message, edge, r2);
    if (vectors) {
      vectors[3*edge] = x; vectors[3*edge+1] = y; vectors[3*edge+2] = z;
    }
  }
}

// Enumerate every periodic image in small boxes. The bounds follow
// |fractional_component| <= cutoff / perpendicular_box_thickness.
__global__ void small_edges(Box box, int n, const double* position, double cutoff,
                            int ax, int ay, int az, bool writing, int* counts,
                            const int* offsets, int* centers, int* neighbors,
                            Real* vectors, MessageCutoff message, int* invalid) {
  // One warp per center. Padding the last group keeps every lane in
  // the ballot, even when there are fewer than 32 atoms.
  const int i = blockIdx.x;
  const int lane = threadIdx.x;
  int count = 0;
  for (int base = 0; base < n; base += 32) {
    const bool valid = base + lane < n;
    const int j = valid ? base + lane : i;
    const double x = position[j] - position[i];
    const double y = position[n+j] - position[n+i];
    const double z = position[2*n+j] - position[2*n+i];
    double sx = box.cpu_h[9]*x + box.cpu_h[10]*y + box.cpu_h[11]*z;
    double sy = box.cpu_h[12]*x + box.cpu_h[13]*y + box.cpu_h[14]*z;
    double sz = box.cpu_h[15]*x + box.cpu_h[16]*y + box.cpu_h[17]*z;
    if (box.pbc_x) sx -= nearbyint(sx);
    if (box.pbc_y) sy -= nearbyint(sy);
    if (box.pbc_z) sz -= nearbyint(sz);
    for (int a = -ax; a <= ax; ++a)
      for (int b = -ay; b <= ay; ++b)
        for (int c = -az; c <= az; ++c) {
          const bool self = i == j && a == 0 && b == 0 && c == 0;
          const double u = sx+a, v = sy+b, w = sz+c;
          record_edge<true>(i, j, box.cpu_h[0]*u+box.cpu_h[1]*v+box.cpu_h[2]*w,
                      box.cpu_h[3]*u+box.cpu_h[4]*v+box.cpu_h[5]*w,
                      box.cpu_h[6]*u+box.cpu_h[7]*v+box.cpu_h[8]*w,
                      cutoff*cutoff, writing, offsets, count, centers, neighbors, vectors, message, invalid, valid && !self);
        }
  }
  if (!writing && lane == 0) counts[i] = count;
}

// Use GPUMD's GPU cell list for production-size boxes. Cell width is cutoff/2;
// the five-cell stencil is unique when every periodic axis has >= 5 cells.
__global__ void large_edges(Box box, int n, const double* position, double cutoff,
                            int nx, int ny, int nz, const int* cell_counts,
                            const int* cell_sum, const int* contents, bool writing,
                            int* counts, const int* offsets, int* centers,
                            int* neighbors, Real* vectors, int* invalid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int cx, cy, cz, cell;
  const double x = position[i], y = position[n+i], z = position[2*n+i];
  find_cell_id(box, x, y, z, 2.0/cutoff, nx, ny, nz, cx, cy, cz, cell);
  const int lx = box.pbc_x ? 2 : 0, ly = box.pbc_y ? 2 : 0, lz = box.pbc_z ? 2 : 0;
  int count = 0;
  for (int a = -lx; a <= lx; ++a)
    for (int b = -ly; b <= ly; ++b)
      for (int c = -lz; c <= lz; ++c) {
        const int bx = (cx+a+nx)%nx, by = (cy+b+ny)%ny, bz = (cz+c+nz)%nz;
        const int next = bx + nx*(by+ny*bz);
        for (int k = 0; k < cell_counts[next]; ++k) {
          const int slot = cell_sum[next]+k;
          const int j = contents ? contents[slot] : slot;
          if (i == j) continue;
          double dx = position[j]-x, dy = position[n+j]-y, dz = position[2*n+j]-z;
          apply_mic(box, dx, dy, dz);
          record_edge(i, j, dx, dy, dz, cutoff*cutoff, writing, offsets, count,
                      centers, neighbors, vectors, {}, invalid);
        }
      }
  if (!writing) counts[i] = count;
}

// The cell list is already a permutation. Keep the displacement reference
// in GPUMD order and gather fresh inputs on every step, including reuse.
__global__ void gather_atoms(int n, const int* order, const double* position,
                             const int* types, double* sorted, int* sorted_types) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const int j=order[i];
  for (int d=0;d<3;++d) sorted[d*n+i]=position[d*n+j];
  sorted_types[i]=types[j];
}

__global__ void validate_types(int n, int n_types, const int* types, int* invalid, bool collect_types) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (types[i] < 0 || types[i] >= n_types) atomicExch(invalid, 2);
  else if (collect_types) atomicExch(invalid+2+types[i], 1);
}
// Reuse a candidate list only while every atom has moved less than skin/2.
// Wrapped endpoints plus the minimum-image displacement also handle inputs
// translated by arbitrarily many periodic box vectors between calls.
__global__ void check_displacement(Box box, int n, const double* position,
                                   const double* reference, double limit2, int* rebuild) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = position[i] - reference[i];
  double y = position[n+i] - reference[n+i];
  double z = position[2*n+i] - reference[2*n+i];
  apply_mic(box, x, y, z);
  if (x*x + y*y + z*z >= limit2) atomicExch(rebuild, 1);
}

// Each candidate CSR row has room for every accepted edge. Filter once
// into that row, retaining the unrounded distance for message cutoffs.
struct alignas(16) ActiveEdge {
  Real x, y, z;
  int neighbor;
};
__global__ void filter_edges(Box box, int n, const double* position, double cutoff,
    const int* rows, const int* neighbors, int* counts, const int* previous,
    ActiveEdge* staged, MessageCutoff message, int* invalid) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (i>=n) return;
  int lane=threadIdx.x%32, count=0;
  int first=rows[i], end=rows[i+1];
  for (int base=first; base<end; base+=32) {
    int j=base+lane<end ? neighbors[base+lane] : i;
    double x=position[j]-position[i], y=position[n+j]-position[n+i], z=position[2*n+j]-position[2*n+i];
    apply_mic(box,x,y,z);
    double r2=x*x+y*y+z*z;
    bool inside=base+lane<end && r2<cutoff*cutoff;
    if (inside && r2<1.e-24) atomicExch(invalid,1);
    unsigned mask=__ballot_sync(0xffffffffu,inside);
    if (inside) {
      int slot=first+count+__popc(mask & ((1u<<lane)-1u));
      staged[slot]={Real(x),Real(y),Real(z),j};
      if (message.value) store_cutoff(message,slot,r2);
    }
    count+=__popc(mask);
  }
  if (lane==0) {
    counts[i]=count;
    if (previous && count!=previous[i+1]-previous[i]) atomicExch(invalid+1,1);
  }
}

// Even with unchanged row lengths, one neighbor can replace another.
__global__ void pack_edges(int n, const int* rows, const ActiveEdge* staged,
    MessageCutoff src, const int* offsets, int* center, int* neighbor, Real* vectors,
    MessageCutoff dst) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
  if (i>=n) return;
  int first=offsets[i];
  for (int e=first+threadIdx.x%32; e<offsets[i+1]; e+=32) {
    int k=rows[i]+(e-first);
    ActiveEdge a=staged[k];
    center[e]=i; neighbor[e]=a.neighbor;
    vectors[3*e]=a.x; vectors[3*e+1]=a.y; vectors[3*e+2]=a.z;
    if (dst.value) {
      dst.value[e]=src.value[k];
      dst.derivative[e]=src.derivative[k];
    }
  }
}
__global__ void wrap_positions(Box box, int n, const double* positions, double* wrapped) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const double x=positions[i],y=positions[n+i],z=positions[2*n+i];
  double sx=box.cpu_h[9]*x+box.cpu_h[10]*y+box.cpu_h[11]*z;
  double sy=box.cpu_h[12]*x+box.cpu_h[13]*y+box.cpu_h[14]*z;
  double sz=box.cpu_h[15]*x+box.cpu_h[16]*y+box.cpu_h[17]*z;
  if (box.pbc_x) sx-=floor(sx);
  if (box.pbc_y) sy-=floor(sy);
  if (box.pbc_z) sz-=floor(sz);
  wrapped[i]=box.cpu_h[0]*sx+box.cpu_h[1]*sy+box.cpu_h[2]*sz;
  wrapped[n+i]=box.cpu_h[3]*sx+box.cpu_h[4]*sy+box.cpu_h[5]*sz;
  wrapped[2*n+i]=box.cpu_h[6]*sx+box.cpu_h[7]*sy+box.cpu_h[8]*sz;
}
__global__ void validate_neighbor_counts(int n, const int* offsets, const Real* vectors,
                                        double radial2, double angular2, int radial_max,
                                        int angular_max, int* invalid) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int radial=0, angular=0;
  for (int e=offsets[i]; e<offsets[i+1]; ++e) {
    const double x=vectors[3*e],y=vectors[3*e+1],z=vectors[3*e+2];
    const double r2=x*x+y*y+z*z;
    radial += r2<radial2; angular += r2<angular2;
  }
  if (radial>radial_max) atomicExch(invalid,3);
  if (angular>angular_max) atomicExch(invalid,4);
}
#ifdef MOBIUS_FP32
// A single-image row contains each neighbor at most once. Rebuild the
// inverse permutation after packing, since atoms can exchange neighbors
// without changing row lengths. Missing partners disable reverse traversal.
__global__ void find_reverse_edges(int count,const int* offsets,const int* center,
    const int* neighbor,int* reverse,int* flags) {
  constexpr int width=8;
  const int e=blockIdx.x*(blockDim.x/width)+threadIdx.x/width;
  if (e>=count) return;
  const int i=center[e], j=neighbor[e], lane=threadIdx.x%width;
  const unsigned mask=0xffu << (threadIdx.x%32-lane);
  for (int k=offsets[j]; k<offsets[j+1]; k+=width) {
    const bool match=k+lane<offsets[j+1] && neighbor[k+lane]==i;
    if (__any_sync(mask,match)) {
      if (match) reverse[e]=k+lane;
      return;
    }
  }
  if (!lane) atomicOr(flags,2);
}

// Assign the same ordered pair to both descriptor kernels and all forward
// and reverse message passes. Single-species frames need no edge index.
__global__ void index_splines(int count, int nt, const int* types, const int* center,
    const int* neighbor, const int* slots, int* pairs, const Real* vectors,
    Real rc, const int* limits, int* outside) {
  int e=blockIdx.x*blockDim.x+threadIdx.x;
  if (e>=count) return;
  int slot=0;
  if (pairs) {
    slot=slots[types[center[e]]*nt+types[neighbor[e]]];
    pairs[e]=slot;
  }
  if (limits) {
    Real t;
    if (gate_interval(vectors+3*e,rc,t)>=limits[slot]) atomicOr(outside,1);
  }
}

// Keep only the current composition. A dense model-pair to slot map is
// cheap, but the coefficient arrays grow quadratically with active types.
void prepare_pair_splines(Model& m, const std::vector<int>& active) {
  ScratchScope persistent(nullptr);
  m.spline_types.clear();
  m.spline_slots={};
  m.gate_limits={};
  m.splines.clear();
  m.radial_spline={};
  m.angular_spline={};
  const int nt=m.i("n_types"), order=m.i("state_l_max");
  const size_t angular=size_t(m.i("angular_channels"))*(order ? 2*order : 1);
  const size_t width=size_t(m.i("n_desc_radial"))+m.i("n_desc_angular")+
      m.i("message_layers")*(m.i("message_groups")+angular);
  size_t budget_mib=512;
  if (const char* option=std::getenv("RUNE_MOBIUS_SPLINE_MIB")) {
    std::istringstream input(option);
    require((input >> budget_mib) && input.eof() && budget_mib>0 &&
            budget_mib<=std::numeric_limits<size_t>::max()/(1024*1024),
            "RUNE_MOBIUS_SPLINE_MIB must be a positive integer");
  }
  const size_t count=active.size()*active.size();
  if (width>budget_mib*1024*1024/(count*gate_intervals*sizeof(float4))) {
    printf("Möbius FP32: %zu ordered pairs exceed the spline budget of %zu MiB, "
           "using direct evaluation.\n",count,budget_mib);
    m.spline_types=active;
    return;
  }
  std::vector<int> pairs, slots(nt*nt);
  for (int center : active) for (int neighbor : active) {
    int pair=center*nt+neighbor;
    slots[pair]=int(pairs.size());
    pairs.push_back(pair);
  }
  m.spline_slots.assign(slots);
  prepare_descriptor_splines(m,pairs);
  if (m.i("message_layers")) prepare_gate_splines(m,pairs);
  m.spline_types=active;
  auto minimum=[&](const Buffer<int>& limits) {
    std::vector<int> host(count);
    cuda_check(cudaMemcpy(host.data(),limits.data(),count*sizeof(int),cudaMemcpyDeviceToHost));
    return *std::min_element(host.begin(),host.end());
  };
  std::string label=count==1 ? m.elements[active[0]] : std::to_string(count)+" ordered pairs";
  printf("Möbius FP32 descriptor splines for %s: %d radial, %d angular intervals validated.\n",
         label.c_str(),minimum(m.radial_spline.valid_intervals),minimum(m.angular_spline.valid_intervals));
  if (m.i("message_layers"))
    printf("Möbius FP32 message gate splines for %s: %d/%d intervals validated at minimum.\n",
           label.c_str(),minimum(m.gate_limits),gate_intervals);
}
#endif
} // namespace

Mobius::Mobius(const char* model_path, int number_of_atoms) : model_(read_model(model_path)) {
  require(number_of_atoms > 0, "empty atom collection");
  mobius_native::prepare_descriptor_model(model_);
  mobius_native::prepare_zbl(model_);
  rc = std::max(model_.r("rcut_radial"), model_.r("rcut_angular"));
  N1 = 0; N2 = number_of_atoms;
  // Persistent neighbor bookkeeping is separate from the scratch workspace.
  counts_.resize(size_t(number_of_atoms)+1, mobius_native::Init::uninitialized);
  offsets_.resize(size_t(number_of_atoms)+1, mobius_native::Init::uninitialized);

#ifdef MOBIUS_FP32
  const char* tile = std::getenv("RUNE_MOBIUS_TILE_GATES");
  model_.tile_gates = model_.passes_angular_states() && tile && std::string(tile) == "1";
  if (model_.tile_gates) {
    if (const char* tile_edges = std::getenv("RUNE_MOBIUS_TILE_EDGES")) {
      char* end=nullptr;
      const long requested=std::strtol(tile_edges,&end,10);
      require(end!=tile_edges && *end=='\0' && requested>0 &&
              requested<=(std::numeric_limits<int>::max()-255)/256,
              "RUNE_MOBIUS_TILE_EDGES must be a positive integer fitting the 256-channel tile");
      model_.angular_tile_edges=int(requested);
    }
    printf("Möbius FP32 angular tile capacity: %d edges.\n",model_.angular_tile_edges);
  }
  const char* stream = std::getenv("RUNE_MOBIUS_STREAM_HARMONICS");
  model_.stream_harmonics = !stream || std::string(stream) != "0";
  const char* stream_scalar = std::getenv("RUNE_MOBIUS_STREAM_SCALAR");
  model_.stream_scalar = !stream_scalar || std::string(stream_scalar) != "0";
  const char* replay_radial = std::getenv("RUNE_MOBIUS_REPLAY_RADIAL");
  model_.replay_radial = !replay_radial || std::string(replay_radial) != "0";
  const char* recompute = std::getenv("RUNE_MOBIUS_RECOMPUTE_GATES");
  recompute_gates_ = model_.tile_gates || (recompute && std::string(recompute) == "1");
  const char* spatial = std::getenv("RUNE_MOBIUS_SPATIAL");
  spatial_ = spatial ? std::string(spatial) == "1" : model_.passes_angular_states();
  // Only Moon and Titan have message gates to tabulate by default.
  const char* option = std::getenv("RUNE_MOBIUS_SPLINE");
  model_.use_splines = option ? std::string(option) == "1" : model_.i("message_layers") > 0;
#endif
  // Error code, out-of-range gate flag, then one presence flag per element.
  invalid_.resize(2+(model_.use_splines ? model_.elements.size() : 0),mobius_native::Init::uninitialized);
  rebuild_.resize(1, mobius_native::Init::uninitialized);
  printf("Möbius native CUDA: %zu elements, %d message layers, state order %d (%s precision).\n",
         model_.elements.size(), model_.i("message_layers"), model_.i("state_l_max"),
#ifdef MOBIUS_FP32
         "single"
#else
         "double"
#endif
  );
}

mobius_native::Edges Mobius::make_edges(Box& box, const GPU_Vector<int>& types,
                                       const GPU_Vector<double>& position) {
  using namespace mobius_native;
  const int n = checked_work_size(types.size());
  checked_work_size(size_t(n)*3);
  require(n > 0, "empty atom collection");
  require(position.size() == size_t(n)*3, "invalid GPUMD position shape");
  require(N1 == 0 && N2 == n, "partial-system potentials are not supported");
  Edges edges; edges.atoms = n; edges.types.resize(n, Init::uninitialized);
  cuda_check(cudaMemset(invalid_.data(), 0, invalid_.size()*sizeof(int)));
  cuda_check(cudaMemset(counts_.data()+n, 0, sizeof(int)));
  const int grid = (n+127)/128;
  validate_types<<<grid,128>>>(n, model_.i("n_types"), types.data(), invalid_.data(), model_.use_splines);
  box.get_inverse(); box.set_is_orthogonal();
  require(std::isfinite(box.get_volume()) && box.get_volume()>0, "invalid simulation box");
  if (wrapped_position_.size()!=size_t(n)*3) wrapped_position_.resize(size_t(n)*3);
  wrap_positions<<<grid,128>>>(box,n,position.data(),wrapped_position_.data());
  // An internal Verlet skin changes only the search, never the model cutoff.
  constexpr double skin = 1.0;
  const double candidate_cutoff = rc + skin;
  int bins[3]; box.get_num_bins(candidate_cutoff*.5, bins);
  const bool small = (box.pbc_x && bins[0] < 5) || (box.pbc_y && bins[1] < 5) ||
                     (box.pbc_z && bins[2] < 5) || (!box.pbc_x && !box.pbc_y && !box.pbc_z);
  const bool reorder=spatial_ && !small;
  Buffer<double> sorted;
  const double* positions=wrapped_position_.data();
  if (!reorder)
    cuda_check(cudaMemcpy(edges.types.data(), types.data(), sizeof(int)*n, cudaMemcpyDeviceToDevice));
  int images[3] = {0,0,0};
  ScratchAllocator allocator(scratch_);
  if (small) {
    // Small cells may contain several images of one atom inside the cutoff.
    // Keep their exact enumeration instead of caching a minimum-image list.
    candidate_valid_ = false;
    active_count_ = -1;
    ++neighbor_stats_.small_box_calls;
    const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
    const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
    for (int d=0; d<3; ++d) {
      require(std::isfinite(thickness[d]) && thickness[d] > 0, "invalid simulation box");
      // After wrapping, |s| <= 1/2. An integer image shift k can only
      // satisfy |s+k| <= rc/thickness when |k| <= floor(rc/thickness+1/2).
      const double limit=periodic[d] ? std::floor(rc/thickness[d]+.5) : 0;
      require(limit<INT_MAX,"periodic image count overflow");
      images[d]=int(limit);
    }
  } else {
    bool rebuild = !candidate_valid_;
    for (int d=0; d<9; ++d) rebuild = rebuild || reference_box_[d] != box.cpu_h[d];
    const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
    for (int d=0; d<3; ++d) rebuild = rebuild || reference_pbc_[d] != periodic[d];
    if (!rebuild) {
      cuda_check(cudaMemset(rebuild_.data(), 0, sizeof(int)));
      check_displacement<<<grid,128>>>(box,n,wrapped_position_.data(),reference_position_.data(),
                                      skin*skin*.25,rebuild_.data());
      launch_check();
      int changed = 0;
      cuda_check(cudaMemcpy(&changed,rebuild_.data(),sizeof(int),cudaMemcpyDeviceToHost));
      rebuild = changed != 0;
    }
    if (rebuild) {
      candidate_valid_ = false;
      if (candidate_counts_.size() != size_t(n)+1) {
        candidate_counts_.resize(size_t(n)+1);
        candidate_offsets_.resize(size_t(n)+1);
      }
      if (reference_position_.size() != size_t(n)*3) reference_position_.resize(size_t(n)*3);
      if (cell_contents_.size() != size_t(n)) cell_contents_.resize(n);
      find_cell_list(candidate_cutoff*.5,bins,box,wrapped_position_,cell_count_,cell_sum_,cell_contents_);
    }
    if (reorder) {
      sorted.resize(size_t(n)*3,Init::uninitialized);
      edges.output_index=cell_contents_.data();
      gather_atoms<<<grid,128>>>(n,edges.output_index,positions,types.data(),sorted.data(),edges.types.data());
      launch_check();
      positions=sorted.data();
    }
    if (rebuild) {
      // In cell order, each cell's contents are its consecutive slot indices.
      const int* contents=reorder ? nullptr : cell_contents_.data();
      cuda_check(cudaMemset(candidate_counts_.data()+n,0,sizeof(int)));
      large_edges<<<grid,128>>>(box,n,positions,candidate_cutoff,bins[0],bins[1],bins[2],
          cell_count_.data(),cell_sum_.data(),contents,false,candidate_counts_.data(),
          candidate_offsets_.data(),nullptr,nullptr,nullptr,invalid_.data());
      launch_check();
      thrust::exclusive_scan(thrust::cuda::par(allocator),candidate_counts_.data(),
                             candidate_counts_.data()+n+1,candidate_offsets_.data(),0,EdgeCountSum{});
      int candidate_count = 0, invalid = 0;
      cuda_check(cudaMemcpy(&candidate_count,candidate_offsets_.data()+n,sizeof(int),cudaMemcpyDeviceToHost));
      cuda_check(cudaMemcpy(&invalid,invalid_.data(),sizeof(int),cudaMemcpyDeviceToHost));
      require(!invalid,invalid == 2 ? "atom type outside model element order" : "overlapping atoms");
      require(candidate_count < INT_MAX,"candidate neighbor edge count overflow");
      if (candidate_neighbors_.size() != size_t(candidate_count)) candidate_neighbors_.resize(candidate_count);
      if (candidate_count) {
        large_edges<<<grid,128>>>(box,n,positions,candidate_cutoff,bins[0],bins[1],bins[2],
            cell_count_.data(),cell_sum_.data(),contents,true,candidate_counts_.data(),
            candidate_offsets_.data(),nullptr,candidate_neighbors_.data(),nullptr,invalid_.data());
        launch_check();
      }
      cuda_check(cudaMemcpy(reference_position_.data(),wrapped_position_.data(),sizeof(double)*size_t(n)*3,
                            cudaMemcpyDeviceToDevice));
      std::copy(box.cpu_h,box.cpu_h+9,reference_box_);
      std::copy(periodic,periodic+3,reference_pbc_);
      candidate_valid_ = true;
      ++neighbor_stats_.candidate_builds;
    } else ++neighbor_stats_.candidate_reuses;
  }
#ifdef MOBIUS_FP32
  const char* walk=std::getenv("RUNE_MOBIUS_EARTH_WALK");
  if ((!walk || std::string(walk)=="1") && !small && !model_.use_splines &&
      box.cpu_h[0]>0 && box.cpu_h[4]>0 && box.cpu_h[8]>0 &&
      box.is_orthogonal && box.pbc_x && box.pbc_y && box.pbc_z &&
      !model_.i("message_layers") && model_.tensors.count("desc.earth_native_specialized") &&
      model_.i("k_max_radial")==17 && model_.i("k_max_angular")==13 &&
      model_.r("rcut_radial")==6. && model_.r("rcut_angular")==5. &&
      !model_.i("zbl_flexible")) {
    int invalid=0;
    cuda_check(cudaMemcpy(&invalid,invalid_.data(),sizeof(int),cudaMemcpyDeviceToHost));
    require(!invalid,"atom type outside model element order");
    edges.candidate_rows=candidate_offsets_.data();
    edges.candidate_neighbors=candidate_neighbors_.size() ? candidate_neighbors_.data() : nullptr;
    edges.positions=positions;
    edges.sorted_positions=sorted;
    edges.lengths=make_double3(box.cpu_h[0],box.cpu_h[4],box.cpu_h[8]);
    active_count_=-1;
    return edges;
  }
#endif
  Buffer<ActiveEdge> staged;
  Buffer<Real> fc, dfc;
  MessageCutoff source={model_.r("message_cutoff"),nullptr,nullptr};
  if (small) {
    small_edges<<<n,32>>>(box,n,wrapped_position_.data(),rc,images[0],images[1],images[2],false,
        counts_.data(),offsets_.data(),nullptr,nullptr,nullptr,{},invalid_.data());
  } else {
    size_t capacity=candidate_neighbors_.size();
    staged.resize(capacity,Init::uninitialized);
    if (model_.i("message_layers")) {
      fc.resize(capacity,Init::uninitialized);
      dfc.resize(capacity,Init::uninitialized);
      source.value=fc.data(); source.derivative=dfc.data();
    }
    filter_edges<<<(n+3)/4,128>>>(box,n,positions,rc,candidate_offsets_.data(),
        capacity ? candidate_neighbors_.data() : nullptr,counts_.data(),
        active_count_>=0 ? offsets_.data() : nullptr,staged.data(),source,invalid_.data());
  }
  launch_check();
  int status[2+max_elements];
  cuda_check(cudaMemcpy(status, invalid_.data(), invalid_.size()*sizeof(int), cudaMemcpyDeviceToHost));
  require(!status[0], status[0] == 2 ? "atom type outside model element order" : "overlapping atoms");
  if (active_count_<0 || status[1]) {
    thrust::exclusive_scan(thrust::cuda::par(allocator), counts_.data(), counts_.data()+n+1,
                           offsets_.data(),0,EdgeCountSum{});
    cuda_check(cudaMemcpy(&edges.count, offsets_.data()+n, sizeof(int), cudaMemcpyDeviceToHost));
    require(edges.count < INT_MAX, "neighbor edge count overflow");
    if (!small) active_count_=edges.count;
    if (status[1]) cuda_check(cudaMemset(invalid_.data()+1,0,sizeof(int)));
  } else edges.count=active_count_;
  checked_work_size(size_t(edges.count)*3);
  edges.center.resize(edges.count, Init::uninitialized);
  edges.neighbor.resize(edges.count, Init::uninitialized);
  edges.vectors = Tensor(edges.count,3, Init::uninitialized);
  if (model_.i("message_layers")) {
    edges.message_cutoff = Tensor(edges.count,1,Init::uninitialized);
    edges.message_cutoff_derivative = Tensor(edges.count,1,Init::uninitialized);
  }
  if (edges.count) {
    MessageCutoff dest={source.radius,edges.message_cutoff.data(),edges.message_cutoff_derivative.data()};
    if (small)
      small_edges<<<n,32>>>(box,n,wrapped_position_.data(),rc,images[0],images[1],images[2],true,
          counts_.data(),offsets_.data(),edges.center.data(),edges.neighbor.data(),edges.vectors.data(),dest,invalid_.data());
    else
      pack_edges<<<(n+3)/4,128>>>(n,candidate_offsets_.data(),staged.data(),source,offsets_.data(),
          edges.center.data(),edges.neighbor.data(),edges.vectors.data(),dest);
    launch_check();
  }
  validate_neighbor_counts<<<grid,128>>>(n,offsets_.data(),edges.vectors.data(),
      model_.r("rcut_radial")*model_.r("rcut_radial"),
      model_.r("rcut_angular")*model_.r("rcut_angular"),
      model_.i("max_neighbors_radial"),model_.i("max_neighbors_angular"),invalid_.data());
  launch_check();
#ifdef MOBIUS_FP32
  bool prepared=false;
  if (model_.use_splines && edges.count) {
    std::vector<int> active;
    const int nt=model_.i("n_types");
    for (int t=0; t<nt; ++t) if (status[2+t]) active.push_back(t);
    prepared=active!=model_.spline_types;
    if (prepared) prepare_pair_splines(model_,active);
    edges.spline=model_.spline_slots.size()!=0;
    // Reverse probes rely on harmonic parity and the full gate array.
    // The descriptor marker certifies the polynomial tables at load time.
    const bool reverse_ok=!model_.passes_angular_states() ||
        (!model_.tile_gates && model_.i("state_l_max")==4 &&
         model_.tensors.count("desc.earth_native_specialized"));
    if (edges.spline && !small && reverse_ok &&
        model_.i("message_layers") && model_.i("hidden_dim")==256 &&
        model_.i("angular_channels")==32 && model_.i("message_groups")==8) {
      edges.reverse.resize(edges.count,Init::uninitialized);
      find_reverse_edges<<<(edges.count+15)/16,128>>>(edges.count,offsets_.data(),
          edges.center.data(),edges.neighbor.data(),edges.reverse.data(),invalid_.data()+1);
      launch_check();
    }
    if (edges.spline && (active.size()>1 || model_.gate_limits.size())) {
      if (active.size()>1) edges.spline_pair.resize(edges.count,Init::uninitialized);
      index_splines<<<(edges.count+127)/128,128>>>(edges.count,nt,edges.types.data(),
          edges.center.data(),edges.neighbor.data(),model_.spline_slots.data(),edges.spline_pair.data(),
          edges.vectors.data(),model_.r("message_cutoff"),model_.gate_limits.data(),invalid_.data()+1);
      launch_check();
    }
  }
#endif
  cuda_check(cudaMemcpy(status,invalid_.data(),2*sizeof(int),cudaMemcpyDeviceToHost));
  require(!status[0], status[0]==3 ? "radial neighbor capacity exceeded" : "angular neighbor capacity exceeded");
#ifdef MOBIUS_FP32
  if (status[1]&1) edges.spline=false;
  if (!edges.spline || (status[1]&2)) edges.reverse={};
  if (prepared && model_.gate_limits.size())
    printf("Möbius FP32 first frame uses %s.\n",edges.spline ? "splines" : "direct gates");
#endif
  edges.offsets = offsets_;
  return edges;
}

void Mobius::compute(Box& box, const GPU_Vector<int>& types,
                     const GPU_Vector<double>& position, GPU_Vector<double>& potential,
                     GPU_Vector<double>& force, GPU_Vector<double>& virial) {
  using namespace mobius_native;
  // Declare before tensors so all scratch aliases return before this scope ends.
  ScratchScope workspace(scratch_);
  const Edges edges = make_edges(box, types, position);
  DescriptorState state;
#ifdef MOBIUS_FP32
  if (edges.candidate_rows) {
    state=earth_forward(model_,edges,invalid_.data());
    int invalid=0;
    cuda_check(cudaMemcpy(&invalid,invalid_.data(),sizeof(int),cudaMemcpyDeviceToHost));
    require(!invalid,invalid==1 ? "overlapping atoms" :
        invalid==3 ? "radial neighbor capacity exceeded" : "angular neighbor capacity exceeded");
  } else
#endif
    state=descriptor_forward(model_,edges);
  std::shared_ptr<LocalCache> local;
  Tensor hidden = local_forward(model_, edges, state.q, local), direction;
  const int layers = model_.i("message_layers");
  std::vector<std::shared_ptr<MessageCache>> scalar(layers);
  std::vector<std::shared_ptr<EquivariantCache>> angular(layers);
  const bool equivariant = model_.passes_angular_states();
  const bool local_equivariant = model_.i("state_l_max")>0;
  std::shared_ptr<LocalEquivariantCache> local_angular;
  if (local_equivariant)
    hidden = local_equivariant_forward(model_, hidden, state.moments, local_angular, &direction);
  for (int layer=0; layer<layers; ++layer) {
    const std::string prefix = "message_blocks."+std::to_string(layer);
    if (equivariant) {
      Tensor next_h, next_direction;
      equivariant_forward(model_,prefix,edges,hidden,direction,state.harmonics,state.moments,
                          next_h,next_direction,angular[layer],recompute_gates_ && layer+1<layers);
      hidden = next_h; direction = next_direction;
    } else hidden = message_forward(model_,prefix,edges,hidden,scalar[layer]);
  }
  std::shared_ptr<ReadoutCache> readout;
  Tensor energy = readout_forward(model_,edges,hidden,readout);
  Tensor dh = readout_backward(model_,edges,*readout), edge_gradient(edges.count,3);
  readout.reset();
  hidden=Tensor();
  Tensor d_direction, d_harmonics, d_moments, probe_gradient;
  if (equivariant) {
    d_direction = Tensor(direction.rows,direction.cols);
    direction=Tensor();
    d_harmonics = Tensor(state.harmonics.rows,state.harmonics.cols);
  }
  for (int layer=layers-1; layer>=0; --layer) {
    const std::string prefix = "message_blocks."+std::to_string(layer);
    if (equivariant) {
      Tensor previous_h;
      equivariant_backward(model_,prefix,edges,*angular[layer],dh,d_direction,
                           previous_h,d_harmonics,edge_gradient,probe_gradient);
      dh = previous_h;
      angular[layer].reset();
    } else {
      dh = message_backward(model_,prefix,edges,*scalar[layer],dh,edge_gradient);
      scalar[layer].reset();
    }
  }
  if (local_equivariant) {
    // The angular update adds a residual to hidden, so dh also flows unchanged to local_backward.
    d_moments = local_equivariant_backward(model_,*local_angular,dh,equivariant ? &d_direction : nullptr);
  }
  if (probe_gradient.size()) add_inplace(d_moments,probe_gradient);
  local_angular.reset();
  d_direction=Tensor();
  probe_gradient=Tensor();
  Tensor dq = local_backward(model_,*local,dh);
  local.reset();
#ifdef MOBIUS_FP32
  if (edges.candidate_rows) {
    earth_backward(model_,edges,state,dq,energy,potential.data(),force.data(),virial.data(),total_virial_);
    return;
  }
#endif
  descriptor_backward(model_,edges,state,dq,d_moments,d_harmonics,edge_gradient);
  add_zbl(model_,edges,energy,edge_gradient);
  accumulate_outputs(edges,energy,edge_gradient,potential.data(),force.data(),virial.data(),total_virial_);
  launch_check();
}
