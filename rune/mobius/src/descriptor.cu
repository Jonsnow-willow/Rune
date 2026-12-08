// Descriptor values and their analytical coordinate derivatives.
// Sparse polynomials are exported from the Python descriptor, keeping the
// NEP-style raw moment metric separate from the normalized direction states.
#include "kernels.cuh"
#include <cmath>

namespace mobius_native {

struct DescriptorCache {
  Tensor angular_radial, radial_derivative, angular_derivative;
};

namespace {
constexpr int threads = 128;
constexpr Real pi = 3.1415926535897932384626433832795;

__device__ Real power(Real x, int exponent) {
  Real value = kOne;
  for (int k = 0; k < exponent; ++k) value *= x;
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

__device__ void radial_channel(
    Real distance, Real cutoff, const Real* coefficients, int count,
    Real& value, Real& derivative) {
  value = derivative = kZero;
  if (distance >= cutoff) return;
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
    value += coefficients[k] * kHalf * (polynomial + kOne) * fc;
    derivative += coefficients[k] * kHalf * (dpolynomial * fc + (polynomial + kOne) * dfc);
  }
}

__global__ void basis_kernel(
    int edge_count, int components, const Real* vectors,
    const Real* terms, const Real* offsets, Real* basis) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= edge_count * components) return;
  int edge = index / components, component = index % components;
  const Real* vector = vectors + 3 * edge;
  Real inverse = kOne / fmax(sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]), kTiny);
  Real unit[3] = {vector[0] * inverse, vector[1] * inverse, vector[2] * inverse};
  Real value, derivative[3];
  angular_component(component, terms, offsets, unit, value, derivative);
  basis[index] = value;
}

__global__ void radial_kernel(
    int edge_count, int channels, int basis_count, int type_count, int qdim,
    Real cutoff, const int* center, const int* neighbor, const int* types,
    const Real* vectors, const Real* coefficients, Real* q,
    Real* radial, Real* radial_derivative) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= edge_count * channels) return;
  int edge = index / channels, channel = index % channels;
  const Real* vector = vectors + 3 * edge;
  Real distance = sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);
  int pair = types[center[edge]] * type_count + types[neighbor[edge]];
  Real value, derivative;
  radial_channel(distance, cutoff, coefficients + (pair * channels + channel) * basis_count,
                 basis_count, value, derivative);
  radial_derivative[index] = derivative;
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

__global__ void invariant_kernel(
    int atoms, int channels, int components, int outputs, int radial_channels,
    int qdim, const Real* terms, const Real* offsets,
    const Real* moments, Real* q) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= atoms * channels * outputs) return;
  int atom = index / (channels * outputs), output = (index / channels) % outputs;
  int channel = index % channels;
  const Real* row = moments + (atom * channels + channel) * components;
  Real value = kZero;
  for (int t = int(offsets[output]); t < int(offsets[output + 1]); ++t) {
    const Real* term = terms + 7 * t;
    Real monomial = term[1];
    for (int k = 0; k < int(term[2]); ++k) monomial *= row[int(term[3 + k])];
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

__global__ void moment_gradient_kernel(
    int atoms, int channels, int components, int radial_channels, int qdim,
    const Real* terms, const Real* offsets, const Real* moments,
    const Real* dq, const Real* direct, Real* gradient) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= atoms * channels * components) return;
  int atom = index / (channels * components);
  int channel = (index / components) % channels, component = index % components;
  const Real* row = moments + (atom * channels + channel) * components;
  // The loader differentiates the same exported polynomials once and groups
  // their terms by destination component. Keep this component's full sum in
  // one register, including the independent equivariant moment contribution.
  Real value = direct ? direct[index] : kZero;
  for (int t = int(offsets[component]); t < int(offsets[component + 1]); ++t) {
    const Real* term = terms + 6 * t;
    int output = int(term[0]), degree = int(term[2]);
    Real product = term[1] * dq[atom * qdim + radial_channels + output * channels + channel];
    for (int k = 0; k < degree; ++k) product *= row[int(term[3 + k])];
    value += product;
  }
  gradient[index] = value;
}

__global__ void geometry_gradient_kernel(
    int edges, int radial_channels, int angular_channels, int components,
    int eq_components, int qdim, const int* center, const Real* vectors,
    const Real* radial_derivative, const Real* angular_radial,
    const Real* angular_derivative, const Real* moment_gradient,
    const Real* dq, const Real* dY, const Real* scale,
    const Real* terms, const Real* offsets, Real* edge_gradient) {
  int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edges) return;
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

int blocks(int count) { return (count + threads - 1) / threads; }
}  // namespace

void prepare_descriptor_model(Model& model) {
  // Differentiate the exported invariant polynomials once at model loading.
  // The original tables and all learned weights stay unchanged. Grouping by
  // destination component preserves each component's original term order.
  const Tensor& original = model.t("desc.invariant_terms");
  int order = model.i("l_max"), outputs = model.i("num_L");
  if (original.cols != 7 || order < 1 || order > 8 || outputs < 1)
    throw std::runtime_error("Invalid descriptor invariant table dimensions");
  int components = order * (order + 2);
  std::vector<Real> host(original.size());
  if (!host.empty())
    cuda_check(cudaMemcpy(host.data(), original.data(), host.size() * sizeof(Real),
                          cudaMemcpyDeviceToHost));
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
}

DescriptorState descriptor_forward(const Model& model, const Edges& edges) {
  int nr = model.i("n_desc_radial"), na = model.i("n_desc_angular");
  int order = model.i("l_max"), components = order * (order + 2);
  int eq_order = model.i("equivariant_l_max");
  int eq_components = model.i("message_mode") == 1 ? eq_order * (eq_order + 2) : 0;
  int outputs = model.i("num_L"), qdim = model.i("input_dim");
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
  Tensor basis(edges.count, components, Init::uninitialized);
  cache.angular_radial = Tensor(edges.count, na, Init::uninitialized);
  cache.radial_derivative = Tensor(edges.count, nr, Init::uninitialized);
  cache.angular_derivative = Tensor(edges.count, na, Init::uninitialized);
  if (edges.count) {
    basis_kernel<<<blocks(edges.count * components), threads>>>(
        edges.count, components, edges.vectors.data(), model.t("desc.basis_terms").data(),
        model.t("desc.basis_offsets").data(), basis.data());
    radial_kernel<<<blocks(edges.count * nr), threads>>>(
        edges.count, nr, model.i("k_max_radial"), model.i("n_types"), qdim,
        model.r("rcut_radial"), edges.center.data(), edges.neighbor.data(), edges.types.data(),
        edges.vectors.data(), model.t("descriptor.radial.c_table").data(), state.q.data(),
        nullptr, cache.radial_derivative.data());
    radial_kernel<<<blocks(edges.count * na), threads>>>(
        edges.count, na, model.i("k_max_angular"), model.i("n_types"), qdim,
        model.r("rcut_angular"), edges.center.data(), edges.neighbor.data(), edges.types.data(),
        edges.vectors.data(), model.t("descriptor.angular.c_table").data(), nullptr,
        cache.angular_radial.data(), cache.angular_derivative.data());
    if (eq_components)
      harmonics_kernel<<<blocks(edges.count * eq_components), threads>>>(
          edges.count, components, eq_components, basis.data(),
          model.t("desc.orthonormal_scale").data(), state.harmonics.data());
    launch_check();
  }
  if (edges.atoms) {
    moments_kernel<<<blocks(edges.atoms * na * components), threads>>>(
        edges.atoms, na, components, edges.offsets.data(), cache.angular_radial.data(),
        basis.data(), state.moments.data());
    invariant_kernel<<<blocks(edges.atoms * na * outputs), threads>>>(
        edges.atoms, na, components, outputs, nr, qdim,
        model.t("desc.invariant_terms").data(), model.t("desc.invariant_offsets").data(),
        state.moments.data(), state.q.data());
    launch_check();
  }
  return state;
}

void descriptor_backward(
    const Model& model, const Edges& edges, const DescriptorState& state,
    const Tensor& dq, const Tensor& dmom, const Tensor& dY, Tensor& edge_gradient) {
  if (!edges.count) return;
  int nr = model.i("n_desc_radial"), na = model.i("n_desc_angular");
  int order = model.i("l_max"), components = order * (order + 2);
  int eq_order = model.i("equivariant_l_max");
  int eq_components = model.i("message_mode") == 1 ? eq_order * (eq_order + 2) : 0;
  int qdim = model.i("input_dim");
  const auto& cache = *state.cache;
  Tensor gradient(edges.atoms, na * components, Init::uninitialized);
  moment_gradient_kernel<<<blocks(edges.atoms * na * components), threads>>>(
      edges.atoms, na, components, nr, qdim,
      model.t("desc.invariant_derivative_terms").data(),
      model.t("desc.invariant_derivative_offsets").data(), state.moments.data(), dq.data(),
      dmom.size() ? dmom.data() : nullptr, gradient.data());
  geometry_gradient_kernel<<<blocks(edges.count), threads>>>(
      edges.count, nr, na, components, eq_components, qdim, edges.center.data(),
      edges.vectors.data(), cache.radial_derivative.data(), cache.angular_radial.data(),
      cache.angular_derivative.data(), gradient.data(), dq.data(), dY.size() ? dY.data() : nullptr,
      model.t("desc.orthonormal_scale").data(), model.t("desc.basis_terms").data(),
      model.t("desc.basis_offsets").data(), edge_gradient.data());
  launch_check();
}

}  // namespace mobius_native
