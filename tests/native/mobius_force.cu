// Compile with the FP32 force.cu and -Irune/potential/src. Dyadic test
// values make every sum exact, independent of the order of accumulation.
#include "kernels.cuh"
#include <iostream>
#include <numeric>

using namespace mobius_native;

namespace {
void check(int degree, int shift, bool reorder=false, bool total_virial=false) {
  // Leave the last atom isolated and the last warp partially occupied.
  // Incoming and outgoing row lengths deliberately differ.
  constexpr int n=4099;
  const int count=(n-1)*degree;
  Edges edges;
  edges.atoms=n;
  edges.count=count;
  std::vector<int> output(n);
  for (int i=0;i<n;++i) output[i]=reorder ? n-1-i : i;
  Buffer<int> order;
  if (reorder) {
    order.assign(output);
    edges.output_index=order.data();
  }
  std::vector<int> offsets(n+1),center(count),neighbor(count);
  std::vector<Real> vectors(3*count),gradient(3*count),energy(n,0.25f);
  std::vector<double> p(n,1.5),f(3*n,-0.5),v(9*n,0.75);
  Buffer<double> potential,forces,virial;
  potential.assign(p);
  forces.assign(f);
  virial.assign(v);
  for (int i=0;i<n;++i) {
    offsets[i]=i*degree;
    energy[i]=(i%17)/16.f;
    p[output[i]]+=energy[i];
  }
  offsets[n]=count;
  for (int e=0;e<count;++e) {
    int i=center[e]=e/degree;
    int j=neighbor[e]=(i+shift+7*(e%degree)-i%3)%(n-1);
    for (int a=0;a<3;++a) {
      vectors[3*e+a]=((11*e+3*a)%31-15)/16.f;
      gradient[3*e+a]=((5*e+7*a)%29-14)/32.f;
      f[a*n+output[i]]+=gradient[3*e+a];
      f[a*n+output[j]]-=gradient[3*e+a];
    }
    const int a[9]={0,1,2,0,0,1,1,2,2}, b[9]={0,1,2,1,2,2,0,0,1};
    for (int k=0;k<9;++k)
      v[k*n+output[j]]-=vectors[3*e+a[k]]*gradient[3*e+b[k]];
  }
  edges.offsets.assign(offsets);
  edges.center.assign(center);
  edges.neighbor.assign(neighbor);
  edges.vectors=Tensor(count,3,Init::uninitialized);
  edges.vectors.values.assign(vectors);
  Tensor g(count,3,Init::uninitialized),u(n,1,Init::uninitialized);
  g.values.assign(gradient);
  u.values.assign(energy);
  accumulate_outputs(edges,u,g,potential.data(),forces.data(),virial.data(),total_virial);
  auto verify=[](const Buffer<double>& device,const std::vector<double>& expected) {
    std::vector<double> actual(expected.size());
    cuda_check(cudaMemcpy(actual.data(),device.data(),actual.size()*sizeof(double),cudaMemcpyDeviceToHost));
    if (actual!=expected) throw std::runtime_error("Incorrect accumulated output");
  };
  verify(potential,p);
  verify(forces,f);
  if (total_virial) {
    std::vector<double> actual(v.size());
    cuda_check(cudaMemcpy(actual.data(),virial.data(),actual.size()*sizeof(double),
                          cudaMemcpyDeviceToHost));
    for (int k=0;k<9;++k) {
      const double sum=std::accumulate(actual.begin()+k*n,actual.begin()+(k+1)*n,0.);
      const double expected=std::accumulate(v.begin()+k*n,v.begin()+(k+1)*n,0.);
      if (sum!=expected) throw std::runtime_error("Incorrect total virial");
    }
  } else verify(virial,v);
  std::cout << "Passed " << count << " directed edges, shift " << shift << '\n';
}
}

int main() {
  ScratchScope scope(std::make_shared<ScratchPool>());
  check(0,1);
  check(63,1);
  check(64,1);
  check(64,11);
  check(65,3);
  check(0,1,true);
  check(63,1,true);
  check(65,3,true);
  check(0,1,false,true);
  check(63,1,true,true);
  check(65,3,true,true);
}
