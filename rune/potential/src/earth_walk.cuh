// Earth direct evaluation on the cached Verlet rows. Only node tensors
// survive the forward pass. Positions and minimum images stay in double.
#include "zbl.cuh"

struct EarthWalk {
  int n,nt;
  const int *rows,*neighbors,*types,*order;
  const double* positions;
  double3 lengths;
  float radial,angular;
  const float *cr,*ca;
  const double2* zbl;
  const float* coeff;
  double inner,outer;

  __device__ bool vector(int i,int j,float* v,float& r,int* invalid) const {
    double x=positions[j]-positions[i], y=positions[n+j]-positions[n+i];
    double z=positions[2*n+j]-positions[2*n+i];
    x+=x<-.5*lengths.x ? lengths.x : x>.5*lengths.x ? -lengths.x : 0.;
    y+=y<-.5*lengths.y ? lengths.y : y>.5*lengths.y ? -lengths.y : 0.;
    z+=z<-.5*lengths.z ? lengths.z : z>.5*lengths.z ? -lengths.z : 0.;
    double d=x*x+y*y+z*z;
    if (!(d<double(radial)*radial)) return false;
    if (d<1.e-24) {
      if (invalid) atomicExch(invalid,1);
      return false;
    }
    v[0]=float(x); v[1]=float(y); v[2]=float(z);
    r=sqrtf(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    return true;
  }
};

template<int channels,int terms,bool backward>
__device__ __forceinline__ void walk_basis(float r,float cutoff,const float* weights,
    float* values,float* slopes) {
  radial_basis(r,cutoff,terms,[&](int k,float p,float fc,float slope) {
    #pragma unroll
    for (int c=0;c<channels;++c) {
      float w=weights[k*channels+c];
      if (!backward || channels==9) values[c]+=w*p*fc;
      if (backward) slopes[c]+=w*slope;
    }
  });
}

// Every block owns one atom. Reuse shared memory for the radial reduction
// and the angular contraction, preserving candidate order within a row.
__global__ void walk_forward(EarthWalk w,float* q,float* moments,int* invalid,
                             int max_radial,int max_angular) {
  constexpr int width=128;
  __shared__ float data[33][width+1];
  __shared__ int populations[4];
  int i=blockIdx.x,t=threadIdx.x;
  int nr=0,na=0;
  float m0=0,m1=0;
  for (int base=w.rows[i];base<w.rows[i+1];base+=width) {
    int count=min(width,w.rows[i+1]-base);
    int j=t<count ? w.neighbors[base+t] : i;
    float v[3],r=0;
    bool active=t<count && w.vector(i,j,v,r,invalid);
    int pair=w.types[i]*w.nt+w.types[j];
    float values[13]={};
    if (active && r<w.radial)
      walk_basis<13,17,false>(r,w.radial,w.cr+pair*221,values,nullptr);
    #pragma unroll
    for(int c=0;c<13;++c) data[c][t]=values[c];
    bool angular=active && r<w.angular;
    if (active) {
      double d=double(v[0])*v[0]+double(v[1])*v[1]+double(v[2])*v[2];
      nr+=d<double(w.radial)*w.radial;
      na+=d<double(w.angular)*w.angular;
    }
    // Compact only inside this block. A warp prefix keeps the original
    // neighbor order and removes the Verlet skin from the contraction.
    unsigned mask=__ballot_sync(0xffffffffu,angular);
    if (!(t%32)) populations[t/32]=__popc(mask);
    __syncthreads();
    // Each warp reduces several channels over the candidates in this tile.
    for (int c=t/32;c<13;c+=4) {
      int lane=t%32;
      float sum=0;
      #pragma unroll
      for (int k=lane;k<width;k+=32) sum+=data[c][k];
      sum=warp_sum(sum);
      if (!lane) q[i*103+c]+=sum;
    }
    __syncthreads();
    int slot=__popc(mask & ((1u<<(t%32))-1));
    int active_count=0;
    #pragma unroll
    for(int k=0;k<4;++k) {
      if(k<t/32) slot+=populations[k];
      active_count+=populations[k];
    }
    float weights[9]={};
    if (angular) {
      walk_basis<9,13,false>(r,w.angular,w.ca+pair*117,weights,nullptr);
      float inv=1.f/fmaxf(r,kTiny),unit[3]={v[0]*inv,v[1]*inv,v[2]*inv};
      #pragma unroll
      for(int c=0;c<24;++c) {
        float value,unused[3];
        earth_angular_component<false>(c,unit,value,unused);
        data[c][slot]=value;
      }
      #pragma unroll
      for(int c=0;c<9;++c) data[24+c][slot]=weights[c];
    }
    __syncthreads();
    #pragma unroll 8
    for(int k=0;k<active_count;++k) {
      m0+=data[24+t/24][k]*data[t%24][k];
      if(t+width<216) m1+=data[24+(t+width)/24][k]*data[(t+width)%24][k];
    }
    __syncthreads();
  }
  moments[i*216+t]=m0;
  if(t+width<216) moments[i*216+t+width]=m1;
  data[0][t]=float(nr); data[1][t]=float(na);
  __syncthreads();
  if (t<32) {
    int radial_count=0,angular_count=0;
    for(int k=t;k<width;k+=32) {
      radial_count+=int(data[0][k]); angular_count+=int(data[1][k]);
    }
    if (warp_sum(radial_count)>max_radial && !t) atomicExch(invalid,3);
    if (warp_sum(angular_count)>max_angular && !t) atomicExch(invalid,4);
  }
}

// Each warp owns one center and replays its directed edges. The incoming
// force and per-atom virial belong to j, including when atoms are reordered.
template<bool total>
__global__ void walk_backward(EarthWalk w,const float* dq,const float* gradient,
    const float* energy,double* potential,double* force,double* virial) {
  int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x%32;
  if(i>=w.n) return;
  int out=w.order ? w.order[i] : i;
  double sum[12]={};
  float repulsion=0;
  for(int edge=w.rows[i]+lane;edge<w.rows[i+1];edge+=32) {
    int j=w.neighbors[edge];
    float v[3],r;
    if(!w.vector(i,j,v,r,nullptr)) continue;
    int pair=w.types[i]*w.nt+w.types[j];
    float inv=1.f/fmaxf(r,kTiny),unit[3]={v[0]*inv,v[1]*inv,v[2]*inv};
    float dr=0,du[3]={};
    if (r<w.radial) {
      float slopes[13]={};
      walk_basis<13,17,true>(r,w.radial,w.cr+pair*221,nullptr,slopes);
      #pragma unroll
      for(int c=0;c<13;++c) dr+=dq[103*i+c]*slopes[c];
    }
    if (r<w.angular) {
      float a[9]={},da[9]={};
      walk_basis<9,13,true>(r,w.angular,w.ca+pair*117,a,da);
      #pragma unroll
      for(int c=0;c<24;++c) {
        float value,d[3];
        earth_angular_component<true>(c,unit,value,d);
        float wa=0,wr=0;
        #pragma unroll
        for(int k=0;k<9;++k) {
          float g=gradient[216*i+24*k+c];
          wa+=g*a[k]; wr+=g*da[k];
        }
        dr+=wr*value;
        for(int k=0;k<3;++k) du[k]+=wa*d[k];
      }
    }
    float proj=unit[0]*du[0]+unit[1]*du[1]+unit[2]*du[2];
    float g[3];
    for(int k=0;k<3;++k) g[k]=dr*unit[k]+inv*(du[k]-proj*unit[k]);
    if(w.zbl && r<=w.outer+1.e-5) {
      double d=sqrt(double(v[0])*v[0]+double(v[1])*v[1]+double(v[2])*v[2]);
      if(d<w.outer) {
        float e;
        double slope=zbl_derivative(d,fmax(d,1.e-12),w.inner,w.outer,w.coeff,w.zbl[pair],e);
        repulsion+=e;
        for(int k=0;k<3;++k) g[k]+=slope*v[k];
      }
    }
    int dest=w.order ? w.order[j] : j;
    #pragma unroll
    for(int k=0;k<3;++k) {
      sum[k]+=g[k];
      atomicAdd(force+k*w.n+dest,-double(g[k]));
    }
    const int x[9]={0,1,2,0,0,1,1,2,2},y[9]={0,1,2,1,2,2,0,0,1};
    #pragma unroll
    for(int k=0;k<9;++k) {
      double value=-double(v[x[k]]*g[y[k]]);
      if (total) sum[k+3]+=value;
      else atomicAdd(virial+k*w.n+dest,value);
    }
  }
  repulsion=warp_sum(repulsion);
  constexpr int nsum=total ? 12 : 3;
  #pragma unroll
  for(int k=0;k<nsum;++k)
    for(int delta=16;delta;delta/=2) sum[k]+=__shfl_down_sync(0xffffffffu,sum[k],delta);
  if (!lane) {
    potential[out]+=double(energy[i]+repulsion);
    for(int k=0;k<3;++k) atomicAdd(force+k*w.n+out,sum[k]);
    if(total) for(int k=0;k<9;++k) virial[k*w.n+out]+=sum[k+3];
  }
}
