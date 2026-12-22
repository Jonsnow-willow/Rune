#pragma once
// Included inside the native evaluator's anonymous namespace.
__device__ inline double zbl_derivative(double raw_r,double r,double inner,double outer,
    const Real* coeff,double2 pair,Real& energy) {
  const double ai=pair.x, prefactor=pair.y;
  double s=0.,ds=0.;
  for(int k=0;k<4;++k) {
    const double rate=coeff[2*k+1]*ai;
    const double term=coeff[2*k]*exp(-rate*r);
    s+=term; ds-=rate*term;
  }
  double fc=1.,dfc=0.;
  if(r>=inner) {
    const double width=fmax(outer-inner,1.e-12);
    const double angle=3.14159265358979323846*(r-inner)/width;
    fc=0.5*cos(angle)+0.5;
    dfc=-0.5*sin(angle)*3.14159265358979323846/width;
  }
  const double screened=prefactor*s/r;
  energy=Real(0.5*screened*fc);
  const double dr=raw_r>=1.e-12 ? 0.5*(prefactor*(ds/r-s/(r*r))*fc+screened*dfc)/r : 0.;
  return dr;
}
