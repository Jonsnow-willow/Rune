// Included by descriptor.cu inside its anonymous namespace (FP32 only).
// Fixed-degree NEP angular polynomials and invariants for Earth. Coefficients
// and component ordering match the exported polynomial tables. Dispatch is
// enabled only when the model's FP32 tables exactly match these constants.
// Each derivative is the algebraic derivative of its corresponding value.
template<int component,bool gradients>
__device__ __forceinline__ void earth_angular_fixed(const Real* unit,Real& value,Real* derivative) {
  const Real x=unit[0],y=unit[1],z=unit[2];
  const Real x2=x*x,y2=y*y,z2=z*z;
  const Real x3=x2*x,y3=y2*y,z3=z2*z;
  const Real x4=x2*x2,y4=y2*y2,z4=z2*z2;
  if constexpr (component==0) {
    value=1.0f*z;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=0.0f;
      derivative[2]=1.0f;
    }
  }
  else if constexpr (component==1) {
    value=1.0f*x;
    if constexpr (gradients) {
      derivative[0]=1.0f;
      derivative[1]=0.0f;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==2) {
    value=1.0f*y;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=1.0f;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==3) {
    value=-1.0f + 3.0f*z2;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=0.0f;
      derivative[2]=6.0f*z;
    }
  }
  else if constexpr (component==4) {
    value=1.0f*x*z;
    if constexpr (gradients) {
      derivative[0]=1.0f*z;
      derivative[1]=0.0f;
      derivative[2]=1.0f*x;
    }
  }
  else if constexpr (component==5) {
    value=1.0f*y*z;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=1.0f*z;
      derivative[2]=1.0f*y;
    }
  }
  else if constexpr (component==6) {
    value=1.0f*x2 + -1.0f*y2;
    if constexpr (gradients) {
      derivative[0]=2.0f*x;
      derivative[1]=-2.0f*y;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==7) {
    value=2.0f*x*y;
    if constexpr (gradients) {
      derivative[0]=2.0f*y;
      derivative[1]=2.0f*x;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==8) {
    value=-3.0f*z + 5.0f*z3;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=0.0f;
      derivative[2]=-3.0f + 15.0f*z2;
    }
  }
  else if constexpr (component==9) {
    value=-1.0f*x + 5.0f*x*z2;
    if constexpr (gradients) {
      derivative[0]=-1.0f + 5.0f*z2;
      derivative[1]=0.0f;
      derivative[2]=10.0f*x*z;
    }
  }
  else if constexpr (component==10) {
    value=-1.0f*y + 5.0f*y*z2;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=-1.0f + 5.0f*z2;
      derivative[2]=10.0f*y*z;
    }
  }
  else if constexpr (component==11) {
    value=1.0f*x2*z + -1.0f*y2*z;
    if constexpr (gradients) {
      derivative[0]=2.0f*x*z;
      derivative[1]=-2.0f*y*z;
      derivative[2]=1.0f*x2 + -1.0f*y2;
    }
  }
  else if constexpr (component==12) {
    value=2.0f*x*y*z;
    if constexpr (gradients) {
      derivative[0]=2.0f*y*z;
      derivative[1]=2.0f*x*z;
      derivative[2]=2.0f*x*y;
    }
  }
  else if constexpr (component==13) {
    value=1.0f*x3 + -3.0f*x*y2;
    if constexpr (gradients) {
      derivative[0]=3.0f*x2 + -3.0f*y2;
      derivative[1]=-6.0f*x*y;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==14) {
    value=3.0f*x2*y + -1.0f*y3;
    if constexpr (gradients) {
      derivative[0]=6.0f*x*y;
      derivative[1]=3.0f*x2 + -3.0f*y2;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==15) {
    value=3.0f + -30.0f*z2 + 35.0f*z4;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=0.0f;
      derivative[2]=-60.0f*z + 140.0f*z3;
    }
  }
  else if constexpr (component==16) {
    value=-3.0f*x*z + 7.0f*x*z3;
    if constexpr (gradients) {
      derivative[0]=-3.0f*z + 7.0f*z3;
      derivative[1]=0.0f;
      derivative[2]=-3.0f*x + 21.0f*x*z2;
    }
  }
  else if constexpr (component==17) {
    value=-3.0f*y*z + 7.0f*y*z3;
    if constexpr (gradients) {
      derivative[0]=0.0f;
      derivative[1]=-3.0f*z + 7.0f*z3;
      derivative[2]=-3.0f*y + 21.0f*y*z2;
    }
  }
  else if constexpr (component==18) {
    value=-1.0f*x2 + 7.0f*x2*z2 + 1.0f*y2 + -7.0f*y2*z2;
    if constexpr (gradients) {
      derivative[0]=-2.0f*x + 14.0f*x*z2;
      derivative[1]=2.0f*y + -14.0f*y*z2;
      derivative[2]=14.0f*x2*z + -14.0f*y2*z;
    }
  }
  else if constexpr (component==19) {
    value=-2.0f*x*y + 14.0f*x*y*z2;
    if constexpr (gradients) {
      derivative[0]=-2.0f*y + 14.0f*y*z2;
      derivative[1]=-2.0f*x + 14.0f*x*z2;
      derivative[2]=28.0f*x*y*z;
    }
  }
  else if constexpr (component==20) {
    value=1.0f*x3*z + -3.0f*x*y2*z;
    if constexpr (gradients) {
      derivative[0]=3.0f*x2*z + -3.0f*y2*z;
      derivative[1]=-6.0f*x*y*z;
      derivative[2]=1.0f*x3 + -3.0f*x*y2;
    }
  }
  else if constexpr (component==21) {
    value=3.0f*x2*y*z + -1.0f*y3*z;
    if constexpr (gradients) {
      derivative[0]=6.0f*x*y*z;
      derivative[1]=3.0f*x2*z + -3.0f*y2*z;
      derivative[2]=3.0f*x2*y + -1.0f*y3;
    }
  }
  else if constexpr (component==22) {
    value=1.0f*x4 + -6.0f*x2*y2 + 1.0f*y4;
    if constexpr (gradients) {
      derivative[0]=4.0f*x3 + -12.0f*x*y2;
      derivative[1]=-12.0f*x2*y + 4.0f*y3;
      derivative[2]=0.0f;
    }
  }
  else if constexpr (component==23) {
    value=4.0f*x3*y + -4.0f*x*y3;
    if constexpr (gradients) {
      derivative[0]=12.0f*x2*y + -4.0f*y3;
      derivative[1]=4.0f*x3 + -12.0f*x*y2;
      derivative[2]=0.0f;
    }
  }
}
template<bool gradients>
__device__ __forceinline__ void earth_angular_component(int component,const Real* unit,Real& value,Real* derivative) {
  switch (component) {
    case 0: earth_angular_fixed<0,gradients>(unit,value,derivative); break;
    case 1: earth_angular_fixed<1,gradients>(unit,value,derivative); break;
    case 2: earth_angular_fixed<2,gradients>(unit,value,derivative); break;
    case 3: earth_angular_fixed<3,gradients>(unit,value,derivative); break;
    case 4: earth_angular_fixed<4,gradients>(unit,value,derivative); break;
    case 5: earth_angular_fixed<5,gradients>(unit,value,derivative); break;
    case 6: earth_angular_fixed<6,gradients>(unit,value,derivative); break;
    case 7: earth_angular_fixed<7,gradients>(unit,value,derivative); break;
    case 8: earth_angular_fixed<8,gradients>(unit,value,derivative); break;
    case 9: earth_angular_fixed<9,gradients>(unit,value,derivative); break;
    case 10: earth_angular_fixed<10,gradients>(unit,value,derivative); break;
    case 11: earth_angular_fixed<11,gradients>(unit,value,derivative); break;
    case 12: earth_angular_fixed<12,gradients>(unit,value,derivative); break;
    case 13: earth_angular_fixed<13,gradients>(unit,value,derivative); break;
    case 14: earth_angular_fixed<14,gradients>(unit,value,derivative); break;
    case 15: earth_angular_fixed<15,gradients>(unit,value,derivative); break;
    case 16: earth_angular_fixed<16,gradients>(unit,value,derivative); break;
    case 17: earth_angular_fixed<17,gradients>(unit,value,derivative); break;
    case 18: earth_angular_fixed<18,gradients>(unit,value,derivative); break;
    case 19: earth_angular_fixed<19,gradients>(unit,value,derivative); break;
    case 20: earth_angular_fixed<20,gradients>(unit,value,derivative); break;
    case 21: earth_angular_fixed<21,gradients>(unit,value,derivative); break;
    case 22: earth_angular_fixed<22,gradients>(unit,value,derivative); break;
    case 23: earth_angular_fixed<23,gradients>(unit,value,derivative); break;
  }
}

__device__ __forceinline__ Real earth_invariant(int output,const Real* row) {
  Real value=0.0f;
  switch (output) {
  case 0:
    value+=0.238732412f*row[0]*row[0];
    value+=0.238732412f*row[1]*row[1];
    value+=0.238732412f*row[2]*row[2];
    break;
  case 1:
    value+=0.0994718373f*row[3]*row[3];
    value+=1.19366205f*row[4]*row[4];
    value+=1.19366205f*row[5]*row[5];
    value+=0.298415512f*row[6]*row[6];
    value+=0.298415512f*row[7]*row[7];
    break;
  case 2:
    value+=0.139260575f*row[8]*row[8];
    value+=0.20889087f*row[9]*row[9];
    value+=0.20889087f*row[10]*row[10];
    value+=2.08890867f*row[11]*row[11];
    value+=2.08890867f*row[12]*row[12];
    value+=0.348151445f*row[13]*row[13];
    value+=0.348151445f*row[14]*row[14];
    break;
  case 3:
    value+=0.0111905821f*row[15]*row[15];
    value+=0.447623283f*row[16]*row[16];
    value+=0.447623283f*row[17]*row[17];
    value+=0.223811641f*row[18]*row[18];
    value+=0.223811641f*row[19]*row[19];
    value+=3.13336301f*row[20]*row[20];
    value+=3.13336301f*row[21]*row[21];
    value+=0.391670376f*row[22]*row[22];
    value+=0.391670376f*row[23]*row[23];
    break;
  case 4:
    value+=-0.00749948062f*row[3]*row[3]*row[3];
    value+=-0.134990647f*row[3]*row[4]*row[4];
    value+=-0.134990647f*row[3]*row[5]*row[5];
    value+=0.0674953237f*row[3]*row[6]*row[6];
    value+=0.0674953237f*row[3]*row[7]*row[7];
    value+=0.404971957f*row[6]*row[5]*row[5];
    value+=-0.404971957f*row[6]*row[4]*row[4];
    value+=-0.809943914f*row[4]*row[5]*row[7];
    break;
  case 5:
    value+=0.0265968107f*row[0]*row[0]*row[0]*row[0];
    value+=0.0531936213f*row[0]*row[0]*row[1]*row[1];
    value+=0.0531936213f*row[0]*row[0]*row[2]*row[2];
    value+=0.0265968107f*row[1]*row[1]*row[1]*row[1];
    value+=0.0531936213f*row[1]*row[1]*row[2]*row[2];
    value+=0.0265968107f*row[2]*row[2]*row[2]*row[2];
    break;
  case 6:
    value+=0.0274935514f*row[0]*row[0]*row[3];
    value+=0.164961308f*row[0]*row[1]*row[4];
    value+=0.164961308f*row[0]*row[2]*row[5];
    value+=-0.0137467757f*row[3]*row[1]*row[1];
    value+=-0.0137467757f*row[3]*row[2]*row[2];
    value+=0.0412403271f*row[6]*row[1]*row[1];
    value+=-0.0412403271f*row[6]*row[2]*row[2];
    value+=0.0824806541f*row[1]*row[2]*row[7];
    break;
  case 7:
    value+=-0.16836293f*row[12]*row[2]*row[4];
    value+=0.16836293f*row[11]*row[2]*row[5];
    value+=-0.16836293f*row[1]*row[11]*row[4];
    value+=-0.16836293f*row[1]*row[12]*row[5];
    value+=-0.0841814652f*row[0]*row[11]*row[6];
    value+=-0.0841814652f*row[0]*row[12]*row[7];
    value+=-0.0420907326f*row[14]*row[2]*row[6];
    value+=0.0420907326f*row[13]*row[2]*row[7];
    value+=-0.0420907326f*row[1]*row[13]*row[6];
    value+=-0.0420907326f*row[1]*row[14]*row[7];
    value+=-0.0673451722f*row[10]*row[0]*row[5];
    value+=-0.0673451722f*row[0]*row[4]*row[9];
    value+=-0.016836293f*row[10]*row[2]*row[3];
    value+=-0.016836293f*row[0]*row[3]*row[8];
    value+=-0.016836293f*row[1]*row[3]*row[9];
    value+=-0.00841814652f*row[10]*row[2]*row[6];
    value+=0.00841814652f*row[10]*row[1]*row[7];
    value+=0.00841814652f*row[2]*row[7]*row[9];
    value+=0.00841814652f*row[1]*row[6]*row[9];
    value+=0.0336725861f*row[2]*row[5]*row[8];
    value+=0.0336725861f*row[1]*row[4]*row[8];
    break;
  case 8:
    value+=0.00857262034f*row[3]*row[8]*row[8];
    value+=0.00964419823f*row[10]*row[10]*row[3];
    value+=0.00964419823f*row[3]*row[9]*row[9];
    value+=-0.0192883965f*row[10]*row[10]*row[6];
    value+=0.0192883965f*row[6]*row[9]*row[9];
    value+=0.025717862f*row[4]*row[8]*row[9];
    value+=0.025717862f*row[10]*row[5]*row[8];
    value+=-0.0267894398f*row[13]*row[13]*row[3];
    value+=-0.0267894398f*row[14]*row[14]*row[3];
    value+=-0.0321473256f*row[14]*row[7]*row[9];
    value+=-0.0321473256f*row[13]*row[6]*row[9];
    value+=-0.0321473256f*row[10]*row[14]*row[6];
    value+=0.0321473256f*row[10]*row[13]*row[7];
    value+=0.0385767929f*row[10]*row[7]*row[9];
    value+=-0.128589302f*row[11]*row[6]*row[8];
    value+=-0.128589302f*row[12]*row[7]*row[8];
    value+=0.192883968f*row[11]*row[4]*row[9];
    value+=0.192883968f*row[12]*row[5]*row[9];
    value+=0.192883968f*row[10]*row[12]*row[4];
    value+=-0.192883968f*row[10]*row[11]*row[5];
    value+=0.321473271f*row[12]*row[14]*row[4];
    value+=0.321473271f*row[11]*row[14]*row[5];
    value+=0.321473271f*row[13]*row[11]*row[4];
    value+=-0.321473271f*row[13]*row[12]*row[5];
    break;
  case 9:
    value+=-0.00364516419f*row[10]*row[15]*row[2];
    value+=-0.00364516419f*row[1]*row[15]*row[9];
    value+=0.00486021908f*row[0]*row[15]*row[8];
    value+=-0.00607527373f*row[1]*row[13]*row[18];
    value+=-0.00607527373f*row[1]*row[14]*row[19];
    value+=-0.00607527373f*row[2]*row[14]*row[18];
    value+=0.00607527373f*row[2]*row[13]*row[19];
    value+=-0.0182258207f*row[10]*row[18]*row[2];
    value+=0.0182258207f*row[1]*row[10]*row[19];
    value+=0.0182258207f*row[1]*row[18]*row[9];
    value+=0.0182258207f*row[2]*row[19]*row[9];
    value+=0.0243010949f*row[1]*row[16]*row[8];
    value+=0.0243010949f*row[2]*row[17]*row[8];
    value+=0.0364516415f*row[0]*row[10]*row[17];
    value+=0.0364516415f*row[0]*row[16]*row[9];
    value+=-0.0364516415f*row[1]*row[11]*row[16];
    value+=-0.0364516415f*row[1]*row[12]*row[17];
    value+=-0.0364516415f*row[2]*row[12]*row[16];
    value+=0.0364516415f*row[2]*row[11]*row[17];
    value+=0.0425269157f*row[1]*row[13]*row[22];
    value+=0.0425269157f*row[1]*row[14]*row[23];
    value+=-0.0425269157f*row[2]*row[14]*row[22];
    value+=0.0425269157f*row[2]*row[13]*row[23];
    value+=0.0729032829f*row[0]*row[11]*row[18];
    value+=0.0729032829f*row[0]*row[12]*row[19];
    value+=0.0850538313f*row[0]*row[13]*row[20];
    value+=0.0850538313f*row[0]*row[14]*row[21];
    value+=0.255161494f*row[1]*row[11]*row[20];
    value+=0.255161494f*row[1]*row[12]*row[21];
    value+=-0.255161494f*row[2]*row[12]*row[20];
    value+=0.255161494f*row[2]*row[11]*row[21];
    break;
  }
  return value;
}

__device__ __forceinline__ Real earth_moment_gradient(int component,const Real* row,const Real* dq) {
  Real value=0.0f;
  switch (component) {
  case 0:
    value+=0.238732412f*dq[0]*row[0];
    value+=0.238732412f*dq[0]*row[0];
    value+=0.0265968107f*dq[45]*row[0]*row[0]*row[0];
    value+=0.0265968107f*dq[45]*row[0]*row[0]*row[0];
    value+=0.0265968107f*dq[45]*row[0]*row[0]*row[0];
    value+=0.0265968107f*dq[45]*row[0]*row[0]*row[0];
    value+=0.0531936213f*dq[45]*row[0]*row[1]*row[1];
    value+=0.0531936213f*dq[45]*row[0]*row[1]*row[1];
    value+=0.0531936213f*dq[45]*row[0]*row[2]*row[2];
    value+=0.0531936213f*dq[45]*row[0]*row[2]*row[2];
    value+=0.0274935514f*dq[54]*row[0]*row[3];
    value+=0.0274935514f*dq[54]*row[0]*row[3];
    value+=0.164961308f*dq[54]*row[1]*row[4];
    value+=0.164961308f*dq[54]*row[2]*row[5];
    value+=-0.0841814652f*dq[63]*row[11]*row[6];
    value+=-0.0841814652f*dq[63]*row[12]*row[7];
    value+=-0.0673451722f*dq[63]*row[10]*row[5];
    value+=-0.0673451722f*dq[63]*row[4]*row[9];
    value+=-0.016836293f*dq[63]*row[3]*row[8];
    value+=0.00486021908f*dq[81]*row[15]*row[8];
    value+=0.0364516415f*dq[81]*row[10]*row[17];
    value+=0.0364516415f*dq[81]*row[16]*row[9];
    value+=0.0729032829f*dq[81]*row[11]*row[18];
    value+=0.0729032829f*dq[81]*row[12]*row[19];
    value+=0.0850538313f*dq[81]*row[13]*row[20];
    value+=0.0850538313f*dq[81]*row[14]*row[21];
    break;
  case 1:
    value+=0.238732412f*dq[0]*row[1];
    value+=0.238732412f*dq[0]*row[1];
    value+=0.0531936213f*dq[45]*row[0]*row[0]*row[1];
    value+=0.0531936213f*dq[45]*row[0]*row[0]*row[1];
    value+=0.0265968107f*dq[45]*row[1]*row[1]*row[1];
    value+=0.0265968107f*dq[45]*row[1]*row[1]*row[1];
    value+=0.0265968107f*dq[45]*row[1]*row[1]*row[1];
    value+=0.0265968107f*dq[45]*row[1]*row[1]*row[1];
    value+=0.0531936213f*dq[45]*row[1]*row[2]*row[2];
    value+=0.0531936213f*dq[45]*row[1]*row[2]*row[2];
    value+=0.164961308f*dq[54]*row[0]*row[4];
    value+=-0.0137467757f*dq[54]*row[3]*row[1];
    value+=-0.0137467757f*dq[54]*row[3]*row[1];
    value+=0.0412403271f*dq[54]*row[6]*row[1];
    value+=0.0412403271f*dq[54]*row[6]*row[1];
    value+=0.0824806541f*dq[54]*row[2]*row[7];
    value+=-0.16836293f*dq[63]*row[11]*row[4];
    value+=-0.16836293f*dq[63]*row[12]*row[5];
    value+=-0.0420907326f*dq[63]*row[13]*row[6];
    value+=-0.0420907326f*dq[63]*row[14]*row[7];
    value+=-0.016836293f*dq[63]*row[3]*row[9];
    value+=0.00841814652f*dq[63]*row[10]*row[7];
    value+=0.00841814652f*dq[63]*row[6]*row[9];
    value+=0.0336725861f*dq[63]*row[4]*row[8];
    value+=-0.00364516419f*dq[81]*row[15]*row[9];
    value+=-0.00607527373f*dq[81]*row[13]*row[18];
    value+=-0.00607527373f*dq[81]*row[14]*row[19];
    value+=0.0182258207f*dq[81]*row[10]*row[19];
    value+=0.0182258207f*dq[81]*row[18]*row[9];
    value+=0.0243010949f*dq[81]*row[16]*row[8];
    value+=-0.0364516415f*dq[81]*row[11]*row[16];
    value+=-0.0364516415f*dq[81]*row[12]*row[17];
    value+=0.0425269157f*dq[81]*row[13]*row[22];
    value+=0.0425269157f*dq[81]*row[14]*row[23];
    value+=0.255161494f*dq[81]*row[11]*row[20];
    value+=0.255161494f*dq[81]*row[12]*row[21];
    break;
  case 2:
    value+=0.238732412f*dq[0]*row[2];
    value+=0.238732412f*dq[0]*row[2];
    value+=0.0531936213f*dq[45]*row[0]*row[0]*row[2];
    value+=0.0531936213f*dq[45]*row[0]*row[0]*row[2];
    value+=0.0531936213f*dq[45]*row[1]*row[1]*row[2];
    value+=0.0531936213f*dq[45]*row[1]*row[1]*row[2];
    value+=0.0265968107f*dq[45]*row[2]*row[2]*row[2];
    value+=0.0265968107f*dq[45]*row[2]*row[2]*row[2];
    value+=0.0265968107f*dq[45]*row[2]*row[2]*row[2];
    value+=0.0265968107f*dq[45]*row[2]*row[2]*row[2];
    value+=0.164961308f*dq[54]*row[0]*row[5];
    value+=-0.0137467757f*dq[54]*row[3]*row[2];
    value+=-0.0137467757f*dq[54]*row[3]*row[2];
    value+=-0.0412403271f*dq[54]*row[6]*row[2];
    value+=-0.0412403271f*dq[54]*row[6]*row[2];
    value+=0.0824806541f*dq[54]*row[1]*row[7];
    value+=-0.16836293f*dq[63]*row[12]*row[4];
    value+=0.16836293f*dq[63]*row[11]*row[5];
    value+=-0.0420907326f*dq[63]*row[14]*row[6];
    value+=0.0420907326f*dq[63]*row[13]*row[7];
    value+=-0.016836293f*dq[63]*row[10]*row[3];
    value+=-0.00841814652f*dq[63]*row[10]*row[6];
    value+=0.00841814652f*dq[63]*row[7]*row[9];
    value+=0.0336725861f*dq[63]*row[5]*row[8];
    value+=-0.00364516419f*dq[81]*row[10]*row[15];
    value+=-0.00607527373f*dq[81]*row[14]*row[18];
    value+=0.00607527373f*dq[81]*row[13]*row[19];
    value+=-0.0182258207f*dq[81]*row[10]*row[18];
    value+=0.0182258207f*dq[81]*row[19]*row[9];
    value+=0.0243010949f*dq[81]*row[17]*row[8];
    value+=-0.0364516415f*dq[81]*row[12]*row[16];
    value+=0.0364516415f*dq[81]*row[11]*row[17];
    value+=-0.0425269157f*dq[81]*row[14]*row[22];
    value+=0.0425269157f*dq[81]*row[13]*row[23];
    value+=-0.255161494f*dq[81]*row[12]*row[20];
    value+=0.255161494f*dq[81]*row[11]*row[21];
    break;
  case 3:
    value+=0.0994718373f*dq[9]*row[3];
    value+=0.0994718373f*dq[9]*row[3];
    value+=-0.00749948062f*dq[36]*row[3]*row[3];
    value+=-0.00749948062f*dq[36]*row[3]*row[3];
    value+=-0.00749948062f*dq[36]*row[3]*row[3];
    value+=-0.134990647f*dq[36]*row[4]*row[4];
    value+=-0.134990647f*dq[36]*row[5]*row[5];
    value+=0.0674953237f*dq[36]*row[6]*row[6];
    value+=0.0674953237f*dq[36]*row[7]*row[7];
    value+=0.0274935514f*dq[54]*row[0]*row[0];
    value+=-0.0137467757f*dq[54]*row[1]*row[1];
    value+=-0.0137467757f*dq[54]*row[2]*row[2];
    value+=-0.016836293f*dq[63]*row[10]*row[2];
    value+=-0.016836293f*dq[63]*row[0]*row[8];
    value+=-0.016836293f*dq[63]*row[1]*row[9];
    value+=0.00857262034f*dq[72]*row[8]*row[8];
    value+=0.00964419823f*dq[72]*row[10]*row[10];
    value+=0.00964419823f*dq[72]*row[9]*row[9];
    value+=-0.0267894398f*dq[72]*row[13]*row[13];
    value+=-0.0267894398f*dq[72]*row[14]*row[14];
    break;
  case 4:
    value+=1.19366205f*dq[9]*row[4];
    value+=1.19366205f*dq[9]*row[4];
    value+=-0.134990647f*dq[36]*row[3]*row[4];
    value+=-0.134990647f*dq[36]*row[3]*row[4];
    value+=-0.404971957f*dq[36]*row[6]*row[4];
    value+=-0.404971957f*dq[36]*row[6]*row[4];
    value+=-0.809943914f*dq[36]*row[5]*row[7];
    value+=0.164961308f*dq[54]*row[0]*row[1];
    value+=-0.16836293f*dq[63]*row[12]*row[2];
    value+=-0.16836293f*dq[63]*row[1]*row[11];
    value+=-0.0673451722f*dq[63]*row[0]*row[9];
    value+=0.0336725861f*dq[63]*row[1]*row[8];
    value+=0.025717862f*dq[72]*row[8]*row[9];
    value+=0.192883968f*dq[72]*row[11]*row[9];
    value+=0.192883968f*dq[72]*row[10]*row[12];
    value+=0.321473271f*dq[72]*row[12]*row[14];
    value+=0.321473271f*dq[72]*row[13]*row[11];
    break;
  case 5:
    value+=1.19366205f*dq[9]*row[5];
    value+=1.19366205f*dq[9]*row[5];
    value+=-0.134990647f*dq[36]*row[3]*row[5];
    value+=-0.134990647f*dq[36]*row[3]*row[5];
    value+=0.404971957f*dq[36]*row[6]*row[5];
    value+=0.404971957f*dq[36]*row[6]*row[5];
    value+=-0.809943914f*dq[36]*row[4]*row[7];
    value+=0.164961308f*dq[54]*row[0]*row[2];
    value+=0.16836293f*dq[63]*row[11]*row[2];
    value+=-0.16836293f*dq[63]*row[1]*row[12];
    value+=-0.0673451722f*dq[63]*row[10]*row[0];
    value+=0.0336725861f*dq[63]*row[2]*row[8];
    value+=0.025717862f*dq[72]*row[10]*row[8];
    value+=0.192883968f*dq[72]*row[12]*row[9];
    value+=-0.192883968f*dq[72]*row[10]*row[11];
    value+=0.321473271f*dq[72]*row[11]*row[14];
    value+=-0.321473271f*dq[72]*row[13]*row[12];
    break;
  case 6:
    value+=0.298415512f*dq[9]*row[6];
    value+=0.298415512f*dq[9]*row[6];
    value+=0.0674953237f*dq[36]*row[3]*row[6];
    value+=0.0674953237f*dq[36]*row[3]*row[6];
    value+=0.404971957f*dq[36]*row[5]*row[5];
    value+=-0.404971957f*dq[36]*row[4]*row[4];
    value+=0.0412403271f*dq[54]*row[1]*row[1];
    value+=-0.0412403271f*dq[54]*row[2]*row[2];
    value+=-0.0841814652f*dq[63]*row[0]*row[11];
    value+=-0.0420907326f*dq[63]*row[14]*row[2];
    value+=-0.0420907326f*dq[63]*row[1]*row[13];
    value+=-0.00841814652f*dq[63]*row[10]*row[2];
    value+=0.00841814652f*dq[63]*row[1]*row[9];
    value+=-0.0192883965f*dq[72]*row[10]*row[10];
    value+=0.0192883965f*dq[72]*row[9]*row[9];
    value+=-0.0321473256f*dq[72]*row[13]*row[9];
    value+=-0.0321473256f*dq[72]*row[10]*row[14];
    value+=-0.128589302f*dq[72]*row[11]*row[8];
    break;
  case 7:
    value+=0.298415512f*dq[9]*row[7];
    value+=0.298415512f*dq[9]*row[7];
    value+=0.0674953237f*dq[36]*row[3]*row[7];
    value+=0.0674953237f*dq[36]*row[3]*row[7];
    value+=-0.809943914f*dq[36]*row[4]*row[5];
    value+=0.0824806541f*dq[54]*row[1]*row[2];
    value+=-0.0841814652f*dq[63]*row[0]*row[12];
    value+=0.0420907326f*dq[63]*row[13]*row[2];
    value+=-0.0420907326f*dq[63]*row[1]*row[14];
    value+=0.00841814652f*dq[63]*row[10]*row[1];
    value+=0.00841814652f*dq[63]*row[2]*row[9];
    value+=-0.0321473256f*dq[72]*row[14]*row[9];
    value+=0.0321473256f*dq[72]*row[10]*row[13];
    value+=0.0385767929f*dq[72]*row[10]*row[9];
    value+=-0.128589302f*dq[72]*row[12]*row[8];
    break;
  case 8:
    value+=0.139260575f*dq[18]*row[8];
    value+=0.139260575f*dq[18]*row[8];
    value+=-0.016836293f*dq[63]*row[0]*row[3];
    value+=0.0336725861f*dq[63]*row[2]*row[5];
    value+=0.0336725861f*dq[63]*row[1]*row[4];
    value+=0.00857262034f*dq[72]*row[3]*row[8];
    value+=0.00857262034f*dq[72]*row[3]*row[8];
    value+=0.025717862f*dq[72]*row[4]*row[9];
    value+=0.025717862f*dq[72]*row[10]*row[5];
    value+=-0.128589302f*dq[72]*row[11]*row[6];
    value+=-0.128589302f*dq[72]*row[12]*row[7];
    value+=0.00486021908f*dq[81]*row[0]*row[15];
    value+=0.0243010949f*dq[81]*row[1]*row[16];
    value+=0.0243010949f*dq[81]*row[2]*row[17];
    break;
  case 9:
    value+=0.20889087f*dq[18]*row[9];
    value+=0.20889087f*dq[18]*row[9];
    value+=-0.0673451722f*dq[63]*row[0]*row[4];
    value+=-0.016836293f*dq[63]*row[1]*row[3];
    value+=0.00841814652f*dq[63]*row[2]*row[7];
    value+=0.00841814652f*dq[63]*row[1]*row[6];
    value+=0.00964419823f*dq[72]*row[3]*row[9];
    value+=0.00964419823f*dq[72]*row[3]*row[9];
    value+=0.0192883965f*dq[72]*row[6]*row[9];
    value+=0.0192883965f*dq[72]*row[6]*row[9];
    value+=0.025717862f*dq[72]*row[4]*row[8];
    value+=-0.0321473256f*dq[72]*row[14]*row[7];
    value+=-0.0321473256f*dq[72]*row[13]*row[6];
    value+=0.0385767929f*dq[72]*row[10]*row[7];
    value+=0.192883968f*dq[72]*row[11]*row[4];
    value+=0.192883968f*dq[72]*row[12]*row[5];
    value+=-0.00364516419f*dq[81]*row[1]*row[15];
    value+=0.0182258207f*dq[81]*row[1]*row[18];
    value+=0.0182258207f*dq[81]*row[2]*row[19];
    value+=0.0364516415f*dq[81]*row[0]*row[16];
    break;
  case 10:
    value+=0.20889087f*dq[18]*row[10];
    value+=0.20889087f*dq[18]*row[10];
    value+=-0.0673451722f*dq[63]*row[0]*row[5];
    value+=-0.016836293f*dq[63]*row[2]*row[3];
    value+=-0.00841814652f*dq[63]*row[2]*row[6];
    value+=0.00841814652f*dq[63]*row[1]*row[7];
    value+=0.00964419823f*dq[72]*row[10]*row[3];
    value+=0.00964419823f*dq[72]*row[10]*row[3];
    value+=-0.0192883965f*dq[72]*row[10]*row[6];
    value+=-0.0192883965f*dq[72]*row[10]*row[6];
    value+=0.025717862f*dq[72]*row[5]*row[8];
    value+=-0.0321473256f*dq[72]*row[14]*row[6];
    value+=0.0321473256f*dq[72]*row[13]*row[7];
    value+=0.0385767929f*dq[72]*row[7]*row[9];
    value+=0.192883968f*dq[72]*row[12]*row[4];
    value+=-0.192883968f*dq[72]*row[11]*row[5];
    value+=-0.00364516419f*dq[81]*row[15]*row[2];
    value+=-0.0182258207f*dq[81]*row[18]*row[2];
    value+=0.0182258207f*dq[81]*row[1]*row[19];
    value+=0.0364516415f*dq[81]*row[0]*row[17];
    break;
  case 11:
    value+=2.08890867f*dq[18]*row[11];
    value+=2.08890867f*dq[18]*row[11];
    value+=0.16836293f*dq[63]*row[2]*row[5];
    value+=-0.16836293f*dq[63]*row[1]*row[4];
    value+=-0.0841814652f*dq[63]*row[0]*row[6];
    value+=-0.128589302f*dq[72]*row[6]*row[8];
    value+=0.192883968f*dq[72]*row[4]*row[9];
    value+=-0.192883968f*dq[72]*row[10]*row[5];
    value+=0.321473271f*dq[72]*row[14]*row[5];
    value+=0.321473271f*dq[72]*row[13]*row[4];
    value+=-0.0364516415f*dq[81]*row[1]*row[16];
    value+=0.0364516415f*dq[81]*row[2]*row[17];
    value+=0.0729032829f*dq[81]*row[0]*row[18];
    value+=0.255161494f*dq[81]*row[1]*row[20];
    value+=0.255161494f*dq[81]*row[2]*row[21];
    break;
  case 12:
    value+=2.08890867f*dq[18]*row[12];
    value+=2.08890867f*dq[18]*row[12];
    value+=-0.16836293f*dq[63]*row[2]*row[4];
    value+=-0.16836293f*dq[63]*row[1]*row[5];
    value+=-0.0841814652f*dq[63]*row[0]*row[7];
    value+=-0.128589302f*dq[72]*row[7]*row[8];
    value+=0.192883968f*dq[72]*row[5]*row[9];
    value+=0.192883968f*dq[72]*row[10]*row[4];
    value+=0.321473271f*dq[72]*row[14]*row[4];
    value+=-0.321473271f*dq[72]*row[13]*row[5];
    value+=-0.0364516415f*dq[81]*row[1]*row[17];
    value+=-0.0364516415f*dq[81]*row[2]*row[16];
    value+=0.0729032829f*dq[81]*row[0]*row[19];
    value+=0.255161494f*dq[81]*row[1]*row[21];
    value+=-0.255161494f*dq[81]*row[2]*row[20];
    break;
  case 13:
    value+=0.348151445f*dq[18]*row[13];
    value+=0.348151445f*dq[18]*row[13];
    value+=0.0420907326f*dq[63]*row[2]*row[7];
    value+=-0.0420907326f*dq[63]*row[1]*row[6];
    value+=-0.0267894398f*dq[72]*row[13]*row[3];
    value+=-0.0267894398f*dq[72]*row[13]*row[3];
    value+=-0.0321473256f*dq[72]*row[6]*row[9];
    value+=0.0321473256f*dq[72]*row[10]*row[7];
    value+=0.321473271f*dq[72]*row[11]*row[4];
    value+=-0.321473271f*dq[72]*row[12]*row[5];
    value+=-0.00607527373f*dq[81]*row[1]*row[18];
    value+=0.00607527373f*dq[81]*row[2]*row[19];
    value+=0.0425269157f*dq[81]*row[1]*row[22];
    value+=0.0425269157f*dq[81]*row[2]*row[23];
    value+=0.0850538313f*dq[81]*row[0]*row[20];
    break;
  case 14:
    value+=0.348151445f*dq[18]*row[14];
    value+=0.348151445f*dq[18]*row[14];
    value+=-0.0420907326f*dq[63]*row[2]*row[6];
    value+=-0.0420907326f*dq[63]*row[1]*row[7];
    value+=-0.0267894398f*dq[72]*row[14]*row[3];
    value+=-0.0267894398f*dq[72]*row[14]*row[3];
    value+=-0.0321473256f*dq[72]*row[7]*row[9];
    value+=-0.0321473256f*dq[72]*row[10]*row[6];
    value+=0.321473271f*dq[72]*row[12]*row[4];
    value+=0.321473271f*dq[72]*row[11]*row[5];
    value+=-0.00607527373f*dq[81]*row[1]*row[19];
    value+=-0.00607527373f*dq[81]*row[2]*row[18];
    value+=0.0425269157f*dq[81]*row[1]*row[23];
    value+=-0.0425269157f*dq[81]*row[2]*row[22];
    value+=0.0850538313f*dq[81]*row[0]*row[21];
    break;
  case 15:
    value+=0.0111905821f*dq[27]*row[15];
    value+=0.0111905821f*dq[27]*row[15];
    value+=-0.00364516419f*dq[81]*row[10]*row[2];
    value+=-0.00364516419f*dq[81]*row[1]*row[9];
    value+=0.00486021908f*dq[81]*row[0]*row[8];
    break;
  case 16:
    value+=0.447623283f*dq[27]*row[16];
    value+=0.447623283f*dq[27]*row[16];
    value+=0.0243010949f*dq[81]*row[1]*row[8];
    value+=0.0364516415f*dq[81]*row[0]*row[9];
    value+=-0.0364516415f*dq[81]*row[1]*row[11];
    value+=-0.0364516415f*dq[81]*row[2]*row[12];
    break;
  case 17:
    value+=0.447623283f*dq[27]*row[17];
    value+=0.447623283f*dq[27]*row[17];
    value+=0.0243010949f*dq[81]*row[2]*row[8];
    value+=0.0364516415f*dq[81]*row[0]*row[10];
    value+=-0.0364516415f*dq[81]*row[1]*row[12];
    value+=0.0364516415f*dq[81]*row[2]*row[11];
    break;
  case 18:
    value+=0.223811641f*dq[27]*row[18];
    value+=0.223811641f*dq[27]*row[18];
    value+=-0.00607527373f*dq[81]*row[1]*row[13];
    value+=-0.00607527373f*dq[81]*row[2]*row[14];
    value+=-0.0182258207f*dq[81]*row[10]*row[2];
    value+=0.0182258207f*dq[81]*row[1]*row[9];
    value+=0.0729032829f*dq[81]*row[0]*row[11];
    break;
  case 19:
    value+=0.223811641f*dq[27]*row[19];
    value+=0.223811641f*dq[27]*row[19];
    value+=-0.00607527373f*dq[81]*row[1]*row[14];
    value+=0.00607527373f*dq[81]*row[2]*row[13];
    value+=0.0182258207f*dq[81]*row[1]*row[10];
    value+=0.0182258207f*dq[81]*row[2]*row[9];
    value+=0.0729032829f*dq[81]*row[0]*row[12];
    break;
  case 20:
    value+=3.13336301f*dq[27]*row[20];
    value+=3.13336301f*dq[27]*row[20];
    value+=0.0850538313f*dq[81]*row[0]*row[13];
    value+=0.255161494f*dq[81]*row[1]*row[11];
    value+=-0.255161494f*dq[81]*row[2]*row[12];
    break;
  case 21:
    value+=3.13336301f*dq[27]*row[21];
    value+=3.13336301f*dq[27]*row[21];
    value+=0.0850538313f*dq[81]*row[0]*row[14];
    value+=0.255161494f*dq[81]*row[1]*row[12];
    value+=0.255161494f*dq[81]*row[2]*row[11];
    break;
  case 22:
    value+=0.391670376f*dq[27]*row[22];
    value+=0.391670376f*dq[27]*row[22];
    value+=0.0425269157f*dq[81]*row[1]*row[13];
    value+=-0.0425269157f*dq[81]*row[2]*row[14];
    break;
  case 23:
    value+=0.391670376f*dq[27]*row[23];
    value+=0.391670376f*dq[27]*row[23];
    value+=0.0425269157f*dq[81]*row[1]*row[14];
    value+=0.0425269157f*dq[81]*row[2]*row[13];
    break;
  }
  return value;
}

// Compare exact FP32 model tables before using the compiled formulas.
template<size_t n>
bool earth_table_matches(const Tensor& tensor,const Real (&expected)[n]) {
  if (tensor.size()!=n) return false;
  std::vector<Real> actual(n);
  cuda_check(cudaMemcpy(actual.data(),tensor.data(),n*sizeof(Real),cudaMemcpyDeviceToHost));
  return std::equal(actual.begin(),actual.end(),expected);
}
bool earth_polynomials_match(const Model& model) {
  static constexpr Real basis_terms[] = {
    0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f,
    2.0f, 1.0f, 0.0f, 1.0f, 0.0f, 3.0f, -1.0f, 0.0f, 0.0f, 0.0f,
    3.0f, 3.0f, 0.0f, 0.0f, 2.0f, 4.0f, 1.0f, 1.0f, 0.0f, 1.0f,
    5.0f, 1.0f, 0.0f, 1.0f, 1.0f, 6.0f, 1.0f, 2.0f, 0.0f, 0.0f,
    6.0f, -1.0f, 0.0f, 2.0f, 0.0f, 7.0f, 2.0f, 1.0f, 1.0f, 0.0f,
    8.0f, -3.0f, 0.0f, 0.0f, 1.0f, 8.0f, 5.0f, 0.0f, 0.0f, 3.0f,
    9.0f, -1.0f, 1.0f, 0.0f, 0.0f, 9.0f, 5.0f, 1.0f, 0.0f, 2.0f,
    10.0f, -1.0f, 0.0f, 1.0f, 0.0f, 10.0f, 5.0f, 0.0f, 1.0f, 2.0f,
    11.0f, 1.0f, 2.0f, 0.0f, 1.0f, 11.0f, -1.0f, 0.0f, 2.0f, 1.0f,
    12.0f, 2.0f, 1.0f, 1.0f, 1.0f, 13.0f, 1.0f, 3.0f, 0.0f, 0.0f,
    13.0f, -3.0f, 1.0f, 2.0f, 0.0f, 14.0f, 3.0f, 2.0f, 1.0f, 0.0f,
    14.0f, -1.0f, 0.0f, 3.0f, 0.0f, 15.0f, 3.0f, 0.0f, 0.0f, 0.0f,
    15.0f, -30.0f, 0.0f, 0.0f, 2.0f, 15.0f, 35.0f, 0.0f, 0.0f, 4.0f,
    16.0f, -3.0f, 1.0f, 0.0f, 1.0f, 16.0f, 7.0f, 1.0f, 0.0f, 3.0f,
    17.0f, -3.0f, 0.0f, 1.0f, 1.0f, 17.0f, 7.0f, 0.0f, 1.0f, 3.0f,
    18.0f, -1.0f, 2.0f, 0.0f, 0.0f, 18.0f, 7.0f, 2.0f, 0.0f, 2.0f,
    18.0f, 1.0f, 0.0f, 2.0f, 0.0f, 18.0f, -7.0f, 0.0f, 2.0f, 2.0f,
    19.0f, -2.0f, 1.0f, 1.0f, 0.0f, 19.0f, 14.0f, 1.0f, 1.0f, 2.0f,
    20.0f, 1.0f, 3.0f, 0.0f, 1.0f, 20.0f, -3.0f, 1.0f, 2.0f, 1.0f,
    21.0f, 3.0f, 2.0f, 1.0f, 1.0f, 21.0f, -1.0f, 0.0f, 3.0f, 1.0f,
    22.0f, 1.0f, 4.0f, 0.0f, 0.0f, 22.0f, -6.0f, 2.0f, 2.0f, 0.0f,
    22.0f, 1.0f, 0.0f, 4.0f, 0.0f, 23.0f, 4.0f, 3.0f, 1.0f, 0.0f,
    23.0f, -4.0f, 1.0f, 3.0f, 0.0f,
  };
  static constexpr Real basis_offsets[] = {
    0.0f, 1.0f, 2.0f, 3.0f, 5.0f, 6.0f, 7.0f, 9.0f, 10.0f, 12.0f,
    14.0f, 16.0f, 18.0f, 19.0f, 21.0f, 23.0f, 26.0f, 28.0f, 30.0f, 34.0f,
    36.0f, 38.0f, 40.0f, 43.0f, 45.0f,
  };
  static constexpr Real invariant_terms[] = {
    0.0f, 0.238732412f, 2.0f, 0.0f, 0.0f, -1.0f, -1.0f, 0.0f, 0.238732412f, 2.0f,
    1.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.238732412f, 2.0f, 2.0f, 2.0f, -1.0f,
    -1.0f, 1.0f, 0.0994718373f, 2.0f, 3.0f, 3.0f, -1.0f, -1.0f, 1.0f, 1.19366205f,
    2.0f, 4.0f, 4.0f, -1.0f, -1.0f, 1.0f, 1.19366205f, 2.0f, 5.0f, 5.0f,
    -1.0f, -1.0f, 1.0f, 0.298415512f, 2.0f, 6.0f, 6.0f, -1.0f, -1.0f, 1.0f,
    0.298415512f, 2.0f, 7.0f, 7.0f, -1.0f, -1.0f, 2.0f, 0.139260575f, 2.0f, 8.0f,
    8.0f, -1.0f, -1.0f, 2.0f, 0.20889087f, 2.0f, 9.0f, 9.0f, -1.0f, -1.0f,
    2.0f, 0.20889087f, 2.0f, 10.0f, 10.0f, -1.0f, -1.0f, 2.0f, 2.08890867f, 2.0f,
    11.0f, 11.0f, -1.0f, -1.0f, 2.0f, 2.08890867f, 2.0f, 12.0f, 12.0f, -1.0f,
    -1.0f, 2.0f, 0.348151445f, 2.0f, 13.0f, 13.0f, -1.0f, -1.0f, 2.0f, 0.348151445f,
    2.0f, 14.0f, 14.0f, -1.0f, -1.0f, 3.0f, 0.0111905821f, 2.0f, 15.0f, 15.0f,
    -1.0f, -1.0f, 3.0f, 0.447623283f, 2.0f, 16.0f, 16.0f, -1.0f, -1.0f, 3.0f,
    0.447623283f, 2.0f, 17.0f, 17.0f, -1.0f, -1.0f, 3.0f, 0.223811641f, 2.0f, 18.0f,
    18.0f, -1.0f, -1.0f, 3.0f, 0.223811641f, 2.0f, 19.0f, 19.0f, -1.0f, -1.0f,
    3.0f, 3.13336301f, 2.0f, 20.0f, 20.0f, -1.0f, -1.0f, 3.0f, 3.13336301f, 2.0f,
    21.0f, 21.0f, -1.0f, -1.0f, 3.0f, 0.391670376f, 2.0f, 22.0f, 22.0f, -1.0f,
    -1.0f, 3.0f, 0.391670376f, 2.0f, 23.0f, 23.0f, -1.0f, -1.0f, 4.0f, -0.00749948062f,
    3.0f, 3.0f, 3.0f, 3.0f, -1.0f, 4.0f, -0.134990647f, 3.0f, 3.0f, 4.0f,
    4.0f, -1.0f, 4.0f, -0.134990647f, 3.0f, 3.0f, 5.0f, 5.0f, -1.0f, 4.0f,
    0.0674953237f, 3.0f, 3.0f, 6.0f, 6.0f, -1.0f, 4.0f, 0.0674953237f, 3.0f, 3.0f,
    7.0f, 7.0f, -1.0f, 4.0f, 0.404971957f, 3.0f, 6.0f, 5.0f, 5.0f, -1.0f,
    4.0f, -0.404971957f, 3.0f, 6.0f, 4.0f, 4.0f, -1.0f, 4.0f, -0.809943914f, 3.0f,
    4.0f, 5.0f, 7.0f, -1.0f, 5.0f, 0.0265968107f, 4.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 5.0f, 0.0531936213f, 4.0f, 0.0f, 0.0f, 1.0f, 1.0f, 5.0f, 0.0531936213f,
    4.0f, 0.0f, 0.0f, 2.0f, 2.0f, 5.0f, 0.0265968107f, 4.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 5.0f, 0.0531936213f, 4.0f, 1.0f, 1.0f, 2.0f, 2.0f, 5.0f,
    0.0265968107f, 4.0f, 2.0f, 2.0f, 2.0f, 2.0f, 6.0f, 0.0274935514f, 3.0f, 0.0f,
    0.0f, 3.0f, -1.0f, 6.0f, 0.164961308f, 3.0f, 0.0f, 1.0f, 4.0f, -1.0f,
    6.0f, 0.164961308f, 3.0f, 0.0f, 2.0f, 5.0f, -1.0f, 6.0f, -0.0137467757f, 3.0f,
    3.0f, 1.0f, 1.0f, -1.0f, 6.0f, -0.0137467757f, 3.0f, 3.0f, 2.0f, 2.0f,
    -1.0f, 6.0f, 0.0412403271f, 3.0f, 6.0f, 1.0f, 1.0f, -1.0f, 6.0f, -0.0412403271f,
    3.0f, 6.0f, 2.0f, 2.0f, -1.0f, 6.0f, 0.0824806541f, 3.0f, 1.0f, 2.0f,
    7.0f, -1.0f, 7.0f, -0.16836293f, 3.0f, 12.0f, 2.0f, 4.0f, -1.0f, 7.0f,
    0.16836293f, 3.0f, 11.0f, 2.0f, 5.0f, -1.0f, 7.0f, -0.16836293f, 3.0f, 1.0f,
    11.0f, 4.0f, -1.0f, 7.0f, -0.16836293f, 3.0f, 1.0f, 12.0f, 5.0f, -1.0f,
    7.0f, -0.0841814652f, 3.0f, 0.0f, 11.0f, 6.0f, -1.0f, 7.0f, -0.0841814652f, 3.0f,
    0.0f, 12.0f, 7.0f, -1.0f, 7.0f, -0.0420907326f, 3.0f, 14.0f, 2.0f, 6.0f,
    -1.0f, 7.0f, 0.0420907326f, 3.0f, 13.0f, 2.0f, 7.0f, -1.0f, 7.0f, -0.0420907326f,
    3.0f, 1.0f, 13.0f, 6.0f, -1.0f, 7.0f, -0.0420907326f, 3.0f, 1.0f, 14.0f,
    7.0f, -1.0f, 7.0f, -0.0673451722f, 3.0f, 10.0f, 0.0f, 5.0f, -1.0f, 7.0f,
    -0.0673451722f, 3.0f, 0.0f, 4.0f, 9.0f, -1.0f, 7.0f, -0.016836293f, 3.0f, 10.0f,
    2.0f, 3.0f, -1.0f, 7.0f, -0.016836293f, 3.0f, 0.0f, 3.0f, 8.0f, -1.0f,
    7.0f, -0.016836293f, 3.0f, 1.0f, 3.0f, 9.0f, -1.0f, 7.0f, -0.00841814652f, 3.0f,
    10.0f, 2.0f, 6.0f, -1.0f, 7.0f, 0.00841814652f, 3.0f, 10.0f, 1.0f, 7.0f,
    -1.0f, 7.0f, 0.00841814652f, 3.0f, 2.0f, 7.0f, 9.0f, -1.0f, 7.0f, 0.00841814652f,
    3.0f, 1.0f, 6.0f, 9.0f, -1.0f, 7.0f, 0.0336725861f, 3.0f, 2.0f, 5.0f,
    8.0f, -1.0f, 7.0f, 0.0336725861f, 3.0f, 1.0f, 4.0f, 8.0f, -1.0f, 8.0f,
    0.00857262034f, 3.0f, 3.0f, 8.0f, 8.0f, -1.0f, 8.0f, 0.00964419823f, 3.0f, 10.0f,
    10.0f, 3.0f, -1.0f, 8.0f, 0.00964419823f, 3.0f, 3.0f, 9.0f, 9.0f, -1.0f,
    8.0f, -0.0192883965f, 3.0f, 10.0f, 10.0f, 6.0f, -1.0f, 8.0f, 0.0192883965f, 3.0f,
    6.0f, 9.0f, 9.0f, -1.0f, 8.0f, 0.025717862f, 3.0f, 4.0f, 8.0f, 9.0f,
    -1.0f, 8.0f, 0.025717862f, 3.0f, 10.0f, 5.0f, 8.0f, -1.0f, 8.0f, -0.0267894398f,
    3.0f, 13.0f, 13.0f, 3.0f, -1.0f, 8.0f, -0.0267894398f, 3.0f, 14.0f, 14.0f,
    3.0f, -1.0f, 8.0f, -0.0321473256f, 3.0f, 14.0f, 7.0f, 9.0f, -1.0f, 8.0f,
    -0.0321473256f, 3.0f, 13.0f, 6.0f, 9.0f, -1.0f, 8.0f, -0.0321473256f, 3.0f, 10.0f,
    14.0f, 6.0f, -1.0f, 8.0f, 0.0321473256f, 3.0f, 10.0f, 13.0f, 7.0f, -1.0f,
    8.0f, 0.0385767929f, 3.0f, 10.0f, 7.0f, 9.0f, -1.0f, 8.0f, -0.128589302f, 3.0f,
    11.0f, 6.0f, 8.0f, -1.0f, 8.0f, -0.128589302f, 3.0f, 12.0f, 7.0f, 8.0f,
    -1.0f, 8.0f, 0.192883968f, 3.0f, 11.0f, 4.0f, 9.0f, -1.0f, 8.0f, 0.192883968f,
    3.0f, 12.0f, 5.0f, 9.0f, -1.0f, 8.0f, 0.192883968f, 3.0f, 10.0f, 12.0f,
    4.0f, -1.0f, 8.0f, -0.192883968f, 3.0f, 10.0f, 11.0f, 5.0f, -1.0f, 8.0f,
    0.321473271f, 3.0f, 12.0f, 14.0f, 4.0f, -1.0f, 8.0f, 0.321473271f, 3.0f, 11.0f,
    14.0f, 5.0f, -1.0f, 8.0f, 0.321473271f, 3.0f, 13.0f, 11.0f, 4.0f, -1.0f,
    8.0f, -0.321473271f, 3.0f, 13.0f, 12.0f, 5.0f, -1.0f, 9.0f, -0.00364516419f, 3.0f,
    10.0f, 15.0f, 2.0f, -1.0f, 9.0f, -0.00364516419f, 3.0f, 1.0f, 15.0f, 9.0f,
    -1.0f, 9.0f, 0.00486021908f, 3.0f, 0.0f, 15.0f, 8.0f, -1.0f, 9.0f, -0.00607527373f,
    3.0f, 1.0f, 13.0f, 18.0f, -1.0f, 9.0f, -0.00607527373f, 3.0f, 1.0f, 14.0f,
    19.0f, -1.0f, 9.0f, -0.00607527373f, 3.0f, 2.0f, 14.0f, 18.0f, -1.0f, 9.0f,
    0.00607527373f, 3.0f, 2.0f, 13.0f, 19.0f, -1.0f, 9.0f, -0.0182258207f, 3.0f, 10.0f,
    18.0f, 2.0f, -1.0f, 9.0f, 0.0182258207f, 3.0f, 1.0f, 10.0f, 19.0f, -1.0f,
    9.0f, 0.0182258207f, 3.0f, 1.0f, 18.0f, 9.0f, -1.0f, 9.0f, 0.0182258207f, 3.0f,
    2.0f, 19.0f, 9.0f, -1.0f, 9.0f, 0.0243010949f, 3.0f, 1.0f, 16.0f, 8.0f,
    -1.0f, 9.0f, 0.0243010949f, 3.0f, 2.0f, 17.0f, 8.0f, -1.0f, 9.0f, 0.0364516415f,
    3.0f, 0.0f, 10.0f, 17.0f, -1.0f, 9.0f, 0.0364516415f, 3.0f, 0.0f, 16.0f,
    9.0f, -1.0f, 9.0f, -0.0364516415f, 3.0f, 1.0f, 11.0f, 16.0f, -1.0f, 9.0f,
    -0.0364516415f, 3.0f, 1.0f, 12.0f, 17.0f, -1.0f, 9.0f, -0.0364516415f, 3.0f, 2.0f,
    12.0f, 16.0f, -1.0f, 9.0f, 0.0364516415f, 3.0f, 2.0f, 11.0f, 17.0f, -1.0f,
    9.0f, 0.0425269157f, 3.0f, 1.0f, 13.0f, 22.0f, -1.0f, 9.0f, 0.0425269157f, 3.0f,
    1.0f, 14.0f, 23.0f, -1.0f, 9.0f, -0.0425269157f, 3.0f, 2.0f, 14.0f, 22.0f,
    -1.0f, 9.0f, 0.0425269157f, 3.0f, 2.0f, 13.0f, 23.0f, -1.0f, 9.0f, 0.0729032829f,
    3.0f, 0.0f, 11.0f, 18.0f, -1.0f, 9.0f, 0.0729032829f, 3.0f, 0.0f, 12.0f,
    19.0f, -1.0f, 9.0f, 0.0850538313f, 3.0f, 0.0f, 13.0f, 20.0f, -1.0f, 9.0f,
    0.0850538313f, 3.0f, 0.0f, 14.0f, 21.0f, -1.0f, 9.0f, 0.255161494f, 3.0f, 1.0f,
    11.0f, 20.0f, -1.0f, 9.0f, 0.255161494f, 3.0f, 1.0f, 12.0f, 21.0f, -1.0f,
    9.0f, -0.255161494f, 3.0f, 2.0f, 12.0f, 20.0f, -1.0f, 9.0f, 0.255161494f, 3.0f,
    2.0f, 11.0f, 21.0f, -1.0f,
  };
  static constexpr Real invariant_offsets[] = {
    0.0f, 3.0f, 8.0f, 15.0f, 24.0f, 32.0f, 38.0f, 46.0f, 67.0f, 91.0f,
    122.0f,
  };
  return earth_table_matches(model.t("desc.basis_terms"),basis_terms) &&
         earth_table_matches(model.t("desc.basis_offsets"),basis_offsets) &&
         earth_table_matches(model.t("desc.invariant_terms"),invariant_terms) &&
         earth_table_matches(model.t("desc.invariant_offsets"),invariant_offsets);
}

bool earth_descriptor_enabled(const Model& model) {
  return model.tensors.count("desc.earth_native_specialized")!=0;
}
