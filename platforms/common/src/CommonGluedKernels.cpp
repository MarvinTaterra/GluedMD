#include "CommonGluedKernels.h"
#include "GluedForce.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/Vec3.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/common/CommonKernelUtilities.h"
#include "openmm/common/ExpressionUtilities.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#ifdef GLUED_HAS_TORCH
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <torch/script.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime.h>
#pragma GCC diagnostic pop
#endif

using namespace GluedPlugin;
using namespace OpenMM;
using namespace std;

// ---------------------------------------------------------------------------
// atomicAdd portability shim.
//
// CUDA exposes atomicAdd() as a built-in for int / unsigned long long / float and
// (sm_60+) double. OpenCL has no symbol called atomicAdd. The kernel sources below
// use the CUDA spelling; this shim maps it onto atom_add (int / unsigned long) and a
// cmpxchg loop on the bit pattern (double) so the SAME source compiles under OpenCL.
// The double overload needs 64-bit base atomics; we enable the extension explicitly
// (OpenMM's common.cl also enables it conditionally, but enabling here is harmless and
// makes the cmpxchg path self-contained). Prepended to every kernel that performs
// atomic accumulation: geometry CVs, the chain-rule scatter, OPES slot counters, and
// the (double) METAD grid deposit. On CUDA the whole block is #ifdef'd out (atomicAdd
// is a built-in there), so NVRTC never sees it.
// ---------------------------------------------------------------------------
extern const string kAtomicAddShim = R"(
#ifdef __OPENCL_VERSION__
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
inline int __attribute__((overloadable))
atomicAdd(volatile __global int* p, int val) {
    return atomic_add(p, val);
}
inline unsigned long __attribute__((overloadable))
atomicAdd(volatile __global unsigned long* p, unsigned long val) {
    return atom_add(p, val);
}
inline void __attribute__((overloadable))
atomicAdd(volatile __global double* p, double val) {
    volatile __global unsigned long* pi = (volatile __global unsigned long*)p;
    union { double f; unsigned long i; } oldv, newv;
    do {
        oldv.i = *pi;
        newv.f = oldv.f + val;
    } while (atom_cmpxchg(pi, oldv.i, newv.i) != oldv.i);
}
#endif
)";

// ---------------------------------------------------------------------------
// Geometry device functions prepended to every kernel that needs PBC.
//
// deltaPBC returns the shortest periodic image of dr. Subtracting rounded multiples
// of c, b and a in that order is exact for a rectangular box, but in a tilted box it
// can return a longer image once the distance exceeds half the smallest box height.
// Every nonzero lattice vector is at least as long as the smallest box height h, so an
// image shorter than h/2 is certain to be the shortest one; anything longer is compared
// with all lattice translations that could still beat it.
// ---------------------------------------------------------------------------
extern const string kGeometryFunctions = kAtomicAddShim + R"(
DEVICE inline real3 deltaPBC(
 real3 dr,
 real4 invBoxSize,
 real4 boxVecX, real4 boxVecY, real4 boxVecZ
) {
 real scale3 = floor(dr.z * invBoxSize.z + (real)0.5);
 dr.x -= scale3 * boxVecZ.x;
 dr.y -= scale3 * boxVecZ.y;
 dr.z -= scale3 * boxVecZ.z;
 real scale2 = floor(dr.y * invBoxSize.y + (real)0.5);
 dr.x -= scale2 * boxVecY.x;
 dr.y -= scale2 * boxVecY.y;
 real scale1 = floor(dr.x * invBoxSize.x + (real)0.5);
 dr.x -= scale1 * boxVecX.x;
 if (boxVecY.x != 0 || boxVecZ.x != 0 || boxVecZ.y != 0) {
  real height = min(boxVecX.x, min(boxVecY.y, boxVecZ.z));
  real best = dr.x*dr.x + dr.y*dr.y + dr.z*dr.z;
  if (4*best > height*height) {
   real3 d = dr;
   int kMax = (int)floor((SQRT(best) + fabs(d.z)) * invBoxSize.z);
   for (int k = -kMax; k <= kMax; k++) {
    real z = d.z + k*boxVecZ.z;
    real left = best - z*z;
    if (left <= 0) continue;
    real radius = SQRT(left);
    real y0 = d.y + k*boxVecZ.y;
    int jMin = (int)ceil((-radius - y0) * invBoxSize.y);
    int jMax = (int)floor((radius - y0) * invBoxSize.y);
    for (int j = jMin; j <= jMax; j++) {
     real y = y0 + j*boxVecY.y;
     real x = d.x + k*boxVecZ.x + j*boxVecY.x;
     x -= floor(x * invBoxSize.x + (real)0.5) * boxVecX.x;
     real r2 = x*x + y*y + z*z;
     if (r2 < best) {
      best = r2;
      dr = make_real3(x, y, z);
     }
    }
   }
  }
 }
 return dr;
}

DEVICE inline real3 deltaNoPBC(real3 a, real3 b) {
 return make_real3(b.x - a.x, b.y - a.y, b.z - a.z);
}

DEVICE inline real distancePBC(
 real4 posA, real4 posB,
 real4 invBoxSize,
 real4 bvX, real4 bvY, real4 bvZ
) {
 real3 dr = make_real3(posB.x - posA.x, posB.y - posA.y, posB.z - posA.z);
 dr = deltaPBC(dr, invBoxSize, bvX, bvY, bvZ);
 return sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
}

DEVICE inline real distanceNoPBC(real4 posA, real4 posB) {
 real dx = posB.x - posA.x;
 real dy = posB.y - posA.y;
 real dz = posB.z - posA.z;
 return sqrt(dx*dx + dy*dy + dz*dz);
}

// ---------------------------------------------------------------------------
// Rational switching function s(x) = (1 - x^n)/(1 - x^m), m > n > 0, and its
// derivative ds/dx, for x >= 0.
//
// The textbook quotient is 0/0 at x = 1, loses all significant digits of the
// derivative in single precision for |x-1| < ~1e-3, and overflows for large x
// (x^(n+m-1) exceeds FLT_MAX long before s itself stops being representable).
// Three algebraically identical forms are used so that every branch is free
// of cancellation and overflow:
//   |x-1| <= 0.25 : s = P_n(x)/P_m(x), P_k(x) = 1 + x + ... + x^(k-1)
//                   (the common factor (1-x) is divided out analytically)
//   x < 0.75      : the direct quotient, built from integer powers
//   x > 1.25      : y = 1/x, s = y^(m-n) (1 - y^n)/(1 - y^m)  (decays to 0)
// Non-integer exponents (and m > 128) take a double-precision path.
// ---------------------------------------------------------------------------
DEVICE inline real gluedIntPow(real x, int n) {
 real r = (real)1;
 real b = x;
 while (n > 0) {
 if (n & 1) r *= b;
 n >>= 1;
 if (n > 0) b *= b;
 }
 return r;
}

DEVICE inline void gluedRationalSwitch(real x, real rn, real rm, real* sOut, real* dsdxOut) {
 int n = (int)(rn + (real)0.5);
 int m = (int)(rm + (real)0.5);
 bool integral = (fabs(rn - (real)n) < (real)1e-6 && fabs(rm - (real)m) < (real)1e-6
                  && n > 0 && m > n && m <= 128);
 if (integral) {
 if (x < (real)0.75) {
  real xnm1 = gluedIntPow(x, n - 1);
  real xn   = xnm1 * x;
  real xmm1 = xnm1 * gluedIntPow(x, m - n);
  real xm   = xmm1 * x;
  real denom = (real)1 - xm;
  *sOut    = ((real)1 - xn) / denom;
  *dsdxOut = ((real)m * xmm1 - (real)n * xnm1 + (real)(n - m) * xn * xmm1)
             / (denom * denom);
 } else if (x <= (real)1.25) {
  // Horner evaluation of P_k and P_k' for k = n and k = m in one pass.
  real P = (real)0, dP = (real)0, Pn = (real)0, dPn = (real)0;
  for (int j = 0; j < m; j++) {
  dP = dP * x + P;
  P  = P * x + (real)1;
  if (j == n - 1) { Pn = P; dPn = dP; }
  }
  real sv = Pn / P;
  *sOut    = sv;
  *dsdxOut = (dPn - sv * dP) / P;
 } else {
  real y   = (real)1 / x;
  real ynm = gluedIntPow(y, m - n);
  real yn  = gluedIntPow(y, n);
  real ym  = ynm * yn;
  real denom = (real)1 - ym;
  *sOut    = ynm * ((real)1 - yn) / denom;
  *dsdxOut = -y * ynm * ((real)(m - n) - (real)m * yn + (real)n * ym)
             / (denom * denom);
 }
 return;
 }
 // General (non-integer) exponents: double precision.
 double xd = (double)x, nd = (double)rn, md = (double)rm;
 double dx = xd - 1.0;
 double sv, dv;
 if (fabs(dx) < 1e-4) {
 // Taylor expansion around x = 1.
 double s0 = nd / md;
 double s1 = 0.5 * nd * (nd - md) / md;
 double s2 = nd * (md*md - 3.0*md*(nd - 1.0) + nd*(2.0*nd - 3.0)) / (6.0*md);
 sv = s0 + dx * (s1 + 0.5 * dx * s2);
 dv = s1 + dx * s2;
 } else if (xd < 1.0) {
 double xnm1 = (xd > 0.0) ? pow(xd, nd - 1.0) : ((nd == 1.0) ? 1.0 : 0.0);
 double xmm1 = (xd > 0.0) ? pow(xd, md - 1.0) : 0.0;
 double xn = xnm1 * xd, xm = xmm1 * xd;
 double denom = 1.0 - xm;
 sv = (1.0 - xn) / denom;
 dv = (md * xmm1 - nd * xnm1 + (nd - md) * xn * xmm1) / (denom * denom);
 } else {
 double y   = 1.0 / xd;
 double ynm = pow(y, md - nd);
 double yn  = pow(y, nd);
 double ym  = ynm * yn;
 double denom = 1.0 - ym;
 sv = ynm * (1.0 - yn) / denom;
 dv = -y * ynm * ((md - nd) - md * yn + nd * ym) / (denom * denom);
 }
 *sOut    = (real)sv;
 *dsdxOut = (real)dv;
}
)";

// ---------------------------------------------------------------------------
// test kernel — exercises GPU position reads and force writes.
//
// mode 1: constant force (scale, 0, 0) on all atoms.
// mode 2: per-atom force (userAtomIdx * scale, 0, 0) — atom-reorder test.
// mode 3: PBC distance atoms 0 and 1, written as force.x of atom 0.
// ---------------------------------------------------------------------------
extern const string kTestForceKernelSrc = kGeometryFunctions + R"(
KERNEL void applyTestForce(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomIndexArray,
 GLOBAL mm_ulong* RESTRICT forceBuffer,
 int paddedNumAtoms,
 int numAtoms,
 int mode,
 double scale,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ
) {
 if (mode == 3) {
 if (GLOBAL_ID == 0 && numAtoms >= 2) {
 int g0 = atomIndexArray[0];
 int g1 = atomIndexArray[1];
 real dist = distancePBC(posq[g0], posq[g1], invBoxSize,
 boxVecX, boxVecY, boxVecZ);
 mm_long fx = (mm_long)((double)dist * 0x100000000LL);
 atomicAdd(&forceBuffer[0], (mm_ulong)fx);
 atomicAdd(&forceBuffer[0 + paddedNumAtoms], (mm_ulong)0LL);
 atomicAdd(&forceBuffer[0 + 2*paddedNumAtoms], (mm_ulong)0LL);
 }
 return;
 }

 for (int gpuAtom = GLOBAL_ID; gpuAtom < numAtoms; gpuAtom += GLOBAL_SIZE) {
 double fx;
 if (mode == 1) {
 fx = scale;
 } else {
 int userAtom = atomIndexArray[gpuAtom];
 fx = (double)userAtom * scale;
 }
 mm_long fixedFx = (mm_long)(fx * 0x100000000LL);
 atomicAdd(&forceBuffer[gpuAtom], (mm_ulong)fixedFx);
 atomicAdd(&forceBuffer[gpuAtom + paddedNumAtoms], (mm_ulong)0LL);
 atomicAdd(&forceBuffer[gpuAtom + 2*paddedNumAtoms], (mm_ulong)0LL);
 }
}
)";

// ---------------------------------------------------------------------------
// Distance CV kernel.
//
// One thread per distance CV. distanceAtomPairs[2*i] and [2*i+1] are
// GPU-space atom indices; this avoids a search through atomIndexArray each
// step. The indices are rebuilt in rebuildGpuAtomIndices() whenever
// OpenMM reorders atoms (getAtomsWereReordered()).
//
// Jacobian gradients are stored as float (direction vectors, |val| ≤ 1);
// the scatter kernel promotes them to double for fixed-point accumulation.
// ---------------------------------------------------------------------------
extern const string kDistanceKernelSrc = kGeometryFunctions + R"(
KERNEL void cvDistance(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT distanceAtomPairs,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = distanceAtomPairs[2*i];
 int gpuB = distanceAtomPairs[2*i + 1];
 real4 posA = posq[gpuA];
 real4 posB = posq[gpuB];

 real3 dr = make_real3(posB.x - posA.x, posB.y - posA.y, posB.z - posA.z);
 if (periodic)
 dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);

 real dist = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
 real invDist = (dist > (real)1e-10) ? ((real)1.0 / dist) : (real)0.0;

 cvValues[firstCVIndex + i] = (double)dist;

 int jac0 = firstJacEntry + 2*i;

 // dDist/dPosA = -dr/dist
 jacobianAtomIdx[jac0] = gpuA;
 jacobianGradsX[jac0] = (float)(-dr.x * invDist);
 jacobianGradsY[jac0] = (float)(-dr.y * invDist);
 jacobianGradsZ[jac0] = (float)(-dr.z * invDist);
 jacobianCvIdx[jac0] = firstCVIndex + i;

 // dDist/dPosB = +dr/dist
 jacobianAtomIdx[jac0+1] = gpuB;
 jacobianGradsX[jac0+1] = (float)(dr.x * invDist);
 jacobianGradsY[jac0+1] = (float)(dr.y * invDist);
 jacobianGradsZ[jac0+1] = (float)(dr.z * invDist);
 jacobianCvIdx[jac0+1] = firstCVIndex + i;
 }
}
)";

// ---------------------------------------------------------------------------
// Angle CV kernel.
//
// One thread per angle CV. Atoms stored as triplets (A, B, C) where B is
// the vertex. With the unit vectors n1, n2 along BA, BC and c = n1 x n2:
//   theta = atan2(|c|, n1.n2),  dTheta/dA = (n1 x c)/(r1 |c|),  dTheta/dC = -(n2 x c)/(r2 |c|)
// Unlike acos(n1.n2), this keeps full precision for nearly collinear atoms, where the
// cosine is flat. The gradient has no direction for exactly collinear atoms and is zero.
// ---------------------------------------------------------------------------
extern const string kAngleKernelSrc = kGeometryFunctions + R"(
KERNEL void cvAngle(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT angleAtoms,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = angleAtoms[3*i];
 int gpuB = angleAtoms[3*i + 1];
 int gpuC = angleAtoms[3*i + 2];
 real4 pA = posq[gpuA];
 real4 pB = posq[gpuB];
 real4 pC = posq[gpuC];

 // dr1 = A-B, dr2 = C-B
 real3 dr1 = make_real3(pA.x-pB.x, pA.y-pB.y, pA.z-pB.z);
 real3 dr2 = make_real3(pC.x-pB.x, pC.y-pB.y, pC.z-pB.z);
 if (periodic) {
 dr1 = deltaPBC(dr1, invBoxSize, boxVecX, boxVecY, boxVecZ);
 dr2 = deltaPBC(dr2, invBoxSize, boxVecX, boxVecY, boxVecZ);
 }

 real r1 = sqrt(dr1.x*dr1.x + dr1.y*dr1.y + dr1.z*dr1.z);
 real r2 = sqrt(dr2.x*dr2.x + dr2.y*dr2.y + dr2.z*dr2.z);
 real invR1 = (r1 > (real)1e-10) ? ((real)1.0/r1) : (real)0.0;
 real invR2 = (r2 > (real)1e-10) ? ((real)1.0/r2) : (real)0.0;

 real3 n1 = make_real3(dr1.x*invR1, dr1.y*invR1, dr1.z*invR1);
 real3 n2 = make_real3(dr2.x*invR2, dr2.y*invR2, dr2.z*invR2);

 real3 c = make_real3(n1.y*n2.z - n1.z*n2.y, n1.z*n2.x - n1.x*n2.z, n1.x*n2.y - n1.y*n2.x);
 real sinT = sqrt(c.x*c.x + c.y*c.y + c.z*c.z);
 real cosT = n1.x*n2.x + n1.y*n2.y + n1.z*n2.z;
 real invSin = (sinT > (real)1e-12) ? ((real)1.0/sinT) : (real)0.0;

 cvValues[firstCVIndex + i] = (double)atan2(sinT, cosT);

 real s1 = invR1 * invSin;
 real s2 = -invR2 * invSin;
 real3 jacA = make_real3((n1.y*c.z - n1.z*c.y)*s1, (n1.z*c.x - n1.x*c.z)*s1, (n1.x*c.y - n1.y*c.x)*s1);
 real3 jacC = make_real3((n2.y*c.z - n2.z*c.y)*s2, (n2.z*c.x - n2.x*c.z)*s2, (n2.x*c.y - n2.y*c.x)*s2);
 real3 jacB = make_real3(-(jacA.x+jacC.x), -(jacA.y+jacC.y), -(jacA.z+jacC.z));

 int jac0 = firstJacEntry + 3*i;
 int cvIdx = firstCVIndex + i;

 jacobianAtomIdx[jac0] = gpuA;
 jacobianGradsX[jac0] = (float)jacA.x;
 jacobianGradsY[jac0] = (float)jacA.y;
 jacobianGradsZ[jac0] = (float)jacA.z;
 jacobianCvIdx[jac0] = cvIdx;

 jacobianAtomIdx[jac0+1] = gpuB;
 jacobianGradsX[jac0+1] = (float)jacB.x;
 jacobianGradsY[jac0+1] = (float)jacB.y;
 jacobianGradsZ[jac0+1] = (float)jacB.z;
 jacobianCvIdx[jac0+1] = cvIdx;

 jacobianAtomIdx[jac0+2] = gpuC;
 jacobianGradsX[jac0+2] = (float)jacC.x;
 jacobianGradsY[jac0+2] = (float)jacC.y;
 jacobianGradsZ[jac0+2] = (float)jacC.z;
 jacobianCvIdx[jac0+2] = cvIdx;
 }
}
)";

// ---------------------------------------------------------------------------
// Dihedral (torsion) CV kernel.
//
// Blondel-Karplus formula (JCC 1996, 17, 1132).
// b1=B-A, b2=C-B, b3=D-C; t=b1×b2, u=b2×b3, d=|b2|.
// phi = atan2(d * dot(b1,u), dot(t,u))
// Guard: |t|^2 or |u|^2 < 1e-10 zeroes the respective Jacobian contribution.
// ---------------------------------------------------------------------------
extern const string kDihedralKernelSrc = kGeometryFunctions + R"(
KERNEL void cvDihedral(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT dihedralAtoms,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = dihedralAtoms[4*i];
 int gpuB = dihedralAtoms[4*i + 1];
 int gpuC = dihedralAtoms[4*i + 2];
 int gpuD = dihedralAtoms[4*i + 3];
 real4 pA = posq[gpuA];
 real4 pB = posq[gpuB];
 real4 pC = posq[gpuC];
 real4 pD = posq[gpuD];

 real3 b1 = make_real3(pB.x-pA.x, pB.y-pA.y, pB.z-pA.z);
 real3 b2 = make_real3(pC.x-pB.x, pC.y-pB.y, pC.z-pB.z);
 real3 b3 = make_real3(pD.x-pC.x, pD.y-pC.y, pD.z-pC.z);
 if (periodic) {
 b1 = deltaPBC(b1, invBoxSize, boxVecX, boxVecY, boxVecZ);
 b2 = deltaPBC(b2, invBoxSize, boxVecX, boxVecY, boxVecZ);
 b3 = deltaPBC(b3, invBoxSize, boxVecX, boxVecY, boxVecZ);
 }

 // t = b1 x b2, u = b2 x b3
 real3 t = make_real3(b1.y*b2.z - b1.z*b2.y,
 b1.z*b2.x - b1.x*b2.z,
 b1.x*b2.y - b1.y*b2.x);
 real3 u = make_real3(b2.y*b3.z - b2.z*b3.y,
 b2.z*b3.x - b2.x*b3.z,
 b2.x*b3.y - b2.y*b3.x);

 real d2 = b2.x*b2.x + b2.y*b2.y + b2.z*b2.z;
 real d = sqrt(d2);
 real t2 = t.x*t.x + t.y*t.y + t.z*t.z;
 real u2 = u.x*u.x + u.y*u.y + u.z*u.z;

 real tuDot = t.x*u.x + t.y*u.y + t.z*u.z;
 real b1uDot = b1.x*u.x + b1.y*u.y + b1.z*u.z;
 real phi = atan2(d * b1uDot, tuDot);

 cvValues[firstCVIndex + i] = (double)phi;

 // Blondel-Karplus Jacobian
 real invT2 = (t2 > (real)1e-10) ? ((real)1.0/t2) : (real)0.0;
 real invU2 = (u2 > (real)1e-10) ? ((real)1.0/u2) : (real)0.0;
 // Guard 1/|b2|: a zero-length central bond (B==C) would otherwise make c1/c2 NaN
 // and poison the Jacobian. With invD=0 the gradient degenerates to ~0 (no NaN).
 real invD = (d > (real)1e-10) ? ((real)1.0/d) : (real)0.0;
 real c1 = (b1.x*b2.x + b1.y*b2.y + b1.z*b2.z) * invD; // b1·b2 / d
 real c2 = (b3.x*b2.x + b3.y*b2.y + b3.z*b2.z) * invD; // b3·b2 / d

 real aT = d * invT2;
 real aU = d * invU2;
 real bT_B = (d + c1) * invT2;
 real bU_B = c2 * invU2;

 real3 jacA = make_real3(-aT*t.x, -aT*t.y, -aT*t.z);
 real3 jacD = make_real3( aU*u.x, aU*u.y, aU*u.z);
 // BK atom B: +(d+c1)/t^2 * t + c2/u^2 * u  (both terms positive — see OpenMM reference)
 real3 jacB = make_real3(+bT_B*t.x + bU_B*u.x, +bT_B*t.y + bU_B*u.y, +bT_B*t.z + bU_B*u.z);
 // Newton's 3rd law: jacC = -(jacA + jacB + jacD) — avoids sign error in b2 expansion
 real3 jacC = make_real3(-(jacA.x+jacB.x+jacD.x),
 -(jacA.y+jacB.y+jacD.y),
 -(jacA.z+jacB.z+jacD.z));

 int jac0 = firstJacEntry + 4*i;
 int cvIdx = firstCVIndex + i;

 jacobianAtomIdx[jac0] = gpuA;
 jacobianGradsX[jac0] = (float)jacA.x;
 jacobianGradsY[jac0] = (float)jacA.y;
 jacobianGradsZ[jac0] = (float)jacA.z;
 jacobianCvIdx[jac0] = cvIdx;

 jacobianAtomIdx[jac0+1] = gpuB;
 jacobianGradsX[jac0+1] = (float)jacB.x;
 jacobianGradsY[jac0+1] = (float)jacB.y;
 jacobianGradsZ[jac0+1] = (float)jacB.z;
 jacobianCvIdx[jac0+1] = cvIdx;

 jacobianAtomIdx[jac0+2] = gpuC;
 jacobianGradsX[jac0+2] = (float)jacC.x;
 jacobianGradsY[jac0+2] = (float)jacC.y;
 jacobianGradsZ[jac0+2] = (float)jacC.z;
 jacobianCvIdx[jac0+2] = cvIdx;

 jacobianAtomIdx[jac0+3] = gpuD;
 jacobianGradsX[jac0+3] = (float)jacD.x;
 jacobianGradsY[jac0+3] = (float)jacD.y;
 jacobianGradsZ[jac0+3] = (float)jacD.z;
 jacobianCvIdx[jac0+3] = cvIdx;
 }
}
)";

// ---------------------------------------------------------------------------
// COM-distance CV kernel.
//
// One thread block per CV: its GROUP_THREADS threads share the atoms, first to sum the
// centres, then to write the Jacobian. atomOffsets is a 2*numCVs+1 interleaved prefix-sum:
// group1 of CV i: [atomOffsets[2i], atomOffsets[2i+1])
// group2 of CV i: [atomOffsets[2i+1], atomOffsets[2i+2])
// Each offset is an index into atoms[] and masses[].
// Jacobian: dDist/dr_k = -dr_unit * (m_k/M1) for k in group1,
// = +dr_unit * (m_k/M2) for k in group2.
// Each centre is summed in double precision relative to the group's first atom, so the
// result does not lose digits with the group size or the distance from the origin.
// ---------------------------------------------------------------------------
extern const string kCOMDistanceKernelSrc = kGeometryFunctions + R"(
KERNEL void cvCOMDistance(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const double* RESTRICT masses,
 GLOBAL const double* RESTRICT totalMasses,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 LOCAL double part[6*GROUP_THREADS];
 LOCAL double total[6];
 int me = LOCAL_ID;
 for (int i = GROUP_ID; i < numCVs; i += NUM_GROUPS) {
 int g1Start = atomOffsets[2*i];
 int g2Start = atomOffsets[2*i + 1];
 int g2End = atomOffsets[2*i + 2];
 double invM1 = 1.0 / totalMasses[2*i];
 double invM2 = 1.0 / totalMasses[2*i + 1];
 real4 ref1 = posq[atoms[g1Start]];
 real4 ref2 = posq[atoms[g2Start]];

 // Every thread sums its share of the atoms, ...
 double cx1 = 0, cy1 = 0, cz1 = 0;
 for (int j = g1Start + me; j < g2Start; j += GROUP_THREADS) {
 real4 p = posq[atoms[j]];
 double w = masses[j];
 cx1 += w * ((double)p.x - ref1.x);
 cy1 += w * ((double)p.y - ref1.y);
 cz1 += w * ((double)p.z - ref1.z);
 }
 double cx2 = 0, cy2 = 0, cz2 = 0;
 for (int j = g2Start + me; j < g2End; j += GROUP_THREADS) {
 real4 p = posq[atoms[j]];
 double w = masses[j];
 cx2 += w * ((double)p.x - ref2.x);
 cy2 += w * ((double)p.y - ref2.y);
 cz2 += w * ((double)p.z - ref2.z);
 }
 part[6*me] = cx1; part[6*me+1] = cy1; part[6*me+2] = cz1;
 part[6*me+3] = cx2; part[6*me+4] = cy2; part[6*me+5] = cz2;
 SYNC_THREADS;
 // ... the first six threads add the shares up, ...
 for (int c = me; c < 6; c += GROUP_THREADS) {
 double sum = 0;
 for (int k = 0; k < GROUP_THREADS; k++) sum += part[6*k + c];
 total[c] = sum;
 }
 SYNC_THREADS;
 real3 dr = make_real3((real)((double)ref2.x - ref1.x + total[3]*invM2 - total[0]*invM1),
 (real)((double)ref2.y - ref1.y + total[4]*invM2 - total[1]*invM1),
 (real)((double)ref2.z - ref1.z + total[5]*invM2 - total[2]*invM1));
 if (periodic)
 dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);

 real dist = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
 real invDist = (dist > (real)1e-10) ? ((real)1.0/dist) : (real)0.0;
 int cvIdx = firstCVIndex + i;
 if (me == 0)
 cvValues[cvIdx] = (double)dist;

 // ... and every thread writes the gradients of its atoms.
 for (int j = g1Start + me; j < g2End; j += GROUP_THREADS) {
 int jac = firstJacEntry + j;
 real w = (j < g2Start) ? (real)(-masses[j] * invM1) : (real)(masses[j] * invM2);
 jacobianAtomIdx[jac] = atoms[j];
 jacobianGradsX[jac] = (float)(dr.x * invDist * w);
 jacobianGradsY[jac] = (float)(dr.y * invDist * w);
 jacobianGradsZ[jac] = (float)(dr.z * invDist * w);
 jacobianCvIdx[jac] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Gyration radius (Rg) CV kernel.
//
// Rg = sqrt( sum_i(m_i * |r_i - r_COM|^2) / M )
// Jacobian: dRg/dr_k = (m_k/M) * (r_k - r_COM) / Rg
//
// PBC is NOT applied when computing the COM (molecule assumed whole);
// only applied when measuring each atom's displacement from COM.
//
// One thread block per CV, as in cvCOMDistance: its threads share the atoms in the centre,
// Rg² and Jacobian passes.
// ---------------------------------------------------------------------------
extern const string kGyrationKernelSrc = kGeometryFunctions + R"(
KERNEL void cvGyration(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const double* RESTRICT masses,
 GLOBAL const double* RESTRICT totalMasses,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 LOCAL double part[3*GROUP_THREADS];
 LOCAL double total[3];
 int me = LOCAL_ID;
 for (int i = GROUP_ID; i < numCVs; i += NUM_GROUPS) {
 int aStart = atomOffsets[i];
 int aEnd = atomOffsets[i + 1];
 double invM = 1.0 / totalMasses[i];

 // Centre: relative to the first atom and in double precision, so that no digits are
 // lost for large groups or far from the origin.
 real4 ref = posq[atoms[aStart]];
 double sx = 0, sy = 0, sz = 0;
 for (int j = aStart + me; j < aEnd; j += GROUP_THREADS) {
 real4 p = posq[atoms[j]];
 double m = masses[j];
 sx += m * ((double)p.x - ref.x);
 sy += m * ((double)p.y - ref.y);
 sz += m * ((double)p.z - ref.z);
 }
 part[3*me] = sx; part[3*me+1] = sy; part[3*me+2] = sz;
 SYNC_THREADS;
 for (int c = me; c < 3; c += GROUP_THREADS) {
 double sum = 0;
 for (int k = 0; k < GROUP_THREADS; k++) sum += part[3*k + c];
 total[c] = sum;
 }
 SYNC_THREADS;
 double comX = total[0]*invM + ref.x, comY = total[1]*invM + ref.y, comZ = total[2]*invM + ref.z;

 // Rg²
 double share = 0;
 for (int j = aStart + me; j < aEnd; j += GROUP_THREADS) {
 real4 p = posq[atoms[j]];
 real3 dr = make_real3((real)(p.x - comX), (real)(p.y - comY), (real)(p.z - comZ));
 if (periodic)
 dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
 share += masses[j] * (dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
 }
 part[me] = share;
 SYNC_THREADS;
 if (me == 0) {
 double sum = 0;
 for (int k = 0; k < GROUP_THREADS; k++) sum += part[k];
 total[0] = sum;
 }
 SYNC_THREADS;
 real rg = (real)sqrt(total[0] * invM);
 real invRg = (rg > (real)1e-10) ? ((real)1.0 / rg) : (real)0.0;
 int cvIdx = firstCVIndex + i;
 if (me == 0)
 cvValues[cvIdx] = (double)rg;

 // Jacobian: dRg/dr_k = (m_k/M) * dr_k / Rg
 for (int j = aStart + me; j < aEnd; j += GROUP_THREADS) {
 real4 p = posq[atoms[j]];
 real3 dr = make_real3((real)(p.x - comX), (real)(p.y - comY), (real)(p.z - comZ));
 if (periodic)
 dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
 real w = (real)(masses[j] * invM);
 int jac = firstJacEntry + j;
 jacobianAtomIdx[jac] = atoms[j];
 jacobianGradsX[jac] = (float)(w * dr.x * invRg);
 jacobianGradsY[jac] = (float)(w * dr.y * invRg);
 jacobianGradsZ[jac] = (float)(w * dr.z * invRg);
 jacobianCvIdx[jac] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Path CV kernel.
//
// Produces two CV values per call: s (progress, 0-indexed) and z (distance).
// wᵢ = exp(-lambda * RMSD²ᵢ), S = Σwᵢ
// s = Σ(i * wᵢ) / S
// z = -log(S) / lambda
//
// Jacobians (M = atoms per path, N = frames):
// ds/dr_k = (-2λ/(M·S)) · Σᵢ (i−s)·wᵢ·(r_k − r_ref_i_k)
// dz/dr_k = (2/(M·S)) · Σᵢ wᵢ·(r_k − r_ref_i_k)
//
// Uses a local float[MAX_PATH_FRAMES] to cache per-frame weights between
// passes; compile-time cap at 128 frames.
// Also caches atom positions (cPx/cPy/cPz) so Pass 1's inner atoms loop
// loads each position once instead of N times (one per frame).  The same
// cache is reused in Pass 2, eliminating its posq loads entirely.
//
// Args (same count as RMSD/coordination): 0=posq, 1=atomOffsets, 2=atoms,
// 3=refOffsets, 4=refPos, 5=pathParams([lambda,N_frames] per CV),
// 6=numCVs, 7=firstCVIndex, 8=firstJacEntry, 9-14=cvValues+jacobian,
// 15-19=PBC, 20=periodic, 21=spare.
// ---------------------------------------------------------------------------
#define MAX_PATH_FRAMES 128
#define MAX_PATH_ATOMS   64

extern const string kPathKernelSrc = kGeometryFunctions + R"(
#define MAX_PATH_FRAMES 128
#define MAX_PATH_ATOMS   64
KERNEL void cvPath(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const int* RESTRICT refOffsets,
 GLOBAL const float* RESTRICT refPos,
 GLOBAL const float* RESTRICT pathParams,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int aStart = atomOffsets[i];
 int aEnd = atomOffsets[i + 1];
 int M = aEnd - aStart;
 int refBase = refOffsets[i]; // start in refPos[], units of atoms
 int N = (int)pathParams[2*i + 1];
 real lambda = (real)pathParams[2*i];

 int cvIdxS = firstCVIndex + 2*i;
 int cvIdxZ = firstCVIndex + 2*i + 1;

 // Cache atom positions once to avoid N re-loads of posq per atom in Pass 1,
 // and to eliminate posq loads entirely in Pass 2.
 bool useAtomCache = (M <= MAX_PATH_ATOMS);
 real cPx[MAX_PATH_ATOMS], cPy[MAX_PATH_ATOMS], cPz[MAX_PATH_ATOMS];
 if (useAtomCache) {
 for (int j = 0; j < M; j++) {
  real4 p = posq[atoms[aStart + j]];
  cPx[j] = p.x; cPy[j] = p.y; cPz[j] = p.z;
 }
 }

 // Pass 1: compute per-frame RMSD², cache weights w[f]
 // Frames are 1-indexed (k=1..N) per Branduardi et al. (2007) convention.
 real wBuf[MAX_PATH_FRAMES];
 real minDistance = (real)1e30;
 real S = (real)0, sNum = (real)0;
 for (int f = 0; f < N; f++) {
 real rmsd2 = (real)0;
 for (int j = 0; j < M; j++) {
 real px, py, pz;
 if (useAtomCache) {
  px = (real)cPx[j]; py = (real)cPy[j]; pz = (real)cPz[j];
 } else {
  real4 p = posq[atoms[aStart + j]]; px = p.x; py = p.y; pz = p.z;
 }
 int ri = 3 * (refBase + f*M + j);
 real dx = px - (real)refPos[ri];
 real dy = py - (real)refPos[ri + 1];
 real dz = pz - (real)refPos[ri + 2];
 rmsd2 += dx*dx + dy*dy + dz*dz;
 }
 rmsd2 /= (real)M;
 wBuf[f] = rmsd2;
 minDistance = min(minDistance, rmsd2);
 }
 for (int f = 0; f < N; f++) {
 real w = exp(-lambda * (wBuf[f] - minDistance));
 wBuf[f] = w;
 S += w;
 sNum += (real)(f + 1) * w;
 }
 real invS = (real)1.0 / S;
 real s = sNum * invS;
 real z = minDistance - log(S) / lambda;

 cvValues[cvIdxS] = (double)s;
 cvValues[cvIdxZ] = (double)z;

 // Pass 2: accumulate Jacobians per atom
 real scaleS = (real)-2.0 * lambda / ((real)M * S);
 real scaleZ = (real)2.0 / ((real)M * S);

 for (int j = 0; j < M; j++) {
 int gpuAtom = atoms[aStart + j];
 real px, py, pz;
 if (useAtomCache) {
 px = (real)cPx[j]; py = (real)cPy[j]; pz = (real)cPz[j];
 } else {
 real4 p = posq[gpuAtom]; px = p.x; py = p.y; pz = p.z;
 }
 real jacSx = (real)0, jacSy = (real)0, jacSz = (real)0;
 real jacZx = (real)0, jacZy = (real)0, jacZz = (real)0;

 for (int f = 0; f < N; f++) {
 int ri = 3 * (refBase + f*M + j);
 real dx = px - (real)refPos[ri];
 real dy = py - (real)refPos[ri + 1];
 real dz = pz - (real)refPos[ri + 2];
 real w = (real)wBuf[f];

 jacSx += ((real)(f + 1) - s) * w * dx;
 jacSy += ((real)(f + 1) - s) * w * dy;
 jacSz += ((real)(f + 1) - s) * w * dz;
 jacZx += w * dx;
 jacZy += w * dy;
 jacZz += w * dz;
 }

 int jacS = firstJacEntry + 2*(aStart + j);
 int jacZ = firstJacEntry + 2*(aStart + j) + 1;

 jacobianAtomIdx[jacS] = gpuAtom;
 jacobianGradsX[jacS] = (float)(scaleS * jacSx);
 jacobianGradsY[jacS] = (float)(scaleS * jacSy);
 jacobianGradsZ[jacS] = (float)(scaleS * jacSz);
 jacobianCvIdx[jacS] = cvIdxS;

 jacobianAtomIdx[jacZ] = gpuAtom;
 jacobianGradsX[jacZ] = (float)(scaleZ * jacZx);
 jacobianGradsY[jacZ] = (float)(scaleZ * jacZy);
 jacobianGradsZ[jacZ] = (float)(scaleZ * jacZz);
 jacobianCvIdx[jacZ] = cvIdxZ;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// RMSD CV kernel (no-fit / TYPE=SIMPLE).
//
// RMSD = sqrt( (1/N) * sum_i |r_i - r_ref_i|^2 )
// Jacobian: dRMSD/d(r_k) = (r_k - r_ref_k) / (N * RMSD)
//
// Reference positions are stored as float[3*total_atoms] in the same
// atom order as rmsdAtoms[]; they are constant (do not depend on the
// Hilbert-curve reorder of posq).
// ---------------------------------------------------------------------------
// Two-pass RMSD caches displacement (dx,dy,dz) per atom in Pass 1 so Pass 2
// avoids re-loading posq and re-reading refPos.  MAX_RMSD_ATOMS caps the cache;
// larger n falls back to re-loading (correctness preserved either way).
#define MAX_RMSD_ATOMS 512
extern const string kRMSDKernelSrc = kGeometryFunctions + R"(
#define MAX_RMSD_ATOMS 512
KERNEL void cvRMSD(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const float* RESTRICT refPos,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int aStart = atomOffsets[i];
 int aEnd = atomOffsets[i + 1];
 int n = aEnd - aStart;
 int cvIdx = firstCVIndex + i;
 bool useCache = (n <= MAX_RMSD_ATOMS);

 float cDx[MAX_RMSD_ATOMS], cDy[MAX_RMSD_ATOMS], cDz[MAX_RMSD_ATOMS];

 // Pass 1: accumulate sum of squared displacements; cache (dx,dy,dz) when n fits.
 real rmsd2 = (real)0;
 for (int j = 0; j < n; j++) {
 real4 p = posq[atoms[aStart + j]];
 int ri = 3 * (aStart + j);
 real dx = p.x - (real)refPos[ri];
 real dy = p.y - (real)refPos[ri + 1];
 real dz = p.z - (real)refPos[ri + 2];
 rmsd2 += dx*dx + dy*dy + dz*dz;
 if (useCache) { cDx[j] = (float)dx; cDy[j] = (float)dy; cDz[j] = (float)dz; }
 }
 rmsd2 /= (real)n;
 real rmsd = sqrt(rmsd2);
 real invRmsd = (rmsd > (real)1e-10) ? ((real)1.0 / rmsd) : (real)0.0;
 cvValues[cvIdx] = (double)rmsd;

 // Pass 2: write Jacobian — use cached displacements to skip position re-loads.
 real scale = invRmsd / (real)n;
 for (int j = 0; j < n; j++) {
 int gpuAtom = atoms[aStart + j];
 real dx, dy, dz;
 if (useCache) {
  dx = (real)cDx[j]; dy = (real)cDy[j]; dz = (real)cDz[j];
 } else {
  real4 p = posq[gpuAtom];
  int ri = 3 * (aStart + j);
  dx = p.x - (real)refPos[ri];
  dy = p.y - (real)refPos[ri + 1];
  dz = p.z - (real)refPos[ri + 2];
 }
 int jac = firstJacEntry + aStart + j;
 jacobianAtomIdx[jac] = gpuAtom;
 jacobianGradsX[jac] = (float)(dx * scale);
 jacobianGradsY[jac] = (float)(dy * scale);
 jacobianGradsZ[jac] = (float)(dz * scale);
 jacobianCvIdx[jac] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Coordination number CV kernels.
//
// CN = sum_{k in A, l in B} f(r_kl) with the rational switching function
// f(r) = (1 - x^n) / (1 - x^m), x = r/r0 (f = n/m at r = r0, decaying to 0 beyond).
//
// cvCoordination runs one work item per atom of either group. Each loops over the
// opposite group and accumulates the gradient of its own atom and its own contact count,
// so no two work items write to the same place. Every pair is therefore evaluated twice,
// which costs far less than running all pairs in sequence. cvCoordinationSum then adds the
// counts of one group (the smaller one; both sums are equal).
//
// An atom that is in both groups is not paired with itself. Two different atoms at the
// same position count as a full contact; the direction of their force is undefined and
// taken as zero.
// atomOffsets[2*N+1] is interleaved: [g1Start, g2Start, g2End, ...].
// ---------------------------------------------------------------------------
extern const string kCoordinationKernelSrc = kGeometryFunctions + R"(
KERNEL void cvCoordination(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const double* RESTRICT params,
 int numEntries,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL const int* RESTRICT entryCV,        // coordination CV that an atom entry belongs to
 GLOBAL double* RESTRICT contactCounts,     // contacts of each atom entry
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int j = GLOBAL_ID; j < numEntries; j += GLOBAL_SIZE) {
  int i = entryCV[j];
  bool inFirstGroup = (j < atomOffsets[2*i + 1]);
  int start = inFirstGroup ? atomOffsets[2*i + 1] : atomOffsets[2*i];
  int end   = inFirstGroup ? atomOffsets[2*i + 2] : atomOffsets[2*i + 1];
  real r0 = (real)params[3*i];
  real rn = (real)params[3*i + 1];
  real rm = (real)params[3*i + 2];
  int atom = atoms[j];
  real4 pos = posq[atom];

  double count = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
  for (int k = start; k < end; k++) {
   int other = atoms[k];
   if (other == atom) continue;
   real4 pos2 = posq[other];
   real3 dr = make_real3(pos.x - pos2.x, pos.y - pos2.y, pos.z - pos2.z);
   if (periodic)
    dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
   real r = SQRT(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
   real f, dfdx;
   gluedRationalSwitch(r / r0, rn, rm, &f, &dfdx);
   count += f;
   if (r > 0) {
    real scale = dfdx / (r0 * r);
    gx += scale * dr.x;
    gy += scale * dr.y;
    gz += scale * dr.z;
   }
  }
  contactCounts[j] = count;

  int jac = firstJacEntry + j;
  jacobianAtomIdx[jac] = atom;
  jacobianGradsX[jac] = (float)gx;
  jacobianGradsY[jac] = (float)gy;
  jacobianGradsZ[jac] = (float)gz;
  jacobianCvIdx[jac] = firstCVIndex + i;
 }
}

KERNEL void cvCoordinationSum(
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const double* RESTRICT contactCounts,
 int numCVs,
 int firstCVIndex,
 GLOBAL double* RESTRICT cvValues
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
  int g1Start = atomOffsets[2*i], g2Start = atomOffsets[2*i + 1], g2End = atomOffsets[2*i + 2];
  bool useFirst = (g2Start - g1Start <= g2End - g2Start);
  int end = useFirst ? g2Start : g2End;
  double count = 0.0;
  for (int j = useFirst ? g1Start : g2Start; j < end; j++)
   count += contactCounts[j];
  cvValues[firstCVIndex + i] = count;
 }
}
)";

// ---------------------------------------------------------------------------
// Chain-rule scatter kernel.
//
// One thread per Jacobian entry. Applies:
// force_i -= (dU/dCV_k) * (dCV_k/dr_i)
// in double arithmetic, then accumulates into the fixed-point force buffer.
//
// jacobianAtomIdx[j] is a GPU-space atom index; the buffer is field-major
// with stride paddedNumAtoms.
// ---------------------------------------------------------------------------
// PyTorch CV helper kernels.
// extractPos: gather atom positions from posq (real4) into a flat float[N*3] buffer for torch.
// deinterleavGrad: scatter interleaved float[N*3] torch gradient into separate XYZ Jacobian arrays.
extern const string kPyTorchKernelSrc = R"(
KERNEL void pytorchExtractPos(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomIdx,
 GLOBAL float* RESTRICT posBuf,
 int numAtoms)
{
 for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
 real4 p = posq[atomIdx[i]];
 posBuf[3*i] = (float)p.x;
 posBuf[3*i+1] = (float)p.y;
 posBuf[3*i+2] = (float)p.z;
 }
}

KERNEL void pytorchDeinterleavGrad(
 GLOBAL const float* RESTRICT gradBuf,
 GLOBAL float* RESTRICT jacX,
 GLOBAL float* RESTRICT jacY,
 GLOBAL float* RESTRICT jacZ,
 int jacOffset,
 int numAtoms)
{
 for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
 jacX[jacOffset + i] = gradBuf[3*i];
 jacY[jacOffset + i] = gradBuf[3*i+1];
 jacZ[jacOffset + i] = gradBuf[3*i+2];
 }
}
)";

// ---------------------------------------------------------------------------
// Position CV kernel.
//
// One thread per CV. Returns the x/y/z coordinate of a single atom.
// No PBC: position is reported in the lab frame.
// Jacobian: 1 entry per CV with gradient = canonical unit vector.
// ---------------------------------------------------------------------------
extern const string kPositionKernelSrc = R"(
KERNEL void cvPosition(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT positionAtoms, // int[N]: GPU atom idx
 GLOBAL const int* RESTRICT positionComponents, // int[N]: 0=x, 1=y, 2=z
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = positionAtoms[i];
 int comp = positionComponents[i];
 real4 pos = posq[gpuA];
 real val = (comp == 0) ? pos.x : (comp == 1) ? pos.y : pos.z;
 cvValues[firstCVIndex + i] = (double)val;

 int jac = firstJacEntry + i;
 jacobianAtomIdx[jac] = gpuA;
 jacobianGradsX[jac] = (comp == 0) ? (float)1.0 : (float)0.0;
 jacobianGradsY[jac] = (comp == 1) ? (float)1.0 : (float)0.0;
 jacobianGradsZ[jac] = (comp == 2) ? (float)1.0 : (float)0.0;
 jacobianCvIdx[jac] = firstCVIndex + i;
 }
}
)";

// ---------------------------------------------------------------------------
// DRMSD (distance RMSD) CV kernel.
//
// DRMSD = sqrt( 1/N * sum_p (d_p - d0_p)^2 )
// One thread per CV. pairOffsets[i..i+1] gives the half-open range into
// pairAtoms[] and refDists[] for CV i. Jacobian: 2 entries per pair.
// dCV/dr_A = -(d-d0)/(N*DRMSD*d) * dr (dr = r_B - r_A)
// dCV/dr_B = +(d-d0)/(N*DRMSD*d) * dr
//
// Two-pass structure caches (dr, dist^{-1}, dev) in local arrays between
// passes, eliminating redundant global loads and sqrt calls in Pass 2.
// MAX_DRMSD_PAIRS caps the cache; nPairs above this falls back to re-loading.
// ---------------------------------------------------------------------------
#define MAX_DRMSD_PAIRS 512
extern const string kDRMSDKernelSrc = kGeometryFunctions + R"(
#define MAX_DRMSD_PAIRS 512
KERNEL void cvDRMSD(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT pairOffsets,
 GLOBAL const int* RESTRICT pairAtoms,
 GLOBAL const float* RESTRICT refDists,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int pStart = pairOffsets[i];
 int pEnd = pairOffsets[i + 1];
 int nPairs = pEnd - pStart;
 bool useCache = (nPairs <= MAX_DRMSD_PAIRS);

 float cDrX[MAX_DRMSD_PAIRS], cDrY[MAX_DRMSD_PAIRS], cDrZ[MAX_DRMSD_PAIRS];
 float cDev[MAX_DRMSD_PAIRS], cInvDist[MAX_DRMSD_PAIRS];

 // Pass 1: accumulate DRMSD²; cache (dr, dev, invDist) when nPairs fits.
 real sumSq = (real)0;
 for (int p = 0; p < nPairs; p++) {
 int gpuA = pairAtoms[2*(pStart+p)];
 int gpuB = pairAtoms[2*(pStart+p)+1];
 real4 pA = posq[gpuA]; real4 pB = posq[gpuB];
 real3 dr = make_real3(pB.x-pA.x, pB.y-pA.y, pB.z-pA.z);
 if (periodic) dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
 real dist = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
 real dev = dist - (real)refDists[pStart+p];
 sumSq += dev * dev;
 if (useCache) {
  cDrX[p] = (float)dr.x; cDrY[p] = (float)dr.y; cDrZ[p] = (float)dr.z;
  cDev[p] = (float)dev;
  cInvDist[p] = (dist > (real)1e-10) ? (float)((real)1.0/dist) : 0.0f;
 }
 }
 real drmsd = sqrt(sumSq / (real)nPairs);
 cvValues[firstCVIndex + i] = (double)drmsd;

 real invDRMSD = (drmsd > (real)1e-10) ? ((real)1.0 / drmsd) : (real)0.0;
 real invN = (real)1.0 / (real)nPairs;
 int cvIdx = firstCVIndex + i;

 // Pass 2: write Jacobian — use cached values to skip position re-loads and sqrt.
 for (int p = 0; p < nPairs; p++) {
 real3 dr; real invDist; real dev;
 if (useCache) {
  dr = make_real3((real)cDrX[p], (real)cDrY[p], (real)cDrZ[p]);
  dev = (real)cDev[p];
  invDist = (real)cInvDist[p];
 } else {
  int gpuA2 = pairAtoms[2*(pStart+p)];
  int gpuB2 = pairAtoms[2*(pStart+p)+1];
  real4 pA2 = posq[gpuA2]; real4 pB2 = posq[gpuB2];
  dr = make_real3(pB2.x-pA2.x, pB2.y-pA2.y, pB2.z-pA2.z);
  if (periodic) dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
  real dist2 = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
  invDist = (dist2 > (real)1e-10) ? ((real)1.0/dist2) : (real)0.0;
  dev = dist2 - (real)refDists[pStart+p];
 }
 real coeff = dev * invN * invDRMSD * invDist;

 int gpuA = pairAtoms[2*(pStart+p)];
 int gpuB = pairAtoms[2*(pStart+p)+1];
 int jacA = firstJacEntry + 2*(pStart+p);
 int jacB = firstJacEntry + 2*(pStart+p)+1;

 jacobianAtomIdx[jacA] = gpuA;
 jacobianGradsX[jacA] = (float)(-coeff * dr.x);
 jacobianGradsY[jacA] = (float)(-coeff * dr.y);
 jacobianGradsZ[jacA] = (float)(-coeff * dr.z);
 jacobianCvIdx[jacA] = cvIdx;

 jacobianAtomIdx[jacB] = gpuB;
 jacobianGradsX[jacB] = (float)(coeff * dr.x);
 jacobianGradsY[jacB] = (float)(coeff * dr.y);
 jacobianGradsZ[jacB] = (float)(coeff * dr.z);
 jacobianCvIdx[jacB] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Contact-map CV kernel.
//
// CV = sum_p w_p * s(d_p; r0_p, nn_p, mm_p)
// s(d; r0, n, m) = (1 - (d/r0)^n) / (1 - (d/r0)^m) [rational switch]
// At d = r0 the fraction is 0/0; the limit is s = n/m with slope
// n(n-m)/(2 m r0). Evaluated by gluedRationalSwitch (kGeometryFunctions).
// Jacobian: 2 entries per pair.
// dCV/dr_A = w_p * (ds/dd) * (-unit_dr)
// dCV/dr_B = w_p * (ds/dd) * (+unit_dr)
// ---------------------------------------------------------------------------
extern const string kContactMapKernelSrc = kGeometryFunctions + R"(
KERNEL void cvContactMap(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT pairOffsets,
 GLOBAL const int* RESTRICT pairAtoms,
 GLOBAL const float* RESTRICT pairParams, // [r0, nn, mm, w] per pair (4 floats)
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int pStart = pairOffsets[i];
 int pEnd = pairOffsets[i + 1];
 int nPairs = pEnd - pStart;

 real cvVal = (real)0;
 for (int p = 0; p < nPairs; p++) {
 int gpuA = pairAtoms[2*(pStart+p)];
 int gpuB = pairAtoms[2*(pStart+p)+1];
 real r0 = (real)pairParams[4*(pStart+p)];
 real rnn = (real)pairParams[4*(pStart+p)+1];
 real rmm = (real)pairParams[4*(pStart+p)+2];
 real w = (real)pairParams[4*(pStart+p)+3];

 real4 pA = posq[gpuA]; real4 pB = posq[gpuB];
 real3 dr = make_real3(pB.x-pA.x, pB.y-pA.y, pB.z-pA.z);
 if (periodic) dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
 real dist = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
 real invDist = (dist > (real)1e-10) ? ((real)1.0/dist) : (real)0.0;
 real invR0 = ((real)1.0) / r0;

 // Overflow-free, cancellation-free rational switch (see gluedRationalSwitch);
 // in particular the derivative at d == r0 is n(n-m)/(2m r0), not zero.
 real s, dsdx;
 gluedRationalSwitch(dist * invR0, rnn, rmm, &s, &dsdx);
 real dsdd = dsdx * invR0;
 cvVal += w * s;

 real coeff = w * dsdd * invDist;
 int jacA = firstJacEntry + 2*(pStart+p);
 int jacB = firstJacEntry + 2*(pStart+p)+1;
 int cvIdx = firstCVIndex + i;

 jacobianAtomIdx[jacA] = gpuA;
 jacobianGradsX[jacA] = (float)(-coeff * dr.x);
 jacobianGradsY[jacA] = (float)(-coeff * dr.y);
 jacobianGradsZ[jacA] = (float)(-coeff * dr.z);
 jacobianCvIdx[jacA] = cvIdx;

 jacobianAtomIdx[jacB] = gpuB;
 jacobianGradsX[jacB] = (float)(coeff * dr.x);
 jacobianGradsY[jacB] = (float)(coeff * dr.y);
 jacobianGradsZ[jacB] = (float)(coeff * dr.z);
 jacobianCvIdx[jacB] = cvIdx;
 }
 cvValues[firstCVIndex + i] = (double)cvVal;
 }
}
)";

// ---------------------------------------------------------------------------
// Plane CV kernel.
//
// CV = n_hat[component] where n = (b-a) × (c-a), n_hat = n / |n|.
// 3 Jacobian entries per CV: grad_a = -(grad_b + grad_c),
// grad_b = (1/|n|) * (v×e_k - n_hat[k]*(v×n_hat))
// grad_c = (1/|n|) * (e_k×u - n_hat[k]*(n_hat×u))
// where u=b-a, v=c-a, k=component.
// ---------------------------------------------------------------------------
extern const string kPlaneKernelSrc = kGeometryFunctions + R"(
KERNEL void cvPlane(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT planeAtoms,
 GLOBAL const int* RESTRICT planeComponents,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic,
 int spare
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = planeAtoms[3*i];
 int gpuB = planeAtoms[3*i + 1];
 int gpuC = planeAtoms[3*i + 2];
 int k = planeComponents[i];

 real4 pA = posq[gpuA], pB = posq[gpuB], pC = posq[gpuC];
 real3 u = make_real3(pB.x-pA.x, pB.y-pA.y, pB.z-pA.z);
 real3 v = make_real3(pC.x-pA.x, pC.y-pA.y, pC.z-pA.z);
 if (periodic) {
 u = deltaPBC(u, invBoxSize, boxVecX, boxVecY, boxVecZ);
 v = deltaPBC(v, invBoxSize, boxVecX, boxVecY, boxVecZ);
 }

 real3 n = make_real3(u.y*v.z - u.z*v.y,
 u.z*v.x - u.x*v.z,
 u.x*v.y - u.y*v.x);
 real len = sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
 real invLen = (len > (real)1e-10) ? ((real)1.0/len) : (real)0.0;
 real3 nh = make_real3(n.x*invLen, n.y*invLen, n.z*invLen);

 real cvVal = (k == 0) ? nh.x : ((k == 1) ? nh.y : nh.z);
 cvValues[firstCVIndex + i] = (double)cvVal;

 // Row k of ∂n/∂u (= v × e_k)
 real3 vXek;
 if (k == 0) vXek = make_real3((real)0, v.z, -v.y);
 else if (k == 1) vXek = make_real3(-v.z, (real)0, v.x);
 else vXek = make_real3( v.y, -v.x, (real)0);

 // Row k of ∂n/∂v (= e_k × u)
 real3 ekXu;
 if (k == 0) ekXu = make_real3((real)0, -u.z, u.y);
 else if (k == 1) ekXu = make_real3( u.z, (real)0, -u.x);
 else ekXu = make_real3(-u.y, u.x, (real)0);

 // v × n_hat and n_hat × u (for the projection term)
 real3 vXnh = make_real3(v.y*nh.z - v.z*nh.y,
 v.z*nh.x - v.x*nh.z,
 v.x*nh.y - v.y*nh.x);
 real3 nhXu = make_real3(nh.y*u.z - nh.z*u.y,
 nh.z*u.x - nh.x*u.z,
 nh.x*u.y - nh.y*u.x);

 real3 grad_b = make_real3(invLen*(vXek.x - cvVal*vXnh.x),
 invLen*(vXek.y - cvVal*vXnh.y),
 invLen*(vXek.z - cvVal*vXnh.z));
 real3 grad_c = make_real3(invLen*(ekXu.x - cvVal*nhXu.x),
 invLen*(ekXu.y - cvVal*nhXu.y),
 invLen*(ekXu.z - cvVal*nhXu.z));
 real3 grad_a = make_real3(-(grad_b.x + grad_c.x),
 -(grad_b.y + grad_c.y),
 -(grad_b.z + grad_c.z));

 int jac0 = firstJacEntry + 3*i;
 int cvIdx = firstCVIndex + i;

 jacobianAtomIdx[jac0] = gpuA;
 jacobianGradsX[jac0] = (float)grad_a.x;
 jacobianGradsY[jac0] = (float)grad_a.y;
 jacobianGradsZ[jac0] = (float)grad_a.z;
 jacobianCvIdx[jac0] = cvIdx;

 jacobianAtomIdx[jac0+1] = gpuB;
 jacobianGradsX[jac0+1] = (float)grad_b.x;
 jacobianGradsY[jac0+1] = (float)grad_b.y;
 jacobianGradsZ[jac0+1] = (float)grad_b.z;
 jacobianCvIdx[jac0+1] = cvIdx;

 jacobianAtomIdx[jac0+2] = gpuC;
 jacobianGradsX[jac0+2] = (float)grad_c.x;
 jacobianGradsY[jac0+2] = (float)grad_c.y;
 jacobianGradsZ[jac0+2] = (float)grad_c.z;
 jacobianCvIdx[jac0+2] = cvIdx;
 }
}
)";

// ---------------------------------------------------------------------------
// Projection CV kernel.
//
// CV = dot(r_b - r_a, d_hat) where d_hat is a pre-normalized direction.
// Jacobian: grad_a = -d_hat, grad_b = +d_hat.
// ---------------------------------------------------------------------------
extern const string kProjectionKernelSrc = kGeometryFunctions + R"(
KERNEL void cvProjection(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT projAtoms,
 GLOBAL const float* RESTRICT projDirs, // [nx,ny,nz] per CV (pre-normalized)
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic,
 int spare
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int gpuA = projAtoms[2*i];
 int gpuB = projAtoms[2*i + 1];
 real4 pA = posq[gpuA], pB = posq[gpuB];
 real3 dr = make_real3(pB.x-pA.x, pB.y-pA.y, pB.z-pA.z);
 if (periodic)
 dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);

 float dx = projDirs[3*i],
 dy = projDirs[3*i + 1],
 dz = projDirs[3*i + 2];

 cvValues[firstCVIndex + i] = (double)(dr.x*dx + dr.y*dy + dr.z*dz);

 int jac0 = firstJacEntry + 2*i;
 int cvIdx = firstCVIndex + i;

 jacobianAtomIdx[jac0] = gpuA;
 jacobianGradsX[jac0] = -dx;
 jacobianGradsY[jac0] = -dy;
 jacobianGradsZ[jac0] = -dz;
 jacobianCvIdx[jac0] = cvIdx;

 jacobianAtomIdx[jac0+1] = gpuB;
 jacobianGradsX[jac0+1] = dx;
 jacobianGradsY[jac0+1] = dy;
 jacobianGradsZ[jac0+1] = dz;
 jacobianCvIdx[jac0+1] = cvIdx;
 }
}
)";

// ---------------------------------------------------------------------------
// +3.16 — Volume and Cell CVs kernel (single-thread).
//
// Volume: V = boxVecX.x * boxVecY.y * boxVecZ.z
// Cell lengths: |a| = boxVecX.x
// |b| = sqrt(boxVecY.x^2 + boxVecY.y^2)
// |c| = sqrt(boxVecZ.x^2 + boxVecZ.y^2 + boxVecZ.z^2)
// No atom Jacobian entries for either kind.
// ---------------------------------------------------------------------------
extern const string kVolumeCellKernelSrc = R"(
KERNEL void cvVolumeCell(
 int numVolumeCVs,
 int volumeFirstCVIndex,
 int numCellCVs,
 int cellFirstCVIndex,
 GLOBAL const int* RESTRICT cellComponents,
 GLOBAL double* RESTRICT cvValues,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int spare
) {
 if (GLOBAL_ID != 0) return;
 real vol = boxVecX.x * boxVecY.y * boxVecZ.z;
 for (int i = 0; i < numVolumeCVs; i++)
 cvValues[volumeFirstCVIndex + i] = (double)vol;

 // a = boxVecX, b = boxVecY, c = boxVecZ
 real la = sqrt(boxVecX.x*boxVecX.x + boxVecX.y*boxVecX.y + boxVecX.z*boxVecX.z);
 real lb = sqrt(boxVecY.x*boxVecY.x + boxVecY.y*boxVecY.y + boxVecY.z*boxVecY.z);
 real lc = sqrt(boxVecZ.x*boxVecZ.x + boxVecZ.y*boxVecZ.y + boxVecZ.z*boxVecZ.z);
 real bc = boxVecY.x*boxVecZ.x + boxVecY.y*boxVecZ.y + boxVecY.z*boxVecZ.z;
 real ac = boxVecX.x*boxVecZ.x + boxVecX.y*boxVecZ.y + boxVecX.z*boxVecZ.z;
 real ab = boxVecX.x*boxVecY.x + boxVecX.y*boxVecY.y + boxVecX.z*boxVecY.z;
 for (int i = 0; i < numCellCVs; i++) {
 int comp = cellComponents[i];
 real val;
 if (comp == 0) val = la; // |a|
 else if (comp == 1) val = lb; // |b|
 else if (comp == 2) val = lc; // |c|
 else if (comp == 3) val = acos(bc / (lb*lc)); // alpha = angle(b,c)
 else if (comp == 4) val = acos(ac / (la*lc)); // beta = angle(a,c)
 else val = acos(ab / (la*lb)); // gamma = angle(a,b)
 cvValues[cellFirstCVIndex + i] = (double)val;
 }
}
)";

// ---------------------------------------------------------------------------
// Dipole CV kernel.
//
// CV = μ_k (k=0→x, 1→y, 2→z) or CV = |μ| (k=3)
// μ = Σ_i q_i * r_i (sum over the selected atom group)
// Jacobian for component k: grad_i = q_i * e_k
// Jacobian for magnitude: grad_i = q_i * μ_hat (guarded: 0 if |μ| < 1e-10)
// N Jacobian entries per CV.
// ---------------------------------------------------------------------------
extern const string kDipoleKernelSrc = R"(
KERNEL void cvDipole(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const float* RESTRICT charges,
 GLOBAL const int* RESTRICT dipoleComponents,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 int spare
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int aStart = atomOffsets[i];
 int aEnd = atomOffsets[i + 1];
 int nAtoms = aEnd - aStart;
 int comp = dipoleComponents[i];
 int cvIdx = firstCVIndex + i;

 real3 mu = make_real3((real)0, (real)0, (real)0);
 for (int j = 0; j < nAtoms; j++) {
 real4 p = posq[atoms[aStart + j]];
 real q = (real)charges[aStart + j];
 mu.x += q * p.x;
 mu.y += q * p.y;
 mu.z += q * p.z;
 }

 real cvVal;
 if (comp == 0) cvVal = mu.x;
 else if (comp == 1) cvVal = mu.y;
 else if (comp == 2) cvVal = mu.z;
 else {
 cvVal = sqrt(mu.x*mu.x + mu.y*mu.y + mu.z*mu.z);
 }
 cvValues[cvIdx] = (double)cvVal;

 real invMag = (comp == 3 && cvVal > (real)1e-10) ? ((real)1.0 / cvVal) : (real)0.0;

 for (int j = 0; j < nAtoms; j++) {
 int jac = firstJacEntry + aStart + j;
 real q = (real)charges[aStart + j];
 jacobianAtomIdx[jac] = atoms[aStart + j];
 jacobianCvIdx[jac] = cvIdx;
 if (comp == 0) {
 jacobianGradsX[jac] = (float)q;
 jacobianGradsY[jac] = (float)0;
 jacobianGradsZ[jac] = (float)0;
 } else if (comp == 1) {
 jacobianGradsX[jac] = (float)0;
 jacobianGradsY[jac] = (float)q;
 jacobianGradsZ[jac] = (float)0;
 } else if (comp == 2) {
 jacobianGradsX[jac] = (float)0;
 jacobianGradsY[jac] = (float)0;
 jacobianGradsZ[jac] = (float)q;
 } else {
 jacobianGradsX[jac] = (float)(q * mu.x * invMag);
 jacobianGradsY[jac] = (float)(q * mu.y * invMag);
 jacobianGradsZ[jac] = (float)(q * mu.z * invMag);
 }
 }
 }
}
)";

// ---------------------------------------------------------------------------
// PCA CV kernel.
//
// CV = dot(r_flat - mean_flat, ev_flat)
// = Σ_i [ (r_i - ref_i) · ev_i ]
// Jacobian: grad_i = ev_i (the eigenvector slice for atom i)
// N Jacobian entries per CV.
// ---------------------------------------------------------------------------
extern const string kPCAKernelSrc = R"(
KERNEL void cvPCA(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT atoms,
 GLOBAL const float* RESTRICT refPos, // [x,y,z] per atom (3*total floats)
 GLOBAL const float* RESTRICT eigvec, // [x,y,z] per atom (3*total floats)
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 int spare
) {
 for (int i = GLOBAL_ID; i < numCVs; i += GLOBAL_SIZE) {
 int aStart = atomOffsets[i];
 int aEnd = atomOffsets[i + 1];
 int nAtoms = aEnd - aStart;
 int cvIdx = firstCVIndex + i;

 double cv = 0.0;
 for (int j = 0; j < nAtoms; j++) {
 int flat = aStart + j;
 real4 p = posq[atoms[flat]];
 real dx = p.x - (real)refPos[3*flat];
 real dy = p.y - (real)refPos[3*flat + 1];
 real dz = p.z - (real)refPos[3*flat + 2];
 cv += (double)(dx * (real)eigvec[3*flat]
 + dy * (real)eigvec[3*flat + 1]
 + dz * (real)eigvec[3*flat + 2]);
 }
 cvValues[cvIdx] = cv;

 for (int j = 0; j < nAtoms; j++) {
 int flat = aStart + j;
 int jac = firstJacEntry + flat;
 jacobianAtomIdx[jac] = atoms[flat];
 jacobianGradsX[jac] = eigvec[3*flat];
 jacobianGradsY[jac] = eigvec[3*flat + 1];
 jacobianGradsZ[jac] = eigvec[3*flat + 2];
 jacobianCvIdx[jac] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// eRMSD for RNA structure comparison (Bottaro et al. 2014, Nucleic Acids Res. 42:13306).
//
// One thread per ERMSD CV. Supports up to N=64 residues per CV (local array
// limit). Each residue is defined by 3 atoms whose centroid forms the frame.
//
// Implements the full 4-D G-vector with form_factor=[2,2,1/0.3] and
// user-supplied dimensionless cutoff (default 2.4). All N*(N-1) ordered pairs
// (i,j) with i≠j contribute; normalization divides by N.
//
// Gradient: exact. G_ij depends on the centroid separation c_j - c_i and on
// the local frame (e1,e2,e3) of residue i, which rotates with that residue's
// three atoms; both dependencies are differentiated (the frame terms by
// reverse-mode differentiation of the frame construction, once per residue).
// Reference: Bottaro et al. (2014) Nucleic Acids Res. 42:13306.
//
// Two-pass cache: when N ≤ MAX_ERMSD_CACHE_N, stores (sc, co, dG0–3) for
// each ordered pair from Pass 1.  Pass 2 then skips sin/cos and the 4
// refG global reads per pair.  MAX_ERMSD_PAIRS = 24*23 = 552.
// ---------------------------------------------------------------------------
#define MAX_ERMSD_CACHE_N    24
#define MAX_ERMSD_PAIRS     (MAX_ERMSD_CACHE_N * (MAX_ERMSD_CACHE_N - 1))
extern const string kErmsdKernelSrc = R"(
#define MAX_ERMSD_CACHE_N    24
#define MAX_ERMSD_PAIRS     (MAX_ERMSD_CACHE_N * (MAX_ERMSD_CACHE_N - 1))
KERNEL void cvErmsd(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT ermsdAtoms,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT nResArray,
 GLOBAL const int* RESTRICT jacOffsets,
 GLOBAL const int* RESTRICT refGOffsets,
 GLOBAL const float* RESTRICT refG,
 GLOBAL const float* RESTRICT cutoffs,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 int spare
) {
 // Bottaro (2014) form factors f=(2, 2, 1/0.3) — eq. (2) of the paper.
 const real ff0 = 2, ff1 = 2, ff2 = (real)(1.0/0.3);
 const real PI = (real)3.14159265358979323846;
 const real THIRD = (real)(1.0/3.0);

 for (int cvI = GLOBAL_ID; cvI < numCVs; cvI += GLOBAL_SIZE) {
 int N = nResArray[cvI];
 int aStart = atomOffsets[cvI];
 int jBase  = jacOffsets[cvI];
 int gBase  = refGOffsets[cvI];
 real cutoff  = cutoffs[cvI];
 real gamma   = PI / cutoff;
 real maxdist = cutoff / ff0;
 int   cvIdx   = firstCVIndex + cvI;

 real cx[64], cy[64], cz[64];
 real e1x[64], e1y[64], e1z[64];
 real e2x[64], e2y[64], e2z[64];
 real e3x[64], e3y[64], e3z[64];
 // Frame intermediates kept for the gradient: a = atom0-center, b = atom1-center,
 // |a| and |a×b|.
 real fax[64], fay[64], faz[64];
 real fbx[64], fby[64], fbz[64];
 real fla[64], fld[64];

 // Build Bottaro local frames: e1=(atom0-center)/|...|, e3=(a×b)/|...|, e2=e3×e1
 for (int i = 0; i < N; i++) {
 int ai = aStart + 3*i;
 real4 p0 = posq[ermsdAtoms[ai  ]];
 real4 p1 = posq[ermsdAtoms[ai+1]];
 real4 p2 = posq[ermsdAtoms[ai+2]];
 cx[i] = (p0.x+p1.x+p2.x)*THIRD;
 cy[i] = (p0.y+p1.y+p2.y)*THIRD;
 cz[i] = (p0.z+p1.z+p2.z)*THIRD;

 real ax = p0.x-cx[i], ay_v = p0.y-cy[i], az_v = p0.z-cz[i];
 real la = sqrt(ax*ax+ay_v*ay_v+az_v*az_v);
 if (la < 1e-8f) la = 1e-8f;
 e1x[i]=ax/la; e1y[i]=ay_v/la; e1z[i]=az_v/la;

 real bx = p1.x-cx[i], by_v = p1.y-cy[i], bz_v = p1.z-cz[i];
 real dx = ay_v*bz_v - az_v*by_v;
 real dy = az_v*bx   - ax*bz_v;
 real dz = ax*by_v   - ay_v*bx;
 real ld = sqrt(dx*dx+dy*dy+dz*dz);
 if (ld < 1e-8f) ld = 1e-8f;
 e3x[i]=dx/ld; e3y[i]=dy/ld; e3z[i]=dz/ld;

 e2x[i]=e3y[i]*e1z[i]-e3z[i]*e1y[i];
 e2y[i]=e3z[i]*e1x[i]-e3x[i]*e1z[i];
 e2z[i]=e3x[i]*e1y[i]-e3y[i]*e1x[i];

 fax[i]=ax; fay[i]=ay_v; faz[i]=az_v;
 fbx[i]=bx; fby[i]=by_v; fbz[i]=bz_v;
 fla[i]=la; fld[i]=ld;
 }

 // Pass 1: accumulate sumSq over all ordered pairs (i,j), i≠j
 // Ordered pair index: pIdx = i*(N-1) + (j < i ? j : j-1)
 // Two-pass cache: when useCache, store (sc,co,dG0-3) in Pass 1 so Pass 2
 // can skip sin/cos and the 4 refG global reads.  cSC=-1 is the sentinel
 // for non-contributing pairs (gradient=0).  sc is always ≥0 in [0,π) range.
 bool useCache = (N <= MAX_ERMSD_CACHE_N);
 real cSC[MAX_ERMSD_PAIRS], cCO[MAX_ERMSD_PAIRS];
 real cDG0[MAX_ERMSD_PAIRS], cDG1[MAX_ERMSD_PAIRS];
 real cDG2[MAX_ERMSD_PAIRS], cDG3[MAX_ERMSD_PAIRS];
 double sumSq = 0.0;
 for (int i = 0; i < N; i++) {
 for (int j = 0; j < N; j++) {
 if (j == i) continue;
 int pIdx = i*(N-1) + (j < i ? j : j-1);
 real drx = cx[j]-cx[i], dry = cy[j]-cy[i], drz = cz[j]-cz[i];
 real dist = sqrt(drx*drx+dry*dry+drz*drz);
 real dG0, dG1, dG2, dG3;
 if (dist < maxdist) {
  real rt0 = (drx*e1x[i]+dry*e1y[i]+drz*e1z[i])*ff0;
  real rt1 = (drx*e2x[i]+dry*e2y[i]+drz*e2z[i])*ff1;
  real rt2 = (drx*e3x[i]+dry*e3y[i]+drz*e3z[i])*ff2;
  real rtn = sqrt(rt0*rt0+rt1*rt1+rt2*rt2);
  real G0, G1, G2, G3;
  if (rtn > 1e-8f && rtn < cutoff) {
   real sc = sin(gamma*rtn)/(rtn*gamma);
   real co = cos(gamma*rtn);
   G0=sc*rt0; G1=sc*rt1; G2=sc*rt2; G3=(1.0f+co)/gamma;
   dG0=G0-refG[gBase+4*pIdx  ]; dG1=G1-refG[gBase+4*pIdx+1];
   dG2=G2-refG[gBase+4*pIdx+2]; dG3=G3-refG[gBase+4*pIdx+3];
   if (useCache) {
    cSC[pIdx]=sc; cCO[pIdx]=co;
    cDG0[pIdx]=dG0; cDG1[pIdx]=dG1;
    cDG2[pIdx]=dG2; cDG3[pIdx]=dG3;
   }
  } else if (rtn <= 1e-8f) {
   G0=rt0; G1=rt1; G2=rt2; G3=2.0f/gamma;
   dG0=G0-refG[gBase+4*pIdx  ]; dG1=G1-refG[gBase+4*pIdx+1];
   dG2=G2-refG[gBase+4*pIdx+2]; dG3=G3-refG[gBase+4*pIdx+3];
   if (useCache) cSC[pIdx] = -1.0f; // rtn too small: gradient=0
  } else {
   G0=G1=G2=G3=0.0f;
   dG0=-refG[gBase+4*pIdx  ]; dG1=-refG[gBase+4*pIdx+1];
   dG2=-refG[gBase+4*pIdx+2]; dG3=-refG[gBase+4*pIdx+3];
   if (useCache) cSC[pIdx] = -1.0f; // rtn >= cutoff: gradient=0
  }
 } else {
  dG0=-refG[gBase+4*pIdx  ]; dG1=-refG[gBase+4*pIdx+1];
  dG2=-refG[gBase+4*pIdx+2]; dG3=-refG[gBase+4*pIdx+3];
  if (useCache) cSC[pIdx] = -1.0f; // dist >= maxdist: gradient=0
 }
 sumSq += (double)(dG0*dG0+dG1*dG1+dG2*dG2+dG3*dG3);
 }
 }
 double ermsd = sqrt(sumSq / N);
 cvValues[cvIdx] = ermsd;

 // Pass 2: Jacobian entries.
 // With q_k = dE/d(rt_k) = iermsd*(A*dG_k + scal2*rt_k), k=0..2, where
 //   A = sc, scal2 = B*(dG·rt) - C*dG3, B = (co-sc)/rtn², C = sc*gamma,
 // and rt_k = ff_k (r·e_k), r = c_j - c_i:
 //   dE/dr   = Σ_k ff_k q_k e_k      -> -1/3 to each atom of i, +1/3 to each atom of j
 //   dE/de_k = ff_k q_k r            -> accumulated over j, then pushed back
 //                                      through the frame of residue i (below).
 real iermsd = (ermsd > 1e-10) ? (real)(1.0/(ermsd*(double)N)) : 0.0f;

 for (int i = 0; i < N; i++) {
 real E1x = 0.0f, E1y = 0.0f, E1z = 0.0f;   // adjoint of e1_i
 real E2x = 0.0f, E2y = 0.0f, E2z = 0.0f;   // adjoint of e2_i
 real E3x = 0.0f, E3y = 0.0f, E3z = 0.0f;   // adjoint of e3_i
 for (int j = 0; j < N; j++) {
 if (j == i) continue;
 int pIdx = i*(N-1) + (j < i ? j : j-1);
 real gFx = 0.0f, gFy = 0.0f, gFz = 0.0f;

 real drx = cx[j]-cx[i], dry = cy[j]-cy[i], drz = cz[j]-cz[i];
 real rt0 = (drx*e1x[i]+dry*e1y[i]+drz*e1z[i])*ff0;
 real rt1 = (drx*e2x[i]+dry*e2y[i]+drz*e2z[i])*ff1;
 real rt2 = (drx*e3x[i]+dry*e3y[i]+drz*e3z[i])*ff2;
 real rtn2 = rt0*rt0+rt1*rt1+rt2*rt2;
 bool contributes = false;
 real sc = 0.0f, co = 0.0f, dG0 = 0.0f, dG1 = 0.0f, dG2 = 0.0f, dG3 = 0.0f;
 if (useCache) {
  if (cSC[pIdx] >= 0.0f) {
   contributes = true;
   sc = cSC[pIdx]; co = cCO[pIdx];
   dG0 = cDG0[pIdx]; dG1 = cDG1[pIdx]; dG2 = cDG2[pIdx]; dG3 = cDG3[pIdx];
  }
  // cSC<0: non-contributing pair, gradient stays 0
 } else {
  real dist = sqrt(drx*drx+dry*dry+drz*drz);
  real rtn = sqrt(rtn2);
  if (dist < maxdist && rtn > 1e-6f && rtn < cutoff) {
   contributes = true;
   sc = sin(gamma*rtn)/(rtn*gamma);
   co = cos(gamma*rtn);
   dG0 = sc*rt0-refG[gBase+4*pIdx  ];
   dG1 = sc*rt1-refG[gBase+4*pIdx+1];
   dG2 = sc*rt2-refG[gBase+4*pIdx+2];
   dG3 = (1.0f+co)/gamma-refG[gBase+4*pIdx+3];
  }
 }
 if (contributes) {
  real irnorm2 = (rtn2 > 1e-12f) ? 1.0f/rtn2 : 0.0f;
  real A = sc;
  real B = (co-sc)*irnorm2;
  real C = sc*gamma;
  real dotDGrt = dG0*rt0+dG1*rt1+dG2*rt2;
  real scal2 = B*dotDGrt - C*dG3;
  real q0 = iermsd*(A*dG0 + scal2*rt0)*ff0;   // ff_k q_k
  real q1 = iermsd*(A*dG1 + scal2*rt1)*ff1;
  real q2 = iermsd*(A*dG2 + scal2*rt2)*ff2;
  gFx = q0*e1x[i] + q1*e2x[i] + q2*e3x[i];
  gFy = q0*e1y[i] + q1*e2y[i] + q2*e3y[i];
  gFz = q0*e1z[i] + q1*e2z[i] + q2*e3z[i];
  E1x += q0*drx; E1y += q0*dry; E1z += q0*drz;
  E2x += q1*drx; E2y += q1*dry; E2z += q1*drz;
  E3x += q2*drx; E3y += q2*dry; E3z += q2*drz;
 }

 int jacPairBase = firstJacEntry + jBase + 6*pIdx;
 // Residue i atoms: center_i = -diff_ij direction
 for (int m = 0; m < 3; m++) {
 jacobianAtomIdx[jacPairBase+m] = ermsdAtoms[aStart+3*i+m];
 jacobianGradsX [jacPairBase+m] = -gFx*THIRD;
 jacobianGradsY [jacPairBase+m] = -gFy*THIRD;
 jacobianGradsZ [jacPairBase+m] = -gFz*THIRD;
 jacobianCvIdx  [jacPairBase+m] = cvIdx;
 }
 // Residue j atoms: center_j = +diff_ij direction
 for (int m = 0; m < 3; m++) {
 jacobianAtomIdx[jacPairBase+3+m] = ermsdAtoms[aStart+3*j+m];
 jacobianGradsX [jacPairBase+3+m] = +gFx*THIRD;
 jacobianGradsY [jacPairBase+3+m] = +gFy*THIRD;
 jacobianGradsZ [jacPairBase+3+m] = +gFz*THIRD;
 jacobianCvIdx  [jacPairBase+3+m] = cvIdx;
 }
 }

 // Frame-rotation terms of residue i: reverse-mode through
 //   e2 = e3 × e1,  e3 = d/|d|,  d = a × b,  e1 = a/|a|,
 //   a = p0 - c,  b = p1 - c,  c = (p0+p1+p2)/3.
 if (N > 1) {
 // e2 = e3 × e1
 E3x += e1y[i]*E2z - e1z[i]*E2y;  E3y += e1z[i]*E2x - e1x[i]*E2z;  E3z += e1x[i]*E2y - e1y[i]*E2x;
 E1x += E2y*e3z[i] - E2z*e3y[i];  E1y += E2z*e3x[i] - E2x*e3z[i];  E1z += E2x*e3y[i] - E2y*e3x[i];
 // e1 = a/|a|
 real p1 = E1x*e1x[i] + E1y*e1y[i] + E1z*e1z[i];
 real ila = 1.0f/fla[i];
 real aBx = (E1x - p1*e1x[i])*ila, aBy = (E1y - p1*e1y[i])*ila, aBz = (E1z - p1*e1z[i])*ila;
 // e3 = d/|d|
 real p3 = E3x*e3x[i] + E3y*e3y[i] + E3z*e3z[i];
 real ild = 1.0f/fld[i];
 real dBx = (E3x - p3*e3x[i])*ild, dBy = (E3y - p3*e3y[i])*ild, dBz = (E3z - p3*e3z[i])*ild;
 // d = a × b
 aBx += fby[i]*dBz - fbz[i]*dBy;  aBy += fbz[i]*dBx - fbx[i]*dBz;  aBz += fbx[i]*dBy - fby[i]*dBx;
 real bBx = dBy*faz[i] - dBz*fay[i];
 real bBy = dBz*fax[i] - dBx*faz[i];
 real bBz = dBx*fay[i] - dBy*fax[i];
 // a = p0 - c, b = p1 - c
 real mBx = (aBx + bBx)*THIRD, mBy = (aBy + bBy)*THIRD, mBz = (aBz + bBz)*THIRD;
 // Added to the residue-i slots of this residue's first ordered pair.
 int jb = firstJacEntry + jBase + 6*(i*(N-1));
 jacobianGradsX[jb  ] += aBx - mBx;  jacobianGradsY[jb  ] += aBy - mBy;  jacobianGradsZ[jb  ] += aBz - mBz;
 jacobianGradsX[jb+1] += bBx - mBx;  jacobianGradsY[jb+1] += bBy - mBy;  jacobianGradsZ[jb+1] += bBz - mBz;
 jacobianGradsX[jb+2] += -mBx;       jacobianGradsY[jb+2] += -mBy;       jacobianGradsZ[jb+2] += -mBz;
 }
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Cremer-Pople ring puckering CV kernel.
//
// One thread per puckering CV. Supports 5- and 6-membered rings.
// Gradients are exact: the six-ring branch includes the dependence of the mean
// plane normal and of the ring centre on the atom positions.
//
// For N=5: output components — 0=Q, 1=φ   (torsion-based, Huang et al. 2014)
// For N=6: output components — 0=Q, 1=θ, 2=φ (Cremer & Pople 1975)
// ---------------------------------------------------------------------------
extern const string kPuckeringKernelSrc = R"(
KERNEL void cvPuckering(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT pkAtoms,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const float* RESTRICT pkParams,
 int numCVs,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT cvValues,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 int spare
) {
 for (int cvI = GLOBAL_ID; cvI < numCVs; cvI += GLOBAL_SIZE) {
 int N = (int)(pkParams[2*cvI] + 0.5f); // ring size (5 or 6)
 int comp = (int)(pkParams[2*cvI+1] + 0.5f); // output component
 int aStart = atomOffsets[cvI];
 int cvIdx = firstCVIndex + cvI;
 int jacBase = firstJacEntry + aStart; // N consecutive Jac entries

 // Load ring atom positions
 real px[6], py[6], pz[6];
 for (int j = 0; j < N; j++) {
 real4 p = posq[pkAtoms[aStart + j]];
 px[j] = p.x; py[j] = p.y; pz[j] = p.z;
 }

 // Centroid
 real cx = 0, cy = 0, cz = 0;
 for (int j = 0; j < N; j++) { cx += px[j]; cy += py[j]; cz += pz[j]; }
 real invN = (real)(1.0) / (real)N;
 cx *= invN; cy *= invN; cz *= invN;

 // Centered positions
 real dx[6], dy[6], dz[6];
 for (int j = 0; j < N; j++) { dx[j]=px[j]-cx; dy[j]=py[j]-cy; dz[j]=pz[j]-cz; }

 // S = sum_j r'_j sin(2*pi*j/N), C = sum_j r'_j cos(2*pi*j/N)
 real Sx=0,Sy=0,Sz=0, Cx2=0,Cy2=0,Cz2=0;
 for (int j = 0; j < N; j++) {
 real ang = (real)(2.0*3.14159265358979323846) * (real)j / (real)N;
 real sj = sin(ang), cj2 = cos(ang);
 Sx += dx[j]*sj; Sy += dy[j]*sj; Sz += dz[j]*sj;
 Cx2 += dx[j]*cj2; Cy2 += dy[j]*cj2; Cz2 += dz[j]*cj2;
 }

 // Normal n = S x C, then normalize
 real nx = Sy*Cz2-Sz*Cy2, ny = Sz*Cx2-Sx*Cz2, nz = Sx*Cy2-Sy*Cx2;
 real nlen = sqrt(nx*nx+ny*ny+nz*nz);
 real invNlen = (nlen > (real)1e-10) ? ((real)1.0/nlen) : (real)0.0;
 nx *= invNlen; ny *= invNlen; nz *= invNlen;

 // Out-of-plane displacements: z_j = r'_j . n_hat
 real zj[6];
 for (int j = 0; j < N; j++)
 zj[j] = dx[j]*nx + dy[j]*ny + dz[j]*nz;

 // Puckering coordinates and full 3D Jacobian gradients
 double cv = 0.0;
 float jacGradX[6], jacGradY[6], jacGradZ[6];
 for (int j=0; j<6; j++) { jacGradX[j]=0.0f; jacGradY[j]=0.0f; jacGradZ[j]=0.0f; }

 if (N == 5) {
 // Huang et al. (2014) torsion-based puckering for 5-membered rings.
 // v1 = torsion(r1,r2,r3,r4), v3 = torsion(r3,r4,r0,r1)
 // Zx=(v1+v3)/(2cos(4π/5)), Zy=(v1-v3)/(2sin(4π/5))
 // amp=sqrt(Zx²+Zy²),  phi=atan2(Zy,Zx)

 // torsion v1: atoms r1(A),r2(B),r3(C),r4(D)
 real b1x=px[2]-px[1], b1y=py[2]-py[1], b1z=pz[2]-pz[1];
 real b2x=px[3]-px[2], b2y=py[3]-py[2], b2z=pz[3]-pz[2];
 real b3x=px[4]-px[3], b3y=py[4]-py[3], b3z=pz[4]-pz[3];
 real t1x=b1y*b2z-b1z*b2y, t1y=b1z*b2x-b1x*b2z, t1z=b1x*b2y-b1y*b2x;
 real u1x=b2y*b3z-b2z*b3y, u1y=b2z*b3x-b2x*b3z, u1z=b2x*b3y-b2y*b3x;
 real d1sq=b2x*b2x+b2y*b2y+b2z*b2z, d1=sqrt(d1sq);
 real v1=(real)atan2((double)(d1*(b1x*u1x+b1y*u1y+b1z*u1z)),(double)(t1x*u1x+t1y*u1y+t1z*u1z));
 real tt1=t1x*t1x+t1y*t1y+t1z*t1z, uu1=u1x*u1x+u1y*u1y+u1z*u1z;
 real invT1=(tt1>(real)1e-10)?((real)1.0/tt1):(real)0.0;
 real invU1=(uu1>(real)1e-10)?((real)1.0/uu1):(real)0.0;
 real c1_1=(b1x*b2x+b1y*b2y+b1z*b2z)/d1, c2_1=(b3x*b2x+b3y*b2y+b3z*b2z)/d1;
 real aT1=d1*invT1, aU1=d1*invU1;
 real bTB1=(d1+c1_1)*invT1, bUB1=c2_1*invU1;
 real jv1Ax=-aT1*t1x, jv1Ay=-aT1*t1y, jv1Az=-aT1*t1z;
 real jv1Dx= aU1*u1x, jv1Dy= aU1*u1y, jv1Dz= aU1*u1z;
 real jv1Bx=bTB1*t1x+bUB1*u1x, jv1By=bTB1*t1y+bUB1*u1y, jv1Bz=bTB1*t1z+bUB1*u1z;
 real jv1Cx=-(jv1Ax+jv1Bx+jv1Dx), jv1Cy=-(jv1Ay+jv1By+jv1Dy), jv1Cz=-(jv1Az+jv1Bz+jv1Dz);

 // torsion v3: atoms r3(A),r4(B),r0(C),r1(D)
 real e1x=px[4]-px[3], e1y=py[4]-py[3], e1z=pz[4]-pz[3];
 real e2x=px[0]-px[4], e2y=py[0]-py[4], e2z=pz[0]-pz[4];
 real e3x=px[1]-px[0], e3y=py[1]-py[0], e3z=pz[1]-pz[0];
 real t3x=e1y*e2z-e1z*e2y, t3y=e1z*e2x-e1x*e2z, t3z=e1x*e2y-e1y*e2x;
 real u3x=e2y*e3z-e2z*e3y, u3y=e2z*e3x-e2x*e3z, u3z=e2x*e3y-e2y*e3x;
 real d3sq=e2x*e2x+e2y*e2y+e2z*e2z, d3=sqrt(d3sq);
 real v3=(real)atan2((double)(d3*(e1x*u3x+e1y*u3y+e1z*u3z)),(double)(t3x*u3x+t3y*u3y+t3z*u3z));
 real tt3=t3x*t3x+t3y*t3y+t3z*t3z, uu3=u3x*u3x+u3y*u3y+u3z*u3z;
 real invT3=(tt3>(real)1e-10)?((real)1.0/tt3):(real)0.0;
 real invU3=(uu3>(real)1e-10)?((real)1.0/uu3):(real)0.0;
 real c1_3=(e1x*e2x+e1y*e2y+e1z*e2z)/d3, c2_3=(e3x*e2x+e3y*e2y+e3z*e2z)/d3;
 real aT3=d3*invT3, aU3=d3*invU3;
 real bTB3=(d3+c1_3)*invT3, bUB3=c2_3*invU3;
 real jv3Ax=-aT3*t3x, jv3Ay=-aT3*t3y, jv3Az=-aT3*t3z;
 real jv3Dx= aU3*u3x, jv3Dy= aU3*u3y, jv3Dz= aU3*u3z;
 real jv3Bx=bTB3*t3x+bUB3*u3x, jv3By=bTB3*t3y+bUB3*u3y, jv3Bz=bTB3*t3z+bUB3*u3z;
 real jv3Cx=-(jv3Ax+jv3Bx+jv3Dx), jv3Cy=-(jv3Ay+jv3By+jv3Dy), jv3Cz=-(jv3Az+jv3Bz+jv3Dz);

 const real cos4pi5 = (real)(-0.8090169943749474);
 const real sin4pi5 = (real)( 0.5877852522924731);
 real Zx = (v1+v3) / ((real)2.0*cos4pi5);
 real Zy = (v1-v3) / ((real)2.0*sin4pi5);
 real amp5 = sqrt(Zx*Zx+Zy*Zy);

 if (comp == 0) { // amplitude
  cv = (double)amp5;
  if (amp5 > (real)1e-10) {
  real invA = (real)1.0/amp5;
  real alpha = Zx*invA / ((real)2.0*cos4pi5);
  real beta  = Zy*invA / ((real)2.0*sin4pi5);
  real dv1 = alpha + beta, dv3 = alpha - beta;
  // v1: r1=A, r2=B, r3=C, r4=D
  jacGradX[1]+=(float)(dv1*jv1Ax); jacGradY[1]+=(float)(dv1*jv1Ay); jacGradZ[1]+=(float)(dv1*jv1Az);
  jacGradX[2]+=(float)(dv1*jv1Bx); jacGradY[2]+=(float)(dv1*jv1By); jacGradZ[2]+=(float)(dv1*jv1Bz);
  jacGradX[3]+=(float)(dv1*jv1Cx); jacGradY[3]+=(float)(dv1*jv1Cy); jacGradZ[3]+=(float)(dv1*jv1Cz);
  jacGradX[4]+=(float)(dv1*jv1Dx); jacGradY[4]+=(float)(dv1*jv1Dy); jacGradZ[4]+=(float)(dv1*jv1Dz);
  // v3: r3=A, r4=B, r0=C, r1=D
  jacGradX[3]+=(float)(dv3*jv3Ax); jacGradY[3]+=(float)(dv3*jv3Ay); jacGradZ[3]+=(float)(dv3*jv3Az);
  jacGradX[4]+=(float)(dv3*jv3Bx); jacGradY[4]+=(float)(dv3*jv3By); jacGradZ[4]+=(float)(dv3*jv3Bz);
  jacGradX[0]+=(float)(dv3*jv3Cx); jacGradY[0]+=(float)(dv3*jv3Cy); jacGradZ[0]+=(float)(dv3*jv3Cz);
  jacGradX[1]+=(float)(dv3*jv3Dx); jacGradY[1]+=(float)(dv3*jv3Dy); jacGradZ[1]+=(float)(dv3*jv3Dz);
  }
 } else { // phi = atan2(Zy, Zx)
  cv = (double)atan2((double)Zy,(double)Zx);
  real amp2_5 = amp5*amp5;
  if (amp2_5 > (real)1e-20) {
  real invA2 = (real)1.0/amp2_5;
  real gamma = -Zy*invA2 / ((real)2.0*cos4pi5);
  real delta  =  Zx*invA2 / ((real)2.0*sin4pi5);
  real dv1 = gamma + delta, dv3 = gamma - delta;
  jacGradX[1]+=(float)(dv1*jv1Ax); jacGradY[1]+=(float)(dv1*jv1Ay); jacGradZ[1]+=(float)(dv1*jv1Az);
  jacGradX[2]+=(float)(dv1*jv1Bx); jacGradY[2]+=(float)(dv1*jv1By); jacGradZ[2]+=(float)(dv1*jv1Bz);
  jacGradX[3]+=(float)(dv1*jv1Cx); jacGradY[3]+=(float)(dv1*jv1Cy); jacGradZ[3]+=(float)(dv1*jv1Cz);
  jacGradX[4]+=(float)(dv1*jv1Dx); jacGradY[4]+=(float)(dv1*jv1Dy); jacGradZ[4]+=(float)(dv1*jv1Dz);
  jacGradX[3]+=(float)(dv3*jv3Ax); jacGradY[3]+=(float)(dv3*jv3Ay); jacGradZ[3]+=(float)(dv3*jv3Az);
  jacGradX[4]+=(float)(dv3*jv3Bx); jacGradY[4]+=(float)(dv3*jv3By); jacGradZ[4]+=(float)(dv3*jv3Bz);
  jacGradX[0]+=(float)(dv3*jv3Cx); jacGradY[0]+=(float)(dv3*jv3Cy); jacGradZ[0]+=(float)(dv3*jv3Cz);
  jacGradX[1]+=(float)(dv3*jv3Dx); jacGradY[1]+=(float)(dv3*jv3Dy); jacGradZ[1]+=(float)(dv3*jv3Dz);
  }
 }

 } else { // N == 6
 const real SQRT1_3 = (real)0.5773502691896258; // sqrt(1/3)
 const real SQRT1_6 = (real)0.4082482904638631; // sqrt(1/6)
 real A2=0, B2=0, q3=0;
 for (int j = 0; j < 6; j++) {
 real ang2 = (real)(2.0*3.14159265358979323846/3.0) * (real)j; // 2*pi*j/3 for mode m=2
 A2 += zj[j] * cos(ang2);
 B2 -= zj[j] * sin(ang2);
 q3 += zj[j] * (j%2==0 ? (real)1.0 : (real)-1.0);
 }
 A2 *= SQRT1_3; B2 *= SQRT1_3; q3 *= SQRT1_6;
 real rho = sqrt(A2*A2 + B2*B2);
 real Q = sqrt(rho*rho + q3*q3);
 float jacS6[6];

 if (comp == 0) { // Q
 cv = (double)Q;
 if (Q > (real)1e-10) {
 real invQ = (real)1.0/Q;
 for (int j = 0; j < 6; j++) {
 real ang2 = (real)(2.0*3.14159265358979323846/3.0) * (real)j;
 real sign3 = (j%2==0) ? (real)1.0 : (real)-1.0;
 jacS6[j] = (float)(invQ * (SQRT1_3*(A2*cos(ang2) - B2*sin(ang2)) + SQRT1_6*sign3*q3));
 }
 } else {
 for (int j = 0; j < 6; j++) jacS6[j] = 0.0f;
 }
 } else if (comp == 1) { // theta = atan2(rho, q3)
 cv = (double)atan2(rho, q3);
 real Q2 = Q*Q;
 if (Q2 > (real)1e-20 && rho > (real)1e-10) {
 real invQ2 = (real)1.0/Q2;
 real invRho = (real)1.0/rho;
 for (int j = 0; j < 6; j++) {
 real ang2 = (real)(2.0*3.14159265358979323846/3.0) * (real)j;
 real sign3 = (j%2==0) ? (real)1.0 : (real)-1.0;
 real termMode2 = SQRT1_3 * (A2*cos(ang2) - B2*sin(ang2));
 real termMode3 = SQRT1_6 * sign3;
 jacS6[j] = (float)(invQ2 * (q3*invRho*termMode2 - rho*termMode3));
 }
 } else {
 for (int j = 0; j < 6; j++) jacS6[j] = 0.0f;
 }
 } else { // phi = atan2(B2, A2)
 cv = (double)atan2(B2, A2);
 real rho2 = rho*rho;
 if (rho2 > (real)1e-20) {
 real invRho2 = (real)1.0/rho2;
 for (int j = 0; j < 6; j++) {
 real ang2 = (real)(2.0*3.14159265358979323846/3.0) * (real)j;
 jacS6[j] = (float)(-SQRT1_3 * invRho2 * (A2*sin(ang2) + B2*cos(ang2)));
 }
 } else {
 for (int j = 0; j < 6; j++) jacS6[j] = 0.0f;
 }
 }
 // Exact gradient. With w_j = dCV/dz_j (jacS6), z_j = d_j·n̂, n̂ = m/|m|,
 // m = S×C, S = Σ_j d_j sin(2πj/N), C = Σ_j d_j cos(2πj/N), d_j = r_j - centroid:
 //   dCV = Σ_j w_j (dd_j·n̂) + g·dn̂,            g = Σ_j w_j d_j
 //   g·dn̂ = h·dm,  h = (g - (g·n̂)n̂)/|m|      (dn̂ is perpendicular to n̂)
 //   h·dm = dS·(C×h) + dC·(h×S)
 // so dCV/dd_j = w_j n̂ + sin_j (C×h) + cos_j (h×S), and since d_j depends on
 // every ring atom through the centroid, dCV/dr_k = dCV/dd_k - mean_j(dCV/dd_j).
 // (The first term alone is the fixed-normal approximation, which is off by
 // several percent for a puckered ring.)
 real gx6 = 0, gy6 = 0, gz6 = 0;
 for (int j = 0; j < 6; j++) {
 gx6 += (real)jacS6[j]*dx[j]; gy6 += (real)jacS6[j]*dy[j]; gz6 += (real)jacS6[j]*dz[j];
 }
 real gn6 = gx6*nx + gy6*ny + gz6*nz;
 real hx6 = (gx6 - gn6*nx)*invNlen, hy6 = (gy6 - gn6*ny)*invNlen, hz6 = (gz6 - gn6*nz)*invNlen;
 real chx = Cy2*hz6 - Cz2*hy6, chy = Cz2*hx6 - Cx2*hz6, chz = Cx2*hy6 - Cy2*hx6; // C × h
 real hsx = hy6*Sz - hz6*Sy,   hsy = hz6*Sx - hx6*Sz,   hsz = hx6*Sy - hy6*Sx;   // h × S
 real Gx6[6], Gy6[6], Gz6[6];
 real mgx = 0, mgy = 0, mgz = 0;
 for (int j = 0; j < 6; j++) {
 real ang = (real)(2.0*3.14159265358979323846) * (real)j / (real)6;
 real sj = sin(ang), cj = cos(ang);
 Gx6[j] = (real)jacS6[j]*nx + sj*chx + cj*hsx;
 Gy6[j] = (real)jacS6[j]*ny + sj*chy + cj*hsy;
 Gz6[j] = (real)jacS6[j]*nz + sj*chz + cj*hsz;
 mgx += Gx6[j]; mgy += Gy6[j]; mgz += Gz6[j];
 }
 mgx *= invN; mgy *= invN; mgz *= invN;
 for (int j = 0; j < 6; j++) {
 jacGradX[j] = (float)(Gx6[j] - mgx);
 jacGradY[j] = (float)(Gy6[j] - mgy);
 jacGradZ[j] = (float)(Gz6[j] - mgz);
 }
 }

 cvValues[cvIdx] = cv;

 for (int j = 0; j < N; j++) {
 jacobianAtomIdx[jacBase + j] = pkAtoms[aStart + j];
 jacobianGradsX [jacBase + j] = jacGradX[j];
 jacobianGradsY [jacBase + j] = jacGradY[j];
 jacobianGradsZ [jacBase + j] = jacGradZ[j];
 jacobianCvIdx [jacBase + j] = cvIdx;
 }
 }
}
)";

// ---------------------------------------------------------------------------
// Secondary structure CV kernel (ALPHARMSD, ANTIBETARMSD, PARABETARMSD).
//
// 5 backbone atoms per residue (N, CA, CB, C, O) × 6 residues = 30 atoms per window.
// Templates (nm), written by tools/gen_secstr_templates.py:
//   alpha helix: Engh & Huber (1991) Acta Cryst. A47:392 bond lengths/angles and
//     Pauling & Corey (1951) backbone dihedrals;
//   beta sheets: averages of real hydrogen-bonded strand pairs from crystal
//     structures. Untwisted strands placed side by side (used previously) have the
//     wrong pairing and score real sheets close to 0.
//
// Subtype 0 = alpha helix:  N*5 backbone atoms, numWindows = N/5−5, stride = 5
// Subtype 1 = antibeta:     30*W backbone atoms (strand pairs), stride = 30
// Subtype 2 = parabeta:     30*W backbone atoms (strand pairs), stride = 30
//   Parabeta has two reference structures; the smaller deviation is used per window.
//
// Metric (PLUMED's default TYPE=DRMSD): for each window the distance RMSD
//   r = sqrt( (1/P) Σ_{a<b} (d_ab − d_ab^ref)² )
// over the P atom pairs whose template distance exceeds 0.17 nm (i.e. all pairs
// that are not covalently bonded), with minimum-image distances when the force
// is periodic. It depends only on interatomic distances, so the CV is invariant
// under rotation and translation of the molecule. (A Cartesian RMSD without
// rotational fit, as used previously, goes to zero for an ideal helix that is
// merely tilted by ~20° relative to the template.)
//   CV = Σ_windows s(r/r0),  s(x) = (1 − x^n)/(1 − x^m)   (default n=8, m=12, r0=0.08 nm)
// evaluated with gluedRationalSwitch, which is smooth through x = 1.
//
// One thread per window (the pair loop is 435 pairs); cvSecondaryStructureSum
// then adds the window values of each CV.
// Jacobian: 30 entries per window at firstJacEntry + window*30 + k.
// ---------------------------------------------------------------------------
extern const string kSecondaryStructureKernelSrc = kGeometryFunctions + R"(
KERNEL void cvSecondaryStructure(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT ssAtoms,
 GLOBAL const int* RESTRICT atomOffsets,
 GLOBAL const int* RESTRICT windowOffsets,
 GLOBAL const float* RESTRICT ssParams,     // [subtype, r0, n, m] per CV
 GLOBAL const int* RESTRICT windowCV,       // CV (local index) owning each window
 int numWindows,
 int firstCVIndex,
 int firstJacEntry,
 GLOBAL double* RESTRICT windowVals,
 GLOBAL int* RESTRICT jacobianAtomIdx,
 GLOBAL float* RESTRICT jacobianGradsX,
 GLOBAL float* RESTRICT jacobianGradsY,
 GLOBAL float* RESTRICT jacobianGradsZ,
 GLOBAL int* RESTRICT jacobianCvIdx,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int periodic
) {
 for (int gw = GLOBAL_ID; gw < numWindows; gw += GLOBAL_SIZE) {
 int cvI = windowCV[gw];
 int subtype = (int)(ssParams[4*cvI] + 0.5f);
 real r0 = (real)ssParams[4*cvI + 1];
 real rn = (real)ssParams[4*cvI + 2];
 real rm = (real)ssParams[4*cvI + 3];

 // Load template 1 (pre-centered, nm)
 float tx1[30], ty1[30], tz1[30];
 if (subtype == 0) {
  // Alpha helix — Engh & Huber (1991) Acta Cryst. A47:392 geometry,
  // Pauling & Corey (1951) phi=-57 deg, psi=-47 deg.
  // Generated by tools/gen_secstr_templates.py via NERF algorithm (Parsons 2005).
  tx1[ 0]=-0.296458f; ty1[ 0]=-0.401214f; tz1[ 0]=-0.210973f;
  tx1[ 1]=-0.150658f; ty1[ 1]=-0.401214f; tz1[ 1]=-0.210973f;
  tx1[ 2]=-0.097391f; ty1[ 2]=-0.472448f; tz1[ 2]=-0.334354f;
  tx1[ 3]=-0.095510f; ty1[ 3]=-0.259035f; tz1[ 3]=-0.210973f;
  tx1[ 4]=-0.005629f; ty1[ 4]=-0.226399f; tz1[ 4]=-0.133767f;
  tx1[ 5]=-0.150113f; ty1[ 5]=-0.174920f; tz1[ 5]=-0.298184f;
  tx1[ 6]=-0.106516f; ty1[ 6]=-0.036167f; tz1[ 6]=-0.308404f;
  tx1[ 7]=-0.190650f; ty1[ 7]=0.038711f; tz1[ 7]=-0.410625f;
  tx1[ 8]=-0.119637f; ty1[ 8]=0.035762f; tz1[ 8]=-0.174574f;
  tx1[ 9]=-0.027661f; ty1[ 9]=0.104531f; tz1[ 9]=-0.130809f;
  tx1[10]=-0.234697f; ty1[10]=0.019284f; tz1[10]=-0.110137f;
  tx1[11]=-0.260076f; ty1[11]=0.082562f; tz1[11]=0.018741f;
  tx1[12]=-0.396021f; ty1[12]=0.040845f; tz1[12]=0.072713f;
  tx1[13]=-0.154352f; ty1[13]=0.043111f; tz1[13]=0.121319f;
  tx1[14]=-0.100415f; ty1[14]=0.128013f; tz1[14]=0.191937f;
  tx1[15]=-0.125318f; ty1[15]=-0.086361f; tz1[15]=0.128833f;
  tx1[16]=-0.026069f; ty1[16]=-0.137298f; tz1[16]=0.222709f;
  tx1[17]=-0.007769f; ty1[17]=-0.287221f; tz1[17]=0.204741f;
  tx1[18]=0.109286f; ty1[18]=-0.070287f; tz1[18]=0.201617f;
  tx1[19]=0.173494f; ty1[19]=-0.026764f; tz1[19]=0.296946f;
  tx1[20]=0.151930f; ty1[20]=-0.062432f; tz1[20]=0.075990f;
  tx1[21]=0.279636f; ty1[21]=-0.000760f; tz1[21]=0.042147f;
  tx1[22]=0.299600f; ty1[22]=0.001091f; tz1[22]=-0.108625f;
  tx1[23]=0.286513f; ty1[23]=0.143018f; tz1[23]=0.092514f;
  tx1[24]=0.385421f; ty1[24]=0.183861f; tz1[24]=0.152957f;
  tx1[25]=0.180638f; ty1[25]=0.219221f; tz1[25]=0.067096f;
  tx1[26]=0.174465f; ty1[26]=0.358497f; tz1[26]=0.109778f;
  tx1[27]=0.039642f; ty1[27]=0.419209f; tz1[27]=0.074122f;
  tx1[28]=0.193480f; ty1[28]=0.370855f; tz1[28]=0.260583f;
  tx1[29]=0.270836f; ty1[29]=0.453949f; tz1[29]=0.307657f;
 } else if (subtype == 1) {
  // Antiparallel beta sheet — average of 124 strand pairs from high-resolution
  // crystal structures (tools/gen_secstr_templates.py). Residue i of strand 1 pairs
  // with residue j+2 of strand 2 and i+2 with j, each through two hydrogen bonds.
  tx1[ 0]=0.363104f; ty1[ 0]=0.292565f; tz1[ 0]=0.048981f;
  tx1[ 1]=0.236364f; ty1[ 1]=0.339041f; tz1[ 1]=0.003426f;
  tx1[ 2]=0.237862f; ty1[ 2]=0.357644f; tz1[ 2]=-0.142702f;
  tx1[ 3]=0.129654f; ty1[ 3]=0.239572f; tz1[ 3]=0.041099f;
  tx1[ 4]=0.152648f; ty1[ 4]=0.121807f; tz1[ 4]=0.033510f;
  tx1[ 5]=0.015209f; ty1[ 5]=0.287120f; tz1[ 5]=0.080813f;
  tx1[ 6]=-0.096645f; ty1[ 6]=0.201701f; tz1[ 6]=0.115011f;
  tx1[ 7]=-0.138624f; ty1[ 7]=0.224016f; tz1[ 7]=0.256754f;
  tx1[ 8]=-0.211228f; ty1[ 8]=0.233140f; tz1[ 8]=0.023492f;
  tx1[ 9]=-0.239836f; ty1[ 9]=0.348653f; tz1[ 9]=-0.001586f;
  tx1[10]=-0.274337f; ty1[10]=0.131302f; tz1[10]=-0.025869f;
  tx1[11]=-0.388266f; ty1[11]=0.147192f; tz1[11]=-0.110661f;
  tx1[12]=-0.359532f; ty1[12]=0.103566f; tz1[12]=-0.247341f;
  tx1[13]=-0.500147f; ty1[13]=0.066216f; tz1[13]=-0.057709f;
  tx1[14]=-0.484364f; ty1[14]=-0.044339f; tz1[14]=-0.017218f;
  tx1[15]=-0.363104f; ty1[15]=-0.292565f; tz1[15]=0.048981f;
  tx1[16]=-0.236364f; ty1[16]=-0.339041f; tz1[16]=0.003426f;
  tx1[17]=-0.237862f; ty1[17]=-0.357644f; tz1[17]=-0.142702f;
  tx1[18]=-0.129654f; ty1[18]=-0.239572f; tz1[18]=0.041099f;
  tx1[19]=-0.152648f; ty1[19]=-0.121807f; tz1[19]=0.033510f;
  tx1[20]=-0.015209f; ty1[20]=-0.287120f; tz1[20]=0.080813f;
  tx1[21]=0.096645f; ty1[21]=-0.201701f; tz1[21]=0.115011f;
  tx1[22]=0.138624f; ty1[22]=-0.224016f; tz1[22]=0.256754f;
  tx1[23]=0.211228f; ty1[23]=-0.233140f; tz1[23]=0.023492f;
  tx1[24]=0.239836f; ty1[24]=-0.348653f; tz1[24]=-0.001586f;
  tx1[25]=0.274337f; ty1[25]=-0.131302f; tz1[25]=-0.025869f;
  tx1[26]=0.388266f; ty1[26]=-0.147192f; tz1[26]=-0.110661f;
  tx1[27]=0.359532f; ty1[27]=-0.103566f; tz1[27]=-0.247341f;
  tx1[28]=0.500147f; ty1[28]=-0.066216f; tz1[28]=-0.057709f;
  tx1[29]=0.484364f; ty1[29]=0.044339f; tz1[29]=-0.017218f;
 } else {
  // Parallel beta sheet, reference 1 — average of 213 strand pairs from
  // high-resolution crystal structures (tools/gen_secstr_templates.py). The middle
  // residue of strand 2 is hydrogen-bonded to the first and last residue of strand 1.
  tx1[ 0]=-0.501506f; ty1[ 0]=-0.097349f; tz1[ 0]=0.045084f;
  tx1[ 1]=-0.422213f; ty1[ 1]=-0.165957f; tz1[ 1]=-0.008309f;
  tx1[ 2]=-0.444312f; ty1[ 2]=-0.150187f; tz1[ 2]=-0.128116f;
  tx1[ 3]=-0.281761f; ty1[ 3]=-0.139631f; tz1[ 3]=0.034565f;
  tx1[ 4]=-0.239373f; ty1[ 4]=-0.027735f; tz1[ 4]=0.033551f;
  tx1[ 5]=-0.212284f; ty1[ 5]=-0.241762f; tz1[ 5]=0.073670f;
  tx1[ 6]=-0.076176f; ty1[ 6]=-0.230476f; tz1[ 6]=0.115890f;
  tx1[ 7]=-0.059791f; ty1[ 7]=-0.286754f; tz1[ 7]=0.252760f;
  tx1[ 8]=0.009560f; ty1[ 8]=-0.306224f; tz1[ 8]=0.020091f;
  tx1[ 9]=-0.015380f; ty1[ 9]=-0.420776f; tz1[ 9]=-0.005427f;
  tx1[10]=0.108381f; ty1[10]=-0.241529f; tz1[10]=-0.033044f;
  tx1[11]=0.198818f; ty1[11]=-0.302530f; tz1[11]=-0.124927f;
  tx1[12]=0.203345f; ty1[12]=-0.237614f; tz1[12]=-0.240294f;
  tx1[13]=0.326067f; ty1[13]=-0.307815f; tz1[13]=-0.079282f;
  tx1[14]=0.375244f; ty1[14]=-0.229235f; tz1[14]=-0.044695f;
  tx1[15]=-0.368716f; ty1[15]=0.356280f; tz1[15]=-0.066465f;
  tx1[16]=-0.274840f; ty1[16]=0.276040f; tz1[16]=-0.094675f;
  tx1[17]=-0.256626f; ty1[17]=0.278308f; tz1[17]=-0.225088f;
  tx1[18]=-0.149126f; ty1[18]=0.311462f; tz1[18]=-0.019899f;
  tx1[19]=-0.107987f; ty1[19]=0.424334f; tz1[19]=-0.018813f;
  tx1[20]=-0.091098f; ty1[20]=0.215752f; tz1[20]=0.043134f;
  tx1[21]=0.031074f; ty1[21]=0.235750f; tz1[21]=0.116973f;
  tx1[22]=0.012499f; ty1[22]=0.198381f; tz1[22]=0.260541f;
  tx1[23]=0.138903f; ty1[23]=0.151023f; tz1[23]=0.055824f;
  tx1[24]=0.120053f; ty1[24]=0.033947f; tz1[24]=0.033897f;
  tx1[25]=0.249252f; ty1[25]=0.211131f; tz1[25]=0.026919f;
  tx1[26]=0.360125f; ty1[26]=0.141286f; tz1[26]=-0.030752f;
  tx1[27]=0.403018f; ty1[27]=0.198168f; tz1[27]=-0.141806f;
  tx1[28]=0.463130f; ty1[28]=0.136154f; tz1[28]=0.051908f;
  tx1[29]=0.501720f; ty1[29]=0.217557f; tz1[29]=0.096783f;
 }

 // Parallel beta sheet, reference 2 — reference 1 with the two strands exchanged.
 float tx2[30], ty2[30], tz2[30];
 if (subtype == 2) {
  tx2[ 0]=-0.368716f; ty2[ 0]=0.356280f; tz2[ 0]=-0.066465f;
  tx2[ 1]=-0.274840f; ty2[ 1]=0.276040f; tz2[ 1]=-0.094675f;
  tx2[ 2]=-0.256626f; ty2[ 2]=0.278308f; tz2[ 2]=-0.225088f;
  tx2[ 3]=-0.149126f; ty2[ 3]=0.311462f; tz2[ 3]=-0.019899f;
  tx2[ 4]=-0.107987f; ty2[ 4]=0.424334f; tz2[ 4]=-0.018813f;
  tx2[ 5]=-0.091098f; ty2[ 5]=0.215752f; tz2[ 5]=0.043134f;
  tx2[ 6]=0.031074f; ty2[ 6]=0.235750f; tz2[ 6]=0.116973f;
  tx2[ 7]=0.012499f; ty2[ 7]=0.198381f; tz2[ 7]=0.260541f;
  tx2[ 8]=0.138903f; ty2[ 8]=0.151023f; tz2[ 8]=0.055824f;
  tx2[ 9]=0.120053f; ty2[ 9]=0.033947f; tz2[ 9]=0.033897f;
  tx2[10]=0.249252f; ty2[10]=0.211131f; tz2[10]=0.026919f;
  tx2[11]=0.360125f; ty2[11]=0.141286f; tz2[11]=-0.030752f;
  tx2[12]=0.403018f; ty2[12]=0.198168f; tz2[12]=-0.141806f;
  tx2[13]=0.463130f; ty2[13]=0.136154f; tz2[13]=0.051908f;
  tx2[14]=0.501720f; ty2[14]=0.217557f; tz2[14]=0.096783f;
  tx2[15]=-0.501506f; ty2[15]=-0.097349f; tz2[15]=0.045084f;
  tx2[16]=-0.422213f; ty2[16]=-0.165957f; tz2[16]=-0.008309f;
  tx2[17]=-0.444312f; ty2[17]=-0.150187f; tz2[17]=-0.128116f;
  tx2[18]=-0.281761f; ty2[18]=-0.139631f; tz2[18]=0.034565f;
  tx2[19]=-0.239373f; ty2[19]=-0.027735f; tz2[19]=0.033551f;
  tx2[20]=-0.212284f; ty2[20]=-0.241762f; tz2[20]=0.073670f;
  tx2[21]=-0.076176f; ty2[21]=-0.230476f; tz2[21]=0.115890f;
  tx2[22]=-0.059791f; ty2[22]=-0.286754f; tz2[22]=0.252760f;
  tx2[23]=0.009560f; ty2[23]=-0.306224f; tz2[23]=0.020091f;
  tx2[24]=-0.015380f; ty2[24]=-0.420776f; tz2[24]=-0.005427f;
  tx2[25]=0.108381f; ty2[25]=-0.241529f; tz2[25]=-0.033044f;
  tx2[26]=0.198818f; ty2[26]=-0.302530f; tz2[26]=-0.124927f;
  tx2[27]=0.203345f; ty2[27]=-0.237614f; tz2[27]=-0.240294f;
  tx2[28]=0.326067f; ty2[28]=-0.307815f; tz2[28]=-0.079282f;
  tx2[29]=0.375244f; ty2[29]=-0.229235f; tz2[29]=-0.044695f;
 }

 // Alpha: stride 5 atoms (one residue); beta: stride 30 (one strand pair).
 int stride = (subtype == 0) ? 5 : 30;
 int w = gw - windowOffsets[cvI];
 int wStart = atomOffsets[cvI] + w * stride;
 int cvIdx = firstCVIndex + cvI;

 real px[30], py[30], pz[30];
 for (int k = 0; k < 30; k++) {
  real4 p = posq[ssAtoms[wStart + k]];
  px[k] = p.x; py[k] = p.y; pz[k] = p.z;
 }

 // Distance RMSD against template 1 (and template 2 for parallel beta), with the
 // unnormalised gradient  g_k = Σ_pairs (d − d_ref) · ∂d/∂r_k  accumulated alongside.
 const real BOND2 = (real)(0.17*0.17);   // pairs closer than 0.17 nm in the template are bonded
 real acc1 = (real)0, acc2 = (real)0;
 int np1 = 0, np2 = 0;
 real g1x[30], g1y[30], g1z[30], g2x[30], g2y[30], g2z[30];
 for (int k = 0; k < 30; k++) {
  g1x[k] = g1y[k] = g1z[k] = (real)0;
  g2x[k] = g2y[k] = g2z[k] = (real)0;
 }
 for (int a = 0; a < 29; a++) {
  for (int b = a + 1; b < 30; b++) {
   real ux = (real)(tx1[b] - tx1[a]), uy = (real)(ty1[b] - ty1[a]), uz = (real)(tz1[b] - tz1[a]);
   real ref1sq = ux*ux + uy*uy + uz*uz;
   bool use1 = (ref1sq > BOND2);
   real ref2sq = (real)0;
   bool use2 = false;
   if (subtype == 2) {
    real vx = (real)(tx2[b] - tx2[a]), vy = (real)(ty2[b] - ty2[a]), vz = (real)(tz2[b] - tz2[a]);
    ref2sq = vx*vx + vy*vy + vz*vz;
    use2 = (ref2sq > BOND2);
   }
   if (!use1 && !use2) continue;
   real3 dr = make_real3(px[b] - px[a], py[b] - py[a], pz[b] - pz[a]);
   if (periodic) dr = deltaPBC(dr, invBoxSize, boxVecX, boxVecY, boxVecZ);
   real d = sqrt(dr.x*dr.x + dr.y*dr.y + dr.z*dr.z);
   real invD = (d > (real)1e-12) ? ((real)1 / d) : (real)0;
   if (use1) {
    real diff = d - sqrt(ref1sq);
    acc1 += diff*diff; np1++;
    real c = diff * invD;
    g1x[b] += c*dr.x; g1y[b] += c*dr.y; g1z[b] += c*dr.z;
    g1x[a] -= c*dr.x; g1y[a] -= c*dr.y; g1z[a] -= c*dr.z;
   }
   if (use2) {
    real diff = d - sqrt(ref2sq);
    acc2 += diff*diff; np2++;
    real c = diff * invD;
    g2x[b] += c*dr.x; g2y[b] += c*dr.y; g2z[b] += c*dr.z;
    g2x[a] -= c*dr.x; g2y[a] -= c*dr.y; g2z[a] -= c*dr.z;
   }
  }
 }
 real r = sqrt(acc1 / (real)np1);
 int np = np1;
 int useT2 = 0;
 if (subtype == 2) {
  real r2 = sqrt(acc2 / (real)np2);
  if (r2 < r) { r = r2; np = np2; useT2 = 1; }
 }

 // s(r/r0) and ds/dr_k = (ds/dx)/r0 · g_k/(P·r); the factor vanishes with r.
 real sw, dsdx;
 gluedRationalSwitch(r / r0, rn, rm, &sw, &dsdx);
 real fac = (r > (real)1e-12) ? dsdx / (r0 * (real)np * r) : (real)0;
 windowVals[gw] = (double)sw;

 int jacBase = firstJacEntry + gw * 30;
 for (int k = 0; k < 30; k++) {
  jacobianAtomIdx[jacBase + k] = ssAtoms[wStart + k];
  jacobianGradsX [jacBase + k] = (float)(fac * (useT2 ? g2x[k] : g1x[k]));
  jacobianGradsY [jacBase + k] = (float)(fac * (useT2 ? g2y[k] : g1y[k]));
  jacobianGradsZ [jacBase + k] = (float)(fac * (useT2 ? g2z[k] : g1z[k]));
  jacobianCvIdx  [jacBase + k] = cvIdx;
 }
 }
}

// CV value = sum of the window values (one thread per secondary-structure CV).
KERNEL void cvSecondaryStructureSum(
 GLOBAL const double* RESTRICT windowVals,
 GLOBAL const int* RESTRICT windowOffsets,
 int numSsCVs,
 int firstCVIndex,
 GLOBAL double* RESTRICT cvValues,
 int spare
) {
 for (int cvI = GLOBAL_ID; cvI < numSsCVs; cvI += GLOBAL_SIZE) {
 double total = 0.0;
 for (int gw = windowOffsets[cvI]; gw < windowOffsets[cvI + 1]; gw++)
  total += windowVals[gw];
 cvValues[firstCVIndex + cvI] = total;
 }
}
)";

// ---------------------------------------------------------------------------
// Unwrapped positions for the atoms referenced by CVs.
//
// OpenMM stores positions wrapped molecule-by-molecule into the periodic box
// and keeps the applied shift as integer cell offsets; the unwrapped coordinate
// is  r = posq - ox·a - oy·b - oz·c  (the convention of Context.getState()).
// One thread per referenced atom writes r into unwrapped[atomIdx] (same layout
// as posq, so the CV kernels can read either array).
// ---------------------------------------------------------------------------
extern const string kUnwrapKernelSrc = R"(
KERNEL void gluedUnwrapPositions(
 GLOBAL const real4* RESTRICT posq,
 GLOBAL const int* RESTRICT atomIdx,
 GLOBAL const int* RESTRICT cellOffsets,
 GLOBAL real4* RESTRICT unwrapped,
 int numEntries,
 real4 boxSize,
 real4 invBoxSize,
 real4 boxVecX,
 real4 boxVecY,
 real4 boxVecZ,
 int spare
) {
 for (int k = GLOBAL_ID; k < numEntries; k += GLOBAL_SIZE) {
 int a = atomIdx[k];
 real4 p = posq[a];
 real ox = (real)cellOffsets[4*k], oy = (real)cellOffsets[4*k+1], oz = (real)cellOffsets[4*k+2];
 p.x -= ox*boxVecX.x + oy*boxVecY.x + oz*boxVecZ.x;
 p.y -= ox*boxVecX.y + oy*boxVecY.y + oz*boxVecZ.y;
 p.z -= ox*boxVecX.z + oy*boxVecY.z + oz*boxVecZ.z;
 unwrapped[a] = p;
 }
}
)";

extern const string kScatterKernelSrc = kAtomicAddShim + R"(
KERNEL void chainRuleScatter(
 GLOBAL const double* RESTRICT cvBiasGradients,
 GLOBAL const int* RESTRICT jacobianAtomIdx,
 GLOBAL const float* RESTRICT jacobianGradsX,
 GLOBAL const float* RESTRICT jacobianGradsY,
 GLOBAL const float* RESTRICT jacobianGradsZ,
 GLOBAL const int* RESTRICT jacobianCvIdx,
 GLOBAL mm_ulong* RESTRICT forceBuffer,
 int paddedNumAtoms,
 int numEntries
) {
 for (int j = GLOBAL_ID; j < numEntries; j += GLOBAL_SIZE) {
 int gpuAtom = jacobianAtomIdx[j];
 int cvIdx = jacobianCvIdx[j];
 double dUdCV = cvBiasGradients[cvIdx];

 mm_long fx = (mm_long)(-(dUdCV * (double)jacobianGradsX[j]) * 0x100000000LL);
 mm_long fy = (mm_long)(-(dUdCV * (double)jacobianGradsY[j]) * 0x100000000LL);
 mm_long fz = (mm_long)(-(dUdCV * (double)jacobianGradsZ[j]) * 0x100000000LL);

 atomicAdd(&forceBuffer[gpuAtom], (mm_ulong)fx);
 atomicAdd(&forceBuffer[gpuAtom + paddedNumAtoms], (mm_ulong)fy);
 atomicAdd(&forceBuffer[gpuAtom + 2*paddedNumAtoms], (mm_ulong)fz);
 }
}
)";

// ---------------------------------------------------------------------------
// CV_ENERGY device-to-device kernels (OPES multithermal).
//
// energyCopyState copies positions from the outer context straight into the linked
// inner context's posq (mixed-precision correction too), using the reorder maps so
// each atom lands in the inner GPU slot for that user atom — the inner charge (.w) is
// preserved. energyCopyForces reads the inner context's fixed-point long force buffer
// after its on-GPU calcForcesAndEnergy and writes dU/dx = -F into the energy CV's
// Jacobian grads. The grads entry baseEntry+u is user atom u (its jacobianAtomIdx =
// userToGpu[u] is set in rebuildGpuAtomIndices); inner GPU slot i maps to user atom
// innerAtomOrder[i]. real4/mixed4/mm_long and USE_MIXED_PRECISION are auto-defined by
// compileProgram. Mirrors OpenMM's customCVForce.cc copyState/copyForces.
// ---------------------------------------------------------------------------
extern const string kEnergyCopyKernelSrc = R"(
KERNEL void energyCopyState(GLOBAL real4* RESTRICT posq, GLOBAL real4* RESTRICT innerPosq,
#ifdef USE_MIXED_PRECISION
        GLOBAL real4* RESTRICT posqCorrection, GLOBAL real4* RESTRICT innerPosqCorrection,
#endif
        GLOBAL const int* RESTRICT atomOrder, GLOBAL const int* RESTRICT innerInvAtomOrder,
        int numAtoms) {
    for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
        int index = innerInvAtomOrder[atomOrder[i]];
        real4 p = posq[i];
        p.w = innerPosq[index].w;        // keep the inner context's charge
        innerPosq[index] = p;
#ifdef USE_MIXED_PRECISION
        innerPosqCorrection[index] = posqCorrection[i];
#endif
    }
}

KERNEL void energyCopyForces(GLOBAL const mm_long* RESTRICT innerForces,
        GLOBAL const int* RESTRICT innerAtomOrder,
        GLOBAL float* RESTRICT jacGradsX, GLOBAL float* RESTRICT jacGradsY,
        GLOBAL float* RESTRICT jacGradsZ,
        int numAtoms, int innerPaddedNumAtoms, int baseEntry) {
    const double invFixed = 1.0 / (double) 0x100000000LL;   // undo fixed-point 2^32
    for (int i = GLOBAL_ID; i < numAtoms; i += GLOBAL_SIZE) {
        int u = innerAtomOrder[i];
        int e = baseEntry + u;
        jacGradsX[e] = (float)(-(double) innerForces[i]                          * invFixed);
        jacGradsY[e] = (float)(-(double) innerForces[i +   innerPaddedNumAtoms]  * invFixed);
        jacGradsZ[e] = (float)(-(double) innerForces[i + 2*innerPaddedNumAtoms]  * invFixed);
    }
}
)";

// ---------------------------------------------------------------------------
// Helpers for bias kernels.
//
// finiteValue: false for NaN and infinities. A CV that is not finite (coordinates blown up)
// must neither index a grid nor enter a running average; the energy is reported as NaN
// instead, which OpenMM and its reporters turn into an error.
//
// cvDifference: differences of periodic CVs.
// Torsion angles and puckering phases live on a circle of length 2*pi, so the distance
// between a value and a reference is the shortest way around. cvPeriodic holds one flag
// per CV value (filled in setupBiases from the CV types). Every bias that depends on a
// difference between CV values uses cvDifference; without it, a wall or a restraint
// would change its force abruptly when the angle passes the +/-pi seam.
// ---------------------------------------------------------------------------
extern const string kCVHelperSrc = R"(
DEVICE inline bool finiteValue(double x) {
 return fabs(x) <= 1e300;
}

DEVICE inline double notANumber() {
 return sqrt(-1.0);
}

DEVICE inline double cvDifference(double delta, int periodic) {
 const double TWO_PI = 6.283185307179586477;
 return periodic ? delta - TWO_PI * floor(delta / TWO_PI + 0.5) : delta;
}
)";

// ---------------------------------------------------------------------------
// Harmonic restraint bias kernel (single thread).
//
// V = Σ_d k_d/2 * (s_d − s0_d)²
// dV/ds_d = k_d * (s_d − s0_d) accumulated into cvBiasGradients.
//
// params layout: [k_0, s0_0, k_1, s0_1, ...] (2 doubles per CV)
// The difference is taken around the circle for periodic CV types, and for every CV of
// the bias when the bias was created with its periodic flag.
// ---------------------------------------------------------------------------
extern const string kHarmonicKernelSrc = kCVHelperSrc + R"(
KERNEL void harmonicEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT params,
 int numCVsBias,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 int periodic,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 double V = 0.0;
 for (int d = 0; d < numCVsBias; d++) {
 double s = cvValues[cvIdxList[d]];
 double k = params[2*d];
 double s0 = params[2*d + 1];
 double ds = cvDifference(s - s0, periodic || cvPeriodic[cvIdxList[d]]);
 V += 0.5 * k * ds * ds;
 cvBiasGradients[cvIdxList[d]] += k * ds;
 }
 biasEnergies[biasIdx] = V;
}
)";

// ---------------------------------------------------------------------------
// Linear coupling bias kernel (single thread).
//
// V = sum_d k_d * cv_d
// dV/dcv_d = k_d (accumulated into cvBiasGradients)
// params layout: [k_0, k_1, ...] (1 double per CV dim)
// The bias is linear in the CV value itself, also for a torsion angle, where the energy
// jumps by 2*pi*k at the seam. Bias sin/cos of the angle (expression CV) instead.
// ---------------------------------------------------------------------------
extern const string kLinearKernelSrc = R"(
KERNEL void linearEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT params, // [k_0, k_1, ...]
 int numCVsBias,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx
) {
 if (GLOBAL_ID != 0) return;
 double V = 0.0;
 for (int d = 0; d < numCVsBias; d++) {
 double s = cvValues[cvIdxList[d]];
 double k = params[d];
 V += k * s;
 cvBiasGradients[cvIdxList[d]] += k;
 }
 biasEnergies[biasIdx] = V;
}
)";

// ---------------------------------------------------------------------------
// One-sided polynomial wall bias kernel (single thread).
//
// wallType=0 UPPER: delta = s - at; activates when delta > 0
// wallType=1 LOWER: delta = at - s; activates when delta > 0
// V = kappa * delta^n * exp(eps * delta)
// dV/ds = kappa * delta^(n-1) * (n + eps*delta) * exp(eps*delta) * sign
// where sign = +1 for upper, -1 for lower
//
// params layout per dim: [at, kappa, eps, n] (4 doubles)
//
// On a periodic CV, delta is the difference around the circle: an upper wall acts on the
// half circle (at, at+pi) and leaves (at-pi, at) free, whatever branch the angle is on.
// ---------------------------------------------------------------------------
extern const string kWallKernelSrc = kCVHelperSrc + R"(
KERNEL void wallEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT params, // [at,kappa,eps,n] per dim
 int numCVsBias,
 int wallType,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 double V = 0.0;
 for (int d = 0; d < numCVsBias; d++) {
 double s = cvValues[cvIdxList[d]];
 double at = params[4*d];
 double kappa = params[4*d + 1];
 double eps = params[4*d + 2];
 double n = params[4*d + 3];

 double delta = cvDifference((wallType == 0) ? (s - at) : (at - s), cvPeriodic[cvIdxList[d]]);
 if (delta <= 0.0) continue;

 // n is typically integer; handle common cases fast to avoid pow()
 double dPow, powered;
 if (n == 1.0) { powered = delta; dPow = 1.0; }
 else if (n == 2.0) { powered = delta*delta; dPow = 2.0*delta; }
 else { powered = pow(delta, n); dPow = n * pow(delta, n - 1.0); }

 double expFac = exp(eps * delta);
 V += kappa * powered * expFac;

 double dV = kappa * (dPow + eps * powered) * expFac;
 double sign = (wallType == 0) ? 1.0 : -1.0;
 cvBiasGradients[cvIdxList[d]] += sign * dV;
 }
 biasEnergies[biasIdx] = V;
}
)";

// ---------------------------------------------------------------------------
// OPES bias evaluation kernel (single thread).
// Algorithm: Invernizzi & Parrinello (2020) J. Phys. Chem. Lett. 11:2731.
//
//   evaluateKernel(s,k) = h_k * (G_unnorm(s|c_k) - ε)   if norm2 < cutoff2, else 0
//   prob_unnorm = Σ_k evaluateKernel(s,k)
//   Zed = sum_uprob / KDNorm / nker
//   p/Zed = prob_unnorm * nker / sum_uprob
//   V(s) = kT·invGF·log(p/Zed + ε)
//
//   cutoff2  = 2·γ/invGF  = 2·γ²/(γ-1)
//   ε        = exp(-1/(invGF·(1-invGF))) = exp(-γ/invGF) = exp(-γ²/(γ-1))
//   invGF    = (γ-1)/γ  = bias_prefactor
//   sum_uprob = Σ_{j,k} h_k*(G_jk - ε)   (maintained by gatherDepositKernel)
// ---------------------------------------------------------------------------
extern const string kOPESKernelSrc = kAtomicAddShim + kCVHelperSrc + R"(
#define MAX_OPES_CVS 16
DEVICE double opesDelta(double delta, int d) {
 return cvDifference(delta, (OPES_PERIODIC_MASK >> d) & 1);
}
// ---------------------------------------------------------------------------
// opesEvalBias — OPES bias potential (Invernizzi & Parrinello 2020)
// ---------------------------------------------------------------------------
KERNEL void opesEvalBias(
 GLOBAL const double* RESTRICT cvValues,         // 0
 GLOBAL const int* RESTRICT cvIdxList,           // 1
 GLOBAL const double* RESTRICT centers,          // 2  (double: bias-storage precision, M-OPESfloat)
 GLOBAL const double* RESTRICT sigmas,           // 3
 GLOBAL const double* RESTRICT logWeights,       // 4
 GLOBAL const int* RESTRICT numKernelsGPU,       // 5
 int numCVsBias,                                 // 6
 double invGammaFactor,                          // 7
 double kT,                                      // 8
 GLOBAL const double* RESTRICT sumUprobGPU,      // 9: Σ_{j,k} h_k*(G_jk-ε) (direct value)
 GLOBAL const double* RESTRICT sumWeightsGPU,    // 10: Σ h_k (KDNorm) — unused in formula but kept for API compat
 double cutoff2,                                 // 11: variant-dependent (2γ²/(γ-1) for METAD, 2γ for EXPLORE/uniform)
 double eps,                                     // 12: variant-dependent ε
 double barrier_kJ,                              // 13: γ·kT (zero-kernel branch)
 GLOBAL double* RESTRICT cvBiasGradients,        // 14
 GLOBAL double* RESTRICT biasEnergies,           // 15
 int biasIdx                                     // 16
) {
 if (GLOBAL_ID != 0) return;

 int numKernels = numKernelsGPU[0];
 if (numKernels == 0) {
  biasEnergies[biasIdx] = -barrier_kJ;
  return;
 }

 double sVals[MAX_OPES_CVS];
 for (int d = 0; d < numCVsBias; d++) {
  sVals[d] = cvValues[cvIdxList[d]];
  if (!finiteValue(sVals[d])) {
   biasEnergies[biasIdx] = notANumber();
   return;
  }
 }

 // Cutoff-corrected KDE: each kernel contributes max(G_k - kfloor, 0) with
 // kfloor = exp(-cutoff2/2), so it goes smoothly to 0 at the cutoff and is never
 // negative. kfloor MUST match the deposit's eps_dep; the regularization ε used
 // in log(pz+ε) is a DIFFERENT, larger quantity. (Using ε as the kernel floor
 // made moderate-distance kernels contribute negatively -> prob_unnorm < 0 ->
 // log(negative) = NaN, which silently skipped the bias force.) Non-finite
 // kernels (e.g. a merge that drove sigma->0) are skipped so prob_unnorm stays
 // finite; the energy is floored if the argument is ever non-positive.
 double kfloor = exp(-0.5 * cutoff2);
 double prob_unnorm = 0.0;
 double dAccum[MAX_OPES_CVS];
 for (int d = 0; d < numCVsBias; d++) dAccum[d] = 0.0;

 for (int k = 0; k < numKernels; k++) {
  double norm2 = 0.0;
  double dc_d[MAX_OPES_CVS], sig_d[MAX_OPES_CVS];
  for (int d = 0; d < numCVsBias; d++) {
   dc_d[d] = opesDelta(sVals[d] - (double)centers[k*numCVsBias + d], d);
   sig_d[d] = (double)sigmas[k*numCVsBias + d];
   norm2 += dc_d[d]*dc_d[d] / (sig_d[d]*sig_d[d]);
  }
  if (!(norm2 < cutoff2)) continue;            // skips >=cutoff AND NaN/inf (sigma->0)
  double G_k  = exp(-0.5*norm2);
  double kern = G_k - kfloor;
  if (kern <= 0.0) continue;                   // kernel support ends at the cutoff floor
  double h_k  = exp((double)logWeights[k]);
  if (!(h_k > 0.0 && h_k < 1e308)) continue;   // skip non-finite / zero weights
  prob_unnorm += h_k * kern;
  for (int d = 0; d < numCVsBias; d++)
   dAccum[d] += h_k * G_k * (-dc_d[d] / (sig_d[d]*sig_d[d]));
 }

 // p/Zed = prob_unnorm * nker / sum_uprob  (prob_unnorm >= 0 now -> pz >= 0)
 double sum_uprob = sumUprobGPU[0];
 double pz = (sum_uprob > 0.0) ? prob_unnorm * (double)numKernels / sum_uprob : 0.0;
 if (!(pz >= 0.0)) pz = 0.0;                    // guard NaN / negative

 // Floor the log argument so the uniform variant (eps==0) cannot emit -inf when the CV
 // leaves every kernel cutoff (pz==0 -> Varg==0 -> log(0)). A finite floor yields a finite,
 // bounded "far from all kernels" bias instead of poisoning the energy with -inf/NaN.
 double Varg = pz + eps;
 double logArg = (Varg > (double)1e-30) ? Varg : (double)1e-30;
 biasEnergies[biasIdx] = invGammaFactor * kT * log(logArg);

 // dV/ds_d = invGF·kT · pz/(pz+ε) / prob_unnorm · dAccum[d]
 if (prob_unnorm > 0.0) {
  double dVfactor = invGammaFactor * kT * (pz / (pz + eps)) / prob_unnorm;
  for (int d = 0; d < numCVsBias; d++)
   cvBiasGradients[cvIdxList[d]] += dVfactor * dAccum[d];
 }
}

// Deposit one OPES kernel and update sum_uprob — fully GPU-resident.
// Algorithm: Invernizzi & Parrinello (2020) J. Phys. Chem. Lett. 11:2731.
//
//  - log_weight = V/kT (full bias / kT, NOT invGF*V/kT)
//  - neff = (1+sum_w)^2/(1+sum_w2)  — 1+ terms give neff≈1 for a single early sample
//  - Silverman: sigma_dep = sigma0*(neff*(D+2)/4)^{-1/(D+4)}
//  - Height correction: stored_height = exp(V/kT) * Π(sigma0/sigma_dep)
//  - sumWArr stores {sum_w, sum_w2} (LINEAR, initialized with sentinel exp(-gamma))
//  - sum_uprob = Σ_{j,k} h_k_stored*(G_jk - ε)  (recomputed after each deposit)
KERNEL void opesGatherDeposit(
 GLOBAL const double* RESTRICT cvValues,          // 0
 GLOBAL const int* RESTRICT cvIdxList,            // 1
 GLOBAL double* RESTRICT runningMean,             // 2
 GLOBAL double* RESTRICT runningM2,              // 3
 GLOBAL double* RESTRICT nSamples,               // 4  (counters are doubles: exact to 2^53)
 GLOBAL double* RESTRICT sigma0,           // 5
 double sigmaMin,                                // 6
 GLOBAL double* RESTRICT kCenters,              // 7  (double: bias-storage precision, M-OPESfloat)
 GLOBAL double* RESTRICT kSigmas,               // 8
 GLOBAL double* RESTRICT kLogWeights,           // 9
 GLOBAL double* RESTRICT logSumPairwiseGPU,     // 10: sum_uprob (direct, not log)
 GLOBAL int* RESTRICT numKernelsGPU,            // 11: committed kernel count (read by eval)
 int D,                                         // 12
 int variant,                                   // 13
 int adaptiveSigmaStride,                       // 14
 GLOBAL const double* RESTRICT biasEnergies,   // 15
 int biasEnergyIdx,                             // 16
 double invKT,                                  // 17: 1/kT — weight = exp(V/kT) (full bias)
 GLOBAL double* RESTRICT sumWeightsGPU,        // 18: Σ h_raw (KDNorm, uncorrected)
 double cutoff2,                                // 19: 2·γ/invGF = 2·γ²/(γ-1)
 GLOBAL double* RESTRICT sumWArr,              // 20: {sum_w, sum_w2} (LINEAR)
 GLOBAL double* RESTRICT stepCountArr,         // 21: deposit count, starting at 1
 GLOBAL int* RESTRICT numAllocatedGPU,         // 22: slot-claim counter; set to -1 when full
 int maxKernels,                                // 23: buffer capacity limit
 double gammaArg,                               // 24: γ (for adaptive-σ factor in EXPLORE/METAD)
 double barrier_kJ                              // 25: γ·kT (unused inside; kept for symmetry)
) {
 if (GLOBAL_ID != 0) return;
 if (adaptiveSigmaStride > 0 && nSamples[0] < adaptiveSigmaStride) return;

 // Compute new kernel center from current CV values.
 double c_new[MAX_OPES_CVS];
 for (int d = 0; d < D; d++) {
  c_new[d] = cvValues[cvIdxList[d]];
  if (!finiteValue(c_new[d])) return;
 }
 if (!finiteValue(biasEnergies[biasEnergyIdx])) return;

 int nBefore = numKernelsGPU[0];
 // METAD and EXPLORE both increment nSamples in non-adaptive mode; uniform doesn't.
 if (variant != 1 && adaptiveSigmaStride == 0) nSamples[0] += 1.0;
 double n = nSamples[0];

 // Variant-dependent kernel height.
 //   variant=0 (METAD):   h_raw = exp(V/kT)  — reweighted KDE of P(s).
 //   variant=1 (uniform): h_raw = exp(V/kT)  — same as METAD.
 //   variant=2 (EXPLORE): h_raw = 1.0       — plain unweighted KDE on biased samples.
 double V_kT = biasEnergies[biasEnergyIdx] * invKT;
 double lw_raw, h_raw;
 if (variant == 2) {
  lw_raw = 0.0;
  h_raw  = 1.0;
 } else {
  lw_raw = V_kT;
  h_raw  = exp(V_kT);
 }

 // Linear weight accumulators {sum_w, sum_w2}.
 // Initialized with sentinel {exp(-gamma), exp(-2*gamma)} before any deposits.
 double reweight = exp(V_kT);
 sumWArr[0] += reweight;
 sumWArr[1] += reweight * reweight;
 stepCountArr[0] += 1.0;

 // neff = (1+sum_w)^2/(1+sum_w2) — 1+ terms give neff≈1
 // for very small early weights (exp(-gamma)), keeping all early deposits equal.
 double sw  = sumWArr[0];
 double sw2 = sumWArr[1];
 double neff_deposit = (1.0 + sw) * (1.0 + sw) / (1.0 + sw2);

 // Size for Silverman rescaling: neff for METAD/uniform, counter for EXPLORE.
 double size_for_silv = (variant == 2) ? stepCountArr[0] : neff_deposit;

 // Compute new kernel sigma.
 // In adaptive mode sigma0 is a sentinel (<= 0) until this simulation has deposited its
 // first kernel. The deposit counter cannot serve as the test: walkers that share a bias
 // also share the counter, while the running variance belongs to each walker.
 bool firstAdaptive = adaptiveSigmaStride > 0 && !(sigma0[0] > 0.0);
 double sig_new[MAX_OPES_CVS];
 for (int d = 0; d < D; d++) {
  double sig;
  if (variant == 1) {
   // FIXED_SIGMA: no Silverman adaptation.
   sig = sigma0[d];
  } else {
   // Follows PLUMED OPESmetad::update. In adaptive mode the running variance
   // is measured during the unbiased warm-up; at the first deposit it is scaled
   // once by gamma to the broader well-tempered distribution and the baseline sigma0 used
   // by the height correction below is fixed from it. METAD then divides the
   // variance by gamma; EXPLORE (factor 1) does not.
   double sigmaFloor = max(sigmaMin, 1e-6);
   if (adaptiveSigmaStride > 0) {
    double factor = (variant == 2) ? 1.0 : gammaArg;
    if (firstAdaptive) {
     runningM2[d] *= gammaArg;
     sigma0[d] = max(sqrt(max(0.0, runningM2[d] / n / factor)), sigmaFloor);
    }
    sig = sqrt(max(0.0, runningM2[d] / n / factor));
   } else {
    sig = sigma0[d];
   }
   // Silverman's rule of thumb, applied to the (bounded) bandwidth.
   sig = max(sig, sigmaFloor);
   sig *= pow(size_for_silv * (D + 2) / 4.0, -1.0 / (D + 4.0));
   sig = max(sig, sigmaFloor);
  }
  sig_new[d] = sig;
 }

 // Height correction: stored_height = exp(V/kT) · Π(sigma0/sigma_dep).
 // Applies for Silverman path in variant 0 (METAD) and 2 (EXPLORE) when sigma0>0.
 // Skipped for adaptive (sigma0=0 sentinel) and for variant=1 (fixed-σ; no rescaling).
 double lw_new = lw_raw;
 if (variant != 1) {
  for (int d = 0; d < D; d++)
   lw_new += log(sigma0[d] / sig_new[d]);
 }
 double h_new = exp(lw_new);

 // Compression: find nearest existing kernel by Mahalanobis distance
 // using that existing kernel's sigma.
 const double compressionThresh2 = 1.0;
 int merge_k  = -1;
 double min_n2 = compressionThresh2;
 for (int kp = 0; kp < nBefore; kp++) {
  double n2 = 0.0;
  bool over = false;
  for (int d = 0; d < D; d++) {
   double dc = opesDelta(c_new[d] - (double)kCenters[kp*D+d], d);
   double s  = (double)kSigmas[kp*D+d];
   double x  = dc / s;
   n2 += x*x;
   if (n2 >= min_n2) { over = true; break; }
  }
  if (!over) { min_n2 = n2; merge_k = kp; }
 }

 int nAfter;
 if (merge_k >= 0) {
  // Merge: weighted Gaussian mixture merge (standard GMM statistics, Bishop 2006 §2.3).
  double lw_old = (double)kLogWeights[merge_k];
  double h_old  = exp(lw_old);
  double h_tot  = h_old + h_new;
  double lw_max = lw_old > lw_new ? lw_old : lw_new;
  double lw_mrg = lw_max + log1p(exp((lw_old < lw_new ? lw_old : lw_new) - lw_max));
  double f1 = h_old / h_tot, f2 = h_new / h_tot;
  for (int d = 0; d < D; d++) {
   double c1 = (double)kCenters[merge_k*D+d];
   double s1 = (double)kSigmas[merge_k*D+d];
   double c2 = c1 + opesDelta(c_new[d]-c1,d), s2 = sig_new[d];
   double cm = f1*c1 + f2*c2;
   double dcMerge = c2-c1;
   double ss = f1*s1*s1 + f2*s2*s2 + f1*f2*dcMerge*dcMerge;
   if (ss < 0.0) ss = 0.0;
   double sm = sqrt(ss);
   if (sm < sigmaMin) sm = sigmaMin;   // a degenerate merge can give ss->0; never store sigma=0
   kCenters[merge_k*D+d] = opesDelta(cm,d);
   kSigmas[merge_k*D+d]  = sm;
  }
  kLogWeights[merge_k] = lw_mrg;
  nAfter = nBefore;
 } else {
  // Append into the next free slot. numAllocatedGPU counts claimed slots and
  // numKernelsGPU the committed ones; without concurrent walkers they agree.
  int k = atomicAdd(numAllocatedGPU, 1);
  if (k < maxKernels) {
   // Write kernel data into the claimed slot.
   for (int d = 0; d < D; d++) {
    kCenters[k*D+d] = c_new[d];
    kSigmas[k*D+d]  = sig_new[d];
   }
   kLogWeights[k] = lw_new;
   // Commit: the eval kernel reads numKernelsGPU[0].
   atomicAdd(numKernelsGPU, 1);
   nAfter = nBefore + 1;
  } else {
   // Table full and no kernel close enough to merge into: undo this deposit's
   // accumulator updates and flag the host (which raises) by negating the
   // allocation counter.
   numAllocatedGPU[0] = -1;
   sumWArr[0] -= reweight;
   sumWArr[1] -= reweight * reweight;
   stepCountArr[0] -= 1.0;
   return;
  }
 }

 // KDNorm update: add uncorrected weight (Σ exp(bias_i/kT)).
 sumWeightsGPU[0] += reweight;

 // Update sum_uprob = Σ_{j,k'} h_{k'}*(G_jk' - ε).
 // ε = exp(-cutoff2/2).  G_jk' uses sigma of k' (asymmetric).
 //
 // Append case (O(N)): when a new kernel k_new is added at index nBefore,
 // only two new cross-sections contribute: the new column (all j vs k_new)
 // and the new row (k_new vs all prior kp).  The existing pairs are unchanged.
 //
 // Merge case (O(N²)): merged kernel changes h, c, and σ at one index,
 // which affects all cross-pairs involving that index.  Merges are rare
 // (occur only when a new deposit lands inside an existing kernel), so full
 // recomputation is acceptable.
 // eps_dep is the deposit-side cutoff floor; it equals exp(-cutoff2/2) for all
 // variants. (The eval-side ε passed to opesEvalBias is in general different —
 // 0 for variant=1, exp(-γ/(γ-1)) for variant=2 — so we keep this inline.)
 double eps_dep = exp(-0.5 * cutoff2);
 if (merge_k < 0 && nAfter > nBefore) {
  // Append: O(N) incremental update.
  // New column k_new (index nBefore, Σ_j h_new*(G(c_j, c_new, s_new)-ε)):
  //   diagonal j=k_new: G=1, contribute h_new*(1-ε).
  double delta = h_new * (1.0 - eps_dep);
  for (int j = 0; j < nBefore; j++) {
   double n2 = 0.0; bool skip = false;
   for (int d = 0; d < D; d++) {
    double dc = opesDelta((double)kCenters[j*D+d] - c_new[d], d);
    n2 += dc*dc / (sig_new[d]*sig_new[d]);
    if (n2 >= cutoff2) { skip = true; break; }
   }
   if (!skip) delta += h_new * (exp(-0.5*n2) - eps_dep);
  }
  // New row j=k_new (Σ_{kp=0..nBefore-1} h_kp*(G(c_new, c_kp, s_kp)-ε)):
  for (int kp = 0; kp < nBefore; kp++) {
   double n2 = 0.0; bool skip = false;
   for (int d = 0; d < D; d++) {
    double dc = opesDelta(c_new[d] - (double)kCenters[kp*D+d], d);
    double s  = (double)kSigmas[kp*D+d];
    n2 += dc*dc / (s*s);
    if (n2 >= cutoff2) { skip = true; break; }
   }
   if (!skip) delta += exp((double)kLogWeights[kp]) * (exp(-0.5*n2) - eps_dep);
  }
  logSumPairwiseGPU[0] += delta;
 } else {
  // Merge (or buffer-full no-op): full O(N²) recomputation.
  // Merges are rare; correctness is paramount.
  double sumUprob = 0.0;
  for (int j = 0; j < nAfter; j++) {
   for (int kp = 0; kp < nAfter; kp++) {
    double lw  = (double)kLogWeights[kp];
    double n2  = 0.0;
    bool skip  = false;
    for (int d = 0; d < D; d++) {
     double dc = opesDelta((double)kCenters[j*D+d] - (double)kCenters[kp*D+d], d);
     double s  = (double)kSigmas[kp*D+d];
     n2 += dc*dc / (s*s);
     if (n2 >= cutoff2) { skip = true; break; }
    }
    if (skip) continue;
    double h_kp = exp(lw);
    double G_jkp = exp(-0.5*n2);
    sumUprob += h_kp * (G_jkp - eps_dep);
   }
  }
  logSumPairwiseGPU[0] = sumUprob;
 }
}

// Every-step Welford accumulator for fully-adaptive sigma mode.
// Called from updateState() (once per step) whenever adaptiveSigmaStride > 0.  The deposit kernel reads the accumulated
// variance instead of computing it at deposition time.
KERNEL void opesAccumulateWelford(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL double* RESTRICT runningMean,
 GLOBAL double* RESTRICT runningM2,
 GLOBAL double* RESTRICT nSamples,
 int D,
 int adaptiveStride
) {
 if (GLOBAL_ID != 0) return;
 for (int d = 0; d < D; d++)
 if (!finiteValue(cvValues[cvIdxList[d]])) return;
 nSamples[0] += 1.0;
 double n = min(nSamples[0], (double)adaptiveStride);
 for (int d = 0; d < D; d++) {
 double cv = cvValues[cvIdxList[d]];
 double delta = opesDelta(cv - runningMean[d], d);
 runningMean[d] += delta / n;
 double delta2 = opesDelta(cv - runningMean[d], d);
 runningM2[d] += delta * delta2;
 }
}
)";

// ---------------------------------------------------------------------------
// OPES Expanded ensemble bias kernel (single thread).
//
// Target: uniform coverage across D thermodynamic states, each described by
// an energy collective variable (ECV) ecv_λ and a pre-normalized target weight w_λ.
//
// logQ(x) = log Σ_λ exp(logW_λ − ecv_λ(x)·invKT)
// V(x) = −kT · (logQ(x) − logZ)
// p_λ(x) = exp(logW_λ − ecv_λ·invKT − logQ) [softmax]
// dV/d(ecv_λ) = p_λ [bias gradient]
//
// logWeights = log(w_λ) are stored as doubles on the GPU.
// logZ is the running log-mean of Q updated on the CPU every pace steps.
// ---------------------------------------------------------------------------
// lw[l] = logWeights[l] - ecv_l * invKT is computed identically in all three
// passes.  Cache it to eliminate the repeated cvValues/logWeights reads.
#define MAX_OPES_EXP_STATES 256

extern const string kOPESExpandedKernelSrc = kCVHelperSrc + R"(
#define MAX_OPES_EXP_STATES 256
KERNEL void opesExpandedEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT logWeights, // log(w_λ) per state
 int numStates,
 double invKT,
 GLOBAL const double* RESTRICT logZGPU,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx
) {
 if (GLOBAL_ID != 0) return;

 // Cache lw[l] = logWeights[l] - ecv_l*invKT to avoid 3× re-reads.
 bool useCache = (numStates <= MAX_OPES_EXP_STATES);
 double lwBuf[MAX_OPES_EXP_STATES];

 // Pass 1: log-max for numerical stability
 double logMax = -1e300;
 for (int l = 0; l < numStates; l++) {
 double lw = logWeights[l] - cvValues[cvIdxList[l]] * invKT;
 if (useCache) lwBuf[l] = lw;
 if (lw > logMax) logMax = lw;
 }

 // Pass 2: sum exp via softmax
 double sumExp = 0.0;
 for (int l = 0; l < numStates; l++) {
 double lw = useCache ? lwBuf[l] : (logWeights[l] - cvValues[cvIdxList[l]] * invKT);
 sumExp += exp(lw - logMax);
 }
 double logQ = logMax + log(sumExp);

 biasEnergies[biasIdx] = -(1.0 / invKT) * (logQ - logZGPU[0]);

 for (int l = 0; l < numStates; l++) {
 double lw = useCache ? lwBuf[l] : (logWeights[l] - cvValues[cvIdxList[l]] * invKT);
 double p = exp(lw - logQ);
 cvBiasGradients[cvIdxList[l]] += p;
 }
}

// Running log-mean logZ update for OPES_EXPANDED — fully GPU-resident.
// logZ = log((n*exp(logZ) + exp(logQ)) / (n+1)) via numerically stable LSE.
KERNEL void opesExpandedUpdateLogZ(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT logWeights,
 GLOBAL double* RESTRICT logZGPU,
 GLOBAL double* RESTRICT numUpdatesGPU,
 int numStates,
 double invKT
) {
 if (GLOBAL_ID != 0) return;
 double logMax = -1e300;
 for (int l = 0; l < numStates; l++) {
 double lw = logWeights[l] - cvValues[cvIdxList[l]] * invKT;
 if (lw > logMax) logMax = lw;
 }
 double sumExp = 0.0;
 for (int l = 0; l < numStates; l++) {
 double lw = logWeights[l] - cvValues[cvIdxList[l]] * invKT;
 sumExp += exp(lw - logMax);
 }
 double logQ = logMax + log(sumExp);
 if (!finiteValue(logQ)) return;
 double n = numUpdatesGPU[0];
 if (n < 0.5) {
 logZGPU[0] = logQ;
 } else {
 double A = logZGPU[0] + log(n);
 double B = logQ;
 double mx = (A > B) ? A : B;
 logZGPU[0] = mx + log(exp(A - mx) + exp(B - mx)) - log(n + 1.0);
 }
 numUpdatesGPU[0] = n + 1.0;
}
)";

// ---------------------------------------------------------------------------
// OPES multithermal bias kernels (single thread, fully GPU-resident).
//
// Expands one CV_ENERGY (value = unbiased PE U) over an inverse-temperature
// ladder {β_l}. Equivalent to OPES_EXPANDED with one energy CV per temperature,
// the canonical (β_l-β0)·U expansion and a fixed 1/N normalization (rather than a
// single learned logZ); per-state free energies ΔF_l are learned on the fly.
//   diff_l = -(β_l-β0)·U + ΔF_l/kT0
//   V      = -kT0·(diffMax + log( Σ_l exp(diff_l - diffMax) / N ))
//   dV/dU  =  kT0·Σ_l p_l·(β_l-β0),  p_l = softmax(diff)_l
// ΔF_l, rct (the c(t) reweighting offset) and the update counter live on the GPU
// and are advanced by multithermalUpdateDeltaF every PACE steps from the U and V
// (biasEnergies[biasIdx]) that updateState() has just re-evaluated at the current
// coordinates. All state is double. The recursion is the stabilized
// log-mean-exp free-energy update (increment = kT0·log(1+exp((V-rct)/kT0 - log(c-1)))).
//
// With a pressure p (constant-pressure simulations) U is replaced by the enthalpy
// H = U + p·V, so that state l is the NPT ensemble at (β_l, p). The product p·V does not
// depend on the coordinates, so dV_bias/dU is unchanged; a Monte Carlo barostat sees the
// volume dependence through the bias energy.
//
// Initialisation (counter == 0 means "not initialised yet"): the ΔF_l cannot
// start at zero, because diff_l = -(β_l-β0)·U is then of order |U|/kT (thousands
// for any condensed-phase system) and a single ladder state carries all the
// weight, so the bias degenerates to a constant and nothing is enhanced. They are set to
// ΔF_l = kT0·(β_l-β0)·<U>, which makes diff_l = -(β_l-β0)·(U-<U>) of order one, from the
// mean energy of an unbiased observation window. Until then the bias is zero.
//
// The mean must describe the equilibrated system: starting from a lattice or a minimised
// structure the energy rises by many times its thermal fluctuation, and a ladder centred
// on the first value would hold the system there. The window is therefore divided into
// four blocks, and it is extended block by block until the means of the last two agree
// within two standard deviations of U; <U> is the mean over those two blocks. Windows of
// fewer than eight observations are averaged without this test.
//   obs = {samples in block, block sum of U-ref, block sum of (U-ref)², completed blocks,
//          mean of the previous block, ref}
// ---------------------------------------------------------------------------
extern const string kMultithermalKernelSrc = kCVHelperSrc + R"(
KERNEL void multithermalEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 int energyCvIdx,
 GLOBAL const double* RESTRICT betaMinusBeta0,
 GLOBAL const double* RESTRICT deltaF,
 int numStates,
 double kT0,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 GLOBAL const double* RESTRICT counterGPU,
 double pV
) {
 if (GLOBAL_ID != 0) return;
 if (counterGPU[0] < 0.5) {        // ΔF not initialised yet: no bias, no force
 biasEnergies[biasIdx] = 0.0;
 return;
 }
 double U = cvValues[energyCvIdx] + pV;
 double diffMax = -1e300;
 for (int l = 0; l < numStates; l++) {
 double d = -betaMinusBeta0[l] * U + deltaF[l] / kT0;
 if (d > diffMax) diffMax = d;
 }
 double sum = 0.0, dsum = 0.0;   // dsum = Σ exp(diff_l-diffMax)·(β_l-β0)
 for (int l = 0; l < numStates; l++) {
 double d = -betaMinusBeta0[l] * U + deltaF[l] / kT0;
 double e = exp(d - diffMax);
 sum  += e;
 dsum += e * betaMinusBeta0[l];
 }
 biasEnergies[biasIdx] = -kT0 * (diffMax + log(sum / (double) numStates));
 cvBiasGradients[energyCvIdx] += kT0 * (dsum / sum);   // dV/dU = kT0·Σ p_l(β_l-β0)
}

KERNEL void multithermalUpdateDeltaF(
 GLOBAL const double* RESTRICT cvValues,
 int energyCvIdx,
 GLOBAL const double* RESTRICT betaMinusBeta0,
 GLOBAL double* RESTRICT deltaF,
 GLOBAL double* RESTRICT rctGPU,
 GLOBAL double* RESTRICT counterGPU,
 GLOBAL const double* RESTRICT biasEnergies,
 int biasIdx,
 int numStates,
 double kT0,
 int initOnly,
 double pV,
 int observationSteps,
 GLOBAL double* RESTRICT obs
) {
 if (GLOBAL_ID != 0) return;
 double U = cvValues[energyCvIdx] + pV;
 if (!finiteValue(U)) return;
 if (counterGPU[0] < 0.5) {
 bool blocks = observationSteps >= 8;
 int blockSize = blocks ? (observationSteps + 3) / 4 : observationSteps;
 if (obs[0] < 0.5) obs[5] = U;      // reference for the sums, against cancellation
 obs[0] += 1.0;
 obs[1] += U - obs[5];
 obs[2] += (U - obs[5]) * (U - obs[5]);
 if (obs[0] < blockSize - 0.5) return;
 double shift = obs[1] / obs[0];
 double mean = obs[5] + shift;
 double variance = max(0.0, obs[2] / obs[0] - shift * shift);
 double previous = obs[4];
 obs[0] = obs[1] = obs[2] = 0.0;
 obs[3] += 1.0;
 obs[4] = mean;
 if (blocks) {
 if (obs[3] < 3.5 || fabs(mean - previous) > 2.0 * sqrt(variance)) return;
 mean = 0.5 * (mean + previous);
 }
 for (int l = 0; l < numStates; l++)
 deltaF[l] = kT0 * betaMinusBeta0[l] * mean;
 rctGPU[0] = 0.0;
 counterGPU[0] = 1.0;
 return;
 }
 if (initOnly) return;
 double V = biasEnergies[biasIdx];
 double rct = rctGPU[0];
 counterGPU[0] += 1.0;
 double cnt  = counterGPU[0];          // new counter (>= 2)
 double logc = log(cnt - 1.0);
 double arg  = (V - rct) / kT0 - logc;
 double increment = (arg > 0.0) ? kT0 * (arg + log1p(exp(-arg)))
                                : kT0 * log1p(exp(arg));
 for (int l = 0; l < numStates; l++) {
 double diff_l = -betaMinusBeta0[l] * U + (V - rct + deltaF[l]) / kT0 - logc;
 double dec = (diff_l > 0.0) ? kT0 * (diff_l + log1p(exp(-diff_l)))
                             : kT0 * log1p(exp(diff_l));
 deltaF[l] += increment - dec;
 }
 rctGPU[0] = rct + increment + kT0 * log1p(-1.0 / cnt);
}
)";

// ---------------------------------------------------------------------------
// Moving restraint bias kernel (single thread).
//
// schedule layout (stride = 1+2*D per anchor):
// schedule[i*stride+0] = step_i (double)
// schedule[i*stride+1+2*d] = k_{i,d} (double)
// schedule[i*stride+2+2*d] = at_{i,d}(double)
//
// Finds the interpolation segment containing currentStep and evaluates
// V = Σ_d 0.5*k_d*(cv_d - at_d)^2 with linearly interpolated k and at. For a periodic
// CV the difference is taken around the circle, while the target moves linearly from one
// scheduled value to the next: a schedule from 3.0 to 3.5 crosses the seam at pi.
// ---------------------------------------------------------------------------
extern const string kMovingRestraintKernelSrc = kCVHelperSrc + R"(
KERNEL void movingRestraintEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT schedule,
 int M, int D,
 double currentStep,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 int stride = 1 + 2*D;

 int i0 = 0, i1 = 0;
 double alpha = 0.0;
 if (M > 1 && currentStep > schedule[0]) {
 if (currentStep >= schedule[(M-1)*stride]) {
 i0 = M-1; i1 = M-1;
 } else {
 for (int i = 0; i < M-1; i++) {
 double s1 = schedule[(i+1)*stride];
 if (currentStep < s1) {
 double s0 = schedule[i*stride];
 i0 = i; i1 = i+1;
 alpha = (currentStep - s0) / (s1 - s0);
 break;
 }
 }
 }
 }

 double V = 0.0;
 for (int d = 0; d < D; d++) {
 double k0 = schedule[i0*stride + 1 + 2*d];
 double at0 = schedule[i0*stride + 2 + 2*d];
 double k = k0, at = at0;
 if (i1 != i0) {
 double k1 = schedule[i1*stride + 1 + 2*d];
 double at1 = schedule[i1*stride + 2 + 2*d];
 k = k0 + alpha * (k1 - k0);
 at = at0 + alpha * (at1 - at0);
 }
 double cv = cvValues[cvIdxList[d]];
 double ds = cvDifference(cv - at, cvPeriodic[cvIdxList[d]]);
 V += 0.5 * k * ds * ds;
 cvBiasGradients[cvIdxList[d]] += k * ds;
 }
 biasEnergies[biasIdx] = V;
}
)";

// ---------------------------------------------------------------------------
// ABMD ratchet bias kernel (single thread).
//
// Ratchet-and-pawl bias — Marchi & Ballone, J. Chem. Phys. 110:3697 (1999):
//   rho   = (cv - TO)^2          (squared distance from target, around the circle for
//                                 periodic CVs)
//   rhoMin = running minimum of rho over the simulation
//   V = 0.5 * kappa * (rho - rhoMin)^2   when rho > rhoMin
//   V = 0                                  when rho <= rhoMin
//
// rhoMin is initialized to -1 (sentinel: first call always updates).
// rhoMin is updated inside evalBias (once per execute() call) — deposition-free.
// ---------------------------------------------------------------------------
extern const string kABMDKernelSrc = kCVHelperSrc + R"(
KERNEL void abmdEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT toValues,
 GLOBAL double* RESTRICT rhoMin,
 GLOBAL const double* RESTRICT kappa,
 int D,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 int commitHistory,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 double V = 0.0;
 for (int d = 0; d < D; d++) {
 double cv = cvValues[cvIdxList[d]];
 double to = toValues[d];
 double cvDist = cvDifference(cv - to, cvPeriodic[cvIdxList[d]]);
 double rho = cvDist * cvDist;
 double rhoM = rhoMin[d];
 if (rhoM < 0.0 || rho < rhoM) {
 if (commitHistory) rhoMin[d] = rho;
 } else {
 double diff = rho - rhoM;
 double k = kappa[d];
 V += 0.5 * k * diff * diff;
 // dV/d(cv) = 2*k*(rho-rhoMin)*(cv-TO) — stored as gradient; scatter negates it
 cvBiasGradients[cvIdxList[d]] += 2.0 * k * diff * cvDist;
 }
 }
 biasEnergies[biasIdx] = V;
}
)";

// ---------------------------------------------------------------------------
// Extended Lagrangian (AFED) bias kernels (single thread each).
//
// extLagInitS: one-shot initialisation — copies cvValues into sArr at step 0.
// extLagLeapfrog: one leapfrog step for the auxiliary coordinate s.
// Coupling potential V = Σ_i κ_i/2*(cv_i - s_i)²
// extLagEvalBias: evaluates V and dV/d(cv_i) using the current sArr (GPU).
//
// Time stepping. updateState() runs once per MD step, after the atoms have reached x_n and
// before the forces on them are computed. With p stored at half steps, the update
//   s_n       = s_{n-1}   + p_{n-1/2} dt/M
//   p_{n+1/2} = p_{n-1/2} + κ (cv(x_n) - s_n) dt
// is the leapfrog scheme OpenMM's integrators apply to the atoms: both sides of the
// coupling are evaluated at the same (x_n, s_n), so the extended system conserves its
// energy like any other degree of freedom. (Kicking s with half of its force at the old
// and half at the new position pumps energy into the oscillation of s around the CV.)
// ---------------------------------------------------------------------------
extern const string kExtLagKernelSrc = kCVHelperSrc + R"(
KERNEL void extLagInitS(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL double* RESTRICT sArr,
 int D
) {
 if (GLOBAL_ID != 0) return;
 for (int i = 0; i < D; i++)
 sArr[i] = cvValues[cvIdxList[i]];
}

KERNEL void extLagLeapfrog(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT kappaArr,
 GLOBAL const double* RESTRICT massSArr,
 GLOBAL double* RESTRICT sArr,
 GLOBAL double* RESTRICT pArr,
 double dt,
 int D,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 for (int i = 0; i < D; i++) {
 int periodic = cvPeriodic[cvIdxList[i]];
 if (!finiteValue(cvValues[cvIdxList[i]])) continue;
 sArr[i] = cvDifference(sArr[i] + pArr[i] * dt / massSArr[i], periodic);
 pArr[i] += kappaArr[i] * cvDifference(cvValues[cvIdxList[i]] - sArr[i], periodic) * dt;
 }
}

KERNEL void extLagEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT kappaArr,
 GLOBAL const double* RESTRICT sArr,
 int D,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 int initialized,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 if (!initialized) { biasEnergies[biasIdx]=0.0; return; }
 double E = 0.0;
 for (int i = 0; i < D; i++) {
 int ci = cvIdxList[i];
 double ds = cvDifference(cvValues[ci] - sArr[i], cvPeriodic[ci]);
 cvBiasGradients[ci] += kappaArr[i] * ds;
 E += 0.5 * kappaArr[i] * ds * ds;
 }
 biasEnergies[biasIdx] = E;
}
)";

// ---------------------------------------------------------------------------
// EDS adaptive bias kernels (single thread).
// Algorithm: White & Voth, J. Chem. Theory Comput. 10:3023 (2014).
//   - Welford online mean+SSD accumulation every step
//   - AdaGrad coupling update every PERIOD steps:
//       step  = 2*(mean−target)*ssd/(N−1)/kbt/scale
//       accum += step²
//       lambda += step * max_range / sqrt(accum)   (lambda = −coupling)
//   - Bias: V = −Σ lambda_i * cv_i,  force = lambda_i on cv_i
//
// For a periodic CV every difference is taken around the circle: the increments of the
// running mean, mean−target, and the CV in the bias, which becomes
// V = −Σ lambda_i * (cv_i − target_i). The mean of an angle that crosses the seam is
// then the circular one. The energy still jumps by 2*pi*lambda opposite the target,
// where a linear function of an angle has to be discontinuous.
//
// edsWVUpdateState: Welford accumulation every step; AdaGrad update + reset
//   when doUpdate != 0.
// edsEvalBias: evaluates the linear bias.
// ---------------------------------------------------------------------------
extern const string kEdsKernelSrc = kCVHelperSrc + R"(
KERNEL void edsWVUpdateState(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL double* RESTRICT eds_mean,
 GLOBAL double* RESTRICT eds_ssd,
 GLOBAL double* RESTRICT eds_lambda,
 GLOBAL double* RESTRICT eds_accum,
 GLOBAL int* RESTRICT eds_count,
 GLOBAL const double* RESTRICT target,
 GLOBAL const double* RESTRICT max_range,
 double kbt,
 int doUpdate,
 int D,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 for (int i = 0; i < D; i++) {
 double cv = cvValues[cvIdxList[i]];
 if (!finiteValue(cv)) continue;
 int n = eds_count[i] + 1;
 eds_count[i] = n;
 int periodic = cvPeriodic[cvIdxList[i]];
 double delta = cvDifference(cv - eds_mean[i], periodic);
 eds_mean[i] += delta / (double)n;
 eds_ssd[i] += delta * delta * ((double)(n - 1) / (double)n);

 if (doUpdate) {
  double tgt = target[i];
  double mr = max_range[i];
  double scale = tgt < 0.0 ? -tgt : tgt;
  if (scale < 1e-10) scale = 1.0;
  double Nm1 = (n > 1) ? (double)(n - 1) : 1.0;
  // step = 2*(mean-target)*ssd/(N-1)/kbt/scale
  double step = 2.0 * cvDifference(eds_mean[i] - tgt, periodic) * eds_ssd[i] / Nm1 / kbt / scale;
  // clip step to max_range
  if (step > mr) step = mr;
  else if (step < -mr) step = -mr;
  eds_accum[i] += step * step;
  double sqrtAccum = sqrt(eds_accum[i]);
  if (sqrtAccum < 1e-300) sqrtAccum = 1e-300;
  // lambda = -coupling; coupling += step*mr/sqrt(accum)
  // => lambda -= step*mr/sqrt(accum)
  eds_lambda[i] -= step * mr / sqrtAccum;
  // Reset statistics for next period
  eds_mean[i] = 0.0;
  eds_ssd[i] = 0.0;
  eds_count[i] = 0;
 }
 }
}

KERNEL void edsEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT lambdaArr,
 int D,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx,
 GLOBAL const double* RESTRICT target,
 GLOBAL const int* RESTRICT cvPeriodic
) {
 if (GLOBAL_ID != 0) return;
 double E = 0.0;
 for (int i = 0; i < D; i++) {
 int ci = cvIdxList[i];
 double cv = cvPeriodic[ci] ? cvDifference(cvValues[ci] - target[i], 1) : cvValues[ci];
 double lam = lambdaArr[i];
 cvBiasGradients[ci] -= lam;
 E -= lam * cv;
 }
 biasEnergies[biasIdx] = E;
}
)";

// ---------------------------------------------------------------------------
// MaxEnt: Lagrange-multiplier linear bias (Cesari et al. JCTC 2016).
//
// maxentUpdateLambda: single-thread kernel, runs every PACE steps.
//   lambda_i += [kappa_i / (1 + t/tau_i)] * (cv_i + xi_i - at_i)
//   with l = convertLambda(type, lambda_i):
//   xi_i (GAUSSIAN): -l * sigma^2
//   xi_i (LAPLACE):  -l * sigma^2 / (1 - l^2*sigma^2/(alpha+1))
//   The Laplace correction diverges at |lambda| = sqrt(alpha+1)/sigma, so lambda_i is
//   limited to sqrt(alpha+1)/sigma - 0.01 after each update.
//   convertLambda(type, lam): EQUAL→lam, INEQUAL_GT→min(lam,0), INEQUAL_LT→max(lam,0)
//
// maxentEvalBias: single-thread kernel, runs every execute().
//   dV/dcv_i = kT * convertLambda(type, lambda_i)
// ---------------------------------------------------------------------------
extern const string kMaxEntKernelSrc = kCVHelperSrc + R"(
// The multiplier that is applied: for an inequality restraint only the sign that pushes
// towards the allowed side.
DEVICE inline double convertLambda(int type, double lam) {
 if (type == 1) return min(lam, 0.0);   // INEQUAL_GT
 if (type == 2) return max(lam, 0.0);   // INEQUAL_LT
 return lam;                            // EQUAL
}

KERNEL void maxentUpdateLambda(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int*    RESTRICT cvIdxList,
 GLOBAL double*       RESTRICT lambdaArr,
 GLOBAL const double* RESTRICT atArr,
 GLOBAL const double* RESTRICT kappaArr,
 GLOBAL const double* RESTRICT tauArr,
 double sigma,
 double alpha,
 int D,
 int type,
 int errorType,
 double updateCount
) {
 if (GLOBAL_ID != 0) return;
 // LAPLACE: the error model has a pole at |lambda| = pole. lambda is kept inside it after
 // every update, so the next correction is always finite.
 double pole = sigma > 0.0 ? sqrt(alpha + 1.0) / sigma : 0.0;
 double limit = max(pole - 0.01, 0.99 * pole);
 for (int i = 0; i < D; i++) {
  double lam = lambdaArr[i];

  // Error model correction, from the multiplier that is actually applied: for an
  // inequality restraint that is zero while the restraint is satisfied.
  double xi = 0.0;
  if (sigma > 0.0) {
   double applied = convertLambda(type, lam);
   xi = -applied * sigma * sigma;
   if (errorType != 0) xi /= 1.0 - applied * applied / (pole * pole);
  }

  // Decaying learning rate
  double lr = kappaArr[i] / (1.0 + updateCount / tauArr[i]);
  double step = lr * (cvValues[cvIdxList[i]] + xi - atArr[i]);
  if (!finiteValue(step)) continue;
  lam += step;
  if (sigma > 0.0 && errorType != 0) lam = min(max(lam, -limit), limit);
  lambdaArr[i] = lam;
 }
}

KERNEL void maxentEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int*    RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT lambdaArr,
 double kbt,
 int D,
 int type,
 GLOBAL double*       RESTRICT cvBiasGradients,
 GLOBAL double*       RESTRICT biasEnergies,
 int biasIdx
) {
 if (GLOBAL_ID != 0) return;
 double E = 0.0;
 for (int i = 0; i < D; i++) {
  int ci = cvIdxList[i];
  double grad = kbt * convertLambda(type, lambdaArr[i]);
  cvBiasGradients[ci] += grad;
  E += grad * cvValues[ci];
 }
 biasEnergies[biasIdx] = E;
}
)";

// ---------------------------------------------------------------------------
// MetaD grid evaluation and Gaussian deposition.
//
// metaDEvalBias: single-thread multilinear interpolation over the bias grid.
// V(cv) and dV/dcv accumulated into cvBiasGradients (+=).
//
// metaDDeposit: parallel kernel (one thread per grid point).
// Deposits a Gaussian of given height and sigma at center[] into grid[].
// No atomicAdd needed — each thread owns exactly one grid cell.
//
// Grid layout: column-major, strides[0]=1, strides[d]=strides[d-1]*actualPoints[d-1].
// actualPoints[d] = numBins[d] + (periodic[d] ? 0 : 1).
// ---------------------------------------------------------------------------
extern const string kMetaDKernelSrc = kAtomicAddShim + kCVHelperSrc + R"(
KERNEL void metaDEvalBias(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT grid,
 GLOBAL const double* RESTRICT origin,
 GLOBAL const double* RESTRICT invSpacing,
 GLOBAL const int* RESTRICT actualPoints,
 GLOBAL const int* RESTRICT strides,
 GLOBAL const int* RESTRICT periodic,
 int D,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT biasEnergies,
 int biasIdx
) {
 if (GLOBAL_ID != 0) return;
 for (int d = 0; d < D; d++)
 if (!finiteValue(cvValues[cvIdxList[d]])) {
 biasEnergies[biasIdx] = notANumber();
 return;
 }
 int lo[3], hi[3];
 double alpha[3], active[3] = {1.0, 1.0, 1.0};
 for (int d = 0; d < D; d++) {
 double frac = (cvValues[cvIdxList[d]] - origin[d]) * invSpacing[d];
 int N = actualPoints[d];
 if (N <= 1) {
 lo[d] = 0; hi[d] = 0; alpha[d] = 0.0; active[d] = 0.0;
 } else if (periodic[d]) {
 frac = frac - floor(frac / (double)N) * (double)N;
 if (frac < 0.0) frac += N;
 lo[d] = (int)frac;
 if (lo[d] >= N) lo[d] = N - 1;
 alpha[d] = frac - lo[d];
 hi[d] = (lo[d] + 1) % N;
 } else {
 if (frac < 0.0 || frac > (double)(N-1)) active[d] = 0.0;
 if (frac < 0.0) frac = 0.0;
 if (frac > (double)(N-1)) frac = (double)(N-1);
 lo[d] = (int)frac;
 if (lo[d] >= N-1) lo[d] = N-2;
 alpha[d] = frac - lo[d];
 hi[d] = lo[d] + 1;
 }
 }
 double V = 0.0, dV[3] = {0.0, 0.0, 0.0};
 int numCorners = 1 << D;
 for (int c = 0; c < numCorners; c++) {
 int flatIdx = 0;
 for (int d = 0; d < D; d++)
 flatIdx += (((c >> d) & 1) ? hi[d] : lo[d]) * strides[d];
 double val = grid[flatIdx];
 double w = 1.0;
 for (int d = 0; d < D; d++)
 w *= ((c >> d) & 1) ? alpha[d] : (1.0 - alpha[d]);
 V += w * val;
 for (int d = 0; d < D; d++) {
 double sign = ((c >> d) & 1) ? 1.0 : -1.0;
 double wo = 1.0;
 for (int d2 = 0; d2 < D; d2++) {
 if (d2 == d) continue;
 wo *= ((c >> d2) & 1) ? alpha[d2] : (1.0 - alpha[d2]);
 }
 dV[d] += sign * wo * val;
 }
 }
 biasEnergies[biasIdx] = V;
 for (int d = 0; d < D; d++)
 cvBiasGradients[cvIdxList[d]] += dV[d] * invSpacing[d] * active[d];
}

// metaDDeposit reads V = biasEnergies[biasEnergyIdx] from the shared energy buffer
// (written by metaDEvalBias in the same execute() before this updateState() call)
// and computes height = h0 * exp(-V * heightInvFactor), where
// heightInvFactor = 0 → flat (γ≤1), height = h0
// heightInvFactor = 1/((γ-1)*kT) → well-tempered
// Grid points are updated with atomicAdd (requires sm_60+ for double atomicAdd).
KERNEL void metaDDeposit(
 GLOBAL double* RESTRICT grid,
 GLOBAL const double* RESTRICT origin,
 GLOBAL const double* RESTRICT invSpacing,
 GLOBAL const int* RESTRICT actualPoints,
 GLOBAL const int* RESTRICT strides,
 GLOBAL const int* RESTRICT periodic,
 int D,
 int totalPoints,
 GLOBAL const double* RESTRICT center,
 GLOBAL const double* RESTRICT sigma,
 GLOBAL const double* RESTRICT biasEnergies,
 int biasEnergyIdx,
 double h0,
 double heightInvFactor
) {
 double V = biasEnergies[biasEnergyIdx];
 double height = (heightInvFactor > 0.0) ? h0 * exp(-V * heightInvFactor) : h0;
 if (!finiteValue(V)) return;   // a CV was not finite
 for (int idx = GLOBAL_ID; idx < totalPoints; idx += GLOBAL_SIZE) {
 double exponent = 0.0;
 for (int d = 0; d < D; d++) {
 int bi = (idx / strides[d]) % actualPoints[d];
 double pos = origin[d] + (double)bi / invSpacing[d];
 double dc = pos - center[d];
 if (periodic[d]) {
 double period = (double)actualPoints[d] / invSpacing[d];
 dc -= round(dc / period) * period;
 }
 double s = sigma[d];
 exponent += dc * dc / (2.0 * s * s);
 }
 if (exponent <= 8.0)
 atomicAdd(&grid[idx], height * exp(-exponent));
 }
}

// Gather CV values into the deposition center buffer — replaces the D2H+H2D round-trip.
KERNEL void metaDGatherCVs(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL double* RESTRICT center,
 int D
) {
 if (GLOBAL_ID != 0) return;
 for (int d = 0; d < D; d++)
 center[d] = cvValues[cvIdxList[d]];
}
)";

// ---------------------------------------------------------------------------
// PBMETAD-specific kernels: log-sum-exp combining and per-sub-grid evaluation.
// ---------------------------------------------------------------------------
extern const string kPBMetaDKernelSrc = kCVHelperSrc + R"(
// Per-sub-grid eval: 1-D linear interpolation writing to localEnergy/localGrad.
// Does NOT write to biasEnergies or cvBiasGradients (combineKernel does that).
KERNEL void pbmetaDSubgridEval(
 GLOBAL const double* RESTRICT cvValues,
 GLOBAL const int* RESTRICT cvIdxList,
 GLOBAL const double* RESTRICT grid,
 GLOBAL const double* RESTRICT origin,
 GLOBAL const double* RESTRICT invSpacing,
 GLOBAL const int* RESTRICT actualPoints,
 GLOBAL const int* RESTRICT periodic,
 GLOBAL double* RESTRICT localEnergy,
 GLOBAL double* RESTRICT localGrad,
 int subgridIdx
) {
 if (GLOBAL_ID != 0) return;
 if (!finiteValue(cvValues[cvIdxList[0]])) {
  localEnergy[subgridIdx] = notANumber();
  localGrad[subgridIdx] = 0.0;
  return;
 }
 double frac = (cvValues[cvIdxList[0]] - origin[0]) * invSpacing[0];
 int N = actualPoints[0];
 int lo, hi;
 double alpha;
 // Outside a non-periodic grid the energy is the constant edge value, so the
 // gradient must be zero there (same convention as metaDEvalBias); keeping the
 // slope of the last cell would apply a force that is not the derivative of
 // the reported energy.
 double active = 1.0;
 if (periodic[0]) {
  frac = frac - floor(frac / (double)N) * (double)N;
  if (frac < 0.0) frac += (double)N;
  lo = (int)frac; if (lo >= N) lo = N - 1;
  alpha = frac - lo;
  hi = (lo + 1) % N;
 } else {
  if (frac < 0.0 || frac > (double)(N - 1)) active = 0.0;
  if (frac < 0.0) frac = 0.0;
  if (frac > (double)(N - 1)) frac = (double)(N - 1);
  lo = (int)frac; if (lo >= N - 1) lo = N - 2;
  alpha = frac - lo;
  hi = lo + 1;
 }
 double vlo = grid[lo];
 double vhi = grid[hi];
 localEnergy[subgridIdx] = vlo * (1.0 - alpha) + vhi * alpha;
 localGrad[subgridIdx]   = (vhi - vlo) * invSpacing[0] * active;
}

// Combine N sub-grid values into log-sum-exp PBMETAD bias.
// Writes V_total to biasEnergies[combinedSlot] and softmax-weighted gradients
// to cvBiasGradients. softmaxWeights[i] is written for use by pbmetaDDeposit.
KERNEL void pbmetaDCombine(
 GLOBAL const double* RESTRICT localEnergy,
 GLOBAL const double* RESTRICT localGrad,
 GLOBAL const int* RESTRICT cvIdxList,
 int N,
 double kT,
 GLOBAL double* RESTRICT biasEnergies,
 int combinedSlot,
 GLOBAL double* RESTRICT cvBiasGradients,
 GLOBAL double* RESTRICT softmaxWeights
) {
 if (GLOBAL_ID != 0) return;
 double bmin = localEnergy[0];
 for (int i = 1; i < N; i++)
  if (localEnergy[i] < bmin) bmin = localEnergy[i];
 double ene = 0.0;
 for (int i = 0; i < N; i++)
  ene += exp((bmin - localEnergy[i]) / kT);
 biasEnergies[combinedSlot] = -kT * (log(ene) - log((double)N)) + bmin;
 for (int i = 0; i < N; i++) {
  double wi = exp((bmin - localEnergy[i]) / kT) / ene;
  softmaxWeights[i] = wi;
  cvBiasGradients[cvIdxList[i]] += wi * localGrad[i];
 }
}

// PBMETAD deposit: height = softmaxWeights[subgridIdx] * h0 * exp(-V_i * heightInvFactor).
KERNEL void pbmetaDDeposit(
 GLOBAL double* RESTRICT grid,
 GLOBAL const double* RESTRICT origin,
 GLOBAL const double* RESTRICT invSpacing,
 GLOBAL const int* RESTRICT actualPoints,
 GLOBAL const int* RESTRICT periodic,
 int totalPoints,
 GLOBAL const double* RESTRICT center,
 GLOBAL const double* RESTRICT sigma,
 GLOBAL const double* RESTRICT localEnergy,
 int subgridIdx,
 double h0,
 double heightInvFactor,
 GLOBAL const double* RESTRICT softmaxWeights
) {
 double Vi = localEnergy[subgridIdx];
 double wi = softmaxWeights[subgridIdx];
 double height = (heightInvFactor > 0.0) ? wi * h0 * exp(-Vi * heightInvFactor) : wi * h0;
 if (!finiteValue(height)) return;   // a CV was not finite
 for (int idx = GLOBAL_ID; idx < totalPoints; idx += GLOBAL_SIZE) {
  int bi = idx;
  double pos = origin[0] + (double)bi / invSpacing[0];
  double dc = pos - center[0];
  if (periodic[0]) {
   double period = (double)actualPoints[0] / invSpacing[0];
   dc -= round(dc / period) * period;
  }
  double s = sigma[0];
  double exponent = dc * dc / (2.0 * s * s);
  if (exponent <= 8.0)
   grid[idx] += height * exp(-exponent);
 }
}
)";


// ---------------------------------------------------------------------------
// Helper: build GpuPlan from Force descriptor and allocate GPU buffers.
// ---------------------------------------------------------------------------

void CommonCalcGluedForceKernel::buildPlan(const System& system,
 const GluedForce& force) {
 int numCVs = force.getNumCollectiveVariables(); // total CV values
 int numSpecs = force.getNumCollectiveVariableSpecs(); // number of addCV calls
 plan_.numCVs = numCVs;
 plan_.periodic = force.usesPeriodicBoundaryConditions();
 plan_.numDistanceCVs = 0;
 plan_.numAngleCVs = 0;
 plan_.numDihedralCVs = 0;
 plan_.numCOMDistanceCVs = 0;
 plan_.numGyrationCVs = 0;
 plan_.numCoordCVs = 0;
 plan_.numRMSDCVs = 0;
 plan_.numPathCVs = 0;
 plan_.numPositionCVs = 0;
 plan_.numDRMSDCVs = 0;
 plan_.numContactMapCVs = 0;
 plan_.numPlaneCVs = 0;
 plan_.numProjectionCVs = 0;
 plan_.numVolumeCVs = 0;
 plan_.numCellCVs = 0;
 plan_.numDipoleCVs = 0;
 plan_.numPCACVs = 0;
 distanceUserAtoms_.clear();
 angleUserAtoms_.clear();
 dihedralUserAtoms_.clear();
 comDistanceUserAtoms_.clear();
 comDistanceNGroup1_.clear();
 comDistanceCVAtomCount_.clear();
 comDistanceMassData_.clear();
 gyrationUserAtoms_.clear();
 gyrationNAtoms_.clear();
 gyrationMassData_.clear();
 coordUserAtoms_.clear();
 coordNGroup1_.clear();
 coordCVAtomCount_.clear();
 coordParamData_.clear();
 rmsdUserAtoms_.clear();
 rmsdNAtoms_.clear();
 rmsdRefPosData_.clear();
 pathUserAtoms_.clear();
 pathNAtoms_.clear();
 pathNFrames_.clear();
 pathLambdaData_.clear();
 pathRefPosData_.clear();
 pytorchCVPlans_.clear();
 pytorchNAtoms_.clear();
 positionUserAtoms_.clear();
 positionComponentData_.clear();
 drmsdUserPairAtoms_.clear();
 drmsdNPairs_.clear();
 drmsdRefDistData_.clear();
 contactMapUserPairAtoms_.clear();
 contactMapNPairs_.clear();
 contactMapParamData_.clear();
 planeUserAtoms_.clear();
 planeComponentData_.clear();
 projectionUserAtoms_.clear();
 projectionDirData_.clear();
 cellComponentData_.clear();
 dipoleUserAtoms_.clear();
 dipoleNAtoms_.clear();
 dipoleChargeData_.clear();
 dipoleComponentData_.clear();
 pcaUserAtoms_.clear();
 pcaNAtoms_.clear();
 pcaRefPosData_.clear();
 pcaEigvecData_.clear();

 // ---- Validation pass: fail loudly instead of out-of-bounds host/GPU reads ----
 // Checks atom-index ranges, per-kind minimum atom/param counts, fixed-size kernel
 // limits (path frames, eRMSD residues, etc.), unknown CV types, and that CVs of the
 // same kind occupy a contiguous run of value slots (the per-kind kernels index as
 // firstCVIndex + i, so interleaving kinds would corrupt the slot mapping).
 {
 // A System is periodic if any of its forces is; OpenMM then has a meaningful box (a
 // vacuum System still carries a default one). Forces that cannot tell throw.
 auto systemIsPeriodic = [&]() {
 for (int f = 0; f < system.getNumForces(); f++) {
 try {
 if (system.getForce(f).usesPeriodicBoundaryConditions())
 return true;
 } catch (...) {}
 }
 return false;
 };
 int numParticles = system.getNumParticles();
 std::set<int> cvAtomSet; // atoms whose coordinates are read by some CV
 std::map<int,int> kindFirst, kindCount; // value-slot contiguity per kind
 int vIdx = 0;
 for (int i = 0; i < numSpecs; i++) {
 int cvType; vector<int> atoms; vector<double> params;
 force.getCollectiveVariableInfo(i, cvType, atoms, params);
 auto err = [&](const string& m){ throw OpenMMException("GluedForce CV " + std::to_string(i) + ": " + m); };
 auto needA = [&](int n){ if ((int)atoms.size() < n) err("expected >= " + std::to_string(n) + " atoms, got " + std::to_string(atoms.size())); };
 auto exactA = [&](int n){ if ((int)atoms.size() != n) err("expected " + std::to_string(n) + " atoms, got " + std::to_string(atoms.size())); };
 auto needP = [&](int n){ if ((int)params.size() < n) err("expected >= " + std::to_string(n) + " parameters, got " + std::to_string(params.size())); };
 for (double value : params)
 if (!std::isfinite(value)) err("parameters must be finite");
 // Expression CVs store their input CV value indices in the atom list, and
 // COORDINATION stores its group-A size in atoms[0]; neither is an atom index.
 {
 size_t first = (cvType == GluedForce::CV_COORDINATION) ? 1 : 0;
 int limit = (cvType == GluedForce::CV_EXPRESSION) ? vIdx : numParticles;
 const char* what = (cvType == GluedForce::CV_EXPRESSION) ? "input CV index " : "atom index ";
 for (size_t ai = first; ai < atoms.size(); ++ai)
 if (atoms[ai] < 0 || atoms[ai] >= limit)
 err(what + std::to_string(atoms[ai]) + " out of range [0," + std::to_string(limit) + ")");
 }
 auto needComponent = [&](double c, int maxComponent, const char* what) {
 if (c < 0 || c > maxComponent || c != floor(c)) err(string("invalid ") + what + " component");
 };
 auto totalMass = [&](size_t begin, size_t end) {
 double mass = 0;
 for (size_t j = begin; j < end; ++j) mass += system.getParticleMass(atoms[j]);
 return mass;
 };
 // Rational switch (1-x^n)/(1-x^m): r0 > 0 and m > n > 0 are required for it
 // to be a switching function at all (r0 = 0 divides by zero, n = m is the
 // constant 1, m < n diverges at large distance).
 auto needSwitch = [&](double r0, double n, double m, const char* what) {
 if (!(r0 > 0) || !std::isfinite(r0)) err(string(what) + " switching distance r0 must be positive");
 if (!(n > 0) || !(m > n) || !std::isfinite(m))
 err(string(what) + " switching exponents must satisfy m > n > 0");
 };
 int nValues = 1;
 bool enforceContig = true;
 switch (cvType) {
 case GluedForce::CV_DISTANCE: exactA(2); break;
 case GluedForce::CV_ANGLE: exactA(3); break;
 case GluedForce::CV_DIHEDRAL: exactA(4); break;
 case GluedForce::CV_COM_DISTANCE: {
 needA(2); needP(1);
 double n1 = params[0];
 if (n1 != floor(n1) || n1 < 1 || n1 >= atoms.size()) err("the size of COM group 1 must be an integer from 1 to the number of atoms minus 1");
 if (totalMass(0, size_t(n1)) <= 0 || totalMass(size_t(n1), atoms.size()) <= 0)
 err("COM groups must have positive total mass");
 break;
 }
 case GluedForce::CV_GYRATION:
 needA(1);
 if (totalMass(0, atoms.size()) <= 0) err("gyration requires positive total mass");
 break;
 case GluedForce::CV_COORDINATION: needA(2); needP(3);
 if (atoms[0] < 1 || atoms[0] >= (int)atoms.size()) err("coordination group-A size atoms[0]=" + std::to_string(atoms[0]) + " invalid");
 needSwitch(params[0], params[1], params[2], "coordination");
 break;
 case GluedForce::CV_RMSD:
 needA(1);
 if (params.size() != 3 * atoms.size()) err("RMSD requires exactly 3 reference coordinates per atom (no masses)");
 break;
 case GluedForce::CV_PATH: {
 needA(1); needP(2);
 if (params[0] <= 0 || params[1] != floor(params[1])) err("path CV requires lambda > 0 and an integer frame count");
 int N = (int)params[1];
 if (N < 2) err("path needs >= 2 frames");
 if (N > 128) err("path frame count " + std::to_string(N) + " exceeds MAX_PATH_FRAMES=128");
 needP(2 + N*3*(int)atoms.size());
 nValues = 2;
 break;
 }
 case GluedForce::CV_POSITION: exactA(1); needP(1); needComponent(params[0], 2, "Cartesian"); break;
 case GluedForce::CV_DRMSD:
 needA(2);
 if (atoms.size() % 2 || params.size() != atoms.size()/2) err("DRMSD needs one reference distance per atom pair");
 break;
 case GluedForce::CV_CONTACTMAP:
 needA(2);
 if (atoms.size() % 2 || params.size() != 2*atoms.size()) err("contact map needs [r0,n,m,w] per atom pair");
 for (size_t pp = 0; pp + 3 < params.size(); pp += 4)
 needSwitch(params[pp], params[pp+1], params[pp+2], "contact map");
 break;
 case GluedForce::CV_PLANE: exactA(3); needP(1); needComponent(params[0], 2, "plane"); break;
 case GluedForce::CV_PROJECTION:
 exactA(2); needP(3);
 if (params[0]*params[0] + params[1]*params[1] + params[2]*params[2] <= 0) err("projection direction must be nonzero");
 break;
 case GluedForce::CV_VOLUME:
 case GluedForce::CV_CELL:
 if (cvType == GluedForce::CV_CELL) { needP(1); needComponent(params[0], 2, "cell"); }
 if (!systemIsPeriodic()) err("a volume or cell CV needs a System with periodic boundary conditions");
 break;
 case GluedForce::CV_DIPOLE: needA(1); needP((int)atoms.size()+1); needComponent(params[atoms.size()], 3, "dipole"); break;
 case GluedForce::CV_PCA: needA(1); needP(6*(int)atoms.size()); break;
 case GluedForce::CV_SECONDARY_STRUCTURE: {
 needP(2);
 if (params.size() != 2 && params.size() != 4)
 err("secondary structure takes params [subtype, r0] or [subtype, r0, n, m]");
 double st = params[0];
 if (st != 0 && st != 1 && st != 2)
 err("secondary structure subtype must be 0 (alpha), 1 (antiparallel beta) or 2 (parallel beta)");
 needSwitch(params[1], params.size() == 4 ? params[2] : 8.0, params.size() == 4 ? params[3] : 12.0,
 "secondary structure");
 // 5 backbone atoms per residue; one window is 6 residues = 30 atoms. Fewer
 // atoms give zero windows (and previously an uninitialised GPU array).
 if (st == 0) {
 if (atoms.size() < 30 || atoms.size() % 5 != 0)
 err("alpha-helix content needs 5 backbone atoms (N, CA, CB, C, O) per residue for at least 6 residues");
 } else if (atoms.size() < 30 || atoms.size() % 30 != 0) {
 err("beta-sheet content needs a multiple of 30 atoms (5 backbone atoms x 6 residues per strand pair)");
 }
 break;
 }
 case GluedForce::CV_PUCKERING:
 needA(5); needP(2);
 if ((atoms.size() != 5 && atoms.size() != 6) || params[0] != atoms.size())
 err("puckering requires a five- or six-atom ring with params[0] equal to the ring size");
 // Five-membered rings have two puckering coordinates (0, 1); six-membered
 // rings have three (0, 1, 2).
 needComponent(params[1], atoms.size() == 5 ? 1 : 2, "puckering");
 break;
 case GluedForce::CV_ERMSD: { needP(1); int N=(int)(params[0]+0.5); if (N < 2) err("eRMSD needs at least 2 residues"); if (N > 64) err("eRMSD residue count " + std::to_string(N) + " exceeds kernel limit 64"); needA(3*N); needP(2 + 4*N*(N-1)); } break;
 case GluedForce::CV_ENERGY: break; // total potential energy; no atoms/params (inner-context eval)
 case GluedForce::CV_EXPRESSION: enforceContig = false; break; // stores its own output index
 case GluedForce::CV_PYTORCH: enforceContig = false; break; // stores its own output index
 default: err("unknown CV type " + std::to_string(cvType));
 }
 // Energy, expression, volume and cell CVs read no atomic coordinates.
 if (cvType != GluedForce::CV_EXPRESSION && cvType != GluedForce::CV_ENERGY &&
     cvType != GluedForce::CV_VOLUME && cvType != GluedForce::CV_CELL) {
 size_t firstAtom = (cvType == GluedForce::CV_COORDINATION) ? 1 : 0;
 for (size_t ai = firstAtom; ai < atoms.size(); ++ai) cvAtomSet.insert(atoms[ai]);
 }
 if (enforceContig) {
 if (kindFirst.find(cvType) == kindFirst.end()) kindFirst[cvType] = vIdx;
 else if (kindFirst[cvType] + kindCount[cvType] != vIdx)
 err("CVs of the same kind must be added contiguously (interleaving CV kinds is unsupported)");
 kindCount[cvType] += nValues;
 }
 vIdx += nValues;
 }
 unwrapAtomsUser_.assign(cvAtomSet.begin(), cvAtomSet.end());
 }

 int cvValueIdx = 0; // running CV value index (2 per PATH, 1 per others)
 for (int i = 0; i < numSpecs; i++) {
 int cvType;
 vector<int> atoms;
 vector<double> params;
 force.getCollectiveVariableInfo(i, cvType, atoms, params);
 if (cvType == GluedForce::CV_DISTANCE) {
 if (plan_.numDistanceCVs == 0) plan_.distanceFirstCVIndex = cvValueIdx;
 distanceUserAtoms_.push_back(atoms[0]);
 distanceUserAtoms_.push_back(atoms[1]);
 plan_.numDistanceCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_ANGLE) {
 if (plan_.numAngleCVs == 0) plan_.angleFirstCVIndex = cvValueIdx;
 angleUserAtoms_.push_back(atoms[0]);
 angleUserAtoms_.push_back(atoms[1]);
 angleUserAtoms_.push_back(atoms[2]);
 plan_.numAngleCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_DIHEDRAL) {
 if (plan_.numDihedralCVs == 0) plan_.dihedralFirstCVIndex = cvValueIdx;
 dihedralUserAtoms_.push_back(atoms[0]);
 dihedralUserAtoms_.push_back(atoms[1]);
 dihedralUserAtoms_.push_back(atoms[2]);
 dihedralUserAtoms_.push_back(atoms[3]);
 plan_.numDihedralCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_COM_DISTANCE) {
 if (plan_.numCOMDistanceCVs == 0) plan_.comDistanceFirstCVIndex = cvValueIdx;
 // Contract (Python Force.add_com_distance): `atoms` holds all atom indices
 // of group1 followed by group2, and params[0] is the size of group1.
 // Per-atom masses come from the System -- the Python layer cannot supply
 // them -- so comDistanceMassData_ gets one entry per atom, matching the
 // length of comDistanceUserAtoms_. (Previously ng1 was misread from
 // atoms[0] and masses were taken from params, so comDistanceMassData_ was
 // sized by params instead of by atom count; on the CUDA platform that
 // mismatch crashed Context creation -- "Error uploading array
 // comDistanceMasses" -- for any COM group with more than one atom.)
 int ng1 = (int)std::lround(params.empty() ? 1.0 : params[0]);
 int totalAtoms = (int)atoms.size();
 comDistanceNGroup1_.push_back(ng1);
 comDistanceCVAtomCount_.push_back(totalAtoms);
 for (int a = 0; a < totalAtoms; a++) {
 comDistanceUserAtoms_.push_back(atoms[a]);
 comDistanceMassData_.push_back(system.getParticleMass(atoms[a]));
 }
 plan_.numCOMDistanceCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_GYRATION) {
 if (plan_.numGyrationCVs == 0) plan_.gyrationFirstCVIndex = cvValueIdx;
 gyrationNAtoms_.push_back((int)atoms.size());
 // Masses come from the System (one per atom), matching the COM-distance fix:
 // the Python layer cannot supply masses, so reading them from `params` left
 // gyrationMassData_ empty (size mismatch -> CUDA "Error uploading array" /
 // garbage totalMass -> NaN Rg). One entry per atom keeps the upload sized to
 // gyrationUserAtoms_.size().
 for (int a : atoms) {
 gyrationUserAtoms_.push_back(a);
 gyrationMassData_.push_back(system.getParticleMass(a));
 }
 plan_.numGyrationCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_COORDINATION) {
 if (plan_.numCoordCVs == 0) plan_.coordFirstCVIndex = cvValueIdx;
 int nA = atoms[0];
 int totalAtoms = (int)atoms.size() - 1;
 coordNGroup1_.push_back(nA);
 coordCVAtomCount_.push_back(totalAtoms);
 for (int a = 1; a <= totalAtoms; a++)
 coordUserAtoms_.push_back(atoms[a]);
 for (int p = 0; p < 3; p++)
 coordParamData_.push_back(params[p]);
 plan_.numCoordCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_RMSD) {
 if (plan_.numRMSDCVs == 0) plan_.rmsdFirstCVIndex = cvValueIdx;
 int n = (int)atoms.size();
 rmsdNAtoms_.push_back(n);
 for (int a : atoms) rmsdUserAtoms_.push_back(a);
 for (double v : params) rmsdRefPosData_.push_back((float)v);
 plan_.numRMSDCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PATH) {
 // params[0]=lambda, params[1]=N_frames, params[2..]=N*M*3 ref coords
 // Produces 2 CV values: s (progress) at cvValueIdx, z (dist) at cvValueIdx+1
 if (plan_.numPathCVs == 0) plan_.pathFirstCVIndex = cvValueIdx;
 int M = (int)atoms.size();
 int N = (int)params[1];
 pathNAtoms_.push_back(M);
 pathNFrames_.push_back(N);
 pathLambdaData_.push_back((float)params[0]);
 for (int a : atoms) pathUserAtoms_.push_back(a);
 for (int p = 2; p < (int)params.size(); p++)
 pathRefPosData_.push_back((float)params[p]);
 plan_.numPathCVs++;
 cvValueIdx += 2;
 } else if (cvType == GluedForce::CV_EXPRESSION) {
 // No atom Jacobian — gradient propagates through CV-level chain rule in execute()
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PYTORCH) {
 // PyTorch CV — CPU-intermediary, populates jacobian at runtime
 PyTorchCVPlan pt;
 pt.outputCVIndex = cvValueIdx;
 pt.numAtoms = (int)atoms.size();
 pt.userAtoms = atoms;
 pt.gpuAtomIdx.resize(pt.numAtoms, 0);
 pytorchCVPlans_.push_back(std::move(pt));
 pytorchNAtoms_.push_back((int)atoms.size());
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_POSITION) {
 // single atom, single component
 if (plan_.numPositionCVs == 0) plan_.positionFirstCVIndex = cvValueIdx;
 positionUserAtoms_.push_back(atoms[0]);
 positionComponentData_.push_back((int)params[0]);
 plan_.numPositionCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_DRMSD) {
 // flat pair list; params = reference distances
 if (plan_.numDRMSDCVs == 0) plan_.drmsdFirstCVIndex = cvValueIdx;
 int nPairs = (int)atoms.size() / 2;
 drmsdNPairs_.push_back(nPairs);
 for (int a : atoms) drmsdUserPairAtoms_.push_back(a);
 for (double d : params) drmsdRefDistData_.push_back((float)d);
 plan_.numDRMSDCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_CONTACTMAP) {
 // flat pair list; params per pair = [r0, nn, mm, w]
 if (plan_.numContactMapCVs == 0) plan_.contactMapFirstCVIndex = cvValueIdx;
 int nPairs = (int)atoms.size() / 2;
 contactMapNPairs_.push_back(nPairs);
 for (int a : atoms) contactMapUserPairAtoms_.push_back(a);
 for (int p = 0; p < nPairs; p++) {
 contactMapParamData_.push_back((float)params[4*p]); // r0
 contactMapParamData_.push_back((float)params[4*p + 1]); // nn
 contactMapParamData_.push_back((float)params[4*p + 2]); // mm
 contactMapParamData_.push_back((float)params[4*p + 3]); // w
 }
 plan_.numContactMapCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PLANE) {
 // 3 atoms [a,b,c]; params[0]=component (0/1/2)
 if (plan_.numPlaneCVs == 0) plan_.planeFirstCVIndex = cvValueIdx;
 planeUserAtoms_.push_back(atoms[0]);
 planeUserAtoms_.push_back(atoms[1]);
 planeUserAtoms_.push_back(atoms[2]);
 planeComponentData_.push_back((int)params[0]);
 plan_.numPlaneCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PROJECTION) {
 // 2 atoms [a,b]; params[0..2]=[nx,ny,nz] direction
 if (plan_.numProjectionCVs == 0) plan_.projectionFirstCVIndex = cvValueIdx;
 projectionUserAtoms_.push_back(atoms[0]);
 projectionUserAtoms_.push_back(atoms[1]);
 // Store pre-normalized direction
 double nx = params[0], ny = params[1], nz = params[2];
 double nlen = sqrt(nx*nx + ny*ny + nz*nz);
 double invNlen = (nlen > 1e-10) ? (1.0/nlen) : 1.0;
 projectionDirData_.push_back((float)(nx * invNlen));
 projectionDirData_.push_back((float)(ny * invNlen));
 projectionDirData_.push_back((float)(nz * invNlen));
 plan_.numProjectionCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_VOLUME) {
 // no atoms; periodic system only; 0 Jacobian entries
 if (plan_.numVolumeCVs == 0) plan_.volumeFirstCVIndex = cvValueIdx;
 plan_.numVolumeCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_CELL) {
 // no atoms; params[0]=component (0=|a|, 1=|b|, 2=|c|)
 if (plan_.numCellCVs == 0) plan_.cellFirstCVIndex = cvValueIdx;
 cellComponentData_.push_back((int)params[0]);
 plan_.numCellCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_DIPOLE) {
 // atoms=group; params=[q0..qN-1, component (0=x,1=y,2=z,3=|μ|)]
 if (plan_.numDipoleCVs == 0) plan_.dipoleFirstCVIndex = cvValueIdx;
 int N = (int)atoms.size();
 dipoleNAtoms_.push_back(N);
 for (int a : atoms) dipoleUserAtoms_.push_back(a);
 // PLUMED-style charge neutralization: subtract the group-mean charge so the dipole of
 // a non-neutral group is taken about its center (gauge/origin-independent). For a neutral
 // group (Sum q = 0) this is a no-op. The neutralized charges feed both the value and the
 // Jacobian (the kernel just reads charges[]).
 double qsum = 0.0;
 for (int j = 0; j < N; j++) qsum += params[j];
 double ctot = (N > 0) ? qsum / (double)N : 0.0;
 for (int j = 0; j < N; j++) dipoleChargeData_.push_back((float)(params[j] - ctot));
 dipoleComponentData_.push_back((int)params[N]);
 plan_.numDipoleCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PCA) {
 // atoms=group; params=[mean_x0,y0,z0..., ev_x0,y0,z0...] (6N floats)
 if (plan_.numPCACVs == 0) plan_.pcaFirstCVIndex = cvValueIdx;
 int N = (int)atoms.size();
 pcaNAtoms_.push_back(N);
 for (int a : atoms) pcaUserAtoms_.push_back(a);
 for (int j = 0; j < 3*N; j++) pcaRefPosData_.push_back((float)params[j]);
 for (int j = 0; j < 3*N; j++) pcaEigvecData_.push_back((float)params[3*N + j]);
 plan_.numPCACVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_SECONDARY_STRUCTURE) {
 // atoms=backbone list (5 per residue: N,CA,CB,C,O); params = [subtype, r0 (nm)] or
 // [subtype, r0, n, m] (switch exponents, default 8/12)
 if (plan_.numSecStrCVs == 0) plan_.secStrFirstCVIndex = cvValueIdx;
 int N = (int)atoms.size();
 secStrNAtoms_.push_back(N);
 for (int a : atoms) secStrUserAtoms_.push_back(a);
 secStrParamData_.push_back((float)params[0]); // subtype
 secStrParamData_.push_back((float)params[1]); // r0
 secStrParamData_.push_back(params.size() >= 4 ? (float)params[2] : 8.0f);  // n (PLUMED NN)
 secStrParamData_.push_back(params.size() >= 4 ? (float)params[3] : 12.0f); // m (PLUMED MM)
 plan_.numSecStrCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_PUCKERING) {
 // ring atoms in sequential order (5 or 6); params[0]=ring_size, params[1]=component
 if (plan_.numPuckeringCVs == 0) plan_.puckerFirstCVIndex = cvValueIdx;
 puckerNAtoms_.push_back((int)atoms.size());
 for (int a : atoms) puckerUserAtoms_.push_back(a);
 puckerParamData_.push_back((float)params[0]); // ring size
 puckerParamData_.push_back((float)params[1]); // component
 plan_.numPuckeringCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_ERMSD) {
 // eRMSD for RNA — 3*N atoms, params=[N, cutoff, G_ref_4D...]
 // G_ref has 4 values per ordered pair (i,j), i≠j: total 4*N*(N-1) values.
 if (plan_.numErmsdCVs == 0) plan_.ermsdFirstCVIndex = cvValueIdx;
 int N = (int)(params[0] + 0.5);
 ermsdNRes_.push_back(N);
 for (int a : atoms) ermsdUserAtoms_.push_back(a); // 3*N atoms
 ermsdCutoffData_.push_back((float)params[1]); // cutoff
 int nPairs = N*(N-1); // all ordered pairs
 for (int p = 0; p < 4*nPairs; p++)
 ermsdRefGData_.push_back((float)params[2 + p]);
 plan_.numErmsdCVs++;
 cvValueIdx += 1;
 } else if (cvType == GluedForce::CV_ENERGY) {
 // Total unbiased potential energy U (OPES multithermal). No atoms/params; the
 // value + per-atom Jacobian (-F) come from a linked inner context in execute().
 if (plan_.numEnergyCVs == 0) plan_.energyFirstCVIndex = cvValueIdx;
 plan_.numEnergyCVs++;
 cvValueIdx += 1;
 }
 }

 // Jacobian entry counts:
 // distance: 2/CV, angle: 3/CV, dihedral: 4/CV
 // COM-distance / gyration / coordination: sum(atoms per CV)
 int comDistanceTotalAtoms = (int)comDistanceUserAtoms_.size();
 int gyrationTotalAtoms = (int)gyrationUserAtoms_.size();
 int coordTotalAtoms = (int)coordUserAtoms_.size();
 int rmsdTotalAtoms = (int)rmsdUserAtoms_.size();
 // Path: 2 Jacobian entries per atom per CV (one for s, one for z)
 int pathTotalAtoms = (int)pathUserAtoms_.size();

 int pytorchTotalAtoms = 0;
 for (int n : pytorchNAtoms_) pytorchTotalAtoms += n;

 int drmsdTotalPairs = (int)drmsdUserPairAtoms_.size() / 2;
 int contactMapTotalPairs = (int)contactMapUserPairAtoms_.size() / 2;

 plan_.distanceFirstJacEntry = 0;
 plan_.angleFirstJacEntry = 2 * plan_.numDistanceCVs;
 plan_.dihedralFirstJacEntry = plan_.angleFirstJacEntry + 3 * plan_.numAngleCVs;
 plan_.comDistanceFirstJacEntry = plan_.dihedralFirstJacEntry + 4 * plan_.numDihedralCVs;
 plan_.gyrationFirstJacEntry = plan_.comDistanceFirstJacEntry + comDistanceTotalAtoms;
 plan_.coordFirstJacEntry = plan_.gyrationFirstJacEntry + gyrationTotalAtoms;
 plan_.rmsdFirstJacEntry = plan_.coordFirstJacEntry + coordTotalAtoms;
 plan_.pathFirstJacEntry = plan_.rmsdFirstJacEntry + rmsdTotalAtoms;
 plan_.pytorchFirstJacEntry = plan_.pathFirstJacEntry + 2 * pathTotalAtoms;
 plan_.positionFirstJacEntry = plan_.pytorchFirstJacEntry + pytorchTotalAtoms;
 plan_.drmsdFirstJacEntry = plan_.positionFirstJacEntry + plan_.numPositionCVs;
 plan_.contactMapFirstJacEntry = plan_.drmsdFirstJacEntry + 2 * drmsdTotalPairs;
 plan_.planeFirstJacEntry = plan_.contactMapFirstJacEntry + 2 * contactMapTotalPairs;
 int dipoleTotalAtoms = (int)dipoleUserAtoms_.size();
 int pcaTotalAtoms = (int)pcaUserAtoms_.size();

 plan_.projectionFirstJacEntry = plan_.planeFirstJacEntry + 3 * plan_.numPlaneCVs;
 plan_.dipoleFirstJacEntry = plan_.projectionFirstJacEntry + 2 * plan_.numProjectionCVs;
 plan_.pcaFirstJacEntry = plan_.dipoleFirstJacEntry + dipoleTotalAtoms;

 // Compute SS total windows (30 Jacobian entries per window)
 int secStrTotalWindows = 0;
 for (int c = 0; c < plan_.numSecStrCVs; c++) {
 int subtype = (int)secStrParamData_[4*c];
 int N = secStrNAtoms_[c];
 // Alpha: N/5 backbone atoms per residue, sliding by 1 residue
 // Beta: stride-30 windows
 secStrTotalWindows += (subtype == 0) ? (N/5 - 5) : (N / 30);
 }
 plan_.secStrTotalWindows = secStrTotalWindows;
 plan_.secStrFirstJacEntry = plan_.pcaFirstJacEntry + pcaTotalAtoms;
 // puckering — N ring atoms per CV (N=5 or 6)
 int puckerTotalAtoms = (int)puckerUserAtoms_.size();
 plan_.puckerFirstJacEntry = plan_.secStrFirstJacEntry + secStrTotalWindows * 30;
 // eRMSD — 6*N*(N-1) Jacobian entries per CV (all ordered pairs)
 int ermsdTotalJac = 0;
 for (int c = 0; c < plan_.numErmsdCVs; c++) {
 int N = ermsdNRes_[c];
 ermsdTotalJac += 6 * N * (N-1);
 }
 plan_.ermsdFirstJacEntry = plan_.puckerFirstJacEntry + puckerTotalAtoms;
 // Energy CV: numParticles Jacobian entries per CV (one per atom, dU/dx = -F).
 plan_.energyFirstJacEntry = plan_.ermsdFirstJacEntry + ermsdTotalJac;
 plan_.numJacEntries = plan_.energyFirstJacEntry
                       + plan_.numEnergyCVs * system.getNumParticles();
 // Volume and Cell have no atom Jacobian entries

 // Assign jacOffset to each PyTorchCVPlan
 {
 int offset = plan_.pytorchFirstJacEntry;
 for (auto& pt : pytorchCVPlans_) {
 pt.jacOffset = offset;
 offset += pt.numAtoms;
 }
 }

 plan_.cvValues.initialize<double>(cc_, numCVs, "cvValues");
 // Readable before the first evaluation (getLastCVValues): no value yet, not old memory.
 plan_.cvValues.upload(vector<double>(numCVs, std::numeric_limits<double>::quiet_NaN()));
 plan_.cvBiasGradients.initialize<double>(cc_, numCVs, "cvBiasGradients");
 cc_.addAutoclearBuffer(plan_.cvBiasGradients);

 if (plan_.numJacEntries > 0) {
 plan_.jacobianAtomIdx.initialize<int>(cc_, plan_.numJacEntries, "jacobianAtomIdx");
 plan_.jacobianGradsX.initialize<float>(cc_, plan_.numJacEntries, "jacobianGradsX");
 plan_.jacobianGradsY.initialize<float>(cc_, plan_.numJacEntries, "jacobianGradsY");
 plan_.jacobianGradsZ.initialize<float>(cc_, plan_.numJacEntries, "jacobianGradsZ");
 plan_.jacobianCvIdx.initialize<int>(cc_, plan_.numJacEntries, "jacobianCvIdx");
 }

 if (plan_.numDistanceCVs > 0)
 plan_.distanceAtoms.initialize<int>(cc_, 2 * plan_.numDistanceCVs, "distanceAtoms");
 if (plan_.numAngleCVs > 0)
 plan_.angleAtoms.initialize<int>(cc_, 3 * plan_.numAngleCVs, "angleAtoms");
 if (plan_.numDihedralCVs > 0)
 plan_.dihedralAtoms.initialize<int>(cc_, 4 * plan_.numDihedralCVs, "dihedralAtoms");

 if (plan_.numCOMDistanceCVs > 0) {
 int N = plan_.numCOMDistanceCVs;
 plan_.comDistanceAtomOffsets.initialize<int>(cc_, 2*N+1, "comDistanceAtomOffsets");
 plan_.comDistanceAtoms.initialize<int>(cc_, comDistanceTotalAtoms, "comDistanceAtoms");
 plan_.comDistanceMasses.initialize<double>(cc_, comDistanceTotalAtoms, "comDistanceMasses");
 plan_.comDistanceTotalMasses.initialize<double>(cc_, 2*N, "comDistanceTotalMasses");

 // Build interleaved offsets and compute total masses (masses don't change with reorder)
 vector<int> offsets(2*N+1);
 vector<double> totMasses(2*N);
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 int ng1 = comDistanceNGroup1_[c];
 int total = comDistanceCVAtomCount_[c];
 int ng2 = total - ng1;
 offsets[2*c] = cursor;
 offsets[2*c+1] = cursor + ng1;
 double m1 = 0, m2 = 0;
 for (int j = 0; j < ng1; j++) m1 += comDistanceMassData_[cursor + j];
 for (int j = ng1; j < total; j++) m2 += comDistanceMassData_[cursor + j];
 totMasses[2*c] = m1;
 totMasses[2*c+1] = m2;
 cursor += total;
 }
 offsets[2*N] = cursor;
 plan_.comDistanceAtomOffsets.upload(offsets);
 plan_.comDistanceMasses.upload(comDistanceMassData_);
 plan_.comDistanceTotalMasses.upload(totMasses);
 }

 if (plan_.numGyrationCVs > 0) {
 int N = plan_.numGyrationCVs;
 plan_.gyrationAtomOffsets.initialize<int>(cc_, N+1, "gyrationAtomOffsets");
 plan_.gyrationAtoms.initialize<int>(cc_, gyrationTotalAtoms, "gyrationAtoms");
 plan_.gyrationMasses.initialize<double>(cc_, gyrationTotalAtoms, "gyrationMasses");
 plan_.gyrationTotalMasses.initialize<double>(cc_, N, "gyrationTotalMasses");

 vector<int> offsets(N+1);
 vector<double> totMasses(N);
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 offsets[c] = cursor;
 double m = 0;
 for (int j = 0; j < gyrationNAtoms_[c]; j++)
 m += gyrationMassData_[cursor + j];
 totMasses[c] = m;
 cursor += gyrationNAtoms_[c];
 }
 offsets[N] = cursor;
 plan_.gyrationAtomOffsets.upload(offsets);
 plan_.gyrationMasses.upload(gyrationMassData_);
 plan_.gyrationTotalMasses.upload(totMasses);
 }

 if (plan_.numCoordCVs > 0) {
 int N = plan_.numCoordCVs;
 plan_.coordAtomOffsets.initialize<int>(cc_, 2*N+1, "coordAtomOffsets");
 plan_.coordAtoms.initialize<int>(cc_, coordTotalAtoms, "coordAtoms");
 plan_.coordParams.initialize<double>(cc_, 3*N, "coordParams");
 plan_.coordEntryCV.initialize<int>(cc_, coordTotalAtoms, "coordEntryCV");
 plan_.coordContactCounts.initialize<double>(cc_, coordTotalAtoms, "coordContactCounts");

 vector<int> offsets(2*N+1), entryCV;
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 int nA = coordNGroup1_[c];
 int total = coordCVAtomCount_[c];
 offsets[2*c] = cursor;
 offsets[2*c+1] = cursor + nA;
 cursor += total;
 entryCV.insert(entryCV.end(), total, c);
 }
 offsets[2*N] = cursor;
 plan_.coordAtomOffsets.upload(offsets);
 plan_.coordEntryCV.upload(entryCV);
 plan_.coordParams.upload(coordParamData_);
 }

 if (plan_.numRMSDCVs > 0) {
 int N = plan_.numRMSDCVs;
 plan_.rmsdAtomOffsets.initialize<int>(cc_, N+1, "rmsdAtomOffsets");
 plan_.rmsdAtoms.initialize<int>(cc_, rmsdTotalAtoms, "rmsdAtoms");
 plan_.rmsdRefPos.initialize<float>(cc_, 3*rmsdTotalAtoms, "rmsdRefPos");

 vector<int> offsets(N+1);
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 offsets[c] = cursor;
 cursor += rmsdNAtoms_[c];
 }
 offsets[N] = cursor;
 plan_.rmsdAtomOffsets.upload(offsets);
 plan_.rmsdRefPos.upload(rmsdRefPosData_);
 }

 if (plan_.numPathCVs > 0) {
 int N = plan_.numPathCVs;
 plan_.pathAtomOffsets.initialize<int>(cc_, N+1, "pathAtomOffsets");
 plan_.pathAtoms.initialize<int>(cc_, pathTotalAtoms, "pathAtoms");

 // refOffsets[c] = cumulative N_i*M_i before CV c (in atoms, not floats)
 vector<int> atomOffsets(N+1), refOffsets(N+1);
 vector<float> paramsVec;
 int aCursor = 0, rCursor = 0;
 for (int c = 0; c < N; c++) {
 atomOffsets[c] = aCursor;
 refOffsets[c] = rCursor;
 paramsVec.push_back(pathLambdaData_[c]);
 paramsVec.push_back((float)pathNFrames_[c]);
 aCursor += pathNAtoms_[c];
 rCursor += pathNFrames_[c] * pathNAtoms_[c];
 }
 atomOffsets[N] = aCursor;
 refOffsets[N] = rCursor;

 int totalRefAtoms = rCursor;
 plan_.pathRefOffsets.initialize<int>(cc_, N+1, "pathRefOffsets");
 plan_.pathRefPos.initialize<float>(cc_, 3*totalRefAtoms, "pathRefPos");
 plan_.pathParams.initialize<float>(cc_, 2*N, "pathParams");

 plan_.pathAtomOffsets.upload(atomOffsets);
 plan_.pathRefOffsets.upload(refOffsets);
 plan_.pathRefPos.upload(pathRefPosData_);
 plan_.pathParams.upload(paramsVec);
 }

 // Position CVs
 if (plan_.numPositionCVs > 0) {
 int N = plan_.numPositionCVs;
 plan_.positionAtoms.initialize<int>(cc_, N, "positionAtoms");
 plan_.positionComponents.initialize<int>(cc_, N, "positionComponents");
 plan_.positionComponents.upload(positionComponentData_);
 // positionAtoms are GPU-space indices; uploaded in rebuildGpuAtomIndices()
 }

 // DRMSD CVs
 if (plan_.numDRMSDCVs > 0) {
 int N = plan_.numDRMSDCVs;
 int totalPairs = (int)drmsdUserPairAtoms_.size() / 2;
 plan_.drmsdPairOffsets.initialize<int>(cc_, N+1, "drmsdPairOffsets");
 plan_.drmsdAtomPairs.initialize<int>(cc_, 2*totalPairs, "drmsdAtomPairs");
 plan_.drmsdRefDists.initialize<float>(cc_, totalPairs, "drmsdRefDists");

 vector<int> offsets(N+1);
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 offsets[c] = cursor;
 cursor += drmsdNPairs_[c];
 }
 offsets[N] = cursor;
 plan_.drmsdPairOffsets.upload(offsets);
 plan_.drmsdRefDists.upload(drmsdRefDistData_);
 // drmsdAtomPairs uploaded in rebuildGpuAtomIndices()
 }

 // ContactMap CVs
 if (plan_.numContactMapCVs > 0) {
 int N = plan_.numContactMapCVs;
 int totalPairs = (int)contactMapUserPairAtoms_.size() / 2;
 plan_.contactMapPairOffsets.initialize<int>(cc_, N+1, "contactMapPairOffsets");
 plan_.contactMapAtomPairs.initialize<int>(cc_, 2*totalPairs, "contactMapAtomPairs");
 plan_.contactMapParams.initialize<float>(cc_, 4*totalPairs, "contactMapParams");

 vector<int> offsets(N+1);
 int cursor = 0;
 for (int c = 0; c < N; c++) {
 offsets[c] = cursor;
 cursor += contactMapNPairs_[c];
 }
 offsets[N] = cursor;
 plan_.contactMapPairOffsets.upload(offsets);
 plan_.contactMapParams.upload(contactMapParamData_);
 // contactMapAtomPairs uploaded in rebuildGpuAtomIndices()
 }

 // Plane CVs
 if (plan_.numPlaneCVs > 0) {
 int N = plan_.numPlaneCVs;
 plan_.planeAtoms.initialize<int>(cc_, 3*N, "planeAtoms");
 plan_.planeComponents.initialize<int>(cc_, N, "planeComponents");
 plan_.planeComponents.upload(planeComponentData_);
 // planeAtoms uploaded in rebuildGpuAtomIndices()
 }

 // Projection CVs
 if (plan_.numProjectionCVs > 0) {
 int N = plan_.numProjectionCVs;
 plan_.projectionAtoms.initialize<int>(cc_, 2*N, "projectionAtoms");
 plan_.projectionDirs.initialize<float>(cc_, 3*N, "projectionDirs");
 plan_.projectionDirs.upload(projectionDirData_);
 // projectionAtoms uploaded in rebuildGpuAtomIndices()
 }

 // Cell CVs
 if (plan_.numCellCVs > 0) {
 int N = plan_.numCellCVs;
 plan_.cellComponents.initialize<int>(cc_, N, "cellComponents");
 plan_.cellComponents.upload(cellComponentData_);
 } else {
 // Always allocate at least 1 to avoid zero-size buffer in the combined kernel
 plan_.cellComponents.initialize<int>(cc_, 1, "cellComponents");
 }

 // Dipole CVs
 if (plan_.numDipoleCVs > 0) {
 int N = plan_.numDipoleCVs;
 vector<int> offsets(N + 1);
 int cursor = 0;
 for (int c = 0; c < N; c++) { offsets[c] = cursor; cursor += dipoleNAtoms_[c]; }
 offsets[N] = cursor;
 plan_.dipoleAtomOffsets.initialize<int>(cc_, N+1, "dipoleAtomOffsets");
 plan_.dipoleAtomOffsets.upload(offsets);
 plan_.dipoleAtoms.initialize<int>(cc_, dipoleTotalAtoms, "dipoleAtoms");
 plan_.dipoleCharges.initialize<float>(cc_, dipoleTotalAtoms, "dipoleCharges");
 plan_.dipoleCharges.upload(dipoleChargeData_);
 plan_.dipoleComponents.initialize<int>(cc_, N, "dipoleComponents");
 plan_.dipoleComponents.upload(dipoleComponentData_);
 // dipoleAtoms uploaded in rebuildGpuAtomIndices()
 }

 // PCA CVs
 if (plan_.numPCACVs > 0) {
 int N = plan_.numPCACVs;
 vector<int> offsets(N + 1);
 int cursor = 0;
 for (int c = 0; c < N; c++) { offsets[c] = cursor; cursor += pcaNAtoms_[c]; }
 offsets[N] = cursor;
 plan_.pcaAtomOffsets.initialize<int>(cc_, N+1, "pcaAtomOffsets");
 plan_.pcaAtomOffsets.upload(offsets);
 plan_.pcaAtoms.initialize<int>(cc_, pcaTotalAtoms, "pcaAtoms");
 plan_.pcaRefPos.initialize<float>(cc_, 3*pcaTotalAtoms, "pcaRefPos");
 plan_.pcaRefPos.upload(pcaRefPosData_);
 plan_.pcaEigvec.initialize<float>(cc_, 3*pcaTotalAtoms, "pcaEigvec");
 plan_.pcaEigvec.upload(pcaEigvecData_);
 // pcaAtoms uploaded in rebuildGpuAtomIndices()
 }

 // Secondary structure CVs
 if (plan_.numSecStrCVs > 0) {
 int numSsCVs = plan_.numSecStrCVs;
 int totalAtoms = (int)secStrUserAtoms_.size();

 // Build atom offsets (prefix sum of atom counts per CV)
 vector<int> atomOff(numSsCVs + 1);
 {
 int cursor = 0;
 for (int c = 0; c < numSsCVs; c++) {
 atomOff[c] = cursor;
 cursor += secStrNAtoms_[c];
 }
 atomOff[numSsCVs] = cursor;
 }

 // Build window offsets (prefix sum of window counts per CV)
 vector<int> winOff(numSsCVs + 1);
 {
 int cursor = 0;
 for (int c = 0; c < numSsCVs; c++) {
 winOff[c] = cursor;
 int subtype = (int)secStrParamData_[4*c];
 int N = secStrNAtoms_[c];
 // MUST match the kernel's numWindows and the Jacobian sizing (secStrTotalWindows):
 // alpha = N/5 - 5 windows, beta = N/30. Using (N-5)/(N/6) here over-counted the
 // per-CV base offset ~5x and overran the Jacobian arrays for >1 SS CV.
 cursor += (subtype == 0) ? (N/5 - 5) : (N / 30);
 }
 winOff[numSsCVs] = cursor;
 }

 plan_.secStrAtomOffsets.initialize<int>(cc_, numSsCVs + 1, "secStrAtomOffsets");
 plan_.secStrAtomOffsets.upload(atomOff);
 plan_.secStrWindowOffsets.initialize<int>(cc_, numSsCVs + 1, "secStrWindowOffsets");
 plan_.secStrWindowOffsets.upload(winOff);
 plan_.secStrAtoms.initialize<int>(cc_, totalAtoms, "secStrAtoms");
 plan_.secStrParams.initialize<float>(cc_, 4 * numSsCVs, "secStrParams");
 plan_.secStrParams.upload(secStrParamData_);
 // One GPU thread per window: map each window to its CV, and hold the
 // per-window switch values that cvSecondaryStructureSum adds up.
 {
 int totalWin = winOff[numSsCVs];
 vector<int> winCV(totalWin);
 for (int c = 0; c < numSsCVs; c++)
 for (int gw = winOff[c]; gw < winOff[c + 1]; gw++) winCV[gw] = c;
 plan_.secStrWindowCV.initialize<int>(cc_, totalWin, "secStrWindowCV");
 plan_.secStrWindowCV.upload(winCV);
 plan_.secStrWindowVals.initialize<double>(cc_, totalWin, "secStrWindowVals");
 }
 // secStrAtoms uploaded in rebuildGpuAtomIndices()
 }

 // Puckering CVs
 if (plan_.numPuckeringCVs > 0) {
 int numP = plan_.numPuckeringCVs;
 vector<int> aOff(numP + 1, 0);
 for (int c = 0; c < numP; c++) aOff[c+1] = aOff[c] + puckerNAtoms_[c];
 plan_.puckerAtomOffsets.initialize<int>(cc_, numP + 1, "puckerAtomOffsets");
 plan_.puckerAtomOffsets.upload(aOff);
 plan_.puckerAtoms.initialize<int>(cc_, (int)puckerUserAtoms_.size(), "puckerAtoms");
 plan_.puckerParams.initialize<float>(cc_, 2 * numP, "puckerParams");
 plan_.puckerParams.upload(puckerParamData_);
 // puckerAtoms uploaded in rebuildGpuAtomIndices()
 }

 // eRMSD CVs
 if (plan_.numErmsdCVs > 0) {
 int numE = plan_.numErmsdCVs;
 vector<int> aOff(numE+1,0), jOff(numE+1,0), gOff(numE+1,0), nRes(numE);
 for (int c = 0; c < numE; c++) {
 int N = ermsdNRes_[c];
 nRes[c] = N;
 aOff[c+1] = aOff[c] + 3*N;
 jOff[c+1] = jOff[c] + 6*N*(N-1);  // all ordered pairs
 gOff[c+1] = gOff[c] + 4*N*(N-1);  // 4D G-vectors, all ordered pairs
 }
 plan_.ermsdAtomOffsets.initialize<int>(cc_, numE+1, "ermsdAtomOffsets");
 plan_.ermsdAtomOffsets.upload(aOff);
 plan_.ermsdJacOffsets.initialize<int>(cc_, numE+1, "ermsdJacOffsets");
 plan_.ermsdJacOffsets.upload(jOff);
 plan_.ermsdRefGOffsets.initialize<int>(cc_, numE+1, "ermsdRefGOffsets");
 plan_.ermsdRefGOffsets.upload(gOff);
 plan_.ermsdNRes.initialize<int>(cc_, numE, "ermsdNRes");
 plan_.ermsdNRes.upload(nRes);
 plan_.ermsdAtoms.initialize<int>(cc_, aOff[numE], "ermsdAtoms");
 plan_.ermsdRefG.initialize<float>(cc_, (int)ermsdRefGData_.size(), "ermsdRefG");
 plan_.ermsdRefG.upload(ermsdRefGData_);
 plan_.ermsdCutoffs.initialize<float>(cc_, numE, "ermsdCutoffs");
 plan_.ermsdCutoffs.upload(ermsdCutoffData_);
 // ermsdAtoms uploaded in rebuildGpuAtomIndices()
 }

 // Unwrapped-position mirror for the atoms read by CVs (see header comment).
 if (!unwrapAtomsUser_.empty()) {
 int nU = (int)unwrapAtomsUser_.size();
 unwrapAtomsGPU_.initialize<int>(cc_, nU, "gluedUnwrapAtoms");
 unwrapOffsetsGPU_.initialize<int>(cc_, 4*nU, "gluedUnwrapOffsets");
 unwrappedPosq_.initialize(cc_, cc_.getPaddedNumAtoms(), cc_.getPosq().getElementSize(),
 "gluedUnwrappedPosq");
 unwrapOffsetsHost_.assign(4*nU, 0);
 unwrapOffsetsDirty_ = true;
 }

 rebuildGpuAtomIndices();
 *atomOrderDirty_ = false;
}

// Keeps a device-side inverse atom-order map (user atom -> GPU slot) in sync with a
// ComputeContext's atom reordering. Used for the CV_ENERGY inner context so the
// copyState kernel can place each outer atom into the right inner GPU slot. Identical
// to OpenMM's CommonCalcCustomCVForceKernel::ReorderListener.
namespace {
class EnergyReorderListener : public ComputeContext::ReorderListener {
public:
    EnergyReorderListener(ComputeContext& cc, ArrayInterface& invAtomOrder)
        : cc_(cc), invAtomOrder_(invAtomOrder) {}
    void execute() override {
        std::vector<int> invOrder(cc_.getPaddedNumAtoms());
        const std::vector<int>& order = cc_.getAtomIndex();
        for (int i = 0; i < (int) order.size(); i++)
            invOrder[order[i]] = i;
        invAtomOrder_.upload(invOrder);
    }
private:
    ComputeContext& cc_;
    ArrayInterface& invAtomOrder_;
};
} // anonymous namespace

// Default: the common layer cannot read platform-specific PlatformData. The Cuda and
// OpenCL kernel subclasses override this; reaching here means an energy CV was added on
// a platform with no device-resident inner context.
ComputeContext& CommonCalcGluedForceKernel::getInnerComputeContext(ContextImpl& innerContext) {
    throw OpenMMException("GluedForce: CV_ENERGY requires the CUDA or OpenCL platform");
}

// Canonical description of everything that determines the layout and meaning
// of the bias state, hashed (FNV-1a, 64-bit) so a checkpoint can be refused
// when the force it is restored into differs from the one that wrote it.
static unsigned long long configurationHash(const GluedForce& force) {
    std::ostringstream text;
    text << std::setprecision(17)
         << force.getTemperature() << ':' << force.usesPeriodicBoundaryConditions();
    for (int i = 0; i < force.getNumCollectiveVariableSpecs(); ++i) {
        int type;
        vector<int> atoms;
        vector<double> params;
        force.getCollectiveVariableInfo(i, type, atoms, params);
        text << "|CV:" << type << ':' << atoms.size();
        for (int a : atoms) text << ':' << a;
        text << ':' << params.size();
        for (double x : params) text << ':' << x;
        if (type == GluedForce::CV_EXPRESSION) {
            string expression;
            vector<int> inputs;
            force.getExpressionCVInfo(i, expression, inputs);
            text << ':' << expression;
        }
        if (type == GluedForce::CV_PYTORCH)
            text << ':' << force.getPyTorchCVModelPath(i);
    }
    for (int i = 0; i < force.getNumBiases(); ++i) {
        int type;
        vector<int> cvs, intParams;
        vector<double> params;
        force.getBiasInfo(i, type, cvs, params, intParams);
        text << "|BIAS:" << type << ':' << cvs.size();
        for (int c : cvs) text << ':' << c;
        text << ':' << params.size();
        for (double x : params) text << ':' << x;
        text << ':' << intParams.size();
        for (size_t j = 0; j < intParams.size(); ++j) {
            // The OPES kernel capacity may be raised on restart.
            bool capacity = (type == GluedForce::BIAS_OPES && j == 2);
            text << ':' << (capacity ? 0 : intParams[j]);
        }
    }
    unsigned long long hash = 14695981039346656037ULL;
    for (unsigned char c : text.str()) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void CommonCalcGluedForceKernel::initialize(const System& system,
 const GluedForce& force) {
 ContextSelector selector(cc_);
 forceGroupFlag_ = 1 << force.getForceGroup();
 configurationHash_ = configurationHash(force);
 testForceMode_ = force.getTestForceMode();
 testForceScale_ = force.getTestForceScale();
 testBiasGradients_ = force.getTestBiasGradients();

 // test kernel (always compiled — cheap NVRTC call at startup)
 ComputeProgram testProg = cc_.compileProgram(kTestForceKernelSrc, {});
 testForceKernel_ = testProg->createKernel("applyTestForce");
 testForceKernel_->addArg(cc_.getPosq());
 testForceKernel_->addArg(cc_.getAtomIndexArray());
 testForceKernel_->addArg(cc_.getLongForceBuffer());
 testForceKernel_->addArg(cc_.getPaddedNumAtoms());
 testForceKernel_->addArg(cc_.getNumAtoms());
 testForceKernel_->addArg(); // 5: mode
 testForceKernel_->addArg(); // 6: scale
 testForceKernel_->addArg(); // 7: boxSize \
 testForceKernel_->addArg(); // 8: invBoxSize | setPeriodicBoxArgs(cc_,k,7)
 testForceKernel_->addArg(); // 9: boxVecX |
 testForceKernel_->addArg(); // 10: boxVecY |
 testForceKernel_->addArg(); // 11: boxVecZ /
 // Note: OpenMM 8.5.1 requires one extra placeholder beyond the 11 PBC
 // args (indices 0-11 = 12 params) because addPrimitiveArg in 8.5.1 uses
 // arrayArgs.size() as the index, and arrayArgs and primitiveArgs can
 // diverge by one element under certain kernel compilation paths.
 testForceKernel_->addArg(); // 12: spare (ensures primitiveArgs.size()>=12)

 // CV kernels only when CVs are present
 if (force.getNumCollectiveVariableSpecs() > 0) {
 buildPlan(system, force);

 compileCVKernels(force);
 setupBiases(force);
 }
}

double CommonCalcGluedForceKernel::execute(ContextImpl& context,
 bool includeForces,
 bool includeEnergy) {
 // test path — short-circuits the CV pipeline
 if (testForceMode_ != 0) {
 ContextSelector selector(cc_);
 testForceKernel_->setArg(5, testForceMode_);
 testForceKernel_->setArg(6, testForceScale_);
 setPeriodicBoxArgs(cc_, testForceKernel_, 7);
 testForceKernel_->execute(cc_.getNumAtoms());
 return 0.0;
 }

 if (plan_.numCVs == 0)
 return 0.0;

 ContextSelector selector(cc_);
 evaluateCVs(context);

 // cvBiasGradients is registered with addAutoclearBuffer — already zeroed by OpenMM.
 // Only upload when test mode supplies explicit gradient values.
 if (!testBiasGradients_.empty())
 plan_.cvBiasGradients.upload(testBiasGradients_);

 // Force evaluation never commits history: energy queries, minimization and
 // rejected trial moves must leave adaptive biases untouched (see updateState()).
 double biasEnergy = evaluateBiases(context, includeEnergy, false);

 // expression CV gradient propagation (reverse dep order).
 // Must run unconditionally — even in testBiasGradients_ mode, the test sets
 // gradients on the expression CV output and expects them to propagate to inputs.
 for (int ei = (int)expressionCVPlans_.size()-1; ei >= 0; ei--)
 if (expressionCVPlans_[ei].numInputs > 0)
 expressionCVPlans_[ei].propKernel->execute(1);

 if (plan_.numJacEntries > 0)
 scatterKernel_->execute(plan_.numJacEntries);

 return biasEnergy;
}

void CommonCalcGluedForceKernel::evaluateCVs(ContextImpl& context) {
 // Refresh GPU atom indices if the atom order changed: OpenMM's periodic
 // Hilbert-sort reorder, or a restored checkpoint (which replaces the order
 // without raising getAtomsWereReordered(); the listener catches both).
 if (*atomOrderDirty_ || cc_.getAtomsWereReordered()) {
 *atomOrderDirty_ = false;
 rebuildGpuAtomIndices();
 }

 // Push box vectors to CV kernels only when the box has actually changed.
 // For NVE/NVT (no barostat) this fires exactly once (first step); for NPT it
 // fires at most once per barostat interval (typically every 25 steps).
 {
 Vec3 a, b, c;
 cc_.getPeriodicBoxVectors(a, b, c);
 if (boxArgsNeedUpdate_ || a != lastBoxA_ || b != lastBoxB_ || c != lastBoxC_) {
 lastBoxA_ = a; lastBoxB_ = b; lastBoxC_ = c;
 boxArgsNeedUpdate_ = false;
 int periodic = plan_.periodic ? 1 : 0;
 if (plan_.numDistanceCVs > 0) {
 setPeriodicBoxArgs(cc_, distanceKernel_, 11);
 distanceKernel_->setArg(16, periodic);
 }
 if (plan_.numAngleCVs > 0) {
 setPeriodicBoxArgs(cc_, angleKernel_, 11);
 angleKernel_->setArg(16, periodic);
 }
 if (plan_.numDihedralCVs > 0) {
 setPeriodicBoxArgs(cc_, dihedralKernel_, 11);
 dihedralKernel_->setArg(16, periodic);
 }
 if (plan_.numCOMDistanceCVs > 0) {
 setPeriodicBoxArgs(cc_, comDistanceKernel_, 14);
 comDistanceKernel_->setArg(19, periodic);
 }
 if (plan_.numGyrationCVs > 0) {
 setPeriodicBoxArgs(cc_, gyrationKernel_, 14);
 // Gyration is computed from unwrapped coordinates (see
 // refreshUnwrappedPositions), where folding displacements from the
 // centre of mass back into the box would be wrong for any group
 // spanning more than half a box length, so the kernel's minimum-image
 // step stays off.
 gyrationKernel_->setArg(19, (int)0);
 }
 if (plan_.numCoordCVs > 0) {
 setPeriodicBoxArgs(cc_, coordKernel_, 14);
 coordKernel_->setArg(19, periodic);
 }
 if (plan_.numRMSDCVs > 0) {
 setPeriodicBoxArgs(cc_, rmsdKernel_, 13);
 rmsdKernel_->setArg(18, periodic);
 }
 if (plan_.numPathCVs > 0) {
 setPeriodicBoxArgs(cc_, pathKernel_, 15);
 pathKernel_->setArg(20, periodic);
 }
 if (plan_.numDRMSDCVs > 0) {
 setPeriodicBoxArgs(cc_, drmsdKernel_, 13);
 drmsdKernel_->setArg(18, periodic);
 }
 if (plan_.numContactMapCVs > 0) {
 setPeriodicBoxArgs(cc_, contactMapKernel_, 13);
 contactMapKernel_->setArg(18, periodic);
 }
 if (plan_.numPlaneCVs > 0) {
 setPeriodicBoxArgs(cc_, planeKernel_, 12);
 planeKernel_->setArg(17, periodic);
 }
 if (plan_.numProjectionCVs > 0) {
 setPeriodicBoxArgs(cc_, projectionKernel_, 12);
 projectionKernel_->setArg(17, periodic);
 }
 if (plan_.numVolumeCVs > 0 || plan_.numCellCVs > 0)
 setPeriodicBoxArgs(cc_, volumeCellKernel_, 6);
 if (plan_.numSecStrCVs > 0) {
 setPeriodicBoxArgs(cc_, secStrKernel_, 15);
 secStrKernel_->setArg(20, periodic);
 }
 }
 }

 // Unwrap the coordinates of CV atoms (no-op while nothing has been wrapped).
 refreshUnwrappedPositions();

 if (plan_.numDistanceCVs > 0)
 distanceKernel_->execute(plan_.numDistanceCVs);
 if (plan_.numAngleCVs > 0)
 angleKernel_->execute(plan_.numAngleCVs);
 if (plan_.numDihedralCVs > 0)
 dihedralKernel_->execute(plan_.numDihedralCVs);
 if (plan_.numCOMDistanceCVs > 0)
 comDistanceKernel_->execute(plan_.numCOMDistanceCVs * groupThreads_, groupThreads_);
 if (plan_.numGyrationCVs > 0)
 gyrationKernel_->execute(plan_.numGyrationCVs * groupThreads_, groupThreads_);
 if (plan_.numCoordCVs > 0) {
 coordKernel_->execute((int)coordUserAtoms_.size());
 coordSumKernel_->execute(plan_.numCoordCVs);
 }
 if (plan_.numRMSDCVs > 0)
 rmsdKernel_->execute(plan_.numRMSDCVs);
 if (plan_.numPathCVs > 0)
 pathKernel_->execute(plan_.numPathCVs);
 if (plan_.numPositionCVs > 0)
 positionKernel_->execute(plan_.numPositionCVs);
 if (plan_.numDRMSDCVs > 0)
 drmsdKernel_->execute(plan_.numDRMSDCVs);
 if (plan_.numContactMapCVs > 0)
 contactMapKernel_->execute(plan_.numContactMapCVs);
 if (plan_.numPlaneCVs > 0)
 planeKernel_->execute(plan_.numPlaneCVs);
 if (plan_.numProjectionCVs > 0)
 projectionKernel_->execute(plan_.numProjectionCVs);
 if (plan_.numVolumeCVs > 0 || plan_.numCellCVs > 0)
 volumeCellKernel_->execute(1);
 if (plan_.numDipoleCVs > 0) {
 dipoleKernel_->execute(plan_.numDipoleCVs);
 }
 if (plan_.numPCACVs > 0) {
 pcaKernel_->execute(plan_.numPCACVs);
 }
 if (plan_.numSecStrCVs > 0) {
 secStrKernel_->execute(plan_.secStrTotalWindows);   // one thread per window
 secStrSumKernel_->execute(plan_.numSecStrCVs);
 }
 if (plan_.numPuckeringCVs > 0) {
 puckerKernel_->execute(plan_.numPuckeringCVs);
 }
 if (plan_.numErmsdCVs > 0) {
 ermsdKernel_->execute(plan_.numErmsdCVs);
 }


 // PyTorch CV evaluation.
 // GPU-native path (primary): extract kernel gathers positions into a GPU buffer;
 // torch runs entirely on the OpenMM CUDA stream via CUDAStreamGuard; backward
 // gradient is D2D-copied to gradBufGPU; deinterleave kernel scatters it into jacXYZ.
 // CPU-intermediary fallback: used when the GPU-native buffers aren't initialized
 // (non-CUDA platform) — downloads posq, runs torch on CPU, uploads results.
 if (!pytorchCVPlans_.empty()) {
#ifdef GLUED_HAS_TORCH
 void* rawStream = getNativeCudaStream();
 if (rawStream != nullptr && pytorchCVPlans_[0].posBufGPU.isInitialized()) {
 // === GPU-native path ===
 // All operations are enqueued on the same CUDA stream (OpenMM's queue
 // and torch ops via CUDAStreamGuard), so they are automatically serialized.
 cudaStream_t stream = static_cast<cudaStream_t>(rawStream);
 auto torchStream = c10::cuda::getStreamFromExternal(
 stream, c10::cuda::current_device());
 c10::cuda::CUDAStreamGuard guard(torchStream);

 for (auto& pt : pytorchCVPlans_) {
 // 1. Gather positions into flat float buffer on GPU
 pt.extractKernel->execute(pt.numAtoms);

 // 2. Zero-copy CUDA tensor wrapping posBufGPU
 void* posBufPtr = getComputeArrayDevPtr(pt.posBufGPU);
 auto opts = torch::TensorOptions()
 .dtype(torch::kFloat32)
 .device(torch::kCUDA, c10::cuda::current_device());
 auto input = torch::from_blob(posBufPtr, {pt.numAtoms, 3}, opts)
 .clone() // D2D copy → leaf tensor
 .requires_grad_(true);

 // 3. Forward pass on the shared CUDA stream
 auto* module = static_cast<torch::jit::script::Module*>(pt.model.get());
 module->to(input.device());
 auto output = module->forward({input}).toTensor().squeeze();
 if (output.numel() != 1 || !output.requires_grad())
     throw OpenMMException("Torch CV must return one differentiable scalar");

 // 4. Write scalar CV value D2D: cast to float64 on GPU then
 // cudaMemcpyAsync directly into the cvValues slot — no CPU touch,
 // no stream sync. .to(kFloat64) is a no-op if the model already
 // outputs double; otherwise it enqueues a cast kernel on the stream.
 {
 auto output_d = output.to(torch::kFloat64);
 char* cvBase = reinterpret_cast<char*>(getComputeArrayDevPtr(plan_.cvValues));
 cudaMemcpyAsync(cvBase + pt.outputCVIndex * sizeof(double),
                 output_d.data_ptr<double>(),
                 sizeof(double), cudaMemcpyDeviceToDevice, stream);
 }

 // 5. Backward pass on the shared CUDA stream
 output.backward();
 if (!input.grad().defined() || input.grad().sizes() != input.sizes())
     throw OpenMMException("Torch CV has no input gradient or an invalid gradient shape");
 auto grad = input.grad().contiguous();

 // 6. D2D copy interleaved gradient into gradBufGPU on the same stream.
 // Stream serialization ensures deinterleavKernel (step 7) sees the
 // completed copy; no explicit sync needed.
 void* gradBufPtr = getComputeArrayDevPtr(pt.gradBufGPU);
 cudaMemcpyAsync(gradBufPtr, grad.data_ptr<float>(),
 static_cast<size_t>(pt.numAtoms) * 3 * sizeof(float),
 cudaMemcpyDeviceToDevice, stream);

 // 7. Deinterleave gradient into separate XYZ Jacobian arrays
 pt.deinterleavKernel->execute(pt.numAtoms);
 }
 } else {
 // === CPU-intermediary fallback ===
 // Flush GPU queue so posq reflects the current step's positions.
 cc_.flushQueue();
 vector<mm_float4> posqAll(cc_.getPaddedNumAtoms());
 if (cc_.getUseDoublePrecision()) {
 vector<mm_double4> precise(cc_.getPaddedNumAtoms());
 currentCVPositions().download(precise);
 for (size_t i = 0; i < precise.size(); ++i)
 posqAll[i] = mm_float4((float)precise[i].x, (float)precise[i].y, (float)precise[i].z, 0);
 } else {
 currentCVPositions().download(posqAll);
 }

 for (auto& pt : pytorchCVPlans_) {
 vector<float> posCPU(pt.numAtoms * 3);
 for (int i = 0; i < pt.numAtoms; i++) {
 int g = pt.gpuAtomIdx[i];
 posCPU[3*i] = posqAll[g].x;
 posCPU[3*i+1] = posqAll[g].y;
 posCPU[3*i+2] = posqAll[g].z;
 }
 auto input = torch::from_blob(posCPU.data(), {pt.numAtoms, 3},
 torch::TensorOptions().dtype(torch::kFloat32))
 .clone()
 .requires_grad_(true);
 auto* module = static_cast<torch::jit::script::Module*>(pt.model.get());
 module->to(input.device());
 auto output = module->forward({input}).toTensor().squeeze();
 if (output.numel() != 1 || !output.requires_grad())
     throw OpenMMException("Torch CV must return one differentiable scalar");
 double cvVal = output.item<double>();
 plan_.cvValues.uploadSubArray(&cvVal, pt.outputCVIndex, 1);
 output.backward();
 if (!input.grad().defined() || input.grad().sizes() != input.sizes())
     throw OpenMMException("Torch CV has no input gradient or an invalid gradient shape");
 auto grad = input.grad().contiguous();
 const float* gdata = grad.data_ptr<float>();
 vector<float> gx(pt.numAtoms), gy(pt.numAtoms), gz(pt.numAtoms);
 for (int i = 0; i < pt.numAtoms; i++) {
 gx[i] = gdata[3*i];
 gy[i] = gdata[3*i+1];
 gz[i] = gdata[3*i+2];
 }
 plan_.jacobianGradsX.uploadSubArray(gx.data(), pt.jacOffset, pt.numAtoms);
 plan_.jacobianGradsY.uploadSubArray(gy.data(), pt.jacOffset, pt.numAtoms);
 plan_.jacobianGradsZ.uploadSubArray(gz.data(), pt.jacOffset, pt.numAtoms);
 }
 }
#else
 throw OpenMMException(
 "GLUED: PyTorch CVs require the CUDA platform compiled with libtorch "
 "(GLUED_HAS_TORCH). Rebuild GLUED with CUDA and libtorch available.");
#endif
 }

 // === CV_ENERGY (OPES multithermal): U and dU/dx = -F from the linked inner context ===
 // The inner context holds the System MINUS this GluedForce, so its potential energy is
 // the UNBIASED total PE U and its forces are the unbiased F (self-excluding by
 // construction). Fully device-to-device: positions are copied outer->inner with a GPU
 // kernel, the inner context evaluates U/F on the GPU (calcForcesAndEnergy), and the inner
 // long force buffer is copied straight into the energy CV's Jacobian (grads = -F) with a
 // second GPU kernel — no posq/force round-trip through the host. U is the scalar energy
 // reduction returned by calcForcesAndEnergy (naturally a host value). Runs after the
 // geometric/pytorch CV values and BEFORE bias eval (which reads cvValues[energyFirstCVIndex]).
 // The inner context shares the outer CUDA context (createLinkedContext), so the active
 // ContextSelector(cc_) above also covers the inner kernels.
 if (plan_.numEnergyCVs > 0 && innerContextImpl_ != nullptr) {
 int Np = cc_.getNumAtoms();
 ComputeContext& cc2 = getInnerComputeContext(*innerContextImpl_);

 // One-time setup: device-side inner reorder map + the two copy kernels (compiled
 // against the outer context, like the scatter kernel). Deferred to first execute()
 // because the inner ComputeContext does not exist at initialize() time.
 if (!energyDeviceInitialized_) {
 energyDeviceInitialized_ = true;
 if (!innerInvAtomOrder_.isInitialized())
 innerInvAtomOrder_.initialize<int>(cc_, cc_.getPaddedNumAtoms(), "gluedInnerInvAtomOrder");
 EnergyReorderListener* listener = new EnergyReorderListener(cc2, innerInvAtomOrder_);
 cc2.addReorderListener(listener);   // cc2 takes ownership
 listener->execute();                // populate before the first copyState
 ComputeProgram prog = cc_.compileProgram(kEnergyCopyKernelSrc, {});
 energyCopyStateKernel_ = prog->createKernel("energyCopyState");
 energyCopyStateKernel_->addArg(cc_.getPosq());
 energyCopyStateKernel_->addArg(cc2.getPosq());
 if (cc_.getUseMixedPrecision()) {
 energyCopyStateKernel_->addArg(cc_.getPosqCorrection());
 energyCopyStateKernel_->addArg(cc2.getPosqCorrection());
 }
 energyCopyStateKernel_->addArg(cc_.getAtomIndexArray());
 energyCopyStateKernel_->addArg(innerInvAtomOrder_);
 energyCopyStateKernel_->addArg(Np);
 energyCopyStateKernel_->addArg();                           // spare (8.5.1 alignment fix)
 energyCopyForcesKernel_ = prog->createKernel("energyCopyForces");
 energyCopyForcesKernel_->addArg(cc2.getLongForceBuffer());  // 0
 energyCopyForcesKernel_->addArg(cc2.getAtomIndexArray());   // 1
 energyCopyForcesKernel_->addArg(plan_.jacobianGradsX);      // 2
 energyCopyForcesKernel_->addArg(plan_.jacobianGradsY);      // 3
 energyCopyForcesKernel_->addArg(plan_.jacobianGradsZ);      // 4
 energyCopyForcesKernel_->addArg(Np);                        // 5
 energyCopyForcesKernel_->addArg(cc2.getPaddedNumAtoms());   // 6
 energyCopyForcesKernel_->addArg((int) 0);                   // 7: baseEntry (per-CV)
 energyCopyForcesKernel_->addArg();                          // spare (8.5.1 alignment fix)
 }

 // Sync the inner box, push positions, evaluate on the GPU, copy forces back.
 Vec3 ba, bb, bc;
 context.getPeriodicBoxVectors(ba, bb, bc);
 innerContextImpl_->setPeriodicBoxVectors(ba, bb, bc);
 for (const auto& parameter : innerContextImpl_->getParameters())
     innerContextImpl_->setParameter(parameter.first, context.getParameter(parameter.first));
 cc2.reorderAtoms();                       // keeps innerInvAtomOrder_ current via listener
 energyCopyStateKernel_->execute(Np);
 double U = innerContextImpl_->calcForcesAndEnergy(true, true, -1);   // all force groups
 for (int e = 0; e < plan_.numEnergyCVs; e++) {
 plan_.cvValues.uploadSubArray(&U, plan_.energyFirstCVIndex + e, 1);
 energyCopyForcesKernel_->setArg(7, plan_.energyFirstJacEntry + e * Np);
 energyCopyForcesKernel_->execute(Np);
 }
 }

 // expression CV eval (reads cvValues of inputs, writes cvValues of output + partials)
 for (auto& ep : expressionCVPlans_)
 ep.evalKernel->execute(1);
}

double CommonCalcGluedForceKernel::evaluateBiases(ContextImpl& context,
 bool includeEnergy, bool commitHistory) {
 // Skip when testBiasGradients_ is set (unit tests supply gradients directly).
 if (!testBiasGradients_.empty())
 return 0.0;
 double biasEnergy = 0.0;
 for (auto& h : harmonicBiases_) {
 h.evalKernel->execute(1);
 }
 // Use context.getStepCount() rather than lastKnownStep_.
 // getState(getEnergy=True) calls execute() WITHOUT calling updateContextState()
 // first, so lastKnownStep_ would be stale (set at step N-1, not N) after
 // the step count is incremented by the Verlet kernel's execute.
 double currentStepForBias = (double)context.getStepCount();
 for (auto& mv : movingRestraintBiases_) {
 if (currentStepForBias != mv.lastStep) {
 mv.lastStep = currentStepForBias;
 mv.evalKernel->setArg(5, currentStepForBias);
 }
 mv.evalKernel->execute(1);
 }
 for (auto& o : opesBiases_) {
 // numKernels is GPU-resident in o.numKernelsGPU — no setArg needed.
 o.evalKernel->execute(1);
 }
 for (auto& a : abmdBiases_) {
 a.evalKernel->setArg(9, commitHistory ? 1 : 0);
 a.evalKernel->execute(1);
 }
 for (auto& m : metaDGridBiases_) {
 m.evalKernel->execute(1);
 }
 for (auto& pb : pbmetaDGridBiases_) {
 for (auto& m : pb.subGrids)
 m.evalKernel->execute(1);  // pbmetaDSubgridEval → localEnergy[d], localGrad[d]
 pb.combineKernel->execute(1); // log-sum-exp → biasEnergies[combinedSlot], softmaxWeights
 }
 for (auto& m : externalGridBiases_) {
 m.evalKernel->execute(1);
 }
 for (auto& lin : linearBiases_) {
 lin.evalKernel->execute(1);
 }
 for (auto& wall : wallBiases_) {
 wall.evalKernel->execute(1);
 }
 for (auto& oe : opesExpandedBiases_)
 oe.evalKernel->execute(1);
 // Extended Lagrangian: evaluate coupling (s is GPU-resident).
 // On first execute() call, s is uninitialized — seed it from current cvValues.
 for (auto& el : extLagBiases_) {
 el.evalKernel->setArg(8, el.initialized ? 1 : 0);
 el.evalKernel->execute(1);
 }
 // EDS: evaluate linear bias (lambda is GPU-resident).
 for (auto& eds : edsBiases_)
 eds.evalKernel->execute(1);
 // MaxEnt: evaluate linear bias (lambda is GPU-resident).
 for (auto& mx : maxentBiases_)
 mx.evalKernel->execute(1);

 // OPES multithermal: expand the CV_ENERGY over the β-ladder on the GPU. The eval
 // kernel reads the GPU-resident U (cvValues[energyCvIdx], filled by the device energy
 // path above), writes the force factor dV/dU into cvBiasGradients[energyCvIdx]
 // (auto-cleared this step) and the bias value V into its biasEnergies slot; the
 // chain-rule scatter then applies dV/dU·F via the energy CV's single Jacobian (-F).
 for (auto& mt : multithermalBiases_) {
 mt.evalKernel->setArg(10, enthalpyOffset(mt));
 mt.evalKernel->execute(1);
 }

 // D2H only when energy reporting is requested — MetaD height and OPES neff
 // are now fully GPU-resident and no longer need this mirror every step.
 if (includeEnergy && !plan_.biasEnergiesCPU.empty()) {
 plan_.biasEnergies.download(plan_.biasEnergiesCPU);
 for (double e : plan_.biasEnergiesCPU) biasEnergy += e;
 }
 return biasEnergy;
}

double CommonCalcGluedForceKernel::enthalpyOffset(const MultithermalBias& mt) {
 if (mt.pressure == 0.0)
 return 0.0;
 Vec3 a, b, c;
 cc_.getPeriodicBoxVectors(a, b, c);
 return mt.pressure * a[0] * b[1] * c[2];
}

bool CommonCalcGluedForceKernel::hasHistory() const {
 return !opesBiases_.empty() || !abmdBiases_.empty() || !metaDGridBiases_.empty() ||
 !pbmetaDGridBiases_.empty() || !opesExpandedBiases_.empty() || !extLagBiases_.empty() ||
 !edsBiases_.empty() || !maxentBiases_.empty() || !multithermalBiases_.empty();
}

bool CommonCalcGluedForceKernel::updateState(ContextImpl& context,
 long long step) {
 // Always track the step count — used by moving restraint in execute().
 lastKnownStep_ = step;
 // A moving restraint changes the potential every step even without history.
 bool changed = !movingRestraintBiases_.empty();
 if (step == lastUpdateStep_ || plan_.numCVs == 0 || !hasHistory())
 return changed;
 lastUpdateStep_ = step;

 ContextSelector selector(cc_);

 // History is committed against the current coordinates, so re-evaluate CVs
 // and biases here rather than reuse the previous force evaluation (which may
 // have been at a trial configuration). Only steps that commit something pay
 // for the extra evaluation; a MetaD run with pace 500 evaluates once per 500
 // steps, while ABMD, extended-Lagrangian, EDS and adaptive OPES need it every
 // step.
 auto due = [&](int pace) { return pace > 0 && step % pace == 0; };
 bool needsEvaluation = !abmdBiases_.empty() || !extLagBiases_.empty() || !edsBiases_.empty();
 for (auto& o : opesBiases_) needsEvaluation = needsEvaluation || o.welfordKernel || due(o.pace);
 for (auto& oe : opesExpandedBiases_) needsEvaluation = needsEvaluation || due(oe.pace);
 for (auto& mt : multithermalBiases_) needsEvaluation = needsEvaluation || due(mt.pace);
 for (auto& m : metaDGridBiases_) needsEvaluation = needsEvaluation || due(m.pace);
 for (auto& pb : pbmetaDGridBiases_) needsEvaluation = needsEvaluation || due(pb.pace);
 for (auto& mx : maxentBiases_) needsEvaluation = needsEvaluation || due(mx.pace);
 if (needsEvaluation) {
 evaluateCVs(context);
 evaluateBiases(context, false, true);   // also commits ABMD's running minimum
 changed = changed || !abmdBiases_.empty();
 }

 // Adaptive OPES: accumulate the CV running variance once per step.
 for (auto& o : opesBiases_) {
 if (step > 0 && o.welfordKernel)
 o.welfordKernel->execute(1);
 }

 // Extended Lagrangian: one leapfrog step of the auxiliary coordinate (see extLagLeapfrog).
 if (!extLagBiases_.empty()) {
 double dt = context.getIntegrator().getStepSize();
 for (auto& el : extLagBiases_) {
 if (!el.initialized) {
 el.initSKernel->execute(1);
 el.initialized = true;
 continue;
 }
 if (dt != el.lastDt) {
 el.lastDt = dt;
 el.leapfrogKernel->setArg(6, dt);
 }
 el.leapfrogKernel->execute(1);
 }
 changed = true;
 }

 // EDS White-Voth: Welford accumulation every step; AdaGrad update every pace steps.
 for (auto& eds : edsBiases_) {
 int doUpdate = due(eds.pace) ? 1 : 0;
 if (doUpdate != eds.lastDoUpdate) {
 eds.lastDoUpdate = doUpdate;
 eds.updateStateKernel->setArg(10, doUpdate);
 }
 eds.updateStateKernel->execute(1);
 changed = changed || doUpdate;
 }

 // MaxEnt: update Lagrange multipliers every pace steps.
 for (auto& mx : maxentBiases_) {
 if (!due(mx.pace)) continue;
 mx.updateKernel->setArg(11, (double)(step / mx.pace));   // update count t
 mx.updateKernel->execute(1);
 changed = true;
 }

 // OPES: kernel deposition every pace steps — fully GPU-resident.
 // gatherDepositKernel reads cvValues and biasEnergies, updates the running
 // statistics and normalization on the GPU, and merges or appends a kernel.
 for (auto& o : opesBiases_) {
 if (step == 0 || !due(o.pace)) continue;
 o.gatherDepositKernel->execute(1);
 // The kernel signals a full table (no merge possible, no free slot) by
 // negating the allocation counter.
 vector<int> allocated(1);
 o.numAllocatedGPU.download(allocated);
 if (allocated[0] < 0) {
 o.numAllocatedGPU.upload(vector<int>{o.maxKernels});
 throw OpenMMException("GLUED: OPES kernel table is full; increase the maximum kernel count");
 }
 changed = true;
 }

 // OPES_EXPANDED: update logZ every pace steps — fully GPU-resident.
 for (auto& oe : opesExpandedBiases_) {
 if (step == 0 || !due(oe.pace)) continue;
 oe.updateLogZKernel->execute(1);
 changed = true;
 }

 // OPES multithermal: learn per-state ΔF_l every pace steps — fully GPU-resident.
 // The first due steps only observe the energy, until ΔF_l can be initialised from it;
 // at step 0 an already-initialised state (restored checkpoint, shared walker) is left
 // alone.
 for (auto& mt : multithermalBiases_) {
 if (!due(mt.pace)) continue;
 mt.updateDeltaFKernel->setArg(11, enthalpyOffset(mt));
 mt.updateDeltaFKernel->setArg(10, (int)(step == 0 ? 1 : 0));
 mt.updateDeltaFKernel->execute(1);
 changed = true;
 }

 // MetaD deposition (pace-gated) — fully GPU-resident.
 // gatherCVsKernel populates centerGPU; depositKernel reads biasEnergies[biasEnergyIdx]
 // to compute the well-tempered height internally — no CPU round-trip.
 for (auto& m : metaDGridBiases_) {
 if (step == 0 || !due(m.pace)) continue;
 m.gatherCVsKernel->execute(1);
 m.depositKernel->execute(m.totalGridPoints);
 m.numDeposited++;
 changed = true;
 }

 // PBMetaD deposition (pace-gated) — fully GPU-resident.
 for (auto& pb : pbmetaDGridBiases_) {
 if (step == 0 || !due(pb.pace)) continue;
 for (auto& m : pb.subGrids) {
 m.gatherCVsKernel->execute(1);
 m.depositKernel->execute(m.totalGridPoints);
 m.numDeposited++;
 }
 changed = true;
 }
 return changed;
}

void CommonCalcGluedForceKernel::getCurrentCVs(ContextImpl& context,
 vector<double>& values) {
 values = downloadCVValues();
}

vector<double> CommonCalcGluedForceKernel::getOPESMetrics(int biasIndex) {
    if (biasIndex < 0 || biasIndex >= (int)opesBiases_.size())
        throw OpenMM::OpenMMException("getOPESMetrics: biasIndex out of range");
    ContextSelector selector(cc_);
    OpesBias& o = opesBiases_[biasIndex];

    // Download all needed buffers.
    vector<double> sumUprobVec(1, 0.0);
    vector<double> sumWVec(1, 0.0);
    vector<double> swArr(2, 0.0);
    vector<int>    nkVec(1, 0);
    vector<double> stepVec(1, 0.0);
    o.logZGPU.download(sumUprobVec);   // misnamed: actually sum_uprob (linear)
    o.sumWeightsGPU.download(sumWVec);     // KDNorm = Σ exp(V/kT)
    o.logSumWGPU.download(swArr);          // {sum_w, sum_w2} for neff
    o.numKernelsGPU.download(nkVec);
    o.stepCountGPU.download(stepVec);

    int    nker    = nkVec[0];
    double sum_up  = sumUprobVec[0];
    double counter = stepVec[0];

    // Variant-dependent KDEnorm:
    //   METAD/uniform: KDEnorm = sum_weights = Σ exp(V/kT)
    //   EXPLORE:       KDEnorm = counter (plain unweighted)
    double KDEnorm = (o.variant == 2) ? counter : sumWVec[0];

    // PLUMED-style Zed: bounded normalization, ~order 1.
    double zed = (nker > 0 && KDEnorm > 0.0)
                 ? sum_up / (KDEnorm * (double)nker)
                 : 1.0;

    // PLUMED-style rct: kT · log(<w>) — same definition for all variants.
    // For EXPLORE this is computed identically; PLUMED still tracks sum_weights
    // as a diagnostic even though the bias formula uses counter.
    double rct = (counter > 0.0 && sumWVec[0] > 0.0)
                 ? o.kT * std::log(sumWVec[0] / counter)
                 : 0.0;

    // neff = (1+sum_w)^2/(1+sum_w2) — same definition in all variants.
    double sw  = swArr[0];
    double sw2 = swArr[1];
    double neff = (1.0 + sw) * (1.0 + sw) / (1.0 + sw2);

    return {zed, rct, (double)nker, neff};
}

long long CommonCalcGluedForceKernel::getNumOPESDeposits(int biasIndex) {
    if (biasIndex < 0 || biasIndex >= (int)opesBiases_.size())
        throw OpenMM::OpenMMException("getNumOPESDeposits: biasIndex out of range");
    ContextSelector selector(cc_);
    vector<double> counter(1);
    opesBiases_[biasIndex].stepCountGPU.download(counter);
    return (long long)counter[0] - 1;      // the counter starts at 1
}

vector<float> CommonCalcGluedForceKernel::getKernelSigmas(int biasIndex) {
    if (biasIndex < 0 || biasIndex >= (int)opesBiases_.size())
        return {};
    ContextSelector selector(cc_);
    OpesBias& o = opesBiases_[biasIndex];
    vector<int> nkVec(1, 0);
    o.numKernelsGPU.download(nkVec);
    int nk = nkVec[0];
    if (nk <= 0)
        return {};
    // The GPU sigma buffer is sized for maxKernels; download only the used
    // portion. ComputeArray.download fills a host vector to its full GPU
    // capacity, so we resize back to the live count afterwards. The GPU array is
    // double (M-OPESfloat); download as double, then narrow to the float return type.
    vector<double> sigmasD(o.kernelSigmas.getSize());
    o.kernelSigmas.download(sigmasD);
    size_t used = (size_t)nk * (size_t)o.numCVsBias;
    vector<float> sigmas(used);
    for (size_t i = 0; i < used; i++) sigmas[i] = (float)sigmasD[i];
    return sigmas;
}

vector<double> CommonCalcGluedForceKernel::downloadCVValues() {
 if (plan_.numCVs == 0)
 return {};
 ContextSelector selector(cc_);
 vector<double> values(plan_.numCVs);
 plan_.cvValues.download(values);
 return values;
}

void CommonCalcGluedForceKernel::downloadBiasForces(vector<Vec3>& forces,
 vector<double>& cvGradients) {
 ContextSelector selector(cc_);
 forces.assign(cc_.getNumAtoms(), Vec3());
 cvGradients.assign(plan_.numCVs, 0.0);
 if (plan_.numCVs == 0)
 return;
 plan_.cvBiasGradients.download(cvGradients);
 if (plan_.numJacEntries == 0)
 return;
 vector<int> gpuAtoms, cvIdx;
 vector<float> gx, gy, gz;
 plan_.jacobianAtomIdx.download(gpuAtoms);
 plan_.jacobianCvIdx.download(cvIdx);
 plan_.jacobianGradsX.download(gx);
 plan_.jacobianGradsY.download(gy);
 plan_.jacobianGradsZ.download(gz);
 const vector<int>& userAtom = cc_.getAtomIndex();
 const int energyBegin = plan_.energyFirstJacEntry;
 const int energyEnd = energyBegin + plan_.numEnergyCVs * cc_.getNumAtoms();
 for (int j = 0; j < plan_.numJacEntries; j++) {
 if (j >= energyBegin && j < energyEnd)
 continue;
 double g = cvGradients[cvIdx[j]];
 forces[userAtom[gpuAtoms[j]]] -= Vec3(g * gx[j], g * gy[j], g * gz[j]);
 }
}

double CommonCalcGluedForceKernel::downloadLastBias() {
 // Sum of all bias-energy slots = the total bias GLUED adds to the system
 // (OPES + walls/restraints), exactly as execute() reports it. The eval
 // kernels write these every force evaluation, so this read-back needs no
 // re-evaluation (and triggers no PyTorch autograd).
 if (!plan_.biasEnergies.isInitialized() || plan_.biasEnergies.getSize() == 0)
 return 0.0;
 ContextSelector selector(cc_);
 vector<double> e(plan_.biasEnergies.getSize());
 plan_.biasEnergies.download(e);
 double total = 0.0;
 for (double v : e)
 total += v;
 return total;
}

