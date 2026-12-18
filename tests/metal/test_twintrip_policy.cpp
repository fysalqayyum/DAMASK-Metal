// GPU policy cp_model_twintrip (cp_models_composite.h) in double on the CPU vs. the Fortran model
// (phase_mechanical_plastic_twintrip.f90) for synthetic states and stresses written by DAMASK with
// DAMASK_TWINTRIP_GOLDEN=<file> (plastic_twintrip_GPUadd): dependent state, homogenized stiffness, Fi,
// Lp, dLp/dMp, dotState, its diagonal; plus finite-difference check of the policy's dLp/dS (Voigt) and, with
// alpha_shape_strain, the accounting of the shape strain (shape_check).
// build: clang++ -std=c++17 -O2 -ffp-contract=off test_twintrip_policy.cpp
// usage: test_twintrip_policy <golden file>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "../../src/grid/metal/cp_models_composite.h"

struct Reader {
  FILE* f;
  template<typename T> void get(T* v, size_t n) { if (std::fread(v, sizeof(T), n, f) != n) { std::printf("short file\n"); std::exit(2); } }
};

static double rel(const double* a, const double* b, int n, double floor = 0.0) {                    // |a-b|/max(|b|,floor)
  double d = 0.0, s = 0.0;
  for (int k = 0; k < n; ++k) { d += (a[k]-b[k])*(a[k]-b[k]); s += b[k]*b[k]; }
  return std::sqrt(d) / std::max(std::sqrt(s), floor);
}

// Shape strain accounting (alpha_shape_strain): epsilon on one system of one plane is converted completely at a
// fixed stress chosen such that one variant forms; all other state is frozen. The integral of the shape strain
// part of Lp plus the shear the epsilon had supplied must equal f_alpha dev(d (x) n) of that variant.
template<class M>
static bool shape_check(const cp_twintrip_param& p_in, std::vector<double> X, double T) {
  static cp_twintrip_param p;
  p = p_in;
  const int k0 = 4, q0 = k0/3;
  const double F0 = 0.05, GE = std::sqrt(0.125);
  for (int k = 0; k < 12; ++k) X[M::iFR+k] = 0.0;
  X[M::iFR+k0] = F0;
  for (int q = 0; q < 4; ++q) X[M::iFA+q] = 0.0;
  if (M::GR) for (int q = 0; q < 4; ++q) X[M::iFG+q] = 0.0;
  p.C_bs = cp_to_pair(0.0); p.chi_alpha = cp_to_pair(1.0); p.k_growth = cp_to_pair(0.0); p.k_band = cp_to_pair(0.0); p.c_eps = cp_to_pair(0.0);   // epsilon route alone
  const double S[6] = {3.0e8, -1.0e8, 0.5e8, 0.7e8, -0.4e8, 0.2e8};
  double D[M::NDEP];
  M::template dependent<double>(p, X.data(), nullptr, T, D);                                        // kept fixed: constant Mp = j^2 S
  const double j2 = D[M::A1 ? int(M::dJ2) : 0], Vm = cp_ldJ<double>(p.V_mol), dVe = cp_ldJ<double>(p.Delta_V_eps);
  double u[6], ub = -1e300, us = -1e300;
  int vb = -1;
  for (int v = 0; v < 6; ++v) {                                                                     // work on the strain not yet supplied by epsilon
    u[v] = -Vm*dVe/3.0*j2*(S[0] + S[1] + S[2]);
    for (int k = 0; k < 6; ++k) u[v] += j2*S[k]*(cp_ldJ<double>(p.Ua[6*(v+6*q0)+k]) - Vm*GE*cp_ldJ<double>(p.Pv_tw[6*k0+k]));
    if (u[v] > ub) { us = ub; ub = u[v]; vb = v; } else if (u[v] > us) us = u[v];
  }
  if (!(ub - us > 1e-6*std::fabs(ub))) { std::printf("shape strain: no single best variant\n"); return false; }
  p.poly_n[2] = 0; p.poly[10] = cp_to_pair(0.5*(ub + us)); p.G_s = cp_to_pair((ub - us)/200.0);
  double I[9] = {0,0,0,0,0,0,0,0,0};
  std::vector<double> dX(M::ND);
  int steps = 0;
  for (; steps < 5000; ++steps) {
    const double wE = F0 - X[M::iFA+q0];
    if (wE < 1e-10*F0) break;
    M::template dot_state_dt<double>(p, S, X.data(), nullptr, D, T, 0.0, dX.data(), nullptr);
    const double rate = dX[M::iFA+q0];
    if (!(rate > 0.0)) { std::printf("shape strain: no conversion (rate %.3e)\n", rate); return false; }
    const double dt = 0.05*wE/rate;
    double L1[9], L0[9];
    p.shape = 1; M::template flow<double>(p, S, X.data(), nullptr, D, T, 0.0, L1, nullptr, 0);
    p.shape = 0; M::template flow<double>(p, S, X.data(), nullptr, D, T, 0.0, L0, nullptr, 0);
    p.shape = 1;
    for (int m = 0; m < 9; ++m) I[m] += (L1[m] - L0[m])*dt;
    X[M::iFA+q0] += rate*dt;
  }
  const double fa = X[M::iFA+q0];
  double Dv[9], tr, e = 0.0, s = 0.0;
  for (int m = 0; m < 9; ++m) Dv[m] = cp_ldJ<double>(p.Da[9*(vb+6*q0)+m]);
  tr = (Dv[0] + Dv[4] + Dv[8])/3.0; Dv[0] -= tr; Dv[4] -= tr; Dv[8] -= tr;
  for (int m = 0; m < 9; ++m) {
    e = std::max(e, std::fabs(I[m] + fa*GE*cp_ldJ<double>(p.P9_tw[9*k0+m]) - fa*Dv[m]));
    s = std::max(s, std::fabs(fa*Dv[m]));
  }
  std::printf("shape strain: epsilon %.3f -> alpha' %.6f in %d steps, variant %d, n.d %.4f, |transformation strain - f dev(d (x) n)| / max %.2e\n",
              F0, fa, steps, vb, 3.0*tr, e/s);
  return fa > 0.999999*F0 && e < 1e-9*s;
}

template<class M>
static int run(Reader& r, const int* dims, const std::vector<double>& C66, const std::vector<double>& blob,
               const std::vector<double>& atol) {
  static cp_twintrip_param p;
  const int ND = M::ND, nt = dims[0], nr = dims[1];
  if (ND != dims[10]) { std::printf("state size: policy %d, DAMASK %d\n", ND, dims[10]); return 1; }
  std::vector<double> pb(CP_BLOB_MAX, 0.0);                                                         // padded as in the bridge
  std::copy(blob.begin(), blob.end(), pb.begin());
  const int used = cp_twintrip_pack(dims, C66.data(), pb.data(), atol.data(), p);
  if (used < 0) { std::printf("blob: index out of range\n"); return 1; }
  if (used != int(blob.size())) { std::printf("blob: %zu values, dims need %d\n", blob.size(), used); return 1; }
  int ns_ = 0; r.get(&ns_, 1);
  if (ns_ < 0 || ns_ > 100000) { std::printf("invalid sample count %d\n", ns_); return 1; }
  double eD = 0, eC = 0, eJ = 0, eL = 0, eK = 0, eX = 0, eJd = 0, eFD = 0;
  int worst_X = -1, worst_s = -1;
  std::vector<double> X_last;
  double T_last = 0.0;
  for (int s = 0; s < ns_; ++s) {
    std::vector<double> X(ND), dotF(ND), JdF(ND), Dref(60 + nt + nr), Cref(36);
    double Mp[9], T, j, Lp_ref[9], K_ref[81];
    r.get(X.data(), ND); r.get(Mp, 9); r.get(&T, 1);
    r.get(Dref.data() + 36, 12); r.get(Dref.data() + 48, nt); r.get(Dref.data() + 48 + nt, nr); r.get(Dref.data() + 48 + nt + nr, 12);
    r.get(Cref.data(), 36); r.get(&j, 1); r.get(Lp_ref, 9); r.get(K_ref, 81); r.get(dotF.data(), ND); r.get(JdF.data(), ND);

    double D[M::NDEP];
    M::template dependent<double>(p, X.data(), nullptr, T, D);
    eD = std::max(eD, rel(D + 36, Dref.data() + 36, 24 + nt + nr));
    eC = std::max(eC, rel(D, Cref.data(), 36));
    const double j2m1 = cp_fi<M>::template j2m1<double>(p, X.data());
    eJ = std::max(eJ, std::fabs(std::sqrt(1.0 + j2m1) - j));
    double S[6], j2 = 1.0 + j2m1;                                                                   // S = Mp/j^2 (Voigt)
    for (int k = 0; k < 6; ++k) S[k] = 0.5*(Mp[CP_IDX(cp_voigt_i(k),cp_voigt_j(k))] + Mp[CP_IDX(cp_voigt_j(k),cp_voigt_i(k))]) / j2;
    double Lp[9], K[81], G[54];
    M::template flow<double>(p, S, X.data(), nullptr, D, T, 0.0, Lp, K, 2);
    for (int q = 0; q < 81; ++q) K[q] /= j2;                                                        // policy: dLp/dS = j^2 dLp/dMp
    double nL = 0; for (int k = 0; k < 9; ++k) nL += Lp_ref[k]*Lp_ref[k];
    eL = std::max(eL, rel(Lp, Lp_ref, 9, 1e-12));
    eK = std::max(eK, rel(K, K_ref, 81, 1e-30));
    std::vector<double> dX(ND);
    std::vector<float> Jd(ND);
    M::template dot_state_dt<double>(p, S, X.data(), nullptr, D, T, 0.0, dX.data(), Jd.data());
    for (int q = 0; q < ND; ++q) {
      double e = std::fabs(dX[q] - dotF[q]) / std::max(std::fabs(dotF[q]), 1e-12*std::max(1.0, std::fabs(X[q])));
      if (e > eX) { eX = e; worst_X = q; worst_s = s; }
      eJd = std::max(eJd, std::fabs(double(Jd[q]) - JdF[q]) / std::max(std::fabs(JdF[q]), 1e-6));
    }
    // dLp/dS (Voigt columns) vs central differences of the policy's Lp
    M::template flow<double>(p, S, X.data(), nullptr, D, T, 0.0, Lp, G, 1);
    double nS = 0; for (int k = 0; k < 6; ++k) nS += S[k]*S[k];
    const double h = 1e-6*std::sqrt(nS);
    double dmax = 0, gmax = 0;
    for (int c = 0; c < 6; ++c) {
      double Sp[6], Sm[6], Lpp[9], Lpm[9];
      for (int k = 0; k < 6; ++k) { Sp[k] = S[k]; Sm[k] = S[k]; }
      Sp[c] += h; Sm[c] -= h;
      M::template flow<double>(p, Sp, X.data(), nullptr, D, T, 0.0, Lpp, nullptr, 0);
      M::template flow<double>(p, Sm, X.data(), nullptr, D, T, 0.0, Lpm, nullptr, 0);
      for (int m = 0; m < 9; ++m) {
        double fd = (Lpp[m] - Lpm[m]) / (2*h);
        dmax = std::max(dmax, std::fabs(fd - G[m+9*c]));
        gmax = std::max(gmax, std::fabs(G[m+9*c]));
      }
    }
    if (gmax > 0) eFD = std::max(eFD, dmax/gmax);
    X_last = X; T_last = T;
  }
  std::printf("%d samples: dependent %.2e  C66 %.2e  j %.2e  Lp %.2e  dLp/dMp %.2e  dotState %.2e (entry %d, sample %d)  Jd %.2e  FD dLp/dS %.2e\n",
              ns_, eD, eC, eJ, eL, eK, eX, worst_X, worst_s, eJd, eFD);
  bool ok = eD < 1e-12 && eC < 1e-12 && eJ < 1e-14 && eL < 1e-12 && eK < 1e-11 && eX < 1e-10 && eJd < 1e-6 && eFD < 1e-4;
  if (p.shape && nr == 12 && ns_ > 0) ok = shape_check<M>(p, X_last, T_last) && ok;
  std::printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s <golden file>\n", argv[0]); return 2; }
  Reader r{std::fopen(argv[1], "rb")};
  if (!r.f) { std::printf("cannot open %s\n", argv[1]); return 2; }
  int dims[11], nb;
  r.get(dims, 11); r.get(&nb, 1);
  if (nb < 0 || nb > CP_BLOB_MAX || dims[10] < 0 || dims[10] > CP_TT_NDMAX) { std::printf("invalid golden file header\n"); return 2; }
  std::vector<double> C66(36), blob(nb), atol(dims[10]);
  r.get(C66.data(), 36); r.get(blob.data(), nb); r.get(atol.data(), dims[10]);
  std::printf("twintrip <%d,%d,%d,%d,%d,%d,%d,%d,%d> Reuss %d, state %d, blob %d\n",
              dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6], dims[7], dims[8], dims[9], dims[10], nb);
#define CP_TT_RUN(q1,q2,q3,q4,q5,q6,q7,q8,q9)                                                       \
  if (dims[0]==q1 && dims[1]==q2 && dims[2]==q3 && dims[3]==q4 && dims[4]==q5 && dims[5]==q6 && dims[6]==q7 \
      && dims[7]==q8 && dims[8]==q9) return run<cp_model_twintrip<q1,q2,q3,q4,q5,q6,q7,q8,q9>>(r, dims, C66, blob, atol);
  CP_TT_CASES(CP_TT_RUN)
#undef CP_TT_RUN
  std::printf("configuration not supported\n");
  return 1;
}
