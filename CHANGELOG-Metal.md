# Changelog of DAMASK-Metal

Versions are named `<DAMASK version>-metal.<n>`.

## Unreleased

### Added
- `kocksmecking` (experimental): new plasticity model, slip only. Power-law kinetics as `phenopowerlaw`,
  slip resistance g = g_0 + chi mu b sqrt(sum a_ab rho_b) and Kocks-Mecking evolution of the dislocation
  density per slip system, dot_rho = (sqrt(sum a_ab rho_b)/K - 2 y_c rho) |dot_gamma| / b (equations of
  Charpagne et al., Acta Mater. 215:117037, 2021). Keys `N_sl`, `dot_gamma_0_sl`, `n_sl`, `g_0_sl`, `b_sl`,
  `rho_0`, `K`, `y_c` (per slip family), `chi` (default 1), `mu`, `h_sl-sl` (a_ab), `atol_rho`, `atol_gamma`;
  outputs `rho_sl`, `g_sl`, `gamma_sl`. CPU and GPU (policy `cp_model_km`); non-Schmid law allowed.
  Example: `examples/config/phase/mechanical/plastic/kocksmecking_IN718-aged.yaml` (aged Inconel 718,
  Table 1 of that paper). Stock models are bit-identical to the previous build (pheno, phenotw and dtung
  at 16³, CPU and GPU).
- `tdt`: optional parent slip hardening by the total twin fraction, with the keys and law of
  `phenopowerlaw` (`c_1`, `c_2`, `f_sat_sl-tw`; defaults off), on the CPU and the GPU.
- `tdt`: optional solute pinning of parent slip (`xi_pin_sl` per slip family, `gamma_pin`; default off).
  The flow rule uses xi_eff = xi + xi_pin exp(-gamma/gamma_pin) per system, with gamma the accumulated
  shear of that system: an excess resistance that delays the onset of slip and is released by the
  system's own slip, which gives a yield point and a Lueders-type plateau. Hardening acts on xi unchanged.
  CPU and GPU. With pinning off, results are bit-identical to the previous build. CPU-GPU agreement
  is 4e-5 relative for gamma_pin = 0.01; a very sharp release (gamma_pin = 0.001) reaches 1e-3,
  limited by the state tolerance, so keep gamma_pin >= ~0.003.

- `twintrip`: sixteen options, CPU and GPU, each off by default (results then bit-identical):
  - `open_gate: true`: twins and epsilon also nucleate at tau >= tau_r, without the factor P_ncs;
  - `C_backstress` (Pa): the stresses of alpha' and of the other regions differ by C times the difference
    of their mean plastic strains, the average stress is unchanged; 6 more states, output `misfit`,
    tolerance `atol_misfit`;
  - `alpha_stress_driven: true`: the stress work of the best of the 6 alpha' variants of each epsilon plane
    enters the alpha' driving force; needs `n_alpha` (habit plane normal), `d_alpha` (shape strain) and
    `p_alpha` ({111} plane parallel to {110}alpha') of one variant, in the austenite lattice;
  - `chi_alpha` (0 to 1): alpha' also forms inside a single set of epsilon bands; share of the shear on the
    epsilon plane itself that counts next to the shear on the other planes;
  - `k_growth` (needs `alpha_stress_driven`): alpha' also grows from the epsilon/alpha' band on a {111} plane
    into the austenite, at a rate proportional to the austenite slip rate, the band fraction, the austenite
    left and the stress-dependent driving force factor summed over the 6 variants of the plane; 4 more
    states, output `f_growth` (the part of `f_alpha` formed in this way);
  - `alpha_shape_strain: true` (needs `alpha_stress_driven`): the deviatoric part of the shape strain of the
    alpha' variants enters Lp, for the epsilon route less the shear that the epsilon has supplied already, with
    the consistent tangent; all 6 variants of a plane then form at their own rate, so `k_alpha` has to be refitted;
    the volume part stays in the eigenstrain (`Delta_V_alpha`, which should agree with n.d of the shape strain);
  - `Delta_V_eps`: volume change of epsilon in the eigenstrain, and the work of the mean stress on it in the
    barrier of gamma->epsilon (Delta_G(T) - V_mol Delta_V_eps tr(sigma)/3), with the tangent term. Without alpha' such a phase runs on the CPU.
  - `f_gamma_min` (0 to < 0.5): retained austenite. The rates that use up austenite (twinning, gamma->epsilon,
    growth of alpha') fall linearly to zero between an austenite fraction of 2 `f_gamma_min` and `f_gamma_min`
    and are unchanged above. Without it a material point can transform completely, and the stress integration
    of a point with almost no austenite left can fail.
  - `k_GJ` with `sigma_GJ` (Pa): dislocation storage in the austenite from accommodating the volume change of
    new alpha' (Greenwood-Johnson), proportional to the alpha' rate and to max(1 - sigma_m/sigma_GJ, 0) with the
    mean stress sigma_m of the austenite, so it is larger in compression than in tension.
  - `f_site0` (needs `k_growth`): constant density of sites, added to the band fraction in the growth rate of
    alpha', so that alpha' can start on a plane without epsilon.
  - `k_band` with `a_band_0`, `m_band`, `chi_band`: slip bands as sites for alpha' (strain-induced nucleation
    without epsilon). A state per {111} plane holds the fraction of the plane in slip bands; it grows with the
    slip on that plane. alpha' forms at the bands or at their crossings, with the variants, driving force and
    shape strain of the growth. Output `f_band`.
  - `eps_from_bands` with `m_eps_band` (needs `k_band`): epsilon forms with the slip bands, a fixed share of
    the austenite per unit of band fraction, on all three systems of the plane and in both senses of the load;
    it replaces the nucleation law of epsilon. Its shear is part of the slip that built the band (no term in Lp).
  - `alpha_work_deviatoric: true`: the work term of the alpha' variants is taken with the deviator of the shape
    strain, so the mean stress does not act on its volume part.
  - `misfit_transformation: true` (needs `C_backstress` and `k_band` or `k_growth`): the alpha' formed in the
    austenite brings the transformation strain of its variants into the misfit of `C_backstress`.
  - `Gamma_c` (with `w_Gamma`, `b_partial`, `fault_storage`; needs `k_band` and `N_tr`): only the faulted share
    phi_i = 1/(1 + exp((Gamma_eff,i - Gamma_c)/w_Gamma)) of the slip builds slip bands and epsilon, with the effective
    stacking fault energy Gamma_eff,i = Gamma_sf(T) - b_partial/2 ((d x n) (x) n):M of the leading and trailing partial;
    with `fault_storage` the faulted slip stores no perfect dislocations; `c_fault_storage` (-1..1, default 1) scales
    that change, (1 - c phi_i) |dot_gamma_i|/(b Lambda), so 0 switches it off and a negative value makes faulted slip store more.
  - `m_annihilation` (0..10, default 0, needs the `Gamma_sf` polynomial): the annihilation distance of the austenite slip
    grows with the stacking fault energy, d_c = D_a b (Gamma_sf(T)/Gamma_sf(T_ref))^m, in dipole formation, climb and both
    annihilation terms.
  - `tau_x` (>= 0 Pa, default 0) with `gamma_x` (> 0, default 0.1): slip resistance beyond forest hardening,
    tau_x (1 - exp(-gamma_i/gamma_x)) in the accumulated slip of each austenite system; monotonic loading only.
  - `tau_band` (needs `k_band`): band-spacing hardening, tau_pass += tau_band sqrt(sum over the other planes of s/(1 - s)).

## 3.1.0-metal.1: first public version

Based on DAMASK 3.1.0.

### Added
- **Apple-GPU (Metal) backend for the grid solver:**
  - Gamma convolution on the GPU (FP32 FFTs via MPSGraph);
  - constitutive update and tangent on the GPU for `phenopowerlaw` (with and without twinning),
    `kinehardening`, `dislotungsten`, `tdt` and `twintrip`;
  - `fast`, `mixed` and `df64` precision modes;
  - an FP64 certificate of every GPU result, with fallback to the CPU;
  - an optional concurrent CPU/GPU split.
- **New plasticity models (experimental, not yet calibrated against experiments):**
  - `tdt`: twinning, detwinning and retwinning with slip inside twins (hcp);
  - `twintrip`: dislocation-density slip in fcc austenite with twinning and γ→ε→α′ martensite.
- **Tests and tools:**
  - Metal tests in CTest (`ctest -L cpu`, `ctest -L gpu`);
  - repeated-run and fault-injection checks;
  - a benchmark script with results for an M6 Mac mini.

### Changed
- **macOS build fixes:** no GCC LTO with Apple's linker; `ISO_Fortran_binding.h` is found for
  Apple clang; link settings for the C++ unit tests.
