! SPDX-License-Identifier: AGPL-3.0-or-later
!--------------------------------------------------------------------------------------------------
!> @brief  TWIP/TRIP model 'twintrip': dislocation-density slip in fcc austenite, twinning, gamma->epsilon
!> and epsilon->alpha' martensite, with crystal plasticity inside twins and both martensites
!> @details Every material point is a composite (iso-stress, Kalidindi 1998) of the austenite parent
!> (volume fraction w_g = 1 - sum(f_tw) - sum(f_tr) - sum(f_g)) and, on each of the four {111} planes p, a twin
!> region (w_T,p = sum of f_tw on p, rotated by the twin rotation), an epsilon region (w_E,p = sum of
!> f_tr on p - f_a,p, Shoji-Nishiyama) and an alpha' region (w_A,p = f_a,p, Kurdjumov-Sachs):
!>   Lp = w_g sum_i gd_i P_i + sum_p sum_R w_R,p sum_j gd_j^(R,p) Q P_j^R Q^T
!>      + gamma_tw sum_k fd_tw,k P_tw,k + gamma_eps sum_k fd_tr,k P_tw,k
!> Parent: slip, dipoles and twin/epsilon nucleation of dislotwin (Ma & Roters 2004, Wong et al. 2016)
!> with these corrections: |dot_gamma_sl| in the nucleation rate also in Lp, transformation shear
!> 1/sqrt(8) applied once on the unit {111}<112> Schmid tensor, thermally activated glide without
!> NaN above tau_0 (softplus) and without overflow at low temperature, bounded mean free paths for
!> sum(f) -> 1. Regions: phenomenological power law with Voce hardening per slip family.
!> alpha' forms where epsilon lamellae on plane p are sheared on the other planes (Olson-Cohen type
!> intersection kinetics) with a driving force factor 1/(1+exp(Delta_G_alpha(T)/G_s)); its volume
!> change gives the isotropic eigenstrain Fi = (1 + Delta_V sum(f_a) + Delta_V_eps sum(w_E))^(1/3) I, with
!> Delta_V_eps = 0 by default. With Delta_V_eps /= 0 the mean stress also does work on this volume change:
!> Delta_G(T) - V_mol Delta_V_eps tr(M)/3 (M: Mandel stress) replaces Delta_G(T) in the barrier tau_hat of gamma->epsilon
!> (contraction: compression helps, tension hinders).
!> Option chi_alpha (0..1): share of the epsilon shear on plane p itself that also forms alpha' there, i.e.
!> inside a single set of epsilon bands; 0 (default): only at intersections, 1: no difference between planes.
!> Option open_gate: twins and epsilon also nucleate at tau >= tau_r, i.e. without the limit and the
!> cross-slip factor P_ncs of Wong et al. (2016); the rate is then set by exp(-(tau_hat/tau)^r) alone.
!> Option alpha_stress_driven: Delta_G_alpha(T) - max_v V_mol sigma:(n_v (x) d_v) replaces Delta_G_alpha(T)
!> (Patel & Cohen 1953), with the 6 of 24 variants v that belong to epsilon plane p and the stress in the
!> austenite; n, d: habit plane normal and shape strain vector, incl. its dilatation.
!> Option k_growth (> 0, needs alpha_stress_driven): alpha' also grows from the band on plane p into the
!> austenite (Yang et al. 2015, Kaoumi & Liu 2018), df_g,p/dt = k_growth w_g (w_E,p + w_A,p) sum|dot_gamma_sl|
!> sum_v 1/(1+exp((Delta_G_alpha(T) - V_mol sigma:(n_v (x) d_v))/G_s)), v: the 6 variants of the plane. It needs
!> straining of the austenite and a band to start from. f_g (4 states, placed last) is the alpha' formed in this
!> way; it is part of w_A,p = f_a,p + f_g,p and, like epsilon, shortens the mean free paths in the austenite
!> (slip, twin and epsilon nucleation).
!> Option f_gamma_min (0 <= f_gamma_min < 0.5, default 0): retained austenite. The rates that consume austenite
!> (twinning, gamma->epsilon, growth of alpha') are multiplied by min(max((w_g - f_gamma_min)/f_gamma_min,0),1):
!> unchanged above w_g = 2 f_gamma_min, zero at w_g = f_gamma_min, continuous in between. Without it a material
!> point can lose its austenite completely, where the mean free paths and the slip of the last austenite have no limit.
!> Option k_GJ (>= 0, default 0, needs alpha') with sigma_GJ (> 0, Pa): the austenite around new alpha' deforms to
!> accommodate its volume change (Greenwood & Johnson 1965) and stores dislocations. Each austenite slip system gets
!> d rho_mob/dt += k_GJ max(1 - sigma_m/sigma_GJ,0) (Delta_V_alpha/3) max(sum of all df_alpha'/dt,0)
!> / (max(w_g,f_gamma_min,W_FLOOR) b Lambda_sl), sigma_m = tr(M)/3 of the austenite: an expansion against a
!> compressive mean stress stores more, under a tensile mean stress less, none above sigma_GJ. The same amount on
!> every system (the expansion is isotropic). It acts on the state only, Lp and its tangent do not change.
!> Option f_site0 (>= 0, default 0, needs k_growth): constant density of sites. The growth rate on plane p uses
!> (w_E,p + w_A,p + f_site0) instead of (w_E,p + w_A,p), so alpha' can start on a plane that holds no epsilon.
!> Option k_band (> 0, needs alpha_stress_driven) with a_band_0 (> 0), m_band (>= 0, default 0), chi_band (0..1,
!> default 0): slip bands are sites for alpha' (strain-induced nucleation, Olson & Cohen 1975), no epsilon needed.
!> State s_b,p (4, the last entries of the state): fraction of plane p that lies in slip bands,
!>   d s_b,p/dt = a(T) (1 - s_b,p) sum_(i on p) |dot_gamma_i|, a(T) = a_band_0 (Gamma_sf(T_ref)/Gamma_sf(T))^m_band.
!> Sites on plane p: chi_band s_b,p + (1 - chi_band) s_b,p sum_(q/=p) s_b,q (the bands alone, or their crossings
!> with the bands of the other planes). The rate of f_g on plane p gets k_band w_t site_p sum_i |dot_gamma_i|
!> sum_v F_v, with the same variants, driving force and shape strain as the growth (k_growth may be 0).
!> Option eps_from_bands (> 0, needs k_band and N_tr) with m_eps_band (>= 0, default 0): epsilon forms with the
!> slip bands instead of by the nucleation law,
!>   d f_tr/dt on plane p = c(T) w_t d s_b,p/dt, c(T) = eps_from_bands (Gamma_sf(T_ref)/Gamma_sf(T))^m_eps_band,
!> in equal parts on the three systems of the plane, whatever the sense of the stress. This epsilon is made of
!> the faults of the slip that built the band, so its shear is part of that slip: it adds nothing to Lp.
!> Option alpha_shape_strain (needs alpha_stress_driven): the shape strain d (x) n of the alpha' variants is part
!> of the deformation. All 6 variants v of a plane form at their own rate (factor 1/(1+exp(x_v)) each, instead
!> of the best variant only), and
!>   Lp += sum_p sum_v [fd_a,pv dev(d_v (x) n_v - E_p) + fd_g,pv dev(d_v (x) n_v)],
!> with E_p = gamma_eps sum_k f_tr,k P_tw,k/sum_k f_tr,k + Delta_V_eps/3 I the strain that the epsilon on plane p
!> has supplied already. The same tensors do the work in the driving force of the epsilon route,
!> x_v = (Delta_G_alpha(T) - V_mol sigma:(n_v (x) d_v - E_p))/G_s. The volume change stays in Fi (Delta_V_alpha;
!> it should agree with n.d of the given shape strain). E_p follows the present mix of epsilon systems on the
!> plane, so the strain taken back on conversion depends on the state, not on the path, unless one system
!> dominates. The back stress state does not see the shape strain.
!> Option Gamma_c (> 0 J/m^2, needs k_band and N_tr) with w_Gamma (> 0 J/m^2), b_partial (>= 0 m, default 0) and
!> fault_storage (default false): the share of the slip of system i that runs as wide stacking faults,
!>   phi_i = 1/(1 + exp((Gamma_eff,i - Gamma_c)/w_Gamma)),  Gamma_eff,i = Gamma_sf(T) - b_partial/2 (q_i (x) n_i):M_o,
!> q_i = d_i x n_i, so that (q_i (x) n_i):M is the resolved shear on the leading minus the trailing Shockley partial
!> (force balance of the partials, Baudouin et al. 2013; Pun et al. 2024 eqs 5-8; leading partial of the intrinsic
!> fault, sign checked against the partial Schmid factors of Pun et al. 2024 Table 3). b_partial = 0 gives a threshold
!> in the intrinsic stacking fault energy alone. Only the faulted slip builds slip bands (and with eps_from_bands
!> epsilon): sum_(i on p) |dot_gamma_i| -> sum_(i on p) phi_i |dot_gamma_i| in d s_b,p/dt and d f_tr/dt.
!> With fault_storage the storage of the faulted slip changes by c_fault_storage (-1..1, default 1):
!>   |dot_gamma_i|/(b Lambda_sl) -> (1 - c_fault_storage phi_i) |dot_gamma_i|/(b Lambda_sl); 1: faulted slip stores no
!>   perfect dislocations, 0: no effect, < 0: faulted (planar) slip stores more.
!> Option m_annihilation (0..10, default 0, needs Gamma_sf): dynamic recovery grows with the stacking fault energy,
!>   d_c,i(T) = D_a b_i (Gamma_sf(T)/Gamma_sf(T_ref))^m_annihilation, used for the dipole distance clamp, dipole
!>   formation, climb and the annihilation of mobile and dipole dislocations (cross-slip of narrower partials is easier).
!> Option tau_x (>= 0 Pa, default 0) with gamma_x (> 0, default 0.1): slip resistance beyond forest hardening,
!>   tau_pass,i += tau_x (1 - exp(-gamma_i/gamma_x)), gamma_i = accumulated slip of system i. Equal to an Armstrong-Frederick
!>   back stress integrated along a monotonic path; not valid for load reversal.
!> Option tau_band (>= 0 Pa, needs k_band): band-spacing (dynamic Hall-Petch) hardening of the austenite slip,
!>   tau_pass,i += tau_band sqrt(sum_(q/=p(i)) r_q), r_q = min(s_q/(1 - s_q),99), s_q = max(s_b,q,0),
!> i.e. a Hall-Petch term K/sqrt(lambda) in the mean spacing lambda of the bands on the other three planes,
!> tau_band = K/sqrt(band thickness).
!> Option alpha_work_deviatoric (needs alpha_stress_driven): the work term of the variants uses dev(n_v (x) d_v), so the
!> mean stress does not act on the volume part n.d of the shape strain.
!> Option misfit_transformation (needs C_backstress and k_band or k_growth): the alpha' formed in the austenite brings
!> its transformation strain into the misfit, dZ/dt = f (d_o - d_alpha) - sum_p sum_v fd_g,pv sym(d_v (x) n_v)
!> (Eshelby-type internal stress with the full transformation strain of each variant, as in Cherkaoui et al. 1998).
!> Option C_backstress (C > 0): alpha' and all other regions carry different stresses,
!> sigma_i = sigma + C (e - e_i), e: mean plastic strain; the average stress is unchanged (phase_stresses).
!> Elasticity: Reuss (default, consistent with iso-stress) or Voigt average of the region stiffnesses.
!--------------------------------------------------------------------------------------------------
submodule(phase:plastic) twintrip

  real(pREAL), parameter :: &
    GAMMA_EPS = sqrt(0.125_pREAL), &                                                                !< shear of epsilon formation (a/sqrt(6) partial on every 2nd {111})
    F_MIN     = 1.0e-12_pREAL, &                                                                    !< regions with w <= F_MIN carry no slip
    F_REG     = 1.0e-3_pREAL, &                                                                     !< regularizes 1/f_alpha in the back stress of alpha'
    W_FLOOR   = 1.0e-3_pREAL                                                                        !< lower bound of 1 - sum(f) in mean free paths

  type :: tRegions                                                                                  !< slip in one kind of product region (one region per {111} plane)
    logical :: plastic = .false.
    integer :: N_sys = 0, N_fam = 0
    integer,     allocatable, dimension(:) :: fam                                                   !< family (1..N_fam) of each system
    real(pREAL), allocatable, dimension(:) :: dot_gamma_0, n, xi_0, xi_inf, h_0, a                  !< per family
    real(pREAL), allocatable, dimension(:,:,:,:) :: P                                               !< (3,3,N,4) Schmid tensors in the parent frame
    real(pREAL), dimension(3,3,4) :: Q                                                              !< lattice rotation per plane
    integer :: o_xi = 0, o_gamma = 0                                                                !< state offsets
  end type tRegions

  type :: tParameters
    real(pREAL) :: &
      Q_cl, omega, D, i_tw, i_tr, L_tw, L_tr, x_c, V_cs, h, V_mol, rho, delta_sl, &
      k_alpha, G_s, Delta_V, Delta_V_eps = 0.0_pREAL, chi_alpha = 0.0_pREAL, C_bs, k_growth = 0.0_pREAL, f_min = 0.0_pREAL, k_GJ = 0.0_pREAL, sigma_GJ = 1.0_pREAL, f_site0 = 0.0_pREAL, &
      k_band = 0.0_pREAL, a_band_0 = 0.0_pREAL, m_band = 0.0_pREAL, chi_band = 0.0_pREAL, &
      c_eps = 0.0_pREAL, m_eps = 0.0_pREAL, &
      Gamma_c = 0.0_pREAL, w_Gamma = 0.0_pREAL, b_partial = 0.0_pREAL, tau_band = 0.0_pREAL, c_fault_storage = 1.0_pREAL, &
      m_ann = 0.0_pREAL, tau_x = 0.0_pREAL, gamma_x = 0.1_pREAL
    type(tPolynomial) :: Gamma_sf, Delta_G, Delta_G_alpha
    real(pREAL), allocatable, dimension(:,:,:) :: Pq_sl                                               !< (d x n) (x) n: leading minus trailing partial
    real(pREAL), allocatable, dimension(:) :: &
      b_sl, Q_sl, v_0, i_sl, p, q, tau_0, B, d_caron, &                                            !< per slip system
      b_tw, t_tw, r, gamma_char_tw, &                                                               !< per twin system
      b_tr, t_tr, s                                                                                 !< per transformation system
    real(pREAL), allocatable, dimension(:,:) :: &
      h_sl_sl, h_sl_tw, h_sl_tr, h_tw_tw, h_tr_tr, n0_sl, forestProjection
    real(pREAL), allocatable, dimension(:,:,:) :: &
      P_sl, P_tw                                                                                    !< P_tw: also the (unit) transformation shear
    real(pREAL), dimension(6,6,3,4) :: C_T                                                          !< twin stiffness per plane: rotated cubic basis (C_11, C_12, C_44)
    real(pREAL), dimension(6,6,5,4) :: C_E                                                          !< epsilon stiffness per plane: rotated hP basis (C_11, C_12, C_44, C_13, C_33)
    real(pREAL), dimension(6,6,4)   :: C_A                                                          !< alpha' stiffness per plane
    real(pREAL), dimension(5)       :: C_hP = 0.0_pREAL                                             !< user epsilon constants (else from the austenite, Martin 1972)
    logical :: user_C_hP = .false., Reuss = .true., alpha = .false., &
               extendedDislocations = .false., omitDipoles = .false., &
               alpha_stress = .false., &                                                            !< work of the stress on the alpha' shape strain in the driving force
               growth = .false., &                                                                  !< alpha' grows from the band into the austenite
               band = .false., &                                                                    !< slip bands are sites for alpha'
               epsband = .false., &                                                                 !< epsilon forms with the slip bands
               mtr = .false., &                                                                     !< transformation strain of alpha' in the misfit
               work_dev = .false., &                                                                !< work term of the variants without the volume part
               fault = .false., &                                                                   !< faulted share of the slip by the effective SFE
               fault_storage = .false., &                                                           !< faulted slip stores no perfect dislocations
               shape = .false., &                                                                   !< shape strain of alpha' in Lp
               open_gate = .false.                                                                  !< nucleation also at tau >= tau_r
    type(tRegions) :: Tw, Ep, Al
    real(pREAL), dimension(3,3,6,4) :: U_a = 0.0_pREAL                                              !< V_mol n (x) d of the alpha' variants (6 per {111} plane), parent frame
    real(pREAL), dimension(3,3,6,4) :: D_a = 0.0_pREAL                                              !< d (x) n of the alpha' variants (shape strain), parent frame
    integer :: sum_N_sl, sum_N_tw, sum_N_tr, o_fa = 0, o_Z = 0, o_fg = 0, o_sb = 0
    integer, allocatable, dimension(:,:) :: pair                                                    !< slip systems of the nucleation pair of each twin/trans system
    character(len=:), allocatable :: isotropic_bound
    character(len=pSTRLEN), allocatable, dimension(:) :: output
    character(len=:), allocatable, dimension(:) :: systems_sl, systems_tw
  end type tParameters

  type :: tTwintripState
    real(pREAL), pointer, dimension(:,:) :: rho_mob, rho_dip, gamma_sl, f_tw, f_tr, f_a, f_g, s_b
  end type tTwintripState

  type :: tTwintripDependentState
    real(pREAL), allocatable, dimension(:,:) :: Lambda_sl, Lambda_tw, Lambda_tr, tau_pass
    real(pREAL), allocatable, dimension(:,:)   :: C_key                                             !< volume fractions and constants of C_bar
    real(pREAL), allocatable, dimension(:,:,:) :: C_bar                                             !< last homogenized stiffness
  end type tTwintripDependentState

  type(tParameters),             allocatable, dimension(:) :: param
  type(tTwintripState),          allocatable, dimension(:) :: state
  type(tTwintripDependentState), allocatable, dimension(:) :: dependentState

contains


!--------------------------------------------------------------------------------------------------
!> @brief Perform module initialization.
!--------------------------------------------------------------------------------------------------
module function plastic_twintrip_init() result(myPlasticity)

  logical, dimension(:), allocatable :: myPlasticity
  integer :: ph, i, p, Nmembers, sizeState, o
  integer, dimension(:), allocatable :: N_sl
  real(pREAL) :: a_cF
  real(pREAL), dimension(:), allocatable :: f_edge, rho_mob_0, rho_dip_0
  real(pREAL), dimension(6,6) :: C
  real(pREAL), dimension(3,3,12) :: Q_tw
  real(pREAL), dimension(3,3,4) :: Q_SN, Q_KS
  character(len=:), allocatable :: refs, extmsg, mixing
  type(tDict), pointer :: phases, phase, mech, pl


  myPlasticity = plastic_active('twintrip')
  if (count(myPlasticity) == 0) return

  print'(/,1x,a)', '<<<+-  phase:mechanical:plastic:twintrip init  -+>>>'
  print'(/,1x,a)', 'A. Ma and F. Roters, Acta Materialia 52(12):3603–3612, 2004'
  print'(  1x,a)', 'https://doi.org/10.1016/j.actamat.2004.04.012'
  print'(/,1x,a)', 'S.L. Wong et al., Acta Materialia 118:140–151, 2016'
  print'(  1x,a)', 'https://doi.org/10.1016/j.actamat.2016.07.032'
  print'(/,1x,a)', 'S.R. Kalidindi, Journal of the Mechanics and Physics of Solids 46:267-290, 1998'
  print'(  1x,a)', 'https://doi.org/10.1016/S0022-5096(97)00051-3'
  print'(/,1x,a)', 'G.B. Olson and M. Cohen, Metallurgical Transactions A 6:791-795, 1975'
  print'(  1x,a)', 'https://doi.org/10.1007/BF02672301'
  print'(/,1x,a,1x,i0)', '# phases:',count(myPlasticity); flush(IO_STDOUT)

  phases => config_material%get_dict('phase')
  allocate(param(size(phases)))
  allocate(state(size(phases)))
  allocate(dependentState(size(phases)))
  extmsg = ''

  Q_tw = crystal_rotation_twin([12],'cF',0.0_pREAL)
  Q_SN = crystal_rotation_SN()
  Q_KS = crystal_rotation_KS()

  do ph = 1, size(phases)
    if (.not. myPlasticity(ph)) cycle

    associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))

    phase => phases%get_dict(ph)
    mech => phase%get_dict('mechanical')
    pl => mech%get_dict('plastic')

    print'(/,1x,a,1x,i0,a)', 'phase',ph,': '//phases%key(ph)
    refs = config_listReferences(pl,indent=3)
    if (len(refs) > 0) print'(/,1x,a)', refs

#if defined (__GFORTRAN__)
    prm%output = output_as1dStr(pl)
#else
    prm%output = pl%get_as1dStr('output',defaultVal=emptyStrArray)
#endif
    if (phase_lattice(ph) /= 'cF') extmsg = trim(extmsg)//' lattice (cF only)'
    prm%isotropic_bound = pl%get_asStr('isotropic_bound',defaultVal='isostrain')
    mixing    = pl%get_asStr('elastic_mixing',defaultVal='Reuss')
    prm%Reuss = mixing == 'Reuss'
    if (all(mixing /= ['Reuss','Voigt'])) extmsg = trim(extmsg)//' elastic_mixing'

!--------------------------------------------------------------------------------------------------
! austenite slip (dislotwin)
    N_sl = pl%get_as1dInt('N_sl')
    prm%sum_N_sl = sum(abs(N_sl))
    if (any(N_sl /= [12])) extmsg = trim(extmsg)//' N_sl ([12] only)'
    prm%P_sl = crystal_SchmidMatrix_slip(N_sl,phase_lattice(ph),phase_cOverA(ph))
    prm%systems_sl = crystal_labels_slip(N_sl,phase_lattice(ph))
    prm%n0_sl = crystal_slip_normal(N_sl,phase_lattice(ph),phase_cOverA(ph))
    allocate(prm%Pq_sl(3,3,size(prm%P_sl,3)),source=0.0_pREAL)
    prm%h_sl_sl = crystal_interaction_SlipBySlip(N_sl,pl%get_as1dReal('h_sl-sl'),phase_lattice(ph))
    prm%extendedDislocations = pl%get_asBool('extend_dislocations',defaultVal=.false.)
    prm%omitDipoles          = pl%get_asBool('omit_dipoles',       defaultVal=.false.)
    prm%Q_cl = pl%get_asReal('Q_cl')
    f_edge     = math_expand(pl%get_as1dReal('f_edge',requiredSize=size(N_sl), &
                                             defaultVal=[(0.5_pREAL,i=1,size(N_sl))]),N_sl)
    rho_mob_0  = math_expand(pl%get_as1dReal('rho_mob_0',requiredSize=size(N_sl)),N_sl)
    rho_dip_0  = math_expand(pl%get_as1dReal('rho_dip_0',requiredSize=size(N_sl)),N_sl)
    prm%v_0    = math_expand(pl%get_as1dReal('v_0',      requiredSize=size(N_sl)),N_sl)
    prm%b_sl   = math_expand(pl%get_as1dReal('b_sl',     requiredSize=size(N_sl)),N_sl)
    prm%Q_sl   = math_expand(pl%get_as1dReal('Q_sl',     requiredSize=size(N_sl)),N_sl)
    prm%i_sl   = math_expand(pl%get_as1dReal('i_sl',     requiredSize=size(N_sl)),N_sl)
    prm%p      = math_expand(pl%get_as1dReal('p_sl',     requiredSize=size(N_sl)),N_sl)
    prm%q      = math_expand(pl%get_as1dReal('q_sl',     requiredSize=size(N_sl)),N_sl)
    prm%tau_0  = math_expand(pl%get_as1dReal('tau_0',    requiredSize=size(N_sl)),N_sl)
    prm%B      = math_expand(pl%get_as1dReal('B',        requiredSize=size(N_sl), &
                                             defaultVal=[(0.0_pREAL,i=1,size(N_sl))]),N_sl)
    prm%d_caron = prm%b_sl * pl%get_asReal('D_a')
    prm%delta_sl = pl%get_asReal('delta_sl',defaultVal=1.0e-3_pREAL)
    prm%forestProjection = spread(          f_edge,1,prm%sum_N_sl) &
                         * crystal_forestProjection_edge (N_sl,phase_lattice(ph),phase_cOverA(ph)) &
                         + spread(1.0_pREAL-f_edge,1,prm%sum_N_sl) &
                         * crystal_forestProjection_screw(N_sl,phase_lattice(ph),phase_cOverA(ph))
    prm%omega = pl%get_asReal('omega', defaultVal=1000.0_pREAL) * 12.0_pREAL
    prm%D = pl%get_asReal('D')
    prm%pair = crystal_CF_TWINNUCLEATIONSLIPPAIR

    if (    prm%Q_cl     <= 0.0_pREAL)          extmsg = trim(extmsg)//' Q_cl'
    if (any(rho_mob_0    <  0.0_pREAL))         extmsg = trim(extmsg)//' rho_mob_0'
    if (any(rho_dip_0    <  0.0_pREAL))         extmsg = trim(extmsg)//' rho_dip_0'
    if (any(prm%v_0      <= 0.0_pREAL))         extmsg = trim(extmsg)//' v_0'
    if (any(prm%b_sl     <= 0.0_pREAL))         extmsg = trim(extmsg)//' b_sl'
    if (any(prm%Q_sl     <= 0.0_pREAL))         extmsg = trim(extmsg)//' Q_sl'
    if (any(prm%i_sl     <= 0.0_pREAL))         extmsg = trim(extmsg)//' i_sl'
    if (any(prm%tau_0    <= 0.0_pREAL))         extmsg = trim(extmsg)//' tau_0'
    if (any(prm%B        <  0.0_pREAL))         extmsg = trim(extmsg)//' B'
    if (any(prm%d_caron  <  0.0_pREAL))         extmsg = trim(extmsg)//' D_a'
    if (any(prm%p<=0.0_pREAL .or. prm%p>1.0_pREAL)) extmsg = trim(extmsg)//' p_sl'
    if (any(prm%q< 1.0_pREAL .or. prm%q>2.0_pREAL)) extmsg = trim(extmsg)//' q_sl'
    if (prm%delta_sl <= 0.0_pREAL)              extmsg = trim(extmsg)//' delta_sl'
    if (prm%D        <= 0.0_pREAL)              extmsg = trim(extmsg)//' D'

!--------------------------------------------------------------------------------------------------
! twinning and gamma->epsilon (both nucleate on the 12 {111}<112> systems, Wong et al. 2016)
    prm%sum_N_tw = sum(abs(pl%get_as1dInt('N_tw',defaultVal=emptyIntArray)))
    prm%sum_N_tr = sum(abs(pl%get_as1dInt('N_tr',defaultVal=emptyIntArray)))
    if (all(prm%sum_N_tw /= [0,12])) extmsg = trim(extmsg)//' N_tw ([12] or none)'
    if (all(prm%sum_N_tr /= [0,12])) extmsg = trim(extmsg)//' N_tr ([12] or none)'
    prm%P_tw = crystal_SchmidMatrix_twin([12],'cF',0.0_pREAL)
    prm%systems_tw = crystal_labels_twin([12],'cF')

    if (prm%sum_N_tw + prm%sum_N_tr > 0) then
      prm%Gamma_sf = polynomial(pl,'Gamma_sf','T')
      prm%x_c  = pl%get_asReal('x_c')
      prm%V_cs = pl%get_asReal('V_cs')
      prm%open_gate = pl%get_asBool('open_gate',defaultVal=.false.)
      if (prm%x_c  < 0.0_pREAL) extmsg = trim(extmsg)//' x_c'
      if (prm%V_cs < 0.0_pREAL) extmsg = trim(extmsg)//' V_cs'
    elseif (prm%extendedDislocations) then
      prm%Gamma_sf = polynomial(pl,'Gamma_sf','T')
    end if

    if (prm%sum_N_tw > 0) then
      prm%gamma_char_tw = abs(crystal_characteristicShear_twin([12],'cF',0.0_pREAL))
      prm%h_tw_tw = crystal_interaction_TwinByTwin([12],pl%get_as1dReal('h_tw-tw'),'cF')
      prm%h_sl_tw = crystal_interaction_SlipByTwin(N_sl,[12],pl%get_as1dReal('h_sl-tw'),'cF')
      prm%L_tw = pl%get_asReal('L_tw')
      prm%i_tw = pl%get_asReal('i_tw')
      prm%b_tw = math_expand(pl%get_as1dReal('b_tw',requiredSize=1),[12])
      prm%t_tw = math_expand(pl%get_as1dReal('t_tw',requiredSize=1),[12])
      prm%r    = math_expand(pl%get_as1dReal('p_tw',requiredSize=1),[12])
      if (prm%L_tw <= 0.0_pREAL)       extmsg = trim(extmsg)//' L_tw'
      if (prm%i_tw <= 0.0_pREAL)       extmsg = trim(extmsg)//' i_tw'
      if (any(prm%b_tw <= 0.0_pREAL))  extmsg = trim(extmsg)//' b_tw'
      if (any(prm%t_tw <= 0.0_pREAL))  extmsg = trim(extmsg)//' t_tw'
      if (any(prm%r    <= 0.0_pREAL))  extmsg = trim(extmsg)//' p_tw'
    else
      allocate(prm%gamma_char_tw,prm%b_tw,prm%t_tw,prm%r,source=emptyRealArray)
      allocate(prm%h_tw_tw(0,0),prm%h_sl_tw(prm%sum_N_sl,0))
    end if

    if (prm%sum_N_tr > 0) then
      prm%h_tr_tr = crystal_interaction_TransByTrans([12],pl%get_as1dReal('h_tr-tr'),'cF')
      prm%h_sl_tr = crystal_interaction_SlipByTrans(N_sl,[12],pl%get_as1dReal('h_sl-tr'),'cF')
      prm%Delta_G = polynomial(pl,'Delta_G','T')
      prm%i_tr  = pl%get_asReal('i_tr')
      prm%L_tr  = pl%get_asReal('L_tr')
      prm%V_mol = pl%get_asReal('V_mol')
      prm%b_tr = math_expand(pl%get_as1dReal('b_tr',requiredSize=1),[12])
      prm%t_tr = math_expand(pl%get_as1dReal('t_tr',requiredSize=1),[12])
      prm%s    = math_expand(pl%get_as1dReal('p_tr',requiredSize=1),[12])
      a_cF     = prm%b_tr(1)*sqrt(6.0_pREAL)                                                        ! b_tr is a Shockley partial
      prm%h    = 5.0_pREAL*a_cF/sqrt(3.0_pREAL)
      prm%rho  = 4.0_pREAL/(sqrt(3.0_pREAL)*a_cF**2)/N_A
      if (prm%L_tr  <= 0.0_pREAL)      extmsg = trim(extmsg)//' L_tr'
      if (prm%i_tr  <= 0.0_pREAL)      extmsg = trim(extmsg)//' i_tr'
      if (prm%V_mol <= 0.0_pREAL)      extmsg = trim(extmsg)//' V_mol'
      if (any(prm%b_tr <= 0.0_pREAL))  extmsg = trim(extmsg)//' b_tr'
      if (any(prm%t_tr <= 0.0_pREAL))  extmsg = trim(extmsg)//' t_tr'
      if (any(prm%s    <= 0.0_pREAL))  extmsg = trim(extmsg)//' p_tr'
      if (prm%sum_N_tw > 0) then
        if (dNeq(prm%b_tw(1),prm%b_tr(1))) extmsg = trim(extmsg)//' b_tw != b_tr'
      end if
    else
      allocate(prm%b_tr,prm%t_tr,prm%s,source=emptyRealArray)
      allocate(prm%h_tr_tr(0,0),prm%h_sl_tr(prm%sum_N_sl,0))
    end if

!--------------------------------------------------------------------------------------------------
! product regions: twins (austenite slip systems), epsilon (hP), alpha' (cI)
    do p = 1, 4
      prm%Tw%Q(1:3,1:3,p) = Q_tw(1:3,1:3,3*p-2)
    end do
    prm%Ep%Q = Q_SN
    prm%Al%Q = Q_KS
    if (pl%get_asBool('alpha_shape_strain',defaultVal=.false.) &
        .and. .not. (prm%sum_N_tr > 0 .and. pl%get_asReal('k_alpha',defaultVal=0.0_pREAL) > 0.0_pREAL)) &
      extmsg = trim(extmsg)//' alpha_shape_strain (needs N_tr and k_alpha > 0)'
    if (prm%sum_N_tr == 0 .and. pl%get_asReal('k_growth',defaultVal=0.0_pREAL) > 0.0_pREAL) &
      extmsg = trim(extmsg)//' k_growth (needs N_tr)'
    prm%f_site0 = pl%get_asReal('f_site0',defaultVal=0.0_pREAL)
    if (prm%f_site0 < 0.0_pREAL) extmsg = trim(extmsg)//' f_site0'
    if (prm%f_site0 > 0.0_pREAL .and. .not. (pl%get_asReal('k_growth',defaultVal=0.0_pREAL) > 0.0_pREAL)) &
      extmsg = trim(extmsg)//' f_site0 (needs k_growth)'
    prm%k_GJ = pl%get_asReal('k_GJ',defaultVal=0.0_pREAL)
    if (prm%k_GJ < 0.0_pREAL) extmsg = trim(extmsg)//' k_GJ'
    if (prm%k_GJ > 0.0_pREAL) then
      prm%sigma_GJ = pl%get_asReal('sigma_GJ')
      if (prm%sigma_GJ <= 0.0_pREAL) extmsg = trim(extmsg)//' sigma_GJ'
      if (.not. (prm%sum_N_tr > 0 .and. pl%get_asReal('k_alpha',defaultVal=0.0_pREAL) > 0.0_pREAL)) &
        extmsg = trim(extmsg)//' k_GJ (needs N_tr and k_alpha > 0)'
    end if
    prm%f_min = pl%get_asReal('f_gamma_min',defaultVal=0.0_pREAL)
    if (prm%f_min < 0.0_pREAL .or. prm%f_min >= 0.5_pREAL) extmsg = trim(extmsg)//' f_gamma_min'
    if (prm%sum_N_tw > 0) call regions_init(prm%Tw,'tw',N_sl,'cF',0.0_pREAL)
    if (prm%sum_N_tr > 0) then
      call regions_init(prm%Ep,'eps',pl%get_as1dInt('N_sl_eps',defaultVal=emptyIntArray),'hP', &
                        pl%get_asReal('c/a_eps',defaultVal=sqrt(8.0_pREAL/3.0_pREAL)))
      prm%Delta_V_eps = pl%get_asReal('Delta_V_eps',defaultVal=0.0_pREAL)
      if (abs(prm%Delta_V_eps) >= 1.0_pREAL) extmsg = trim(extmsg)//' Delta_V_eps'
      prm%k_alpha = pl%get_asReal('k_alpha',defaultVal=0.0_pREAL)
      prm%alpha = prm%k_alpha > 0.0_pREAL
      if (prm%k_alpha < 0.0_pREAL) extmsg = trim(extmsg)//' k_alpha'
      if (prm%alpha) then
        prm%Delta_G_alpha = polynomial(pl,'Delta_G_alpha','T')
        prm%G_s     = pl%get_asReal('G_s')
        prm%Delta_V = pl%get_asReal('Delta_V_alpha',defaultVal=0.03_pREAL)
        if (prm%G_s <= 0.0_pREAL)     extmsg = trim(extmsg)//' G_s'
        if (prm%Delta_V < 0.0_pREAL)  extmsg = trim(extmsg)//' Delta_V_alpha'
        prm%chi_alpha = pl%get_asReal('chi_alpha',defaultVal=0.0_pREAL)
        if (prm%chi_alpha < 0.0_pREAL .or. prm%chi_alpha > 1.0_pREAL) extmsg = trim(extmsg)//' chi_alpha'
        prm%alpha_stress = pl%get_asBool('alpha_stress_driven',defaultVal=.false.)
        if (prm%alpha_stress) then
          if (norm2(pl%get_as1dReal('d_alpha',requiredSize=3)) > 0.5_pREAL) &                        ! shape strain, not a unit direction
            extmsg = trim(extmsg)//' d_alpha'
          call variants_init(prm%U_a,prm%V_mol,prm%n0_sl,pl%get_as1dReal('n_alpha',requiredSize=3), &
                             pl%get_as1dReal('d_alpha',requiredSize=3),pl%get_as1dReal('p_alpha',requiredSize=3))
        end if
        prm%shape = pl%get_asBool('alpha_shape_strain',defaultVal=.false.)
        if (prm%shape .and. .not. prm%alpha_stress) extmsg = trim(extmsg)//' alpha_shape_strain (needs alpha_stress_driven)'
        prm%mtr = pl%get_asBool('misfit_transformation',defaultVal=.false.)
        if (prm%shape .or. prm%mtr) then
          do p = 1, 4; do i = 1, 6
            prm%D_a(1:3,1:3,i,p) = transpose(prm%U_a(1:3,1:3,i,p))/prm%V_mol
          end do; end do
        end if
        prm%work_dev = pl%get_asBool('alpha_work_deviatoric',defaultVal=.false.)
        if (prm%work_dev .and. .not. prm%alpha_stress) extmsg = trim(extmsg)//' alpha_work_deviatoric (needs alpha_stress_driven)'
        if (prm%work_dev) then
          do p = 1, 4; do i = 1, 6
            prm%U_a(1:3,1:3,i,p) = prm%U_a(1:3,1:3,i,p) - math_I3*math_trace33(prm%U_a(1:3,1:3,i,p))/3.0_pREAL
          end do; end do
        end if
        call regions_init(prm%Al,'alpha',pl%get_as1dInt('N_sl_alpha',defaultVal=emptyIntArray),'cI',0.0_pREAL)
        C = crystal_assembleStiffness(pl%get_asReal('C_11_alpha'),pl%get_asReal('C_12_alpha'), &
                                      pl%get_asReal('C_44_alpha'),lattice='cI')
        do p = 1, 4
          prm%C_A(1:6,1:6,p) = crystal_C66_rotate(C,Q_KS(1:3,1:3,p))
        end do
      end if
      prm%k_growth = pl%get_asReal('k_growth',defaultVal=0.0_pREAL)
      prm%growth = prm%k_growth > 0.0_pREAL
      if (prm%k_growth < 0.0_pREAL) extmsg = trim(extmsg)//' k_growth'
      if (prm%growth .and. .not. (prm%alpha .and. prm%alpha_stress)) &
        extmsg = trim(extmsg)//' k_growth (needs k_alpha > 0 and alpha_stress_driven)'
      prm%k_band = pl%get_asReal('k_band',defaultVal=0.0_pREAL)
      prm%band = prm%k_band > 0.0_pREAL
      if (prm%k_band < 0.0_pREAL) extmsg = trim(extmsg)//' k_band'
      if (prm%band) then
        prm%a_band_0 = pl%get_asReal('a_band_0')
        prm%m_band   = pl%get_asReal('m_band',defaultVal=0.0_pREAL)
        prm%chi_band = pl%get_asReal('chi_band',defaultVal=0.0_pREAL)
        if (.not. (prm%alpha .and. prm%alpha_stress)) extmsg = trim(extmsg)//' k_band (needs k_alpha > 0 and alpha_stress_driven)'
        if (prm%a_band_0 <= 0.0_pREAL) extmsg = trim(extmsg)//' a_band_0'
        if (prm%m_band < 0.0_pREAL)    extmsg = trim(extmsg)//' m_band'
        if (prm%chi_band < 0.0_pREAL .or. prm%chi_band > 1.0_pREAL) extmsg = trim(extmsg)//' chi_band'
        prm%growth = .true.                                                                         ! the alpha' from bands is part of f_g
      end if
      prm%Gamma_c = pl%get_asReal('Gamma_c',defaultVal=0.0_pREAL)
      prm%fault = prm%Gamma_c > 0.0_pREAL
      if (prm%Gamma_c < 0.0_pREAL) extmsg = trim(extmsg)//' Gamma_c'
      if (prm%fault) then
        prm%w_Gamma   = pl%get_asReal('w_Gamma')
        prm%b_partial = pl%get_asReal('b_partial',defaultVal=0.0_pREAL)
        prm%fault_storage = pl%get_asBool('fault_storage',defaultVal=.false.)
        if (prm%fault_storage) prm%c_fault_storage = pl%get_asReal('c_fault_storage',defaultVal=1.0_pREAL)
        if (prm%c_fault_storage < -1.0_pREAL .or. prm%c_fault_storage > 1.0_pREAL) &
          extmsg = trim(extmsg)//' c_fault_storage'
        if (.not. prm%band .or. prm%sum_N_tr == 0) extmsg = trim(extmsg)//' Gamma_c (needs k_band > 0 and N_tr)'
        if (prm%w_Gamma <= 0.0_pREAL)  extmsg = trim(extmsg)//' w_Gamma'
        if (prm%b_partial < 0.0_pREAL) extmsg = trim(extmsg)//' b_partial'
        do i = 1, size(prm%P_sl,3)
          prm%Pq_sl(1:3,1:3,i) = math_outer(math_cross(matmul(prm%P_sl(1:3,1:3,i),prm%n0_sl(1:3,i)),prm%n0_sl(1:3,i)), &
                                            prm%n0_sl(1:3,i))
        end do
      end if
      prm%m_ann = pl%get_asReal('m_annihilation',defaultVal=0.0_pREAL)
      if (prm%m_ann < 0.0_pREAL .or. prm%m_ann > 10.0_pREAL) extmsg = trim(extmsg)//' m_annihilation'
      if (prm%m_ann > 0.0_pREAL .and. prm%sum_N_tw + prm%sum_N_tr == 0 .and. .not. prm%extendedDislocations) &
        extmsg = trim(extmsg)//' m_annihilation (needs Gamma_sf)'
      prm%tau_x   = pl%get_asReal('tau_x',  defaultVal=0.0_pREAL)
      prm%gamma_x = pl%get_asReal('gamma_x',defaultVal=0.1_pREAL)
      if (prm%tau_x   <  0.0_pREAL) extmsg = trim(extmsg)//' tau_x'
      if (prm%gamma_x <= 0.0_pREAL) extmsg = trim(extmsg)//' gamma_x'
      prm%tau_band = pl%get_asReal('tau_band',defaultVal=0.0_pREAL)
      if (prm%tau_band < 0.0_pREAL) extmsg = trim(extmsg)//' tau_band'
      if (prm%tau_band > 0.0_pREAL .and. .not. prm%band) extmsg = trim(extmsg)//' tau_band (needs k_band > 0)'
      prm%c_eps = pl%get_asReal('eps_from_bands',defaultVal=0.0_pREAL)
      prm%epsband = prm%c_eps > 0.0_pREAL
      if (prm%c_eps < 0.0_pREAL) extmsg = trim(extmsg)//' eps_from_bands'
      if (prm%epsband) then
        prm%m_eps = pl%get_asReal('m_eps_band',defaultVal=0.0_pREAL)
        if (.not. prm%band .or. prm%sum_N_tr == 0) extmsg = trim(extmsg)//' eps_from_bands (needs k_band > 0 and N_tr)'
        if (prm%m_eps < 0.0_pREAL) extmsg = trim(extmsg)//' m_eps_band'
      end if
      prm%user_C_hP = pl%contains('C_11_eps')
      if (prm%user_C_hP) &
        prm%C_hP = [pl%get_asReal('C_11_eps'),pl%get_asReal('C_12_eps'),pl%get_asReal('C_44_eps'), &
                    pl%get_asReal('C_13_eps'),pl%get_asReal('C_33_eps')]
    end if

    prm%C_bs = pl%get_asReal('C_backstress',defaultVal=0.0_pREAL)
    if (prm%C_bs < 0.0_pREAL)                             extmsg = trim(extmsg)//' C_backstress'
    if (prm%C_bs > 0.0_pREAL .and. .not. prm%Al%plastic)  extmsg = trim(extmsg)//' C_backstress (needs slip in alpha'')'
    if (prm%mtr .and. .not. (prm%C_bs > 0.0_pREAL .and. prm%growth)) &
      extmsg = trim(extmsg)//' misfit_transformation (needs C_backstress and k_band or k_growth)'

    ! rotated basis stiffnesses: region stiffness is linear in the (possibly temperature dependent) constants
    do p = 1, 4
      do i = 1, 3
        C = crystal_assembleStiffness(merge(1.0_pREAL,0.0_pREAL,i==1),merge(1.0_pREAL,0.0_pREAL,i==2), &
                                      merge(1.0_pREAL,0.0_pREAL,i==3),lattice='cF')
        prm%C_T(1:6,1:6,i,p) = crystal_C66_rotate(C,prm%Tw%Q(1:3,1:3,p))
      end do
      do i = 1, 5
        C = crystal_assembleStiffness(merge(1.0_pREAL,0.0_pREAL,i==1),merge(1.0_pREAL,0.0_pREAL,i==2), &
                                      merge(1.0_pREAL,0.0_pREAL,i==3),merge(1.0_pREAL,0.0_pREAL,i==4), &
                                      merge(1.0_pREAL,0.0_pREAL,i==5),lattice='hP')
        prm%C_E(1:6,1:6,i,p) = crystal_C66_rotate(C,Q_SN(1:3,1:3,p))
      end do
    end do

!--------------------------------------------------------------------------------------------------
! state: rho_mob, rho_dip, gamma_sl, f_tw, f_tr, f_a, [xi, gamma] per plastic region kind, (Z), (f_g), (s_b)
    Nmembers = count(material_ID_phase == ph)
    o = 3*prm%sum_N_sl + prm%sum_N_tw + prm%sum_N_tr
    if (prm%alpha) then
      prm%o_fa = o; o = o + 4
    end if
    call regions_offsets(prm%Tw,o)
    call regions_offsets(prm%Ep,o)
    call regions_offsets(prm%Al,o)
    if (prm%C_bs > 0.0_pREAL) then
      prm%o_Z = o; o = o + 6
    end if
    if (prm%growth) then
      prm%o_fg = o; o = o + 4
    end if
    if (prm%band) then
      prm%o_sb = o; o = o + 4
    end if
    sizeState = o
    call phase_allocateState(plasticState(ph),Nmembers,sizeState,sizeState,0)
    deallocate(plasticState(ph)%dotState)

    o = 0
    stt%rho_mob  => plasticState(ph)%state(o+1:o+prm%sum_N_sl,:); o = o + prm%sum_N_sl
    stt%rho_mob  = spread(rho_mob_0,2,Nmembers)
    stt%rho_dip  => plasticState(ph)%state(o+1:o+prm%sum_N_sl,:); o = o + prm%sum_N_sl
    stt%rho_dip  = spread(rho_dip_0,2,Nmembers)
    plasticState(ph)%atol(1:o) = pl%get_asReal('atol_rho',defaultVal=1.0_pREAL)
    stt%gamma_sl => plasticState(ph)%state(o+1:o+prm%sum_N_sl,:)
    plasticState(ph)%atol(o+1:o+prm%sum_N_sl) = pl%get_asReal('atol_gamma',defaultVal=1.0e-6_pREAL)
    o = o + prm%sum_N_sl
    stt%f_tw     => plasticState(ph)%state(o+1:o+prm%sum_N_tw,:)
    plasticState(ph)%atol(o+1:o+prm%sum_N_tw) = pl%get_asReal('atol_f_tw',defaultVal=1.0e-9_pREAL)
    o = o + prm%sum_N_tw
    stt%f_tr     => plasticState(ph)%state(o+1:o+prm%sum_N_tr,:)
    plasticState(ph)%atol(o+1:o+prm%sum_N_tr) = pl%get_asReal('atol_f_tr',defaultVal=1.0e-9_pREAL)
    o = o + prm%sum_N_tr
    if (prm%alpha) then
      stt%f_a    => plasticState(ph)%state(o+1:o+4,:)
      plasticState(ph)%atol(o+1:o+4) = pl%get_asReal('atol_f_tr',defaultVal=1.0e-9_pREAL)
    else
      stt%f_a    => plasticState(ph)%state(o+1:o,:)
    end if
    call regions_state(prm%Tw)
    call regions_state(prm%Ep)
    call regions_state(prm%Al)
    if (prm%C_bs > 0.0_pREAL) &
      plasticState(ph)%atol(prm%o_Z+1:prm%o_Z+6) = pl%get_asReal('atol_misfit',defaultVal=1.0e-7_pREAL)
    if (prm%growth) then
      stt%f_g    => plasticState(ph)%state(prm%o_fg+1:prm%o_fg+4,:)
      plasticState(ph)%atol(prm%o_fg+1:prm%o_fg+4) = pl%get_asReal('atol_f_tr',defaultVal=1.0e-9_pREAL)
    else
      stt%f_g    => plasticState(ph)%state(1:0,:)
    end if
    if (prm%band) then
      stt%s_b    => plasticState(ph)%state(prm%o_sb+1:prm%o_sb+4,:)
      plasticState(ph)%atol(prm%o_sb+1:prm%o_sb+4) = pl%get_asReal('atol_band',defaultVal=1.0e-6_pREAL)
    else
      stt%s_b    => plasticState(ph)%state(1:0,:)
    end if
    if (any(plasticState(ph)%atol < 0.0_pREAL)) extmsg = trim(extmsg)//' atol'

    allocate(dst%tau_pass (prm%sum_N_sl,Nmembers),source=0.0_pREAL)
    allocate(dst%Lambda_sl(prm%sum_N_sl,Nmembers),source=0.0_pREAL)
    allocate(dst%Lambda_tw(prm%sum_N_tw,Nmembers),source=0.0_pREAL)
    allocate(dst%Lambda_tr(prm%sum_N_tr,Nmembers),source=0.0_pREAL)
    allocate(dst%C_key(15,Nmembers),source=-1.0_pREAL)
    allocate(dst%C_bar(6,6,Nmembers),source=0.0_pREAL)

    end associate

    if (extmsg /= '') call IO_error(211,ext_msg=trim(extmsg))

  end do

  contains

  !> slip systems and parameters of one kind of product region (YAML keys with suffix _sl_<sfx>)
  subroutine regions_init(R,sfx,N,lattice,cOverA)
    type(tRegions),        intent(inout) :: R
    character(len=*),      intent(in)    :: sfx, lattice
    integer, dimension(:), intent(in)    :: N
    real(pREAL),           intent(in)    :: cOverA
    real(pREAL), dimension(:,:,:), allocatable :: P0
    integer :: f, k, j, pp
    R%plastic = sum(abs(N)) > 0 .and. pl%contains('xi_0_sl_'//sfx)
    if (.not. R%plastic) return
    R%N_sys = sum(abs(N))
    R%N_fam = count(N > 0)
    allocate(R%fam(R%N_sys))
    k = 0
    do f = 1, size(N)
      if (N(f) <= 0) cycle
      k = k + 1
      R%fam(sum(N(1:f-1))+1:sum(N(1:f))) = k
    end do
    R%dot_gamma_0 = pack(pl%get_as1dReal('dot_gamma_0_sl_'//sfx,requiredSize=size(N)),N > 0)
    R%n           = pack(pl%get_as1dReal('n_sl_'//sfx,          requiredSize=size(N)),N > 0)
    R%xi_0        = pack(pl%get_as1dReal('xi_0_sl_'//sfx,       requiredSize=size(N)),N > 0)
    R%xi_inf      = pack(pl%get_as1dReal('xi_inf_sl_'//sfx,     requiredSize=size(N)),N > 0)
    R%h_0         = pack(pl%get_as1dReal('h_0_sl_'//sfx,        requiredSize=size(N)),N > 0)
    R%a           = pack(pl%get_as1dReal('a_sl_'//sfx,          requiredSize=size(N)),N > 0)
    if (any(R%dot_gamma_0 <= 0.0_pREAL)) extmsg = trim(extmsg)//' dot_gamma_0_sl_'//sfx
    if (any(R%n           <= 0.0_pREAL)) extmsg = trim(extmsg)//' n_sl_'//sfx
    if (any(R%xi_0        <= 0.0_pREAL)) extmsg = trim(extmsg)//' xi_0_sl_'//sfx
    if (any(R%xi_inf      <= 0.0_pREAL)) extmsg = trim(extmsg)//' xi_inf_sl_'//sfx
    if (any(R%a           <= 0.0_pREAL)) extmsg = trim(extmsg)//' a_sl_'//sfx
    P0 = crystal_SchmidMatrix_slip(N,lattice,cOverA)
    allocate(R%P(3,3,R%N_sys,4))
    do pp = 1, 4; do j = 1, R%N_sys
      R%P(1:3,1:3,j,pp) = matmul(matmul(R%Q(1:3,1:3,pp),P0(1:3,1:3,j)),transpose(R%Q(1:3,1:3,pp)))
    end do; end do
  end subroutine regions_init

  !> V_mol n (x) d of the 24 cubic equivalents of one alpha' variant (habit plane normal n, shape strain
  !> vector d), sorted by the {111} plane p that is parallel to {110}alpha', i.e. by the epsilon plane
  subroutine variants_init(U,V_mol,n0,n,d,p)
    real(pREAL), dimension(3,3,6,4), intent(out) :: U
    real(pREAL),                     intent(in)  :: V_mol
    real(pREAL), dimension(:,:),     intent(in)  :: n0                                              !< {111} plane normals of the slip systems
    real(pREAL), dimension(3),       intent(in)  :: n, d, p
    real(pREAL), dimension(3,3) :: R
    real(pREAL), dimension(4) :: c
    integer, dimension(4) :: N_v
    integer :: a, b, s, q
    U = 0.0_pREAL
    if (norm2(n) <= 0.0_pREAL) extmsg = trim(extmsg)//' n_alpha'
    if (norm2(d) <= 0.0_pREAL) extmsg = trim(extmsg)//' d_alpha'
    if (.not. all(dEq(abs(p),abs(p(1)))) .or. .not. abs(p(1)) > 0.0_pREAL) extmsg = trim(extmsg)//' p_alpha ({111})'
    if (extmsg /= '') return
    N_v = 0
    do a = 1, 3; do b = 1, 3                                                                        ! 24 proper cubic rotations: signed permutations, det = 1
      if (a == b) cycle
      do s = 0, 3
        R = 0.0_pREAL
        R(1,a) = merge(-1.0_pREAL,1.0_pREAL,btest(s,0))
        R(2,b) = merge(-1.0_pREAL,1.0_pREAL,btest(s,1))
        R(3,1:3) = math_cross(R(1,1:3),R(2,1:3))
        c = [(abs(dot_product(matmul(R,p),n0(1:3,3*q-2))),q=1,4)]
        q = maxloc(c,1)
        N_v(q) = N_v(q) + 1
        U(1:3,1:3,N_v(q),q) = V_mol*math_outer(matmul(R,n)/norm2(n),matmul(R,d))
      end do
    end do; end do
    if (any(N_v /= 6)) error stop 'twintrip: alpha'' variants per plane'
  end subroutine variants_init

  subroutine regions_offsets(R,o)
    type(tRegions), intent(inout) :: R
    integer,        intent(inout) :: o
    if (.not. R%plastic) return
    R%o_xi = o;    o = o + 4*R%N_fam
    R%o_gamma = o; o = o + 4
  end subroutine regions_offsets

  subroutine regions_state(R)
    type(tRegions), intent(in) :: R
    integer :: pp
    if (.not. R%plastic) return
    do pp = 1, 4
      plasticState(ph)%state(R%o_xi+R%N_fam*(pp-1)+1:R%o_xi+R%N_fam*pp,:) = spread(R%xi_0,2,Nmembers)
    end do
    plasticState(ph)%atol(R%o_xi+1:R%o_xi+4*R%N_fam)  = pl%get_asReal('atol_xi',   defaultVal=1.0_pREAL)
    plasticState(ph)%atol(R%o_gamma+1:R%o_gamma+4)    = pl%get_asReal('atol_gamma',defaultVal=1.0e-6_pREAL)
  end subroutine regions_state

end function plastic_twintrip_init


!--------------------------------------------------------------------------------------------------
!> @brief Plastic velocity gradient and its tangent.
!--------------------------------------------------------------------------------------------------
module subroutine twintrip_LpAndItsTangent(Lp,dLp_dMp,Mp,ph,en)

  real(pREAL), dimension(3,3),     intent(out) :: Lp
  real(pREAL), dimension(3,3,3,3), intent(out) :: dLp_dMp
  real(pREAL), dimension(3,3),     intent(in)  :: Mp
  integer,                         intent(in)  :: ph, en

  real(pREAL), dimension(param(ph)%sum_N_sl) :: gd
  real(pREAL), dimension(param(ph)%sum_N_tw) :: fd_tw
  real(pREAL), dimension(param(ph)%sum_N_tr) :: fd_tr
  real(pREAL), dimension(4) :: gT, gE, gA


  call kinetics(Mp,thermal_T(ph,en),ph,en,gd,fd_tw,fd_tr,gT,gE,gA,Lp,dLp_dMp)

end subroutine twintrip_LpAndItsTangent


!--------------------------------------------------------------------------------------------------
!> @brief Isotropic eigenstrain of the volume changes of alpha' and epsilon.
!> @details Li such that Fi = (I - dt Li)^-1 Fi0 (after the push forward of phase_LiAndItsTangents)
!> is exactly j I (eigenstretch) for the current state, given Fi0 = j0 I.
!--------------------------------------------------------------------------------------------------
module subroutine twintrip_LiAndItsTangent(Li,dLi_dMi,detFi,detFi0,Delta_t,ph,en)

  real(pREAL), dimension(3,3),     intent(out) :: Li
  real(pREAL), dimension(3,3,3,3), intent(out) :: dLi_dMi
  real(pREAL),                     intent(in)  :: detFi, detFi0, Delta_t
  integer,                         intent(in)  :: ph, en

  real(pREAL) :: j, j0


  Li = 0.0_pREAL
  dLi_dMi = 0.0_pREAL
  associate(prm => param(ph))
    if (.not. (prm%alpha .or. dNeq0(prm%Delta_V_eps)) .or. .not. Delta_t > 0.0_pREAL) return
    j  = eigenstretch(ph,en)
    j0 = detFi0**(1.0_pREAL/3.0_pREAL)
    Li = math_I3 * (1.0_pREAL - j0/j)/(Delta_t*detFi)
  end associate

end subroutine twintrip_LiAndItsTangent


!--------------------------------------------------------------------------------------------------
!> @brief j of Fi = j I: j^3 = 1 + Delta_V (sum(f_a) + sum(f_g)) + Delta_V_eps sum(w_E).
!--------------------------------------------------------------------------------------------------
real(pREAL) function eigenstretch(ph,en) result(j)

  integer, intent(in) :: ph, en

  real(pREAL), dimension(4) :: wE


  associate(prm => param(ph), stt => state(ph))
    j = 1.0_pREAL
    if (prm%growth) then
      j = j + prm%Delta_V*(sum(stt%f_a(:,en)) + sum(stt%f_g(:,en)))
    elseif (prm%alpha) then
      j = j + prm%Delta_V*sum(stt%f_a(:,en))
    end if
    if (dNeq0(prm%Delta_V_eps)) then
      call fractions(ph,en,wE=wE)
      j = j + prm%Delta_V_eps*sum(wE)
    end if
    j = j**(1.0_pREAL/3.0_pREAL)
  end associate

end function eigenstretch


!--------------------------------------------------------------------------------------------------
!> @brief Rate of change of the state.
!--------------------------------------------------------------------------------------------------
module function twintrip_dotState(Mp,ph,en) result(dotState)

  real(pREAL), dimension(3,3), intent(in) :: Mp
  integer,                     intent(in) :: ph, en
  real(pREAL), dimension(plasticState(ph)%sizeDotState) :: dotState

  integer :: i, ns, nt, nr
  real(pREAL) :: d_hat, v_cl, tau, sigma_cl, b_d, mu, nu, T
  real(pREAL), dimension(param(ph)%sum_N_sl) :: dot_rho_dip_formation, dot_rho_dip_climb, gd, agd, phi, dc
  real(pREAL), dimension(param(ph)%sum_N_tw) :: fd_tw
  real(pREAL), dimension(param(ph)%sum_N_tr) :: fd_tr
  real(pREAL), dimension(4) :: gT, gE, gA, fd_a, fd_g
  real(pREAL), dimension(3,3) :: M_o, M_a, Lp, Lp_a, E_tr
  real(pREAL) :: f, w_g


  associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))

    ns = prm%sum_N_sl; nt = prm%sum_N_tw; nr = prm%sum_N_tr
    mu = elastic_mu(ph,en,prm%isotropic_bound)
    nu = elastic_nu(ph,en,prm%isotropic_bound)
    T  = thermal_T(ph,en)

    call phase_stresses(Mp,ph,en,M_o,M_a)
    if (prm%mtr) then
      call kinetics(Mp,T,ph,en,gd,fd_tw,fd_tr,gT,gE,gA,Lp=Lp,fd_a=fd_a,Lp_a=Lp_a,fd_g=fd_g,E_tr=E_tr)
    elseif (prm%C_bs > 0.0_pREAL) then
      call kinetics(Mp,T,ph,en,gd,fd_tw,fd_tr,gT,gE,gA,Lp=Lp,fd_a=fd_a,Lp_a=Lp_a,fd_g=fd_g)
    else
      call kinetics(Mp,T,ph,en,gd,fd_tw,fd_tr,gT,gE,gA,fd_a=fd_a,fd_g=fd_g)
    end if
    agd = abs(gd)
    if (prm%fault) phi = fault_share(M_o,T,ph)
    if (prm%m_ann > 0.0_pREAL) then                                                                 ! annihilation distance grows with the SFE
      dc = prm%d_caron*(prm%Gamma_sf%at(T)/prm%Gamma_sf%at(prm%Gamma_sf%x_ref))**prm%m_ann
    else
      dc = prm%d_caron
    end if

    do i = 1, ns
      tau = math_tensordot(M_o,prm%P_sl(1:3,1:3,i))
      if (dEq0(tau) .or. prm%omitDipoles) then
        d_hat = dst%Lambda_sl(i,en)
        dot_rho_dip_formation(i) = 0.0_pREAL
      else
        d_hat = 3.0_pREAL*mu*prm%b_sl(i)/(16.0_pREAL*PI*abs(tau))
        d_hat = math_clip(d_hat, right = dst%Lambda_sl(i,en))
        d_hat = math_clip(d_hat, left  = dc(i))
        dot_rho_dip_formation(i) = 2.0_pREAL*(d_hat-dc(i))/prm%b_sl(i) * stt%rho_mob(i,en)*agd(i)
      end if
      if (dEq(d_hat,dc(i))) then
        dot_rho_dip_climb(i) = 0.0_pREAL
      else
        sigma_cl = dot_product(prm%n0_sl(1:3,i),matmul(M_o,prm%n0_sl(1:3,i)))
        if (prm%extendedDislocations) then
          b_d = 24.0_pREAL*PI*(1.0_pREAL - nu)/(2.0_pREAL + nu) * prm%Gamma_sf%at(T) / (mu*prm%b_sl(i))
        else
          b_d = 1.0_pREAL
        end if
        v_cl = 2.0_pREAL*prm%omega*b_d**2*exp(-prm%Q_cl/(K_B*T)) &
             * (exp(abs(sigma_cl)*prm%b_sl(i)**3/(K_B*T)) - 1.0_pREAL)
        dot_rho_dip_climb(i) = 4.0_pREAL*v_cl*stt%rho_dip(i,en)/(d_hat-dc(i))
      end if
    end do

    dotState(1:ns)        = agd/(prm%b_sl*dst%Lambda_sl(:,en)) - dot_rho_dip_formation &
                          - 2.0_pREAL*dc/prm%b_sl * stt%rho_mob(:,en)*agd
    if (prm%k_GJ > 0.0_pREAL) then                                                                  ! accommodation of the volume change of alpha'
      call fractions(ph,en,w_g)
      f = sum(fd_a)
      if (prm%growth) f = f + sum(fd_g)
      dotState(1:ns) = dotState(1:ns) + prm%k_GJ*max(1.0_pREAL - math_trace33(M_o)/(3.0_pREAL*prm%sigma_GJ),0.0_pREAL) &
                     * prm%Delta_V/3.0_pREAL*max(f,0.0_pREAL)/max(w_g,prm%f_min,W_FLOOR)/(prm%b_sl*dst%Lambda_sl(:,en))
    end if
    if (prm%fault_storage) &                                                                        ! faulted slip stores no perfect dislocations
      dotState(1:ns) = dotState(1:ns) - prm%c_fault_storage*phi*agd/(prm%b_sl*dst%Lambda_sl(:,en))
    dotState(ns+1:2*ns)   = dot_rho_dip_formation - 2.0_pREAL*dc/prm%b_sl * stt%rho_dip(:,en)*agd &
                          - dot_rho_dip_climb
    dotState(2*ns+1:3*ns) = agd
    dotState(3*ns+1:3*ns+nt)       = fd_tw
    dotState(3*ns+nt+1:3*ns+nt+nr) = fd_tr
    if (prm%alpha) dotState(prm%o_fa+1:prm%o_fa+4) = fd_a
    if (prm%growth) dotState(prm%o_fg+1:prm%o_fg+4) = fd_g
    if (prm%band) then                                                                              ! slip bands on the four planes (slip systems 3p-2..3p)
      f = prm%a_band_0
      if (prm%m_band > 0.0_pREAL) f = f*(prm%Gamma_sf%at(prm%Gamma_sf%x_ref)/prm%Gamma_sf%at(T))**prm%m_band
      do i = 1, 4
        dotState(prm%o_sb+i) = f*max(1.0_pREAL - stt%s_b(i,en),0.0_pREAL)*sum(agd(3*i-2:3*i))
      end do
    end if
    if (prm%fault) then                                                                             ! only the faulted share of the slip builds bands
      f = prm%a_band_0
      if (prm%m_band > 0.0_pREAL) f = f*(prm%Gamma_sf%at(prm%Gamma_sf%x_ref)/prm%Gamma_sf%at(T))**prm%m_band
      do i = 1, 4
        dotState(prm%o_sb+i) = f*max(1.0_pREAL - stt%s_b(i,en),0.0_pREAL)*sum(phi(3*i-2:3*i)*agd(3*i-2:3*i))
      end do
    end if
    call regions_dot(prm%Tw,gT)
    call regions_dot(prm%Ep,gE)
    call regions_dot(prm%Al,gA)
    if (prm%C_bs > 0.0_pREAL) then                                                                  ! dZ/dt = f (d_o - d_alpha), d_o: mean of all other regions
      f = alpha_total(ph,en)
      dotState(prm%o_Z+1:prm%o_Z+6) = (f*math_33toVoigt6_stress(math_symmetric33(Lp)) &
                                       - math_33toVoigt6_stress(math_symmetric33(Lp_a)))/max(1.0_pREAL-f,W_FLOOR)
    end if
    if (prm%mtr) dotState(prm%o_Z+1:prm%o_Z+6) = dotState(prm%o_Z+1:prm%o_Z+6) - math_33toVoigt6_stress(math_symmetric33(E_tr))

  end associate

  contains

  !> Voce hardening per family, driven by the total slip rate in the region
  subroutine regions_dot(R,g)
    type(tRegions),            intent(in) :: R
    real(pREAL), dimension(4), intent(in) :: g
    integer :: pp, f, o
    real(pREAL) :: x
    if (.not. R%plastic) return
    do pp = 1, 4
      do f = 1, R%N_fam
        o = R%o_xi + R%N_fam*(pp-1) + f
        x = 1.0_pREAL - plasticState(ph)%state(o,en)/R%xi_inf(f)
        dotState(o) = R%h_0(f)*sign(abs(x)**R%a(f),x)*g(pp)
      end do
    end do
    dotState(R%o_gamma+1:R%o_gamma+4) = g
  end subroutine regions_dot

end function twintrip_dotState


!--------------------------------------------------------------------------------------------------
!> @brief Diagonal of d(dotState)/d(state) (<= 0) for the preconditioned state update (slip
!> resistances inside product regions; tiny regions have stiff, unconstrained local slip rates).
!--------------------------------------------------------------------------------------------------
module function twintrip_dotStateDiag(Mp,ph,en) result(Jd)

  real(pREAL), dimension(3,3), intent(in) :: Mp
  integer,                     intent(in) :: ph, en
  real(pREAL), dimension(plasticState(ph)%sizeDotState) :: Jd

  real(pREAL), dimension(param(ph)%sum_N_sl) :: gd
  real(pREAL), dimension(param(ph)%sum_N_tw) :: fd_tw
  real(pREAL), dimension(param(ph)%sum_N_tr) :: fd_tr
  real(pREAL), dimension(4) :: gT, gE, gA
  real(pREAL), dimension(max(param(ph)%Tw%N_fam,1),4) :: nT                                         ! automatic: no heap allocation per call
  real(pREAL), dimension(max(param(ph)%Ep%N_fam,1),4) :: nE
  real(pREAL), dimension(max(param(ph)%Al%N_fam,1),4) :: nA


  associate(prm => param(ph))
    call kinetics(Mp,thermal_T(ph,en),ph,en,gd,fd_tw,fd_tr,gT,gE,gA,nT=nT,nE=nE,nA=nA)
    Jd = 0.0_pREAL
    call regions_diag(prm%Tw,gT,nT)
    call regions_diag(prm%Ep,gE,nE)
    call regions_diag(prm%Al,gA,nA)
  end associate

  contains

  !> d/dxi of h0 sign(|x|^a,x) G(xi), x = 1 - xi/xi_inf, dG/dxi = -nG/xi (own family), clamped <= 0
  subroutine regions_diag(R,G,nG)
    type(tRegions),              intent(in) :: R
    real(pREAL), dimension(4),   intent(in) :: G
    real(pREAL), dimension(:,:), intent(in) :: nG
    integer :: pp, f, o
    real(pREAL) :: x, xi, l, dl
    if (.not. R%plastic) return
    do pp = 1, 4
      do f = 1, R%N_fam
        o = R%o_xi + R%N_fam*(pp-1) + f
        xi = plasticState(ph)%state(o,en)
        x = 1.0_pREAL - xi/R%xi_inf(f)
        l  = merge(abs(x)**R%a(f),0.0_pREAL,abs(x) > 0.0_pREAL)
        dl = merge(R%a(f)*l/abs(x),0.0_pREAL,abs(x) > 0.0_pREAL)
        Jd(o) = min(R%h_0(f)*(-(dl/R%xi_inf(f))*G(pp) - sign(l,x)*nG(f,pp)/xi),0.0_pREAL)
      end do
    end do
  end subroutine regions_diag

end function twintrip_dotStateDiag


!--------------------------------------------------------------------------------------------------
!> @brief Mean free paths and passing stress (dislotwin, with bounded 1/(1 - sum(f))). alpha' grown into the
!> austenite (f_g) acts on the slip length like epsilon.
!--------------------------------------------------------------------------------------------------
module subroutine twintrip_dependentState(ph,en)

  integer, intent(in) :: ph, en

  real(pREAL) :: sumf_tw, sumf_tr, mu
  real(pREAL), dimension(param(ph)%sum_N_sl) :: inv_lambda_sl
  real(pREAL), dimension(param(ph)%sum_N_tw) :: f_over_t_tw
  real(pREAL), dimension(param(ph)%sum_N_tr) :: f_over_t_tr
  real(pREAL), dimension(4) :: sb
  integer :: i


  associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))

    mu = elastic_mu(ph,en,prm%isotropic_bound)
    sumf_tw = sum(stt%f_tw(:,en))
    sumf_tr = sum(stt%f_tr(:,en))
    if (prm%growth) sumf_tr = sumf_tr + sum(stt%f_g(:,en))
    f_over_t_tw = stt%f_tw(:,en)/prm%t_tw
    f_over_t_tr = sumf_tr/prm%t_tr

    inv_lambda_sl = sqrt(matmul(prm%forestProjection,stt%rho_mob(:,en)+stt%rho_dip(:,en)))/prm%i_sl
    if (prm%sum_N_tw > 0) &
      inv_lambda_sl = inv_lambda_sl + matmul(prm%h_sl_tw,f_over_t_tw)/max(1.0_pREAL-sumf_tw,W_FLOOR)
    if (prm%sum_N_tr > 0) &
      inv_lambda_sl = inv_lambda_sl + matmul(prm%h_sl_tr,f_over_t_tr)/max(1.0_pREAL-sumf_tr,W_FLOOR)
    dst%Lambda_sl(:,en) = prm%D/(1.0_pREAL+prm%D*inv_lambda_sl)

    if (prm%sum_N_tw > 0) &
      dst%Lambda_tw(:,en) = prm%i_tw*prm%D &
                          / (1.0_pREAL+prm%D*matmul(prm%h_tw_tw,f_over_t_tw)/max(1.0_pREAL-sumf_tw,W_FLOOR))
    if (prm%sum_N_tr > 0) &
      dst%Lambda_tr(:,en) = prm%i_tr*prm%D &
                          / (1.0_pREAL+prm%D*matmul(prm%h_tr_tr,f_over_t_tr)/max(1.0_pREAL-sumf_tr,W_FLOOR))

    dst%tau_pass(:,en) = mu*prm%b_sl*sqrt(matmul(prm%h_sl_sl,stt%rho_mob(:,en)+stt%rho_dip(:,en)))
    if (prm%tau_band > 0.0_pREAL) then                                                              ! band spacing: bands on the other three planes
      sb = max(stt%s_b(1:4,en),0.0_pREAL)
      where (sb < 0.999_pREAL)
        sb = min(sb/(1.0_pREAL - sb),99.0_pREAL)
      elsewhere
        sb = 99.0_pREAL
      end where
      do i = 1, prm%sum_N_sl
        dst%tau_pass(i,en) = dst%tau_pass(i,en) + prm%tau_band*sqrt(sum(sb) - sb((i+2)/3))
      end do
    end if
    if (prm%tau_x > 0.0_pREAL) &                                                                    ! hardening beyond the forest term
      dst%tau_pass(:,en) = dst%tau_pass(:,en) + prm%tau_x*(1.0_pREAL - exp(-stt%gamma_sl(:,en)/prm%gamma_x))

  end associate

end subroutine twintrip_dependentState


!--------------------------------------------------------------------------------------------------
!> @brief Homogenized stiffness of all regions (Reuss or Voigt).
!--------------------------------------------------------------------------------------------------
module function plastic_twintrip_homogenizedC(ph,en) result(homogenizedC)

  integer, intent(in) :: ph, en
  real(pREAL), dimension(6,6) :: homogenizedC

  real(pREAL), dimension(4) :: wT, wE, wA
  real(pREAL), dimension(6,6) :: C
  real(pREAL), dimension(15) :: key


  call fractions(ph,en,wT=wT,wE=wE,wA=wA)
  C = elastic_C66(ph,en)
  key = [wT,wE,wA,C(1,1),C(1,2),C(4,4)]
  associate(dst => dependentState(ph))                                                              ! called many times per state: reuse the last result
    if (any(key /= dst%C_key(:,en))) then
      dst%C_key(:,en) = key
      dst%C_bar(:,:,en) = twintrip_C66(C,wT,wE,wA,ph)
    end if
    homogenizedC = dst%C_bar(:,:,en)
  end associate

end function plastic_twintrip_homogenizedC


!--------------------------------------------------------------------------------------------------
!> @brief Homogenized stiffness for given austenite stiffness and region volume fractions.
!--------------------------------------------------------------------------------------------------
function twintrip_C66(C,wT,wE,wA,ph) result(Cbar)

  real(pREAL), dimension(6,6), intent(in) :: C
  real(pREAL), dimension(4),   intent(in) :: wT, wE, wA
  integer,                     intent(in) :: ph
  real(pREAL), dimension(6,6) :: Cbar

  real(pREAL), dimension(5) :: c_hP
  real(pREAL), dimension(6,6) :: C_r
  real(pREAL) :: w_g, C11, C12, C13, C33, C44, C14
  integer :: p, i


  associate(prm => param(ph))

    if (sum(wT) + sum(wE) + sum(wA) <= 0.0_pREAL) then                                              ! austenite only: exactly C
      Cbar = C
      return
    end if
    w_g = max(1.0_pREAL - sum(wT) - sum(wE) - sum(wA),0.0_pREAL)
    if (prm%user_C_hP) then
      c_hP = prm%C_hP
    else                                                                                            ! Martin 1972, Wong et al. 2016 eqs. (47), (48)
      C11 = (C(1,1) + C(1,2) + 2.0_pREAL*C(4,4))/2.0_pREAL
      C12 = (C(1,1) + 5.0_pREAL*C(1,2) - 2.0_pREAL*C(4,4))/6.0_pREAL
      C33 = (C(1,1) + 2.0_pREAL*C(1,2) + 4.0_pREAL*C(4,4))/3.0_pREAL
      C13 = (C(1,1) + 2.0_pREAL*C(1,2) - 2.0_pREAL*C(4,4))/3.0_pREAL
      C44 = (C(1,1) - C(1,2) + C(4,4))/3.0_pREAL
      C14 = (C(1,1) - C(1,2) - 2.0_pREAL*C(4,4))/(3.0_pREAL*sqrt(2.0_pREAL))
      c_hP = [C11 - C14**2/C44, C12 + C14**2/C44, C44 - C14**2/(0.5_pREAL*(C11 - C12)), C13, C33]
    end if

    Cbar = w_g*inv66_if(C,prm%Reuss)
    do p = 1, 4
      if (wT(p) > 0.0_pREAL) then
        C_r = C(1,1)*prm%C_T(:,:,1,p) + C(1,2)*prm%C_T(:,:,2,p) + C(4,4)*prm%C_T(:,:,3,p)
        Cbar = Cbar + wT(p)*inv66_if(C_r,prm%Reuss)
      end if
      if (wE(p) > 0.0_pREAL) then
        C_r = 0.0_pREAL
        do i = 1, 5
          C_r = C_r + c_hP(i)*prm%C_E(:,:,i,p)
        end do
        Cbar = Cbar + wE(p)*inv66_if(C_r,prm%Reuss)
      end if
      if (wA(p) > 0.0_pREAL) Cbar = Cbar + wA(p)*inv66_if(prm%C_A(:,:,p),prm%Reuss)
    end do
    if (prm%Reuss) Cbar = inv66(Cbar)

  end associate

end function twintrip_C66


!--------------------------------------------------------------------------------------------------
!> @brief Volume fractions of the austenite and of the product regions on each plane.
!--------------------------------------------------------------------------------------------------
subroutine fractions(ph,en,w_g,wT,wE,wA)

  integer, intent(in) :: ph, en
  real(pREAL),               intent(out), optional :: w_g
  real(pREAL), dimension(4), intent(out), optional :: wT, wE, wA

  real(pREAL), dimension(4) :: T_, E_, A_
  integer :: p


  associate(prm => param(ph), stt => state(ph))
    T_ = 0.0_pREAL; E_ = 0.0_pREAL; A_ = 0.0_pREAL
    do p = 1, 4
      if (prm%sum_N_tw > 0) T_(p) = max(sum(stt%f_tw(3*p-2:3*p,en)),0.0_pREAL)
      if (prm%sum_N_tr > 0) E_(p) = sum(stt%f_tr(3*p-2:3*p,en))
      if (prm%alpha)        A_(p) = max(stt%f_a(p,en),0.0_pREAL)
    end do
    E_ = max(E_ - A_,0.0_pREAL)
    if (present(w_g)) w_g = 1.0_pREAL - sum(stt%f_tw(:,en)) - sum(stt%f_tr(:,en))
    if (prm%growth) then                                                                            ! alpha' grown into the austenite
      A_ = A_ + max(stt%f_g(:,en),0.0_pREAL)
      if (present(w_g)) w_g = w_g - sum(stt%f_g(:,en))
    end if
    if (present(wT)) wT = T_
    if (present(wE)) wE = E_
    if (present(wA)) wA = A_
  end associate

end subroutine fractions


!--------------------------------------------------------------------------------------------------
!> @brief Write results to HDF5 output file.
!--------------------------------------------------------------------------------------------------
module subroutine plastic_twintrip_result(ph,group)

  integer,          intent(in) :: ph
  character(len=*), intent(in) :: group

  integer :: ou, en
  real(pREAL), dimension(:,:), allocatable :: w


  associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))
    do ou = 1, size(prm%output)
      select case(trim(prm%output(ou)))
        case('rho_mob')
          call result_writeDataset(stt%rho_mob,group,'rho_mob','mobile dislocation density','1/m²',prm%systems_sl)
        case('rho_dip')
          call result_writeDataset(stt%rho_dip,group,'rho_dip','dislocation dipole density','1/m²',prm%systems_sl)
        case('gamma_sl')
          call result_writeDataset(stt%gamma_sl,group,'gamma_sl','plastic shear (austenite)','1',prm%systems_sl)
        case('Lambda_sl')
          call result_writeDataset(dst%Lambda_sl,group,'Lambda_sl','mean free path for slip','m',prm%systems_sl)
        case('tau_pass')
          call result_writeDataset(dst%tau_pass,group,'tau_pass','passing stress for slip','Pa',prm%systems_sl)
        case('f_tw')
          if (prm%sum_N_tw > 0) call result_writeDataset(stt%f_tw,group,'f_tw','twinned volume fraction', &
                                                         'm³/m³',prm%systems_tw)
        case('gamma_tw')
          if (prm%sum_N_tw > 0) call result_writeDataset(stt%f_tw*spread(prm%gamma_char_tw,2,size(stt%f_tw,2)), &
                                                         group,'gamma_tw','twinning shear','1',prm%systems_tw)
        case('Lambda_tw')
          if (prm%sum_N_tw > 0) call result_writeDataset(dst%Lambda_tw,group,'Lambda_tw', &
                                                         'mean free path for twinning','m',prm%systems_tw)
        case('f_tr')
          if (prm%sum_N_tr > 0) call result_writeDataset(stt%f_tr,group,'f_tr', &
                                                         'transformed volume fraction (epsilon and alpha'')', &
                                                         'm³/m³',prm%systems_tw)
        case('f_eps','f_alpha')
          allocate(w(4,size(stt%rho_mob,2)))
          do en = 1, size(w,2)
            if (trim(prm%output(ou)) == 'f_eps') then
              call fractions(ph,en,wE=w(:,en))
            else
              call fractions(ph,en,wA=w(:,en))
            end if
          end do
          call result_writeDataset(w,group,trim(prm%output(ou)),'volume fraction per {111} plane','m³/m³')
          deallocate(w)
        case('f_growth')
          if (prm%growth) call result_writeDataset(stt%f_g,group,'f_growth', &
                                                   'alpha'' grown into the austenite per {111} plane (part of f_alpha)','m³/m³')
        case('f_band')
          if (prm%band) call result_writeDataset(stt%s_b,group,'f_band','fraction of each {111} plane in slip bands','1')
        case('misfit')
          if (prm%C_bs > 0.0_pREAL) &
            call result_writeDataset(plasticState(ph)%state(prm%o_Z+1:prm%o_Z+6,:),group,'misfit', &
                                     'f_alpha times plastic strain of the other regions minus alpha'' (11,22,33,23,13,12)','1')
        case('xi_sl_tw','xi_sl_eps','xi_sl_alpha','gamma_sl_tw','gamma_sl_eps','gamma_sl_alpha')
          call regions_result(trim(prm%output(ou)))
      end select
    end do
  end associate

  contains

  subroutine regions_result(label)
    character(len=*), intent(in) :: label
    type(tRegions) :: R
    select case(label(index(label,'_',back=.true.)+1:))
      case('tw');    R = param(ph)%Tw
      case('eps');   R = param(ph)%Ep
      case('alpha'); R = param(ph)%Al
    end select
    if (.not. R%plastic) return
    if (label(1:2) == 'xi') then
      call result_writeDataset(plasticState(ph)%state(R%o_xi+1:R%o_xi+4*R%N_fam,:),group,label, &
                               'slip resistance per {111} plane (slip family fastest)','Pa')
    else
      call result_writeDataset(plasticState(ph)%state(R%o_gamma+1:R%o_gamma+4,:),group,label, &
                               'accumulated slip per {111} plane','1')
    end if
  end subroutine regions_result

end subroutine plastic_twintrip_result


!--------------------------------------------------------------------------------------------------
!> @brief Mandel stress in alpha' (M_a) and in all other regions (M_o) from the back stress.
!> @details State Z = f (e_o - e_alpha), f = sum(f_a) + sum(f_g), e: mean plastic strains. alpha' that has just formed
!> inherits e_o, which makes dZ/dt = f (d_o - d_alpha) free of a transformation term.
!> M_a = Mp + C (1-f) Z/(f+F_REG), M_o = Mp - C f Z/(f+F_REG), hence f M_a + (1-f) M_o = Mp for any f.
!--------------------------------------------------------------------------------------------------
pure subroutine phase_stresses(Mp,ph,en,M_o,M_a)

  real(pREAL), dimension(3,3), intent(in)  :: Mp
  integer,                     intent(in)  :: ph, en
  real(pREAL), dimension(3,3), intent(out) :: M_o, M_a

  real(pREAL), dimension(3,3) :: Z
  real(pREAL) :: f


  M_o = Mp
  M_a = Mp
  associate(prm => param(ph), stt => state(ph))
    if (.not. prm%C_bs > 0.0_pREAL) return
    f = alpha_total(ph,en)
    Z = math_Voigt6to33_stress(plasticState(ph)%state(prm%o_Z+1:prm%o_Z+6,en))
    M_o = Mp - prm%C_bs*f/(f+F_REG)*Z
    M_a = Mp + prm%C_bs*(1.0_pREAL-f)/(f+F_REG)*Z
  end associate

end subroutine phase_stresses


!--------------------------------------------------------------------------------------------------
!> @brief Volume fraction of alpha' (both routes).
!--------------------------------------------------------------------------------------------------
pure real(pREAL) function alpha_total(ph,en) result(f)

  integer, intent(in) :: ph, en


  f = sum(max(state(ph)%f_a(:,en),0.0_pREAL))
  if (param(ph)%growth) f = f + sum(max(state(ph)%f_g(:,en),0.0_pREAL))

end function alpha_total


!--------------------------------------------------------------------------------------------------
!> @brief 1/(1+exp(x)) without overflow.
!--------------------------------------------------------------------------------------------------
pure real(pREAL) function logistic(x)

  real(pREAL), intent(in) :: x


  logistic = 1.0_pREAL/(1.0_pREAL + exp(min(x,700.0_pREAL)))

end function logistic


!--------------------------------------------------------------------------------------------------
!> @brief Faulted share of the slip of each system, phi_i = logistic((Gamma_eff,i - Gamma_c)/w_Gamma).
!--------------------------------------------------------------------------------------------------
function fault_share(M_o,T,ph) result(phi)

  real(pREAL), dimension(3,3), intent(in) :: M_o
  real(pREAL),                 intent(in) :: T
  integer,                     intent(in) :: ph
  real(pREAL), dimension(param(ph)%sum_N_sl) :: phi

  integer :: i
  real(pREAL) :: G


  associate(prm => param(ph))
    G = prm%Gamma_sf%at(T)
    do i = 1, prm%sum_N_sl
      phi(i) = logistic((G - 0.5_pREAL*prm%b_partial*math_tensordot(M_o,prm%Pq_sl(1:3,1:3,i)) - prm%Gamma_c)/prm%w_Gamma)
    end do
  end associate

end function fault_share


!--------------------------------------------------------------------------------------------------
!> @brief Slip, twinning and transformation rates and (optionally) Lp and dLp/dMp.
!> @details gd: austenite slip rates (signed), fd_tw, fd_tr: df/dt, gT/gE/gA: sum of |slip rates| in
!> the twin/epsilon/alpha' region of each plane, fd_a: alpha' rates, nT/nE/nA: sum n |gd| per family,
!> Lp_a: contribution of slip in alpha' to Lp (if present, Lp is without the alpha' shape strain), fd_g: rates of alpha' growing into the austenite. The back stress depends on the state only: dM_o/dMp = dM_a/dMp = I.
!--------------------------------------------------------------------------------------------------
subroutine kinetics(Mp,T,ph,en,gd,fd_tw,fd_tr,gT,gE,gA,Lp,dLp_dMp,fd_a,nT,nE,nA,Lp_a,fd_g,E_tr)

  real(pREAL), dimension(3,3), intent(in) :: Mp
  real(pREAL),                 intent(in) :: T
  integer,                     intent(in) :: ph, en
  real(pREAL), dimension(param(ph)%sum_N_sl), intent(out) :: gd
  real(pREAL), dimension(param(ph)%sum_N_tw), intent(out) :: fd_tw
  real(pREAL), dimension(param(ph)%sum_N_tr), intent(out) :: fd_tr
  real(pREAL), dimension(4),                  intent(out) :: gT, gE, gA
  real(pREAL), dimension(3,3),     intent(out), optional :: Lp
  real(pREAL), dimension(3,3,3,3), intent(out), optional :: dLp_dMp
  real(pREAL), dimension(4),       intent(out), optional :: fd_a
  real(pREAL), dimension(:,:),     intent(out), optional :: nT, nE, nA
  real(pREAL), dimension(3,3),     intent(out), optional :: Lp_a
  real(pREAL), dimension(4),       intent(out), optional :: fd_g
  real(pREAL), dimension(3,3),     intent(out), optional :: E_tr                                    !< rate of the transformation strain of the alpha' formed in the austenite

  real(pREAL), dimension(3,3) :: M_o, M_a
  real(pREAL), dimension(param(ph)%sum_N_sl) :: dgd, phi
  real(pREAL), dimension(4) :: wT, wE, wA, S_p
  real(pREAL) :: w_g, w_t, mu, nu, Gamma_sf, x0, tau_r, tau_hat, dG, amp, dth, c_b
  real(pREAL), dimension(4) :: site
  real(pREAL), dimension(6) :: F_v
  real(pREAL), dimension(3,3) :: E, dA, dsgd
  real(pREAL), dimension(3,3,6) :: W
  real(pREAL), dimension(3,3,4) :: dS_p, dgE
  real(pREAL), dimension(3,3,12) :: dfd_tr
  integer :: k, l, m, n, i, p
  logical :: flow, deriv, strain, dstrain


  flow  = present(Lp)
  deriv = present(dLp_dMp)
  if (flow)  Lp = 0.0_pREAL
  if (deriv) dLp_dMp = 0.0_pREAL
  if (present(Lp_a)) Lp_a = 0.0_pREAL
  strain  = param(ph)%shape .and. flow .and. .not. present(Lp_a)                                    ! alpha' shape strain in Lp
  dstrain = strain .and. deriv
  call phase_stresses(Mp,ph,en,M_o,M_a)

  associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))

    call fractions(ph,en,w_g,wT,wE,wA)
    w_g = max(w_g,0.0_pREAL)
    w_t = w_g                                                                                       ! austenite open to transformation
    if (prm%f_min > 0.0_pREAL) w_t = w_g*min(max((w_g - prm%f_min)/prm%f_min,0.0_pREAL),1.0_pREAL)

    ! austenite slip
    call kinetics_sl(M_o,T,ph,en,gd,dgd)
    if (flow) then
      do i = 1, prm%sum_N_sl
        if (dEq0(gd(i))) cycle
        Lp = Lp + w_g*gd(i)*prm%P_sl(1:3,1:3,i)
        if (.not. deriv) cycle
        forall (k=1:3,l=1:3,m=1:3,n=1:3) &
          dLp_dMp(k,l,m,n) = dLp_dMp(k,l,m,n) + w_g*dgd(i)*prm%P_sl(k,l,i)*prm%P_sl(m,n,i)
      end do
    end if

    ! twinning and gamma->epsilon: nucleation on the twin systems
    if (prm%sum_N_tw + prm%sum_N_tr > 0) then
      mu = elastic_mu(ph,en,prm%isotropic_bound)
      nu = elastic_nu(ph,en,prm%isotropic_bound)
      Gamma_sf = prm%Gamma_sf%at(T)
      x0 = mu*prm%b_sl(1)**2*(2.0_pREAL+nu)/(Gamma_sf*8.0_pREAL*PI*(1.0_pREAL-nu))
      tau_r = mu*prm%b_sl(1)/(2.0_pREAL*PI)*(1.0_pREAL/(x0+prm%x_c)+cos(PI/3.0_pREAL)/x0)
    end if
    if (prm%sum_N_tw > 0) then
      tau_hat = 3.0_pREAL*prm%b_tw(1)*mu/prm%L_tw + Gamma_sf/(3.0_pREAL*prm%b_tw(1))
      dth = 0.0_pREAL
      call nucleation(fd_tw,prm%r,prm%L_tw,prm%t_tw,dst%Lambda_tw(:,en),prm%gamma_char_tw)
    end if
    if (prm%epsband) then                                                                           ! epsilon forms with the slip bands, no shear of its own
      amp = prm%c_eps*w_t*prm%a_band_0
      if (prm%m_band > 0.0_pREAL) amp = amp*(prm%Gamma_sf%at(prm%Gamma_sf%x_ref)/Gamma_sf)**prm%m_band
      if (prm%m_eps  > 0.0_pREAL) amp = amp*(prm%Gamma_sf%at(prm%Gamma_sf%x_ref)/Gamma_sf)**prm%m_eps
      do p = 1, 4
        fd_tr(3*p-2:3*p) = amp*max(1.0_pREAL - stt%s_b(p,en),0.0_pREAL)*sum(abs(gd(3*p-2:3*p)))/3.0_pREAL
      end do
      if (prm%fault) then                                                                           ! only the faulted share of the slip forms epsilon
        phi = fault_share(M_o,T,ph)
        do p = 1, 4
          fd_tr(3*p-2:3*p) = amp*max(1.0_pREAL - stt%s_b(p,en),0.0_pREAL)*sum(phi(3*p-2:3*p)*abs(gd(3*p-2:3*p)))/3.0_pREAL
        end do
      end if
      if (dstrain) dfd_tr = 0.0_pREAL
    elseif (prm%sum_N_tr > 0) then
      dG = prm%Delta_G%at(T)
      dth = 0.0_pREAL
      if (dNeq0(prm%Delta_V_eps)) then                                                              ! work of the mean stress on the volume change of epsilon
        dG  = dG - prm%V_mol*prm%Delta_V_eps*math_trace33(M_o)/3.0_pREAL
        dth = -(prm%h/prm%V_mol - 2.0_pREAL*prm%rho)*prm%V_mol*prm%Delta_V_eps/(9.0_pREAL*prm%b_tr(1)) ! d tau_hat/d M_kk
      end if
      tau_hat = 3.0_pREAL*prm%b_tr(1)*mu/prm%L_tr &
              + (Gamma_sf + (prm%h/prm%V_mol - 2.0_pREAL*prm%rho)*dG)/(3.0_pREAL*prm%b_tr(1))
      if (dstrain) then
        dfd_tr = 0.0_pREAL
        call nucleation(fd_tr,prm%s,prm%L_tr,prm%t_tr,dst%Lambda_tr(:,en),spread(GAMMA_EPS,1,12),dfd_tr)
      else
        call nucleation(fd_tr,prm%s,prm%L_tr,prm%t_tr,dst%Lambda_tr(:,en),spread(GAMMA_EPS,1,12))
      end if
    end if

    ! slip in the product regions
    call regions_kinetics(prm%Tw,M_o,wT,gT,nT)
    if (dstrain) then
      dgE = 0.0_pREAL
      call regions_kinetics(prm%Ep,M_o,wE,gE,nE,dg_dM=dgE)
    else
      call regions_kinetics(prm%Ep,M_o,wE,gE,nE)
    end if
    call regions_kinetics(prm%Al,M_a,wA,gA,nA,Lp_a)

    ! alpha' at epsilon lamellae sheared on the other planes, and growing from the band into the austenite
    if (present(fd_a)) fd_a = 0.0_pREAL
    if (present(fd_g)) fd_g = 0.0_pREAL
    if (present(E_tr)) E_tr = 0.0_pREAL
    if (prm%alpha .and. (present(fd_a) .or. present(fd_g) .or. strain)) then
      do p = 1, 4
        S_p(p) = wE(p)*gE(p) + GAMMA_EPS*sum(fd_tr(3*p-2:3*p))
      end do
      if (prm%epsband) S_p = wE*gE                                                                  ! epsilon from bands brings no shear
      dA = 0.0_pREAL
      if (prm%band) then                                                                            ! sites in slip bands
        site = min(max(stt%s_b(1:4,en),0.0_pREAL),1.0_pREAL)
        site = prm%chi_band*site + (1.0_pREAL - prm%chi_band)*site*(sum(site) - site)
      end if
      if (dstrain) then
        do p = 1, 4
          dS_p(1:3,1:3,p) = wE(p)*dgE(1:3,1:3,p) + GAMMA_EPS*sum(dfd_tr(1:3,1:3,3*p-2:3*p),3)
        end do
        dsgd = 0.0_pREAL
        do i = 1, prm%sum_N_sl
          dsgd = dsgd + sign(1.0_pREAL,gd(i))*dgd(i)*prm%P_sl(1:3,1:3,i)
        end do
      end if
      do p = 1, 4
        if (prm%shape) then                                                                         ! all 6 variants, work on the strain not yet supplied by epsilon
          E = 0.0_pREAL
          if (sum(stt%f_tr(3*p-2:3*p,en)) > F_MIN) then
            do i = 3*p-2, 3*p
              E = E + stt%f_tr(i,en)*prm%P_tw(1:3,1:3,i)
            end do
            E = GAMMA_EPS*E/sum(stt%f_tr(3*p-2:3*p,en)) + prm%Delta_V_eps/3.0_pREAL*math_I3
          end if
          dG = prm%Delta_G_alpha%at(T)
          amp = prm%k_alpha*wE(p)*(sum(S_p) - (1.0_pREAL - prm%chi_alpha)*S_p(p))
          do i = 1, 6
            W(1:3,1:3,i) = prm%U_a(1:3,1:3,i,p) - prm%V_mol*E
            F_v(i) = logistic((dG - math_tensordot(M_o,W(1:3,1:3,i)))/prm%G_s)
          end do
          if (present(fd_a)) fd_a(p) = amp*sum(F_v)
          if (dstrain) dA = prm%k_alpha*wE(p)*(sum(dS_p,3) - (1.0_pREAL - prm%chi_alpha)*dS_p(1:3,1:3,p))
          if (strain) call shape_strain(p,amp,F_v,E,W,dA)
        elseif (present(fd_a)) then
          dG = prm%Delta_G_alpha%at(T)
          if (prm%alpha_stress) &                                                                   ! best variant of the plane, stress in the austenite
            dG = dG - maxval([(math_tensordot(M_o,prm%U_a(1:3,1:3,i,p)),i=1,6)])
          fd_a(p) = prm%k_alpha/(1.0_pREAL + exp(dG/prm%G_s)) &
                  * wE(p)*(sum(S_p) - (1.0_pREAL - prm%chi_alpha)*S_p(p))
        end if
        if (prm%growth) then                                                                        ! all 6 variants
          dG = prm%Delta_G_alpha%at(T)
          amp = prm%k_growth*w_t*(wE(p) + wA(p) + prm%f_site0)*sum(abs(gd))
          c_b = 0.0_pREAL
          if (prm%band) then
            c_b = prm%k_band*w_t*site(p)
            amp = amp + c_b*sum(abs(gd))
          end if
          do i = 1, 6
            F_v(i) = logistic((dG - math_tensordot(M_o,prm%U_a(1:3,1:3,i,p)))/prm%G_s)
          end do
          if (present(fd_g)) fd_g(p) = amp*sum(F_v)
          if (present(E_tr)) then
            do i = 1, 6
              E_tr = E_tr + amp*F_v(i)*prm%D_a(1:3,1:3,i,p)
            end do
          end if
          if (dstrain) dA = prm%k_growth*w_t*(wE(p) + wA(p) + prm%f_site0)*dsgd
          if (dstrain .and. prm%band) dA = dA + c_b*dsgd
          if (strain) call shape_strain(p,amp,F_v,reshape(spread(0.0_pREAL,1,9),[3,3]),prm%U_a(1:3,1:3,1:6,p),dA)
        end if
      end do
    end if

  end associate

  contains

  !> adds amp sum_v F_v dev(d_v (x) n_v - E0) of the variants of plane pp to Lp, and its tangent
  !> (D_v F_v) (x) d amp/dMp + amp F_v (1 - F_v)/G_s D_v (x) W_v, W_v: tensor that does the work in F_v
  subroutine shape_strain(pp,amp_,F_,E0,W_,dA_)
    integer,                       intent(in) :: pp
    real(pREAL),                   intent(in) :: amp_
    real(pREAL), dimension(6),     intent(in) :: F_
    real(pREAL), dimension(3,3),   intent(in) :: E0, dA_
    real(pREAL), dimension(3,3,6), intent(in) :: W_
    real(pREAL), dimension(3,3) :: D, DF
    real(pREAL) :: c
    integer :: v
    DF = 0.0_pREAL
    do v = 1, 6
      D = param(ph)%D_a(1:3,1:3,v,pp) - E0
      D = D - math_I3*math_trace33(D)/3.0_pREAL
      Lp = Lp + amp_*F_(v)*D
      if (.not. deriv) cycle
      DF = DF + F_(v)*D
      c = amp_*F_(v)*(1.0_pREAL - F_(v))/param(ph)%G_s
      forall (k=1:3,l=1:3,m=1:3,n=1:3) &
        dLp_dMp(k,l,m,n) = dLp_dMp(k,l,m,n) + c*D(k,l)*W_(m,n,v)
    end do
    if (deriv) then
      forall (k=1:3,l=1:3,m=1:3,n=1:3) &
        dLp_dMp(k,l,m,n) = dLp_dMp(k,l,m,n) + DF(k,l)*dA_(m,n)
    end if
  end subroutine shape_strain

  !> volume fraction rates of twins or epsilon (Wong et al. 2016) with |dot_gamma_sl| in the nucleation
  !> rate; adds gamma_char fd P_tw to Lp and its tangent, including the nucleation-rate dependence;
  !> dfd_dM: d fd/d Mp (entries of inactive systems are left as they are); dth (host): d tau_hat/d Mp_kk
  subroutine nucleation(fd,r,L_n,t_n,Lambda,gamma_char,dfd_dM)
    real(pREAL), dimension(12), intent(out) :: fd
    real(pREAL), dimension(12), intent(in)  :: r, t_n, Lambda, gamma_char
    real(pREAL), dimension(3,3,12), intent(inout), optional :: dfd_dM
    real(pREAL),                intent(in)  :: L_n
    real(pREAL) :: tau, P, dP_dtau, P_ncs, dP_ncs_dtau, N0, V, c, dfd_dtau, dfd_dp
    real(pREAL), dimension(3,3) :: dN0_dMp
    integer :: kk, s1, s2
    associate(prm => param(ph), stt => state(ph))
      do kk = 1, 12
        fd(kk) = 0.0_pREAL
        tau = math_tensordot(M_o,prm%P_tw(1:3,1:3,kk))
        if (.not. (tau > tol_math_check .and. (tau < tau_r .or. prm%open_gate))) cycle
        if (tau_hat <= 0.0_pREAL) then                                          ! driving force exceeds the fault energy: no barrier
          P = 1.0_pREAL
          dP_dtau = 0.0_pREAL
        else
          P = exp(-(tau_hat/tau)**r(kk))
          dP_dtau = r(kk)*(tau_hat/tau)**r(kk)/tau*P
        end if
        s1 = prm%pair(1,kk); s2 = prm%pair(2,kk)
        N0 = (abs(gd(s2))*(stt%rho_mob(s1,en)+stt%rho_dip(s1,en)) &
            + abs(gd(s1))*(stt%rho_mob(s2,en)+stt%rho_dip(s2,en)))/(3.0_pREAL*L_n)
        if (prm%open_gate) then
          P_ncs = 1.0_pREAL
          dP_ncs_dtau = 0.0_pREAL
        else
          P_ncs = 1.0_pREAL - exp(-prm%V_cs/(K_B*T)*(tau_r-tau))
          dP_ncs_dtau = prm%V_cs/(K_B*T)*(P_ncs - 1.0_pREAL)
        end if
        V = PI/4.0_pREAL*Lambda(kk)**2*t_n(kk)
        c = w_t*V*P_ncs*P
        fd(kk) = c*N0
        if (flow) Lp = Lp + gamma_char(kk)*fd(kk)*prm%P_tw(1:3,1:3,kk)
        if (.not. deriv) cycle
        dfd_dtau = w_t*V*N0*(P*dP_ncs_dtau + P_ncs*dP_dtau)
        dN0_dMp = (sign(1.0_pREAL,gd(s2))*dgd(s2)*(stt%rho_mob(s1,en)+stt%rho_dip(s1,en))*prm%P_sl(1:3,1:3,s2) &
                 + sign(1.0_pREAL,gd(s1))*dgd(s1)*(stt%rho_mob(s2,en)+stt%rho_dip(s2,en))*prm%P_sl(1:3,1:3,s1)) &
                / (3.0_pREAL*L_n)
        forall (k=1:3,l=1:3,m=1:3,n=1:3) &
          dLp_dMp(k,l,m,n) = dLp_dMp(k,l,m,n) + gamma_char(kk)*prm%P_tw(k,l,kk) &
                                               * (dfd_dtau*prm%P_tw(m,n,kk) + c*dN0_dMp(m,n))
        if (present(dfd_dM)) dfd_dM(1:3,1:3,kk) = dfd_dtau*prm%P_tw(1:3,1:3,kk) + c*dN0_dMp
        if (dNeq0(dth) .and. dNeq0(dP_dtau)) then                                                   ! barrier depends on the mean stress
          dfd_dp = -w_t*V*N0*P_ncs*dP_dtau*tau/tau_hat*dth
          forall (k=1:3,l=1:3,m=1:3) &
            dLp_dMp(k,l,m,m) = dLp_dMp(k,l,m,m) + gamma_char(kk)*prm%P_tw(k,l,kk)*dfd_dp
          if (present(dfd_dM)) dfd_dM(1:3,1:3,kk) = dfd_dM(1:3,1:3,kk) + dfd_dp*math_I3
        end if
      end do
    end associate
  end subroutine nucleation

  !> power-law slip in the product regions of one kind
  subroutine regions_kinetics(R,M_R,w,g,nG,Lp_R,dg_dM)
    type(tRegions),              intent(in) :: R
    real(pREAL), dimension(3,3), intent(in) :: M_R                                                  !< Mandel stress in these regions
    real(pREAL), dimension(4),   intent(in) :: w
    real(pREAL), dimension(4),   intent(out) :: g
    real(pREAL), dimension(:,:), intent(out), optional :: nG
    real(pREAL), dimension(3,3), intent(inout), optional :: Lp_R                                    !< sum of their contributions to Lp
    real(pREAL), dimension(3,3,4), intent(inout), optional :: dg_dM                                 !< d g/d Mp per plane
    real(pREAL) :: tau, xi, gg, dg
    integer :: pp, j, f
    g = 0.0_pREAL
    if (present(nG)) nG = 0.0_pREAL
    if (.not. R%plastic) return
    do pp = 1, 4
      if (w(pp) <= F_MIN) cycle
      do j = 1, R%N_sys
        f = R%fam(j)
        tau = math_tensordot(M_R,R%P(1:3,1:3,j,pp))
        xi  = plasticState(ph)%state(R%o_xi+R%N_fam*(pp-1)+f,en)
        gg  = sign(R%dot_gamma_0(f)*(abs(tau)/xi)**R%n(f),tau)
        g(pp) = g(pp) + abs(gg)
        if (present(nG)) nG(f,pp) = nG(f,pp) + R%n(f)*abs(gg)
        if (.not. (flow .and. dNeq0(gg))) cycle
        Lp = Lp + w(pp)*gg*R%P(1:3,1:3,j,pp)
        if (present(Lp_R)) Lp_R = Lp_R + w(pp)*gg*R%P(1:3,1:3,j,pp)
        if (.not. deriv) cycle
        dg = w(pp)*gg*R%n(f)/tau
        forall (k=1:3,l=1:3,m=1:3,n=1:3) &
          dLp_dMp(k,l,m,n) = dLp_dMp(k,l,m,n) + dg*R%P(k,l,j,pp)*R%P(m,n,j,pp)
        if (present(dg_dM)) dg_dM(1:3,1:3,pp) = dg_dM(1:3,1:3,pp) + abs(gg)*R%n(f)/tau*R%P(1:3,1:3,j,pp)
      end do
    end do
  end subroutine regions_kinetics

end subroutine kinetics


!--------------------------------------------------------------------------------------------------
!> @brief Thermally activated glide in the austenite (dislotwin), written without overflow
!> (rate = rho b v_0 e^-A / (1 + v_0 e^-A B/(tau_eff b)), A = Q/kT x^q) and with the barrier term
!> x = softplus_delta(1 - (tau_eff/tau_0)^p) > 0, i.e. drag-controlled glide above tau_0 instead of NaN.
!--------------------------------------------------------------------------------------------------
pure subroutine kinetics_sl(Mp,T,ph,en,dot_gamma_sl,ddot_gamma_dtau_sl)

  real(pREAL), dimension(3,3), intent(in) :: Mp
  real(pREAL),                 intent(in) :: T
  integer,                     intent(in) :: ph, en
  real(pREAL), dimension(param(ph)%sum_N_sl), intent(out) :: dot_gamma_sl, ddot_gamma_dtau_sl

  real(pREAL) :: tau, tau_eff, SR, y, x, sg, A, u, du, den, rate, dA, Q_kB_T
  integer :: i


  associate(prm => param(ph), stt => state(ph), dst => dependentState(ph))
    do i = 1, prm%sum_N_sl
      tau = math_tensordot(Mp,prm%P_sl(1:3,1:3,i))
      tau_eff = abs(tau) - dst%tau_pass(i,en)
      if (.not. tau_eff > tol_math_check) then
        dot_gamma_sl(i) = 0.0_pREAL
        ddot_gamma_dtau_sl(i) = 0.0_pREAL
        cycle
      end if
      Q_kB_T = prm%Q_sl(i)/(K_B*T)
      SR = tau_eff/prm%tau_0(i)
      y  = (1.0_pREAL - SR**prm%p(i))/prm%delta_sl
      if (y > 30.0_pREAL) then                                                                      ! softplus(y) = y to double precision
        x  = y*prm%delta_sl
        sg = 1.0_pREAL
      else
        x  = prm%delta_sl*log(1.0_pREAL + exp(y))
        sg = 1.0_pREAL/(1.0_pREAL + exp(-y))
      end if
      A   = Q_kB_T*x**prm%q(i)
      u   = prm%v_0(i)*exp(-A)
      dA  = Q_kB_T*prm%q(i)*x**(prm%q(i)-1.0_pREAL)*sg*(-prm%p(i)*SR**(prm%p(i)-1.0_pREAL)/prm%tau_0(i))
      du  = -u*dA
      den = tau_eff*prm%b_sl(i) + u*prm%B(i)
      rate = stt%rho_mob(i,en)*prm%b_sl(i)*u*tau_eff*prm%b_sl(i)/den
      dot_gamma_sl(i) = sign(rate,tau)
      ddot_gamma_dtau_sl(i) = stt%rho_mob(i,en)*prm%b_sl(i) &
                            * (du*(tau_eff*prm%b_sl(i))**2 + u**2*prm%b_sl(i)*prm%B(i))/den**2
    end do
  end associate

end subroutine kinetics_sl


#if defined(METAL) && defined(GRID)
!--------------------------------------------------------------------------------------------------
!> @brief Upload the model of a phase to the GPU constitutive kernel (cp_model_twintrip,
!> cp_models_composite.h). Returns the GPU handle or a negative number if the phase stays on the CPU.
!> @details dims = [N_tw, N_tr, alpha' (2: with back stress, +2: with growth), N_sys/N_fam of the twin, epsilon, alpha' regions, Reuss, sizeState],
!> blob = [13 region compliances (Reuss) or stiffnesses (Voigt): austenite, twin p, epsilon p, alpha' p;
!> P_sl, n0_sl, P_tw; forestProjection, h_sl_sl, (h_sl_tw), (h_sl_tr), (h_tw_tw), (h_tr_tr);
!> b_sl, Q_sl, v_0, i_sl, p, q, tau_0, B, d_caron; (t_tw, r, gamma_char_tw); (t_tr, s); pair;
!> per plastic region kind: P, fam, dot_gamma_0, n, xi_inf, h_0, a; Gamma_sf, Delta_G, Delta_G_alpha as
!> [degree, x_ref, coef(0:4)]; 20 scalars, extend_dislocations, omit_dipoles, open_gate, C_backstress, alpha_stress, U_a, Delta_V_eps,
!> chi_alpha, k_growth, alpha_shape_strain, D_a, f_gamma_min, k_GJ, sigma_GJ, f_site0, k_band, a_band_0, m_band, chi_band,
!> eps_from_bands, m_eps_band, misfit_transformation, alpha_work_deviatoric, Gamma_c, w_Gamma, b_partial,
!> c_fault_storage (0 if fault_storage is off), tau_band, (d x n) (x) n of the 12 slip systems, m_annihilation, tau_x, gamma_x]
!> (see cp_twintrip_pack).
!--------------------------------------------------------------------------------------------------
module function plastic_twintrip_GPUadd(ph,C66,numerics,ndep) result(handle)

  integer, intent(in) :: ph
  real(pREAL), dimension(6,6), intent(in) :: C66
  real(pREAL), dimension(7), intent(in) :: numerics
  integer, intent(out) :: ndep                                                                     !< size of the dependent state passed along with the state
  integer :: handle

  real(pREAL), dimension(:), allocatable :: blob
  real(pREAL), dimension(13,6,6) :: M
  real(pREAL), dimension(6,6) :: C_r
  real(pREAL), dimension(5) :: c_hP
  real(pREAL), dimension(20) :: sc
  real(pREAL) :: C11, C12, C13, C33, C44, C14
  integer :: p, i, k_rnd
  real(pREAL), dimension(:), allocatable :: x_g                                                     ! GPU_golden
  character(len=:), allocatable :: reason


  handle = -1
  associate(prm => param(ph))

    ndep = 36 + 2*prm%sum_N_sl + prm%sum_N_tw + prm%sum_N_tr + merge(1,0,prm%alpha)
    if (prm%user_C_hP) then
      c_hP = prm%C_hP
    else                                                                                            ! as twintrip_C66
      C11 = (C66(1,1) + C66(1,2) + 2.0_pREAL*C66(4,4))/2.0_pREAL
      C12 = (C66(1,1) + 5.0_pREAL*C66(1,2) - 2.0_pREAL*C66(4,4))/6.0_pREAL
      C33 = (C66(1,1) + 2.0_pREAL*C66(1,2) + 4.0_pREAL*C66(4,4))/3.0_pREAL
      C13 = (C66(1,1) + 2.0_pREAL*C66(1,2) - 2.0_pREAL*C66(4,4))/3.0_pREAL
      C44 = (C66(1,1) - C66(1,2) + C66(4,4))/3.0_pREAL
      C14 = (C66(1,1) - C66(1,2) - 2.0_pREAL*C66(4,4))/(3.0_pREAL*sqrt(2.0_pREAL))
      c_hP = [C11 - C14**2/C44, C12 + C14**2/C44, C44 - C14**2/(0.5_pREAL*(C11 - C12)), C13, C33]
    end if
    M = 0.0_pREAL
    M(1,:,:) = inv66_if(C66,prm%Reuss)
    do p = 1, 4
      C_r = C66(1,1)*prm%C_T(:,:,1,p) + C66(1,2)*prm%C_T(:,:,2,p) + C66(4,4)*prm%C_T(:,:,3,p)
      M(1+p,:,:) = inv66_if(C_r,prm%Reuss)
      C_r = 0.0_pREAL
      do i = 1, 5
        C_r = C_r + c_hP(i)*prm%C_E(:,:,i,p)
      end do
      if (prm%sum_N_tr > 0) M(5+p,:,:) = inv66_if(C_r,prm%Reuss)
      if (prm%alpha)        M(9+p,:,:) = inv66_if(prm%C_A(:,:,p),prm%Reuss)
    end do

    blob = [(reshape(M(i,:,:),[36]),i=1,13), &
            reshape(prm%P_sl,[108]), reshape(prm%n0_sl,[36]), reshape(prm%P_tw,[108]), &
            reshape(prm%forestProjection,[144]), reshape(prm%h_sl_sl,[144])]
    if (prm%sum_N_tw > 0) blob = [blob, reshape(prm%h_sl_tw,[144])]
    if (prm%sum_N_tr > 0) blob = [blob, reshape(prm%h_sl_tr,[144])]
    if (prm%sum_N_tw > 0) blob = [blob, reshape(prm%h_tw_tw,[144])]
    if (prm%sum_N_tr > 0) blob = [blob, reshape(prm%h_tr_tr,[144])]
    blob = [blob, prm%b_sl, prm%Q_sl, prm%v_0, prm%i_sl, prm%p, prm%q, prm%tau_0, prm%B, prm%d_caron]
    if (prm%sum_N_tw > 0) blob = [blob, prm%t_tw, prm%r, prm%gamma_char_tw]
    if (prm%sum_N_tr > 0) blob = [blob, prm%t_tr, prm%s]
    blob = [blob, real(reshape(prm%pair,[24]),pREAL)]
    call region_blob(prm%Tw)
    call region_blob(prm%Ep)
    call region_blob(prm%Al)
    reason = ''
    if (dNeq0(prm%Delta_V_eps) .and. .not. prm%alpha) reason = 'Delta_V_eps without alpha'''
    call polynomial_blob(prm%Gamma_sf, prm%sum_N_tw + prm%sum_N_tr > 0 .or. prm%extendedDislocations)
    call polynomial_blob(prm%Delta_G,  prm%sum_N_tr > 0)
    call polynomial_blob(prm%Delta_G_alpha, prm%alpha)

    sc = 0.0_pREAL
    sc([3,4,5,15]) = [prm%Q_cl, prm%omega, prm%D, prm%delta_sl]
    if (prm%sum_N_tw > 0) sc([1,6,8]) = [prm%b_tw(1), prm%i_tw, prm%L_tw]
    if (prm%sum_N_tr > 0) sc([2,7,9,12,13,14]) = [prm%b_tr(1), prm%i_tr, prm%L_tr, prm%h, prm%V_mol, prm%rho]
    if (prm%sum_N_tw + prm%sum_N_tr > 0) sc([10,11]) = [prm%x_c, prm%V_cs]
    if (prm%alpha) sc([16,17,18]) = [prm%k_alpha, prm%G_s, prm%Delta_V]
    sc(19) = elastic_mu(ph,1,prm%isotropic_bound)
    sc(20) = elastic_nu(ph,1,prm%isotropic_bound)
    blob = [blob, sc, merge(1.0_pREAL,0.0_pREAL,prm%extendedDislocations), merge(1.0_pREAL,0.0_pREAL,prm%omitDipoles), &
            merge(1.0_pREAL,0.0_pREAL,prm%open_gate), prm%C_bs, &
            merge(1.0_pREAL,0.0_pREAL,prm%alpha_stress), reshape(prm%U_a,[216]), prm%Delta_V_eps, prm%chi_alpha, prm%k_growth, &
            merge(1.0_pREAL,0.0_pREAL,prm%shape), reshape(prm%D_a,[216]), prm%f_min, prm%k_GJ, prm%sigma_GJ, prm%f_site0, &
            prm%k_band, prm%a_band_0, prm%m_band, prm%chi_band, prm%c_eps, prm%m_eps, &
            merge(1.0_pREAL,0.0_pREAL,prm%mtr), merge(1.0_pREAL,0.0_pREAL,prm%work_dev), &
            prm%Gamma_c, prm%w_Gamma, prm%b_partial, merge(prm%c_fault_storage,0.0_pREAL,prm%fault_storage), prm%tau_band, &
            reshape(prm%Pq_sl,[108]), prm%m_ann, prm%tau_x, prm%gamma_x]

    block
      integer :: l
      character(len=pSTRLEN) :: golden
      call get_environment_variable('DAMASK_TWINTRIP_GOLDEN',golden,length=l)
      if (l > 0) then                                                                               ! diagnostics: reference values for the GPU policy, then stop
        call GPU_golden(trim(golden))
        call quit(0)
      end if
    end block
    if (reason == '') then
      handle = Metal_cpAddPhaseTwintrip(Metal_ctx, &
                                        int([prm%sum_N_tw,prm%sum_N_tr,merge(merge(2,1,prm%C_bs > 0.0_pREAL),0,prm%alpha)+merge(2,0,prm%growth)+merge(2,0,prm%band), &
                                             prm%Tw%N_sys,prm%Tw%N_fam,prm%Ep%N_sys,prm%Ep%N_fam,prm%Al%N_sys,prm%Al%N_fam, &
                                             merge(1,0,prm%Reuss),plasticState(ph)%sizeState],C_INT), &
                                        int(size(blob),C_INT),C66,blob,plasticState(ph)%atol,numerics)
      reason = 'region slip systems not supported or GPU initialization failed'
    end if
  end associate

  if (handle >= 0) then
    print'(/,1x,a,i0,a)', 'phase ',ph,': twintrip constitutive update on GPU'
  else
    print'(/,1x,a,i0,a)', 'phase ',ph,': twintrip constitutive update on CPU ('//reason//')'
  end if
  flush(IO_STDOUT)

  contains

  !> Fortran results for synthetic states and stresses of entry 1 (test_twintrip_policy.cpp)
  subroutine GPU_golden(fname)
    character(len=*), intent(in) :: fname
    integer, parameter :: N_SAMPLES = 200
    real(pREAL), dimension(plasticState(ph)%sizeState) :: x_saved, dot, Jd
    real(pREAL), dimension(3,3) :: Mp, Lp
    real(pREAL), dimension(3,3,3,3) :: dLp_dMp
    real(pREAL), dimension(6,6) :: C
    real(pREAL) :: sc_M
    integer :: u, t, pp, f, o, NS
    NS = plasticState(ph)%sizeState
    associate(prm => param(ph), dst => dependentState(ph))
    x_saved = plasticState(ph)%state(:,1)
    open(newunit=u,file=fname,access='stream',form='unformatted',status='replace')
    write(u) int([prm%sum_N_tw,prm%sum_N_tr,merge(merge(2,1,prm%C_bs > 0.0_pREAL),0,prm%alpha)+merge(2,0,prm%growth)+merge(2,0,prm%band),prm%Tw%N_sys,prm%Tw%N_fam,prm%Ep%N_sys,prm%Ep%N_fam, &
                  prm%Al%N_sys,prm%Al%N_fam,merge(1,0,prm%Reuss),NS],C_INT), int(size(blob),C_INT)
    write(u) C66, blob, plasticState(ph)%atol, int(N_SAMPLES,C_INT)
    k_rnd = 0
    do t = 1, N_SAMPLES
      x_g = x_saved
      x_g(1:2*prm%sum_N_sl) = x_g(1:2*prm%sum_N_sl)*(0.5_pREAL + 10.0_pREAL*[(rnd(),o=1,2*prm%sum_N_sl)])
      x_g(2*prm%sum_N_sl+1:3*prm%sum_N_sl) = 0.1_pREAL*[(rnd(),o=1,prm%sum_N_sl)]
      o = 3*prm%sum_N_sl
      if (t > 50) then                                                                              ! products present
        x_g(o+1:o+prm%sum_N_tw+prm%sum_N_tr) = 0.03_pREAL*[(rnd(),f=1,prm%sum_N_tw+prm%sum_N_tr)]
        if (prm%alpha) then
          do pp = 1, 4
            x_g(prm%o_fa+pp) = 0.5_pREAL*rnd()*sum(x_g(o+prm%sum_N_tw+3*pp-2:o+prm%sum_N_tw+3*pp))
          end do
        end if
      end if
      call region_state(prm%Tw); call region_state(prm%Ep); call region_state(prm%Al)
      if (prm%C_bs > 0.0_pREAL) &
        x_g(prm%o_Z+1:prm%o_Z+6) = 0.1_pREAL*sum(x_g(prm%o_fa+1:prm%o_fa+4))*[(rnd()-0.5_pREAL,f=1,6)]
      if (prm%growth .and. t > 50) x_g(prm%o_fg+1:prm%o_fg+4) = 0.03_pREAL*[(rnd(),f=1,4)]
      if (prm%band) x_g(prm%o_sb+1:prm%o_sb+4) = [(rnd(),f=1,4)]
      sc_M = 5.0e7_pREAL + 5.5e8_pREAL*rnd()
      Mp = reshape([(rnd()-0.5_pREAL,f=1,9)],[3,3])
      Mp = sc_M*(Mp + transpose(Mp))
      plasticState(ph)%state(:,1) = x_g
      dst%C_key(:,1) = -1.0_pREAL
      call twintrip_dependentState(ph,1)
      C = plastic_twintrip_homogenizedC(ph,1)
      call twintrip_LpAndItsTangent(Lp,dLp_dMp,Mp,ph,1)
      dot = twintrip_dotState(Mp,ph,1)
      Jd  = twintrip_dotStateDiag(Mp,ph,1)
      write(u) x_g, Mp, thermal_T(ph,1), dst%Lambda_sl(:,1), dst%Lambda_tw(:,1), dst%Lambda_tr(:,1), dst%tau_pass(:,1), &
               C, plastic_twintrip_GPUj(ph,1), Lp, dLp_dMp, dot, Jd
    end do
    close(u)
    plasticState(ph)%state(:,1) = x_saved
    dst%C_key(:,1) = -1.0_pREAL
    call twintrip_dependentState(ph,1)
    end associate
    print'(/,1x,a,i0,a)', 'twintrip: ',N_SAMPLES,' reference samples written to '//fname

  end subroutine GPU_golden

  real(pREAL) function rnd()                                                                       ! deterministic pseudo random numbers in [0,1)
    k_rnd = k_rnd + 1
    rnd = modulo(sin(real(k_rnd,pREAL)*12.9898_pREAL)*43758.5453_pREAL,1.0_pREAL)
  end function rnd

  subroutine region_state(R)
    type(tRegions), intent(in) :: R
    integer :: q, ff
    if (.not. R%plastic) return
    do q = 1, 4; do ff = 1, R%N_fam
      x_g(R%o_xi+R%N_fam*(q-1)+ff) = R%xi_0(ff) + rnd()*(R%xi_inf(ff) - R%xi_0(ff))
    end do; end do
    x_g(R%o_gamma+1:R%o_gamma+4) = [(rnd(),q=1,4)]
  end subroutine region_state

  subroutine region_blob(R)
    type(tRegions), intent(in) :: R
    if (.not. R%plastic) return
    blob = [blob, reshape(R%P,[36*R%N_sys]), real(R%fam,pREAL), R%dot_gamma_0, R%n, R%xi_inf, R%h_0, R%a]
  end subroutine region_blob

  subroutine polynomial_blob(P,used)
    type(tPolynomial), intent(in) :: P
    logical,           intent(in) :: used
    real(pREAL), dimension(7) :: v
    integer :: n
    v = 0.0_pREAL
    if (used) then
      n = ubound(P%coef,1)
      if (n > 4) reason = 'polynomial of degree > 4'
      v(1) = real(min(n,4),pREAL)
      if (n > 0) v(2) = P%x_ref
      v(3:3+min(n,4)) = P%coef(0:min(n,4))
    end if
    blob = [blob, v]
  end subroutine polynomial_blob

end function plastic_twintrip_GPUadd


!--------------------------------------------------------------------------------------------------
!> @brief Get (set = .false.) or set the dependent state of an entry for the GPU kernel:
!> D = [C66, Lambda_sl, Lambda_tw, Lambda_tr, tau_pass, (j^2)]; computed on the GPU from the state.
!--------------------------------------------------------------------------------------------------
module subroutine plastic_twintrip_GPUdependent(ph,en,D,set)

  integer, intent(in) :: ph, en
  real(pREAL), dimension(:), intent(inout) :: D
  logical, intent(in) :: set

  integer :: o


  if (.not. set) then
    D = 0.0_pREAL
    return
  end if
  associate(prm => param(ph), dst => dependentState(ph))
    o = 36
    dst%Lambda_sl(:,en) = D(o+1:o+prm%sum_N_sl); o = o + prm%sum_N_sl
    dst%Lambda_tw(:,en) = D(o+1:o+prm%sum_N_tw); o = o + prm%sum_N_tw
    dst%Lambda_tr(:,en) = D(o+1:o+prm%sum_N_tr); o = o + prm%sum_N_tr
    dst%tau_pass(:,en)  = D(o+1:o+prm%sum_N_sl)
  end associate

end subroutine plastic_twintrip_GPUdependent


!--------------------------------------------------------------------------------------------------
!> @brief Eigenstrain Fi = j I of the current state (for the GPU results).
!--------------------------------------------------------------------------------------------------
module function plastic_twintrip_GPUj(ph,en) result(j)

  integer, intent(in) :: ph, en
  real(pREAL) :: j


  j = eigenstretch(ph,en)

end function plastic_twintrip_GPUj
#endif

end submodule twintrip
