! nh3_moltype.f90
!
! Minimal stub for the TROVE "moltype" module required by polyansky.f90
! (pot_user module).  Defines the MoleculeType derived type and the module-
! level "molec" variable that MLpoten_xy3_morbid_Roman_10 reads for
! equilibrium parameters.
!
! Only fields actually accessed by the Ndihedrals==0 code path are needed:
!
!   molec%req(1)        — equilibrium N-H bond length [Å]
!   molec%alphaeq(1)    — equilibrium H-N-H angle     [rad]
!   molec%specparam(1)  — Morse a parameter           [1/Å]
!   molec%Ndihedrals    — set to 0 to choose the alpha-input branch
!   molec%Ncoords       — total number of internal coordinates (6)
!   molec%potentype     — potential type name string
!   molec%coords_transform — transformation type (only read for Ndihedrals==1)
!   molec%local_eq      — equilibrium local coordinates (only read in ML_MEP)
!   molec%mep_params    — MEP parameters (only read in ML_MEP_OH3P)
!
! Fixed-size arrays are used throughout; no dynamic allocation is required
! for the narrow code path driven by poten_nh3_wrapper.f90.

module moltype
  use accuracy
  implicit none

  type MoleculeType
    integer(ik) :: Ndihedrals = 0
    integer(ik) :: Ncoords    = 6

    real(ark) :: req(10)       = 0.0_ark   ! equilibrium distances
    real(ark) :: alphaeq(10)   = 0.0_ark   ! equilibrium angles [rad]
    real(ark) :: specparam(10) = 0.0_ark   ! special parameters (Morse a, etc.)

    real(ark) :: local_eq(10)  = 0.0_ark   ! equilibrium local coords (ML_MEP)
    real(ark) :: mep_params(10) = 0.0_ark  ! MEP polynomial coefficients

    character(cl) :: potentype       = 'GENERAL'
    character(cl) :: coords_transform = ''
  end type MoleculeType

  ! Module-level molecule object — initialised by poten_nh3_ before each call
  type(MoleculeType), save :: molec

end module moltype
