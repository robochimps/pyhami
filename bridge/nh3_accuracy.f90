! nh3_accuracy.f90
!
! Minimal stub for the TROVE "accuracy" module required by polyansky.f90
! (pot_user module).  Only the symbols actually referenced by the NH3 PES
! are defined here; the full TROVE accuracy module is not needed.

module accuracy
  implicit none

  ! Integer kind: default 4-byte integer used as loop indices / flags
  integer, parameter :: ik = 4

  ! Real kind: 8-byte double precision (ark = 8 ↔ REAL(8) / DOUBLE PRECISION)
  integer, parameter :: ark = 8

  ! Character length for strings (e.g. potentype, coords_transform)
  integer, parameter :: cl = 256

  ! Output unit for diagnostic writes (stdout)
  integer, parameter :: out = 6

  ! Small number used for numerical guard clauses (e.g. cosalpha > 1 check)
  real(kind=ark), parameter :: small_ = 1.0e-12_ark

  ! Pi — 20 significant digits
  real(kind=ark), parameter :: pi = &
      3.14159265358979323846_ark

end module accuracy
