module poten
  use iso_c_binding
  implicit none

  integer, parameter :: rk = selected_real_kind(12, 25)
  integer, parameter :: ik = selected_int_kind(8)

contains

  subroutine potv_jacobi(npoints, points, v) bind(c, name='potv_jacobi')
    integer(c_int), intent(in), value :: npoints
    real(c_double), intent(in) :: points(npoints, 3)
    real(c_double), intent(out) :: v(npoints)
    integer(ik) :: ipoint
    double precision XMASS(3), G1, G2, xmassr(3), v_, r_small, r_big, theta
    common/MASS/XMASS, G1, G2, xmassr

    do ipoint = 1, npoints
      XMASS = (/1.007537d0, 1.007537d0, 1.007537d0/)
      G1 = 0.5d0
      G2 = 0.0d0
      xmassr = (/0.0d0, 0.0d0, 0.0d0/)
      r_small = points(ipoint, 1)
      r_big = points(ipoint, 2)
      theta = points(ipoint, 3)
      call potv(v_, r_small, r_big, dcos(theta))
      v(ipoint) = v_
    end do
  end subroutine potv_jacobi

  subroutine deriv_potv_jacobi(npoints, points, v) bind(c, name='deriv_potv_jacobi')
    integer(c_int), intent(in), value :: npoints
    real(c_double), intent(in) :: points(npoints, 3)
    real(c_double), intent(out) :: v(npoints, 3)
    integer(ik) :: ipoint, icoo, i
    double precision XMASS(3), G1, G2, xmassr(3), v_
    double precision h, fdn_step(4), fdn_coef(4), x(3), x0(3)
    common/MASS/XMASS, G1, G2, xmassr

    XMASS = (/1.007537d0, 1.007537d0, 1.007537d0/)
    G1 = 0.5d0
    G2 = 0.0d0
    xmassr = (/0.0d0, 0.0d0, 0.0d0/)

    ! 5-point finite-difference rule for first-order derivative of potential
    h = 1e-3
    fdn_step = (/-2.0d0*h, -h, h, 2.0d0*h/)
    fdn_coef = (/1.0d0, -8.0d0, 8.0d0, -1.0d0/)
    fdn_coef = fdn_coef/(12.0d0*h)

    v = 0.0d0

    do ipoint = 1, npoints
      x0(1) = points(ipoint, 1)
      x0(2) = points(ipoint, 2)
      x0(3) = points(ipoint, 3)
      do icoo = 1, 3
        do i = 1, 4
          x = x0
          x(icoo) = x0(icoo) + fdn_step(i)
          call potv(v_, x(1), x(2), dcos(x(3)))
          v(ipoint, icoo) = v(ipoint, icoo) + v_*fdn_coef(i)
        end do
      end do
    end do
  end subroutine deriv_potv_jacobi

  subroutine newpot_dist(npoints, points, v) bind(c, name='newpot_dist')
    integer(c_int), intent(in), value :: npoints
    real(c_double), intent(in) :: points(npoints, 3)
    real(c_double), intent(out) :: v(npoints)
    integer(ik) :: ipoint
    double precision v_, r1, r2, r3

    do ipoint = 1, npoints
      r1 = points(ipoint, 1)
      r2 = points(ipoint, 2)
      r3 = points(ipoint, 3)
      call newpot(r1, r2, r3, v_)
      v(ipoint) = v_
    end do
  end subroutine newpot_dist

  subroutine deriv_newpot_dist(npoints, points, v) bind(c, name='deriv_newpot_dist')
    integer(c_int), intent(in), value :: npoints
    real(c_double), intent(in) :: points(npoints, 3)
    real(c_double), intent(out) :: v(npoints, 3)
    integer(ik) :: ipoint, icoo, i
    double precision v_, h, fdn_step(4), fdn_coef(4), x(3), x0(3)

    ! 5-point finite-difference rule for first-order derivative of potential
    h = 1e-3
    fdn_step = (/-2.0d0*h, -h, h, 2.0d0*h/)
    fdn_coef = (/1.0d0, -8.0d0, 8.0d0, -1.0d0/)
    fdn_coef = fdn_coef/(12.0d0*h)

    v = 0.0d0

    do ipoint = 1, npoints
      x0(1) = points(ipoint, 1)
      x0(2) = points(ipoint, 2)
      x0(3) = points(ipoint, 3)
      do icoo = 1, 3
        do i = 1, 4
          x = x0
          x(icoo) = x0(icoo) + fdn_step(i)
          call newpot(x(1), x(2), x(3), v_)
          v(ipoint, icoo) = v(ipoint, icoo) + v_*fdn_coef(i)
        end do
      end do
    end do
  end subroutine deriv_newpot_dist

end module poten