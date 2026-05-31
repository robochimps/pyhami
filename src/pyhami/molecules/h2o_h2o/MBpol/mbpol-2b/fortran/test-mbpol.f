      program test
c
      implicit none
c
      double precision Vpot
      double precision Cart(18)
      integer i
c
c    O H H O H H ... (x y z x y z x y z ...)
c
      data Cart/-1.516074336d+00,  -2.023167650d-01,   1.454672917d+00,
     x          -6.218989773d-01,  -6.009430735d-01,   1.572437625d+00,
     x          -2.017613812d+00,  -4.190350349d-01,   2.239642849d+00,
     x          -1.763651687d+00,  -3.816594649d-01,  -1.300353949d+00,
     x          -1.903851736d+00,  -4.935677617d-01,  -3.457810126d-01,
     x          -2.527904158d+00,  -7.613550077d-01,  -1.733803676d+00/
c     
      call calcpot(2,Vpot,Cart)
c
c      print *, 'Vpot (kcal/mol) = ', Vpot     
c
c      end program test
       do i = 1, 10
           if (i > 1) then
               Cart(i) = Cart(i) - 0.1d0
           end if
c
          call calcpot(2, Vpot, Cart)
c     
          print *, 'Vpot', i, ' (kcal/mol) = ', Vpot
       end do
c
      end program test
