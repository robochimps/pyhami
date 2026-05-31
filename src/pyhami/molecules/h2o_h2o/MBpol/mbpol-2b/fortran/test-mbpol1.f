      SUBROUTINE potential(N, Vpot, Cart)
      IMPLICIT NONE
      INTEGER, INTENT(IN) :: N
      DOUBLE PRECISION, DIMENSION(N), INTENT(IN) :: Cart
      DOUBLE PRECISION, INTENT(OUT) :: Vpot
c
      CALL calcpot(2, Vpot, Cart)
c
      END SUBROUTINE potential