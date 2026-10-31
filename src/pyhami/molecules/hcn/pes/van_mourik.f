! vqzano_clean.f90 — Enzyme-clean, unified-ABI HCN van Mourik et al. (2001) VQZANO+ PES.
!
! Derived from VQZANO+.f90 (kept alongside for comparison). Cleaning applied:
!   1. the test main program (with its `write(6,*) pot`) was removed;
!   2. remaining `write` statements were commented out;
!   3. float literals promoted to D-notation for true double precision.
! The numeric `potv` kernel below is identical to the validated build output.
!
! A fixed-form unified-ABI entry point `poten(x, f)` is prepended: it takes
! canonical coordinates and returns cm^-1, doing the Å→Bohr, gamma→cos(gamma)
! and Hartree→cm^-1 conversions internally (Enzyme differentiates through
! them, so gradients arrive in cm^-1 per Å / rad).
!
! Unified ABI:  subroutine poten(x, f)
!   x(1)=r [Å] (CN bond), x(2)=R [Å] (H–CN COM dist), x(3)=gamma [rad]
!   f = energy [cm^-1]
      subroutine poten(x, f)
      implicit none
      double precision x(3), f
      double precision smallr, bigr, xgamma
      double precision ang2bohr, eh2cm
      parameter (ang2bohr = 1.8897261246257702d0)
      parameter (eh2cm    = 219474.624d0)
      smallr = x(1) * ang2bohr
      bigr   = x(2) * ang2bohr
      xgamma = cos(x(3))
      call potv(f, smallr, bigr, xgamma)
      f = f * eh2cm
      end subroutine poten

      subroutine potv(pot, smallr, bigR, xgamma)

! Jacobi coordinates are used.
! Units of lengths in a0 and energy in Hartree.
!
! INPUT
!
! smallr is the C to N bond length.

! bigr is the H to CN center of mass distance.

! xgamma is the cosine of the angle between the bigr and smallr,
!      an angle of 0  is linear HCN
!      and an angle of Pi is CNH
!
! OUTPUT
!
! pot the potential energy in Hartree
!
! HCN minimum is at:-
! R=3.1855
! r=2.1785

      implicit double precision (a-h,o-z)
      double precision  coeff(252), bigReC(4), smallreC(3), 
     * BsmallrC(1), BbigRC(3), R_co(5), m_co(9)

      coeff(1)=0.14940421045032473D0
      coeff(2)=0.217900654326183458D0
      coeff(3)=-0.327392028888569882D0
      coeff(4)=0.835149682488571383D0
      coeff(5)=-0.661914417213925382D0
      coeff(6)=0.459971320763026929D0
      coeff(7)=-0.273866303732020775D0
      coeff(8)=-4.44011996836376689D0
      coeff(9)=11.092776718502913D0
      coeff(10)=-13.9524491007917121D0
      coeff(11)=11.012961975027332D0
      coeff(12)=-7.26313371323174033D0
      coeff(13)=2.22448398431496846D0
      coeff(14)=-0.567318455569261296D0
      coeff(15)=-11.9640827597094234D0
      coeff(16)=32.8653804821333301D0
      coeff(17)=-34.0404066146125822D0
      coeff(18)=26.4703151786085983D0
      coeff(19)=-10.2448811590431805D0
      coeff(20)=4.32881481015119248D0
      coeff(21)=0.630240096316927718D0
      coeff(22)=-12.8165844409942811D0
      coeff(23)=35.0125449481178856D0
      coeff(24)=-27.870513172896129D0
      coeff(25)=24.1683798317469438D0
      coeff(26)=-3.07770877307937299D0
      coeff(27)=2.18326384079993883D0
      coeff(28)=2.46114066751500652D0
      coeff(29)=-5.09487215547354142D0
      coeff(30)=17.597963501201852D0
      coeff(31)=-7.99277500160802139D0
      coeff(32)=10.4884249553040064D0
      coeff(33)=2.66301409632960294D0
      coeff(34)=0.996764643446198058D0
      coeff(35)=2.09946959256891876D0
      coeff(36)=-0.703740212541100076D0
      coeff(37)=3.27905614092978895D0
      coeff(38)=-0.306076218649636794D0
      coeff(39)=1.87568055546004295D0
      coeff(40)=0.933946587021956015D0
      coeff(41)=0.278425171895907322D0
      coeff(42)=0.65792221319690957D0
      coeff(43)=4.79670129410093857D0
      coeff(44)=-13.1800600884948861D0
      coeff(45)=13.4840914735171191D0
      coeff(46)=-11.9580853105867104D0
      coeff(47)=6.42577079074903925D0
      coeff(48)=-2.49123707146380389D0
      coeff(49)=0.607472235122679231D0
      coeff(50)=-7.89849133799544658D0
      coeff(51)=25.1589820523135178D0
      coeff(52)=-22.2888265767286886D0
      coeff(53)=23.1929301464181875D0
      coeff(54)=-7.30009638305873811D0
      coeff(55)=4.1865822852996565D0
      coeff(56)=1.46836639793191452D0
      coeff(57)=-50.5330802775276632D0
      coeff(58)=114.406187033876383D0
      coeff(59)=-133.041030039099562D0
      coeff(60)=80.6240317074125061D0
      coeff(61)=-41.4342872689681454D0
      coeff(62)=5.32954162529848163D0
      coeff(63)=-1.05787093721719226D0
      coeff(64)=-60.2851896270153013D0
      coeff(65)=108.032425862793044D0
      coeff(66)=-144.568192050097044D0
      coeff(67)=52.2262947988976505D0
      coeff(68)=-38.5488354429517188D0
      coeff(69)=-6.43052804920155153D0
      coeff(70)=-0.247080415183886974D0
      coeff(71)=-29.720097128681807D0
      coeff(72)=24.865213190357119D0
      coeff(73)=-68.4487383668746743D0
      coeff(74)=-0.0251946841118654547D0
      coeff(75)=-24.2008817437959262D0
      coeff(76)=-9.85201778163083597D0
      coeff(77)=1.55839015596968458D0
      coeff(78)=-5.0047676699041352D0
      coeff(79)=-3.43858035544414142D0
      coeff(80)=-12.2039861533350778D0
      coeff(81)=-2.25814109580532698D0
      coeff(82)=-8.13283230977259383D0
      coeff(83)=-3.99117790275047103D0
      coeff(84)=1.25279897438148715D0
      coeff(85)=20.8036047668437169D0
      coeff(86)=-47.5279621339239009D0
      coeff(87)=60.2300636622413646D0
      coeff(88)=-43.9793450716278635D0
      coeff(89)=27.1038177803201726D0
      coeff(90)=-9.40221067114798413D0
      coeff(91)=3.13434570006633654D0
      coeff(92)=-11.1163350222532166D0
      coeff(93)=11.7792174719772819D0
      coeff(94)=-36.6636632117557018D0
      coeff(95)=10.9186893345684749D0
      coeff(96)=-20.3231652982557202D0
      coeff(97)=-0.113407046159886923D0
      coeff(98)=-3.91167981684250297D0
      coeff(99)=-108.38148996906446D0
      coeff(100)=249.010701131692587D0
      coeff(101)=-284.970366750339567D0
      coeff(102)=185.408326698166527D0
      coeff(103)=-109.874292113305107D0
      coeff(104)=33.7297262519754285D0
      coeff(105)=-19.1135372402709026D0
      coeff(106)=-98.1310653318854648D0
      coeff(107)=257.18609219016259D0
      coeff(108)=-250.524805629300039D0
      coeff(109)=189.957003395679738D0
      coeff(110)=-102.598875479190147D0
      coeff(111)=24.4409064516133971D0
      coeff(112)=-22.4419254439761535D0
      coeff(113)=-4.23469120278782542D0
      coeff(114)=85.5239709588279186D0
      coeff(115)=-49.9962123601848539D0
      coeff(116)=114.159219655855833D0
      coeff(117)=-45.3333409447954793D0
      coeff(118)=-1.45266945791890963D0
      coeff(119)=-10.2409789131196286D0
      coeff(120)=14.0046926224722434D0
      coeff(121)=0.228389578366991434D0
      coeff(122)=0.592139306963308471D0
      coeff(123)=39.0750420262782737D0
      coeff(124)=-9.49856667268513727D0
      coeff(125)=-6.4021519862004659D0
      coeff(126)=-0.451235768817357659D0
      coeff(127)=15.5677024289479361D0
      coeff(128)=-42.8526104991173929D0
      coeff(129)=37.5848122640195081D0
      coeff(130)=-28.3655343569062971D0
      coeff(131)=5.19581160700064373D0
      coeff(132)=-2.38014608559048141D0
      coeff(133)=-2.52584705312179486D0
      coeff(134)=-61.7257431194142384D0
      coeff(135)=195.435978585348013D0
      coeff(136)=-190.552420901440047D0
      coeff(137)=195.786024883592538D0
      coeff(138)=-92.9815589243333036D0
      coeff(139)=51.0648967354336233D0
      coeff(140)=-12.3539356971417142D0
      coeff(141)=-226.05258154251356D0
      coeff(142)=654.334735212995248D0
      coeff(143)=-562.970034173071587D0
      coeff(144)=534.327791258369423D0
      coeff(145)=-209.946943298766379D0
      coeff(146)=132.124388708316738D0
      coeff(147)=-19.7837592205861324D0
      coeff(148)=-167.856639772833117D0
      coeff(149)=567.436843943118731D0
      coeff(150)=-426.493408394709266D0
      coeff(151)=524.714925632482882D0
      coeff(152)=-125.400907528039235D0
      coeff(153)=136.816986685874855D0
      coeff(154)=-19.4639342702480096D0
      coeff(155)=6.92965254059776948D0
      coeff(156)=120.353749310575446D0
      coeff(157)=-158.21889462617053D0
      coeff(158)=287.134527967565371D0
      coeff(159)=-15.721708590422863D0
      coeff(160)=59.6370591713209051D0
      coeff(161)=-9.65069174642444399D0
      coeff(162)=37.5086851831762387D0
      coeff(163)=-17.2820167523175888D0
      coeff(164)=-43.4876566190562057D0
      coeff(165)=81.670913965896217D0
      coeff(166)=7.98616268395208555D0
      coeff(167)=3.5915178003836471D0
      coeff(168)=-1.31084971183005057D0
      coeff(169)=-8.49338556661102412D0
      coeff(170)=28.4499305965348798D0
      coeff(171)=-38.0055315627361919D0
      coeff(172)=44.7421989870746499D0
      coeff(173)=-28.5021543517553095D0
      coeff(174)=16.4652733581730212D0
      coeff(175)=-3.9702076094434707D0
      coeff(176)=-154.26878299291816D0
      coeff(177)=337.283260656237265D0
      coeff(178)=-446.478135789661496D0
      coeff(179)=295.150552411495791D0
      coeff(180)=-181.669803091897394D0
      coeff(181)=53.1698460567440208D0
      coeff(182)=-6.68633327469084964D0
      coeff(183)=-392.559366501732743D0
      coeff(184)=697.148899455349974D0
      coeff(185)=-950.292339165103396D0
      coeff(186)=453.846744674231419D0
      coeff(187)=-327.950331825650804D0
      coeff(188)=66.7420024502840966D0
      coeff(189)=-5.60423992400915793D0
      coeff(190)=-341.855063951868785D0
      coeff(191)=435.685071018598849D0
      coeff(192)=-896.920052715331572D0
      coeff(193)=209.915919841349364D0
      coeff(194)=-282.977076772405832D0
      coeff(195)=55.3632684162478713D0
      coeff(196)=-5.49938828126457749D0
      coeff(197)=-67.0029167154898878D0
      coeff(198)=15.4353939881417699D0
      coeff(199)=-487.506148168839836D0
      coeff(200)=26.6401499628514139D0
      coeff(201)=-112.609855324789777D0
      coeff(202)=23.8420323212550498D0
      coeff(203)=-3.8907626415968107D0
      coeff(204)=24.4021330289898155D0
      coeff(205)=-50.0559916368805536D0
      coeff(206)=-143.002841315594935D0
      coeff(207)=8.15036150283440724D0
      coeff(208)=-6.25375080821558273D0
      coeff(209)=1.30917207719287929D0
      coeff(210)=-1.36035423758027847D0
      coeff(211)=-11.4223709641714344D0
      coeff(212)=30.2573863334748862D0
      coeff(213)=-38.6980457616891423D0
      coeff(214)=32.5476707701009811D0
      coeff(215)=-19.6140444249989411D0
      coeff(216)=7.70543274621848194D0
      coeff(217)=-0.259930351577392869D0
      coeff(218)=-73.8642627982317255D0
      coeff(219)=213.266441880770153D0
      coeff(220)=-199.017958243210714D0
      coeff(221)=167.152490923235094D0
      coeff(222)=-60.4156462971610874D0
      coeff(223)=14.4818513843296322D0
      coeff(224)=1.54144204733481677D0
      coeff(225)=-140.528331123614929D0
      coeff(226)=465.913406208203455D0
      coeff(227)=-285.722301436150354D0
      coeff(228)=260.989603824715535D0
      coeff(229)=-68.6547591363068364D0
      coeff(230)=14.6775390967586618D0
      coeff(231)=5.32361174537634982D0
      coeff(232)=-67.1037226424881053D0
      coeff(233)=467.555923121107807D0
      coeff(234)=-130.191942382774234D0
      coeff(235)=188.706186094361021D0
      coeff(236)=-42.6384789693953906D0
      coeff(237)=15.784078931513617D0
      coeff(238)=6.04338941414585238D0
      coeff(239)=49.314791519219286D0
      coeff(240)=234.004630307177036D0
      coeff(241)=-28.3706394384382075D0
      coeff(242)=71.6637535185337326D0
      coeff(243)=-9.17026849397892469D0
      coeff(244)=9.93611164655507751D0
      coeff(245)=2.6669742312744035D0
      coeff(246)=40.506711919631071D0
      coeff(247)=51.9245838131337154D0
      coeff(248)=-16.4333079845281006D0
      coeff(249)=11.1712491707103627D0
      coeff(250)=3.95529588005568118D0
      coeff(251)=1.78716569984616024D0
      coeff(252)=0.0708944545076405778D0


      bigReC(1)=3.3088409915851508813D0
      bigReC(2)=-2.4563416322017199711D0
      bigReC(3)=-1.0989512458800640982D0
      bigReC(4)=0.8804973060435498100D0

      BbigRC(1)=0.83389452953072795705D0
      BbigRC(2)=-0.063550404733614548891D0
      BbigRC(3)=0.28431597260435503838D0

      smallreC(1)=2.2535051699746539988D0
      smallreC(2)=-0.89102535433330598558D0
      smallreC(3)=2.228022014935958417D0

      BsmallrC(1)=1.6606332738405520377D0
      pot = 0.0D0
      icoefref = 1

! Least Energy Isomerisation PATH COEFFICENTS

      R_co(1) = 2.06021279535746D0
      R_co(2) = 0.206149293036705D0
      R_co(3) = 1.38850960996447D0
      R_co(4) = -0.0678082821258994D0
      R_co(5) = -0.412935160444408D0

! HNC R MOPRHING COEFFIECNTS

      m_co(1) = -0.000303673553151895D0
      m_co(2) = 0.00435465925587477D0
      m_co(3) = 0.00402462914869603D0
      m_co(4) = 0.0139187573949336D0
      m_co(5) = 0.0416697727891190D0
      m_co(6) = 0.0264801392783952D0
      m_co(7) = -0.0216034082004957D0
      m_co(8) = -0.0493168970474053D0
      m_co(9) = -0.0297172762227854D0

      gamma = acos(xgamma)

! CRITCIAL POINT COORDINATE REMAPPING.

      sr = smallr + 0.001635D0 + 
     *     (0.0018646949949D0 * ((sin(gamma)+
     *     (0.131325005D0*sin(gamma*2.0D0)))**4))

      br = bigR + 0.002205D0 -
     *    (0.014287178436D0 * ((sin(gamma)+
     *    (0.131325005D0*sin(gamma*2.0D0)))**4))

      gamma = gamma+ (0.0105990601023D0* 
     *    ((sin(gamma)+(0.131325005D0*sin(gamma*2.0D0)))**16))

      cosgamma = cos(gamma)

      ! BEGIN HNC R MORPHING

      Rmin = 0.0D0
      do j=0, 4
        Rmin = Rmin + (R_co(j+1)*(cosgamma**j))
      enddo

      tempR = bR-Rmin
      shift1=0.0D0

      do i=0, 2
         do j=0, 2

            shift1 = shift1 + (m_co(j+(i*3)+1) * (tempR**i)
     *               * (cosgamma**j)) 
         enddo
      enddo

      bR=bR+(shift1*
     * exp(-((0.6D0*(acos(cosgamma)-3.1415927D0))**6)))

! NEXT THE MAIN FIT CALCULATION

      rLEbigR =  bigReC(1)+(bigReC(2)*cosgamma)
     * +(bigReC(3)*cosgamma*cosgamma)
     * +(bigReC(4)*cosgamma*cosgamma*sr)

      rLEsmallr = smallreC(1)+(smallreC(2)*cosgamma)
     * +(smallreC(3)*cosgamma*cosgamma)

      betabigR= BbigRC(1) + (BbigRC(2) * cosgamma)
     * + (BbigRC(3) * cosgamma * cosgamma)

      betasmallr = BsmallrC(1)

      do i=0, 5
               
         call rmorsecoord(bR, betabigR, rLEbigR, i, bigmorse)

         do j=0, 5

      call rmorsecoord(sr, betasmallr, rLEsmallr, j, smallmorse)

            do k=0, 6

               call plgndr(k, 0, cosgamma, apolynom)

            temp = coeff(icoefref)*bigmorse*smallmorse*apolynom

               pot = pot + temp

               icoefref=icoefref+1
            enddo
         enddo
      enddo

! CRITICAL POINT ENERGY SCALING NEXT

      pot = pot +((-1.2381427D-7 *
     * (atan(15.0D0*(gamma-1.2D0))+1.5708D0)) +
     * (1.2115228d-04 *
     * ((sin(gamma)+(0.131325005D0*sin(gamma*2)))**16)))

!     lower limits to potential (hole patches)


! general low R patch
      if (bigR .LE. 1.0D0) then
         pot=100.0D0
      endif

!     Patch for irritating holes at higher low R
      if (cosgamma .le. 0.969D0 .and. cosgamma .gt. 0.071D0) then
!       calculate approxomate LEI
      aprxRbig = 2.113058664103D0 
     * + (cosgamma * 0.1544661511693D0)
     * + (cosgamma * cosgamma * 0.9706585547594D0)
      if (bigR .LE. (aprxRbig-0.8D0)) then
         pot=100.0D0
      endif
      endif

! small r patch
      if (smallr .LE. 1.7D0) then 
      	pot = 100.0D0
      endif

!     patch for large smallr
      if (smallr .GE. 3.5D0) then 
      	pot = 100.0D0
      endif

!     patch for large R
! general upper limit
      if(bigR .GE. 7.0D0) then
	pot = 100.0D0
      endif

! angular conditions upper limit patchs
      if (bigR .GE. 6.5D0 .AND. cosgamma .le. 0.35D0) then
	pot = 100.0D0
      endif
      if (bigR .GE. 6.0D0 .AND. cosgamma .le. 0.3D0) then
	pot = 100.0D0
      endif
      if (bigR .GE. 5.5D0 .AND. cosgamma .le. 0.23173D0) then
	pot = 100.0D0
      endif

      if (bigR .GE. 5.0D0 .AND. cosgamma .le. 0.12945D0) then
	pot = 100.0D0
      endif

      if (bigR .GE. 4.8D0 .AND. cosgamma .le. -0.12944D0) then
	pot = 100.0D0
      endif

      pot = pot-4.250289D-5  ! zero potential at HCN minimum

!	call relativistic  correction

      call rel_corr(rcor, smallr, bigR, cosgamma)
      pot = pot + rcor

! 	call DBOC correction

      call DBOC_corr(DBOCcor, smallr, bigR, cosgamma)
      pot = pot + DBOCcor

      return
      end


! ************************************************************************

      subroutine plgndr(l, m, x, pmm)

! subroutine to calculate the asociated legenre polynomials, translated drectly from a C 
! version to fortran version. The C version comes from Numerical recipies in C,  Press et al. 
      implicit double precision (a-h, o-z) 
      double precision fact, pll, pmm, pmmp1, somx2, x, temp
      integer i, ll

      if (m .LT. 0 .OR. m .GT. l .OR. (x*x) .GT. 1.0D0) then
!          write(6,*)  "!ERROR! bad arguments in routine plgndr"
      endif

      pmm = 1.0D0

      if (m .GT. 0) then
   
         somx2=sqrt((1.0D0 - x) * (1.0D0 + x))
         fact = 1.0D0
         do i=1, m
            pmm = pmm*(-fact * somx2)
            fact = fact+ 2.0D0
         enddo
      endif

      if (l .NE. m) then
         pmmp1 = x * (2.0D0 * m + 1.0D0) * pmm

         if (l .EQ. (m + 1)) then
            pmm=pmmp1
         else
            do ll = m+2, l
           fm = m
           fll = ll
           
          pll=((x*((2.0D0*fll)-1.0D0)*pmmp1)-((fll+fm-1.0D0)*pmm))
          temp = (fll-fm)
          pll = pll / temp
            pmm=pmmp1
            pmmp1=pll
            enddo
            pmm=pll
         endif
      endif

!      write(6,*) l, x, pmm

      return
      end

! ********************************************************************

      subroutine rmorsecoord(R, beta, requalib, n, rmor)

      implicit double precision (a-h,o-z)

      ratio = -beta * ((R - requalib) /requalib)
      temp = (1 - exp(ratio))

      rmor = temp**n

!      write (6,*) temp, rmor, n

      return
      end

! *************************************************

      subroutine DBOC_corr(pot, smallr, bigR, cosgamma)

! Jacobi coordinates are used.
! Units of lengths in a0 and energy in Hartree.
!
! adiabatic correction surface.
!
! INPUT
! smallr is the C to N bond length.

! bigr is the H to CN center of mass distance.

! cosgamma is the cosine of the angle between the bigr and smallr,
!      an angle of 0 coresponds to a linear molecule of configuration
!      HCN and an angle of Pi is CNH
!
! OUTPUT
!
! pot the adiabatic correction in Hartree
!

      implicit double precision (a-h,o-z)
      double precision  coeff(60)
      EH = 219474.624D0

      coeff(1)=61300.7135899D0
      coeff(2)=895.886162423D0
      coeff(3)=-70565.8990549D0
      coeff(4)=4773.9817209D0
      coeff(5)=8856.65590136D0
      coeff(6)=-80797.3926551D0
      coeff(7)=-1682.1616785D0
      coeff(8)=92565.9091745D0
      coeff(9)=-5602.42892746D0
      coeff(10)=-9198.09369058D0
      coeff(11)=35939.9687435D0
      coeff(12)=929.150781931D0
      coeff(13)=-40169.8574301D0
      coeff(14)=2130.09338513D0
      coeff(15)=2704.67838662D0
      coeff(16)=-5313.95221068D0
      coeff(17)=-157.566257215D0
      coeff(18)=5780.36035164D0
      coeff(19)=-260.350322598D0
      coeff(20)=-167.44015843D0
      coeff(21)=-55370.316994D0
      coeff(22)=4754.39164204D0
      coeff(23)=83030.3122802D0
      coeff(24)=-8281.26766355D0
      coeff(25)=-26969.0665816D0
      coeff(26)=74094.2408883D0
      coeff(27)=-5925.76456913D0
      coeff(28)=-110370.495912D0
      coeff(29)=10527.0804951D0
      coeff(30)=34834.6549419D0
      coeff(31)=-33001.6947725D0
      coeff(32)=2471.70897939D0
      coeff(33)=48649.3467107D0
      coeff(34)=-4437.80010694D0
      coeff(35)=-14790.4934647D0
      coeff(36)=4887.37761221D0
      coeff(37)=-345.374981145D0
      coeff(38)=-7117.25664686D0
      coeff(39)=620.415816354D0
      coeff(40)=2062.69994319D0
      coeff(41)=12554.0937029D0
      coeff(42)=-1936.70511436D0
      coeff(43)=-21736.5239009D0
      coeff(44)=2472.52194725D0
      coeff(45)=9092.30843229D0
      coeff(46)=-16808.5214793D0
      coeff(47)=2498.58479994D0
      coeff(48)=29077.903879D0
      coeff(49)=-3205.61349595D0
      coeff(50)=-12071.3921973D0
      coeff(51)=7489.67926539D0
      coeff(52)=-1077.32941536D0
      coeff(53)=-12914.6546977D0
      coeff(54)=1383.34822742D0
      coeff(55)=5304.19453882D0
      coeff(56)=-1109.80874249D0
      coeff(57)=155.135287705D0
      coeff(58)=1905.01555022D0
      coeff(59)=-198.680122409D0
      coeff(60)=-771.435653363D0


      pot = -840.6019631D0 ! averge value of correction
      icoef = 1

      do i=0, 2
               
         bigmorse=bigR**i

         do j=0, 3

         smallmorse=smallr**j

            do k=0, 4

               apolynom=cosgamma**k

         temp = coeff(icoef)*bigmorse*smallmorse*apolynom

               pot = pot + temp

               icoef=icoef+1
            enddo
         enddo
      enddo

      pot = pot / EH ! CONVERT FORM CM-1 TO HARTREE

      return
      end


! ************************************************************************
 
      subroutine rel_corr(pot, smallr, bigR, cosgamma)
!
! The relativistic correction surface.
!
! Jacobi coordinates are used.
! Units of lengths in a0 and energy in Hartree.
!
! INPUT
! smallr is the C to N bond length.
!
! bigr is the H to CN center of mass distance.
!
! cosgamma is the cosine of the angle between the bigr and smallr,
!      an angle of 0 corresponds to a linear molecule of configuration
!      HCN and an angle of Pi is CNH
!
! OUTPUT
!
! pot the relativistic correction in Hartree
!

      implicit double precision (a-h,o-z)
      double precision  coeff(80)

      coeff(1)=-0.0805585205815292D0
      coeff(2)=0.0950673303720766D0
      coeff(3)=-0.253364906126069D0
      coeff(4)=-0.084129451710227D0
      coeff(5)=-0.0745419772100667D0
      coeff(6)=0.0477227356064123D0
      coeff(7)=-0.130026022694324D0
      coeff(8)=0.335629886457965D0
      coeff(9)=0.107905706720457D0
      coeff(10)=0.0993733461559782D0
      coeff(11)=-0.0237612599129882D0
      coeff(12)=0.0595297964464055D0
      coeff(13)=-0.149509867823676D0
      coeff(14)=-0.0460734392042994D0
      coeff(15)=-0.0439643487346239D0
      coeff(16)=0.00388436986158473D0
      coeff(17)=-0.00906898001283882D0
      coeff(18)=0.0221602015192701D0
      coeff(19)=0.0065691932071385D0
      coeff(20)=0.00645621168784551D0
      coeff(21)=0.0266090487964399D0
      coeff(22)=-0.115552391578968D0
      coeff(23)=0.252922948126617D0
      coeff(24)=0.0870075200551087D0
      coeff(25)=0.0506809331899964D0
      coeff(26)=-0.041492313771614D0
      coeff(27)=0.156584563160005D0
      coeff(28)=-0.332335667002259D0
      coeff(29)=-0.111669707104665D0
      coeff(30)=-0.06770235689405D0
      coeff(31)=0.0220056679462455D0
      coeff(32)=-0.0710958741686161D0
      coeff(33)=0.146735654274853D0
      coeff(34)=0.047768960584727D0
      coeff(35)=0.0298863818957252D0
      coeff(36)=-0.00375993578145236D0
      coeff(37)=0.0107485671294735D0
      coeff(38)=-0.021583118481192D0
      coeff(39)=-0.00682587066702194D0
      coeff(40)=-0.00437935957298068D0
      coeff(41)=-0.0131085901581377D0
      coeff(42)=0.0460835147852451D0
      coeff(43)=-0.0826635630451006D0
      coeff(44)=-0.0312833158935659D0
      coeff(45)=-0.00904915849992159D0
      coeff(46)=0.0193658221974871D0
      coeff(47)=-0.0618956123071639D0
      coeff(48)=0.107774673538991D0
      coeff(49)=0.040184308696244D0
      coeff(50)=0.0123015451000135D0
      coeff(51)=-0.00973451656341789D0
      coeff(52)=0.0278651342014908D0
      coeff(53)=-0.0471541574047327D0
      coeff(54)=-0.0172250650594388D0
      coeff(55)=-0.00546984649469844D0
      coeff(56)=0.001602231058765D0
      coeff(57)=-0.00418032677019256D0
      coeff(58)=0.00687897584843289D0
      coeff(59)=0.00246635113824095D0
      coeff(60)=0.000805450828032454D0
      coeff(61)=0.00229338173792963D0
      coeff(62)=-0.00610190383854349D0
      coeff(63)=0.00863846660156985D0
      coeff(64)=0.00393643841031911D0
      coeff(65)=0.000202814342030121D0
      coeff(66)=-0.00323246774517316D0
      coeff(67)=0.00812760212687042D0
      coeff(68)=-0.011178025856714D0
      coeff(69)=-0.00505844398525825D0
      coeff(70)=-0.000330146921869386D0
      coeff(71)=0.00154631457145571D0
      coeff(72)=-0.0036279978431523D0
      coeff(73)=0.00484658611284714D0
      coeff(74)=0.00217108938922934D0
      coeff(75)=0.000160901000351014D0
      coeff(76)=-0.000244921320434022D0
      coeff(77)=0.000539999643014766D0
      coeff(78)=-0.000700947801549237D0
      coeff(79)=-0.000311210335395826D0
      coeff(80)=-2.53086031415751D-5

      pot = 0.0472411971073D0
      icoef = 1

      do i=0, 3
               
         bigmorse=bigR**i

         do j=0, 3

         smallmorse=smallr**j

            do k=0, 4

               apolynom=cosgamma**k

            temp = coeff(icoef)*bigmorse*smallmorse*apolynom

               pot = pot + temp

               icoef=icoef+1
            enddo
         enddo
      enddo

      return
      end

