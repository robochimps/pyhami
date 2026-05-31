!    This is the VQZANO+ potential with 3 point mappings,
!      HNC morphing, relativistic (relcor2) and 
!      adiabatic (DBOCcor) corrections OF:-
!
! T. van Mourik, G. J. Harris, O. L. Polyansky, J. Tennyson,
! A. G. Csaszar and P. J. Knowles, J. Chem. Phys. 2001.
!
!      Written by GJH  14th September 2000
!      Rewritten by GJH 16th March 2001

! A test main program.

      implicit double precision (a-h,o-z)
      cosg=0.428692561
      bigr= 2.411733056
      smallr=2.228551927

!      should then give pot = 7.1128437522311E-2 Hartree

      call potv(pot, smallr, bigr, cosg)
      write(6,*) pot
      end

! *************************************************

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

      coeff(1)=0.14940421045032473
      coeff(2)=0.217900654326183458
      coeff(3)=-0.327392028888569882
      coeff(4)=0.835149682488571383
      coeff(5)=-0.661914417213925382
      coeff(6)=0.459971320763026929
      coeff(7)=-0.273866303732020775
      coeff(8)=-4.44011996836376689
      coeff(9)=11.092776718502913
      coeff(10)=-13.9524491007917121
      coeff(11)=11.012961975027332
      coeff(12)=-7.26313371323174033
      coeff(13)=2.22448398431496846
      coeff(14)=-0.567318455569261296
      coeff(15)=-11.9640827597094234
      coeff(16)=32.8653804821333301
      coeff(17)=-34.0404066146125822
      coeff(18)=26.4703151786085983
      coeff(19)=-10.2448811590431805
      coeff(20)=4.32881481015119248
      coeff(21)=0.630240096316927718
      coeff(22)=-12.8165844409942811
      coeff(23)=35.0125449481178856
      coeff(24)=-27.870513172896129
      coeff(25)=24.1683798317469438
      coeff(26)=-3.07770877307937299
      coeff(27)=2.18326384079993883
      coeff(28)=2.46114066751500652
      coeff(29)=-5.09487215547354142
      coeff(30)=17.597963501201852
      coeff(31)=-7.99277500160802139
      coeff(32)=10.4884249553040064
      coeff(33)=2.66301409632960294
      coeff(34)=0.996764643446198058
      coeff(35)=2.09946959256891876
      coeff(36)=-0.703740212541100076
      coeff(37)=3.27905614092978895
      coeff(38)=-0.306076218649636794
      coeff(39)=1.87568055546004295
      coeff(40)=0.933946587021956015
      coeff(41)=0.278425171895907322
      coeff(42)=0.65792221319690957
      coeff(43)=4.79670129410093857
      coeff(44)=-13.1800600884948861
      coeff(45)=13.4840914735171191
      coeff(46)=-11.9580853105867104
      coeff(47)=6.42577079074903925
      coeff(48)=-2.49123707146380389
      coeff(49)=0.607472235122679231
      coeff(50)=-7.89849133799544658
      coeff(51)=25.1589820523135178
      coeff(52)=-22.2888265767286886
      coeff(53)=23.1929301464181875
      coeff(54)=-7.30009638305873811
      coeff(55)=4.1865822852996565
      coeff(56)=1.46836639793191452
      coeff(57)=-50.5330802775276632
      coeff(58)=114.406187033876383
      coeff(59)=-133.041030039099562
      coeff(60)=80.6240317074125061
      coeff(61)=-41.4342872689681454
      coeff(62)=5.32954162529848163
      coeff(63)=-1.05787093721719226
      coeff(64)=-60.2851896270153013
      coeff(65)=108.032425862793044
      coeff(66)=-144.568192050097044
      coeff(67)=52.2262947988976505
      coeff(68)=-38.5488354429517188
      coeff(69)=-6.43052804920155153
      coeff(70)=-0.247080415183886974
      coeff(71)=-29.720097128681807
      coeff(72)=24.865213190357119
      coeff(73)=-68.4487383668746743
      coeff(74)=-0.0251946841118654547
      coeff(75)=-24.2008817437959262
      coeff(76)=-9.85201778163083597
      coeff(77)=1.55839015596968458
      coeff(78)=-5.0047676699041352
      coeff(79)=-3.43858035544414142
      coeff(80)=-12.2039861533350778
      coeff(81)=-2.25814109580532698
      coeff(82)=-8.13283230977259383
      coeff(83)=-3.99117790275047103
      coeff(84)=1.25279897438148715
      coeff(85)=20.8036047668437169
      coeff(86)=-47.5279621339239009
      coeff(87)=60.2300636622413646
      coeff(88)=-43.9793450716278635
      coeff(89)=27.1038177803201726
      coeff(90)=-9.40221067114798413
      coeff(91)=3.13434570006633654
      coeff(92)=-11.1163350222532166
      coeff(93)=11.7792174719772819
      coeff(94)=-36.6636632117557018
      coeff(95)=10.9186893345684749
      coeff(96)=-20.3231652982557202
      coeff(97)=-0.113407046159886923
      coeff(98)=-3.91167981684250297
      coeff(99)=-108.38148996906446
      coeff(100)=249.010701131692587
      coeff(101)=-284.970366750339567
      coeff(102)=185.408326698166527
      coeff(103)=-109.874292113305107
      coeff(104)=33.7297262519754285
      coeff(105)=-19.1135372402709026
      coeff(106)=-98.1310653318854648
      coeff(107)=257.18609219016259
      coeff(108)=-250.524805629300039
      coeff(109)=189.957003395679738
      coeff(110)=-102.598875479190147
      coeff(111)=24.4409064516133971
      coeff(112)=-22.4419254439761535
      coeff(113)=-4.23469120278782542
      coeff(114)=85.5239709588279186
      coeff(115)=-49.9962123601848539
      coeff(116)=114.159219655855833
      coeff(117)=-45.3333409447954793
      coeff(118)=-1.45266945791890963
      coeff(119)=-10.2409789131196286
      coeff(120)=14.0046926224722434
      coeff(121)=0.228389578366991434
      coeff(122)=0.592139306963308471
      coeff(123)=39.0750420262782737
      coeff(124)=-9.49856667268513727
      coeff(125)=-6.4021519862004659
      coeff(126)=-0.451235768817357659
      coeff(127)=15.5677024289479361
      coeff(128)=-42.8526104991173929
      coeff(129)=37.5848122640195081
      coeff(130)=-28.3655343569062971
      coeff(131)=5.19581160700064373
      coeff(132)=-2.38014608559048141
      coeff(133)=-2.52584705312179486
      coeff(134)=-61.7257431194142384
      coeff(135)=195.435978585348013
      coeff(136)=-190.552420901440047
      coeff(137)=195.786024883592538
      coeff(138)=-92.9815589243333036
      coeff(139)=51.0648967354336233
      coeff(140)=-12.3539356971417142
      coeff(141)=-226.05258154251356
      coeff(142)=654.334735212995248
      coeff(143)=-562.970034173071587
      coeff(144)=534.327791258369423
      coeff(145)=-209.946943298766379
      coeff(146)=132.124388708316738
      coeff(147)=-19.7837592205861324
      coeff(148)=-167.856639772833117
      coeff(149)=567.436843943118731
      coeff(150)=-426.493408394709266
      coeff(151)=524.714925632482882
      coeff(152)=-125.400907528039235
      coeff(153)=136.816986685874855
      coeff(154)=-19.4639342702480096
      coeff(155)=6.92965254059776948
      coeff(156)=120.353749310575446
      coeff(157)=-158.21889462617053
      coeff(158)=287.134527967565371
      coeff(159)=-15.721708590422863
      coeff(160)=59.6370591713209051
      coeff(161)=-9.65069174642444399
      coeff(162)=37.5086851831762387
      coeff(163)=-17.2820167523175888
      coeff(164)=-43.4876566190562057
      coeff(165)=81.670913965896217
      coeff(166)=7.98616268395208555
      coeff(167)=3.5915178003836471
      coeff(168)=-1.31084971183005057
      coeff(169)=-8.49338556661102412
      coeff(170)=28.4499305965348798
      coeff(171)=-38.0055315627361919
      coeff(172)=44.7421989870746499
      coeff(173)=-28.5021543517553095
      coeff(174)=16.4652733581730212
      coeff(175)=-3.9702076094434707
      coeff(176)=-154.26878299291816
      coeff(177)=337.283260656237265
      coeff(178)=-446.478135789661496
      coeff(179)=295.150552411495791
      coeff(180)=-181.669803091897394
      coeff(181)=53.1698460567440208
      coeff(182)=-6.68633327469084964
      coeff(183)=-392.559366501732743
      coeff(184)=697.148899455349974
      coeff(185)=-950.292339165103396
      coeff(186)=453.846744674231419
      coeff(187)=-327.950331825650804
      coeff(188)=66.7420024502840966
      coeff(189)=-5.60423992400915793
      coeff(190)=-341.855063951868785
      coeff(191)=435.685071018598849
      coeff(192)=-896.920052715331572
      coeff(193)=209.915919841349364
      coeff(194)=-282.977076772405832
      coeff(195)=55.3632684162478713
      coeff(196)=-5.49938828126457749
      coeff(197)=-67.0029167154898878
      coeff(198)=15.4353939881417699
      coeff(199)=-487.506148168839836
      coeff(200)=26.6401499628514139
      coeff(201)=-112.609855324789777
      coeff(202)=23.8420323212550498
      coeff(203)=-3.8907626415968107
      coeff(204)=24.4021330289898155
      coeff(205)=-50.0559916368805536
      coeff(206)=-143.002841315594935
      coeff(207)=8.15036150283440724
      coeff(208)=-6.25375080821558273
      coeff(209)=1.30917207719287929
      coeff(210)=-1.36035423758027847
      coeff(211)=-11.4223709641714344
      coeff(212)=30.2573863334748862
      coeff(213)=-38.6980457616891423
      coeff(214)=32.5476707701009811
      coeff(215)=-19.6140444249989411
      coeff(216)=7.70543274621848194
      coeff(217)=-0.259930351577392869
      coeff(218)=-73.8642627982317255
      coeff(219)=213.266441880770153
      coeff(220)=-199.017958243210714
      coeff(221)=167.152490923235094
      coeff(222)=-60.4156462971610874
      coeff(223)=14.4818513843296322
      coeff(224)=1.54144204733481677
      coeff(225)=-140.528331123614929
      coeff(226)=465.913406208203455
      coeff(227)=-285.722301436150354
      coeff(228)=260.989603824715535
      coeff(229)=-68.6547591363068364
      coeff(230)=14.6775390967586618
      coeff(231)=5.32361174537634982
      coeff(232)=-67.1037226424881053
      coeff(233)=467.555923121107807
      coeff(234)=-130.191942382774234
      coeff(235)=188.706186094361021
      coeff(236)=-42.6384789693953906
      coeff(237)=15.784078931513617
      coeff(238)=6.04338941414585238
      coeff(239)=49.314791519219286
      coeff(240)=234.004630307177036
      coeff(241)=-28.3706394384382075
      coeff(242)=71.6637535185337326
      coeff(243)=-9.17026849397892469
      coeff(244)=9.93611164655507751
      coeff(245)=2.6669742312744035
      coeff(246)=40.506711919631071
      coeff(247)=51.9245838131337154
      coeff(248)=-16.4333079845281006
      coeff(249)=11.1712491707103627
      coeff(250)=3.95529588005568118
      coeff(251)=1.78716569984616024
      coeff(252)=0.0708944545076405778


      bigReC(1)=3.3088409915851508813
      bigReC(2)=-2.4563416322017199711
      bigReC(3)=-1.0989512458800640982
      bigReC(4)=0.8804973060435498100

      BbigRC(1)=0.83389452953072795705
      BbigRC(2)=-0.063550404733614548891
      BbigRC(3)=0.28431597260435503838

      smallreC(1)=2.2535051699746539988
      smallreC(2)=-0.89102535433330598558
      smallreC(3)=2.228022014935958417

      BsmallrC(1)=1.6606332738405520377
      pot = 0.0
      icoefref = 1

! Least Energy Isomerisation PATH COEFFICENTS

      R_co(1) = 2.06021279535746
      R_co(2) = 0.206149293036705
      R_co(3) = 1.38850960996447
      R_co(4) = -0.0678082821258994
      R_co(5) = -0.412935160444408

! HNC R MOPRHING COEFFIECNTS

      m_co(1) = -0.000303673553151895
      m_co(2) = 0.00435465925587477
      m_co(3) = 0.00402462914869603
      m_co(4) = 0.0139187573949336
      m_co(5) = 0.0416697727891190
      m_co(6) = 0.0264801392783952
      m_co(7) = -0.0216034082004957
      m_co(8) = -0.0493168970474053
      m_co(9) = -0.0297172762227854

      gamma = acos(xgamma)

! CRITCIAL POINT COORDINATE REMAPPING.

      sr = smallr + 0.001635 + 
     *     (0.0018646949949 * ((sin(gamma)+
     *     (0.131325005*sin(gamma*2.0)))**4))

      br = bigR + 0.002205 -
     *    (0.014287178436 * ((sin(gamma)+
     *    (0.131325005*sin(gamma*2.0)))**4))

      gamma = gamma+ (0.0105990601023* 
     *    ((sin(gamma)+(0.131325005*sin(gamma*2.0)))**16))

      cosgamma = cos(gamma)

      ! BEGIN HNC R MORPHING

      Rmin = 0.0
      do j=0, 4
        Rmin = Rmin + (R_co(j+1)*(cosgamma**j))
      enddo

      tempR = bR-Rmin
      shift1=0.0

      do i=0, 2
         do j=0, 2

            shift1 = shift1 + (m_co(j+(i*3)+1) * (tempR**i)
     *               * (cosgamma**j)) 
         enddo
      enddo

      bR=bR+(shift1*
     * exp(-((0.6*(acos(cosgamma)-3.1415927))**6)))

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

      pot = pot +((-1.2381427e-7 *
     * (atan(15.0*(gamma-1.2))+1.5708)) +
     * (1.2115228d-04 *
     * ((sin(gamma)+(0.131325005*sin(gamma*2)))**16)))

!     lower limits to potential (hole patches)


! general low R patch
      if (bigR .LE. 1.0) then
         pot=100.0
      endif

!     Patch for irritating holes at higher low R
      if (cosgamma .le. 0.969 .and. cosgamma .gt. 0.071) then
!       calculate approxomate LEI
      aprxRbig = 2.113058664103 
     * + (cosgamma * 0.1544661511693)
     * + (cosgamma * cosgamma * 0.9706585547594)
      if (bigR .LE. (aprxRbig-0.8)) then
         pot=100.0
      endif
      endif

! small r patch
      if (smallr .LE. 1.7) then 
      	pot = 100.0
      endif

!     patch for large smallr
      if (smallr .GE. 3.5) then 
      	pot = 100.0
      endif

!     patch for large R
! general upper limit
      if(bigR .GE. 7.0) then
	pot = 100.0
      endif

! angular conditions upper limit patchs
      if (bigR .GE. 6.5 .AND. cosgamma .le. 0.35) then
	pot = 100.0
      endif
      if (bigR .GE. 6.0 .AND. cosgamma .le. 0.3) then
	pot = 100.0
      endif
      if (bigR .GE. 5.5 .AND. cosgamma .le. 0.23173) then
	pot = 100.0
      endif

      if (bigR .GE. 5.0 .AND. cosgamma .le. 0.12945) then
	pot = 100.0
      endif

      if (bigR .GE. 4.8 .AND. cosgamma .le. -0.12944) then
	pot = 100.0
      endif

      pot = pot-4.250289e-5  ! zero potential at HCN minimum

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

      if (m .LT. 0 .OR. m .GT. l .OR. (x*x) .GT. 1.0) then
         write(6,*)  "!ERROR! bad arguments in routine plgndr"
      endif

      pmm = 1.0

      if (m .GT. 0) then
   
         somx2=sqrt((1.0 - x) * (1.0 + x))
         fact = 1.0
         do i=1, m
            pmm = pmm*(-fact * somx2)
            fact = fact+ 2.0
         enddo
      endif

      if (l .NE. m) then
         pmmp1 = x * (2.0 * m + 1.0) * pmm

         if (l .EQ. (m + 1)) then
            pmm=pmmp1
         else
            do ll = m+2, l
           fm = m
           fll = ll
           
          pll=((x*((2.0*fll)-1.0)*pmmp1)-((fll+fm-1.0)*pmm))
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
      EH = 219474.624

      coeff(1)=61300.7135899
      coeff(2)=895.886162423
      coeff(3)=-70565.8990549
      coeff(4)=4773.9817209
      coeff(5)=8856.65590136
      coeff(6)=-80797.3926551
      coeff(7)=-1682.1616785
      coeff(8)=92565.9091745
      coeff(9)=-5602.42892746
      coeff(10)=-9198.09369058
      coeff(11)=35939.9687435
      coeff(12)=929.150781931
      coeff(13)=-40169.8574301
      coeff(14)=2130.09338513
      coeff(15)=2704.67838662
      coeff(16)=-5313.95221068
      coeff(17)=-157.566257215
      coeff(18)=5780.36035164
      coeff(19)=-260.350322598
      coeff(20)=-167.44015843
      coeff(21)=-55370.316994
      coeff(22)=4754.39164204
      coeff(23)=83030.3122802
      coeff(24)=-8281.26766355
      coeff(25)=-26969.0665816
      coeff(26)=74094.2408883
      coeff(27)=-5925.76456913
      coeff(28)=-110370.495912
      coeff(29)=10527.0804951
      coeff(30)=34834.6549419
      coeff(31)=-33001.6947725
      coeff(32)=2471.70897939
      coeff(33)=48649.3467107
      coeff(34)=-4437.80010694
      coeff(35)=-14790.4934647
      coeff(36)=4887.37761221
      coeff(37)=-345.374981145
      coeff(38)=-7117.25664686
      coeff(39)=620.415816354
      coeff(40)=2062.69994319
      coeff(41)=12554.0937029
      coeff(42)=-1936.70511436
      coeff(43)=-21736.5239009
      coeff(44)=2472.52194725
      coeff(45)=9092.30843229
      coeff(46)=-16808.5214793
      coeff(47)=2498.58479994
      coeff(48)=29077.903879
      coeff(49)=-3205.61349595
      coeff(50)=-12071.3921973
      coeff(51)=7489.67926539
      coeff(52)=-1077.32941536
      coeff(53)=-12914.6546977
      coeff(54)=1383.34822742
      coeff(55)=5304.19453882
      coeff(56)=-1109.80874249
      coeff(57)=155.135287705
      coeff(58)=1905.01555022
      coeff(59)=-198.680122409
      coeff(60)=-771.435653363


      pot = -840.6019631 ! averge value of correction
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

      coeff(1)=-0.0805585205815292
      coeff(2)=0.0950673303720766
      coeff(3)=-0.253364906126069
      coeff(4)=-0.084129451710227
      coeff(5)=-0.0745419772100667
      coeff(6)=0.0477227356064123
      coeff(7)=-0.130026022694324
      coeff(8)=0.335629886457965
      coeff(9)=0.107905706720457
      coeff(10)=0.0993733461559782
      coeff(11)=-0.0237612599129882
      coeff(12)=0.0595297964464055
      coeff(13)=-0.149509867823676
      coeff(14)=-0.0460734392042994
      coeff(15)=-0.0439643487346239
      coeff(16)=0.00388436986158473
      coeff(17)=-0.00906898001283882
      coeff(18)=0.0221602015192701
      coeff(19)=0.0065691932071385
      coeff(20)=0.00645621168784551
      coeff(21)=0.0266090487964399
      coeff(22)=-0.115552391578968
      coeff(23)=0.252922948126617
      coeff(24)=0.0870075200551087
      coeff(25)=0.0506809331899964
      coeff(26)=-0.041492313771614
      coeff(27)=0.156584563160005
      coeff(28)=-0.332335667002259
      coeff(29)=-0.111669707104665
      coeff(30)=-0.06770235689405
      coeff(31)=0.0220056679462455
      coeff(32)=-0.0710958741686161
      coeff(33)=0.146735654274853
      coeff(34)=0.047768960584727
      coeff(35)=0.0298863818957252
      coeff(36)=-0.00375993578145236
      coeff(37)=0.0107485671294735
      coeff(38)=-0.021583118481192
      coeff(39)=-0.00682587066702194
      coeff(40)=-0.00437935957298068
      coeff(41)=-0.0131085901581377
      coeff(42)=0.0460835147852451
      coeff(43)=-0.0826635630451006
      coeff(44)=-0.0312833158935659
      coeff(45)=-0.00904915849992159
      coeff(46)=0.0193658221974871
      coeff(47)=-0.0618956123071639
      coeff(48)=0.107774673538991
      coeff(49)=0.040184308696244
      coeff(50)=0.0123015451000135
      coeff(51)=-0.00973451656341789
      coeff(52)=0.0278651342014908
      coeff(53)=-0.0471541574047327
      coeff(54)=-0.0172250650594388
      coeff(55)=-0.00546984649469844
      coeff(56)=0.001602231058765
      coeff(57)=-0.00418032677019256
      coeff(58)=0.00687897584843289
      coeff(59)=0.00246635113824095
      coeff(60)=0.000805450828032454
      coeff(61)=0.00229338173792963
      coeff(62)=-0.00610190383854349
      coeff(63)=0.00863846660156985
      coeff(64)=0.00393643841031911
      coeff(65)=0.000202814342030121
      coeff(66)=-0.00323246774517316
      coeff(67)=0.00812760212687042
      coeff(68)=-0.011178025856714
      coeff(69)=-0.00505844398525825
      coeff(70)=-0.000330146921869386
      coeff(71)=0.00154631457145571
      coeff(72)=-0.0036279978431523
      coeff(73)=0.00484658611284714
      coeff(74)=0.00217108938922934
      coeff(75)=0.000160901000351014
      coeff(76)=-0.000244921320434022
      coeff(77)=0.000539999643014766
      coeff(78)=-0.000700947801549237
      coeff(79)=-0.000311210335395826
      coeff(80)=-2.53086031415751e-5

      pot = 0.0472411971073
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

