! poten_nh3_wrapper.f90
!
! Standalone wrapper subroutine for the NH3 Polyansky (2016) PES.
!
! Exports:
!   poten_nh3_(pot, r1, r2, r3, a4, a5, a6)
!   (Fortran name mangling: subroutine poten_nh3 → symbol poten_nh3_)
!
! Arguments (all double precision):
!   pot         — output: potential energy [cm⁻¹]
!   r1, r2, r3  — N-H bond lengths [Å]
!   a4, a5, a6  — bond angles in the TROVE local ordering:
!                 a4 = local(4) = alpha3 (H1-N-H2 angle) [rad]
!                 a5 = local(5) = alpha2 (H1-N-H3 angle) [rad]
!                 a6 = local(6) = alpha1 (H2-N-H3 angle) [rad]
!
! This order mirrors the Ndihedrals==0 branch of MLpoten_xy3_morbid_Roman_10:
!   local(4) = alpha3, local(5) = alpha2, local(6) = alpha1
!
! The wrapper initialises molec with the Polyansky (2016) equilibrium
! parameters, fills the 305-element force array with the published force
! constants (force(305) = 0 disables the second-order correction in
! MLpoten_xy3_morbid_Roman_10 that is absent from the Python backend),
! and calls MLpoten from pot_user.
!
! Build order (must be compiled after accuracy, moltype, and pot_user):
!   see build_all.sh — Part A NH3

subroutine poten_nh3(pot, r1, r2, r3, a4, a5, a6)
  use accuracy
  use moltype
  use pot_user, only: MLpoten
  implicit none

  real(ark), intent(out) :: pot
  real(ark), intent(in)  :: r1, r2, r3   ! N-H bond lengths [Å]
  real(ark), intent(in)  :: a4, a5, a6   ! bond angles [rad], TROVE local order

  real(ark) :: local(6), xyz(4, 3), force(305)

  ! ── Initialise molecule object ──────────────────────────────────────────────
  ! req(1):      N-H equilibrium bond length [Å]
  ! alphaeq(1):  equilibrium H-N-H angle [rad]  (PARAMS[1]=106.719° converted)
  ! specparam(1): Morse a parameter [1/Å]
  ! Ndihedrals = 0 → MLpoten_xy3_morbid_Roman_10 reads alpha1..alpha3 from
  !                    local(4..6) and computes tau internally.
  molec%req(1)       = 1.0116_ark
  molec%alphaeq(1)   = 106.719_ark * pi / 180.0_ark
  molec%specparam(1) = 2.15_ark
  molec%Ndihedrals   = 0
  molec%Ncoords      = 6
  ! molec%potentype and molec%coords_transform are already initialised
  ! to 'GENERAL' and '' respectively at module-declaration time in
  ! nh3_moltype.f90 — assigning them here would generate llvm.memset
  ! on the mixed float/char global, which Enzyme cannot type-analyse.

  ! ── Local coordinates ───────────────────────────────────────────────────────
  ! MLpoten_xy3_morbid_Roman_10, Ndihedrals==0 branch reads:
  !   r14=local(1), r24=local(2), r34=local(3)
  !   alpha3=local(4), alpha2=local(5), alpha1=local(6)
  local(1) = r1   ! N-H1 bond length [Å]
  local(2) = r2   ! N-H2 bond length [Å]
  local(3) = r3   ! N-H3 bond length [Å]
  local(4) = a4   ! alpha3 (H1-N-H2) [rad]
  local(5) = a5   ! alpha2 (H1-N-H3) [rad]
  local(6) = a6   ! alpha1 (H2-N-H3) [rad]

  ! xyz is not used in the Ndihedrals==0 path
  xyz = 0.0_ark

  ! ── Force constants (Polyansky 2016, PARAMS[3:]) ────────────────────────────
  ! 304 values from the Python PARAMS array; force(305)=0 zeroes the
  ! second-order correction term (f2*force(305) in MLpoten_xy3_morbid_Roman_10)
  ! so this wrapper matches the Python poten() function exactly.
  force = 0.0_ark
  force(  1) = 0.0_ark
  force(  2) = 0.0_ark
  force(  3) = 325716.01620952_ark
  force(  4) = -407584.0366255_ark
  force(  5) = 1014034.78769_ark
  force(  6) = -1680432.9859656_ark
  force(  7) = 2653016.8674755_ark
  force(  8) = 0.0_ark
  force(  9) = 0.0_ark
  force( 10) = -33847.45030612_ark
  force( 11) = 41948.95243411_ark
  force( 12) = -335300.46545705_ark
  force( 13) = 1180588.2923599_ark
  force( 14) = -2467933.023065_ark
  force( 15) = 0.0_ark
  force( 16) = 38673.15768901_ark
  force( 17) = -17258.93955723_ark
  force( 18) = 48181.53737878_ark
  force( 19) = -440317.81040339_ark
  force( 20) = 1006257.8864685_ark
  force( 21) = -399.75472893_ark
  force( 22) = 5064.71956757_ark
  force( 23) = 43265.54969011_ark
  force( 24) = -230499.41244708_ark
  force( 25) = 747144.62550837_ark
  force( 26) = -3665.00101387_ark
  force( 27) = -17152.16618535_ark
  force( 28) = -48191.67633686_ark
  force( 29) = 182490.16960839_ark
  force( 30) = -455703.88828046_ark
  force( 31) = 16836.26967329_ark
  force( 32) = 67410.13104391_ark
  force( 33) = -110855.42203699_ark
  force( 34) = 292024.69853247_ark
  force( 35) = -463478.17915716_ark
  force( 36) = 252.15277304_ark
  force( 37) = -9129.14167136_ark
  force( 38) = 58443.79069821_ark
  force( 39) = -272130.21548714_ark
  force( 40) = -193.44330596_ark
  force( 41) = 993.34082987_ark
  force( 42) = 24203.47725401_ark
  force( 43) = -89053.23498056_ark
  force( 44) = -2080.85739431_ark
  force( 45) = -6144.58328076_ark
  force( 46) = -71711.99913172_ark
  force( 47) = 191776.7163636_ark
  force( 48) = -354.67270273_ark
  force( 49) = 5553.25042008_ark
  force( 50) = 11746.93901892_ark
  force( 51) = -99650.71751511_ark
  force( 52) = 1958.1784164_ark
  force( 53) = 6042.23661704_ark
  force( 54) = -4987.22255119_ark
  force( 55) = 0.0_ark
  force( 56) = -1504.87608047_ark
  force( 57) = -6778.20174955_ark
  force( 58) = -23325.39037316_ark
  force( 59) = 102811.78804491_ark
  force( 60) = -3060.00110539_ark
  force( 61) = -9086.29961334_ark
  force( 62) = -2050.17915889_ark
  force( 63) = -180133.35562909_ark
  force( 64) = 1751.53997262_ark
  force( 65) = -57822.0293761_ark
  force( 66) = -3330.23525544_ark
  force( 67) = 476248.89710336_ark
  force( 68) = 3188.0950773_ark
  force( 69) = -7030.54469512_ark
  force( 70) = 48730.33047541_ark
  force( 71) = -469.26948366_ark
  force( 72) = -851.20253936_ark
  force( 73) = 5880.55673854_ark
  force( 74) = -539.86634451_ark
  force( 75) = -5231.66476955_ark
  force( 76) = -26529.30140552_ark
  force( 77) = -178.31552262_ark
  force( 78) = 653.23244274_ark
  force( 79) = 28320.31700448_ark
  force( 80) = -120.67354833_ark
  force( 81) = 2874.18913319_ark
  force( 82) = -13635.49088938_ark
  force( 83) = 764.77540472_ark
  force( 84) = 1819.96723987_ark
  force( 85) = 224.22445177_ark
  force( 86) = 1406.20699602_ark
  force( 87) = 5183.96179903_ark
  force( 88) = 1043.62814536_ark
  force( 89) = -1378.65195059_ark
  force( 90) = -6134.53433367_ark
  force( 91) = 21292.41744159_ark
  force( 92) = -2601.69106804_ark
  force( 93) = -13348.02867757_ark
  force( 94) = 29334.10650864_ark
  force( 95) = 538.56485959_ark
  force( 96) = -2614.63638781_ark
  force( 97) = -33047.2990435_ark
  force( 98) = 1382.88710616_ark
  force( 99) = -487.52311828_ark
  force(100) = -8243.93545709_ark
  force(101) = -620.16323142_ark
  force(102) = -3667.15979207_ark
  force(103) = -9209.48373012_ark
  force(104) = -1819.70801539_ark
  force(105) = -6395.76333555_ark
  force(106) = -84881.66744031_ark
  force(107) = 426.88966992_ark
  force(108) = 9484.15054744_ark
  force(109) = 20178.9806376_ark
  force(110) = -28.60638496_ark
  force(111) = 2325.42507496_ark
  force(112) = 363.19971764_ark
  force(113) = -1205.21968684_ark
  force(114) = -2081.87577455_ark
  force(115) = -13455.67347374_ark
  force(116) = 861.67023978_ark
  force(117) = 3651.69054892_ark
  force(118) = 3168.8610693_ark
  force(119) = 1342.84711417_ark
  force(120) = 7248.66481993_ark
  force(121) = -71843.35550719_ark
  force(122) = -2304.9607411_ark
  force(123) = -13064.92587616_ark
  force(124) = 132813.73687691_ark
  force(125) = -220.32144297_ark
  force(126) = 2338.25588237_ark
  force(127) = 2444.07673858_ark
  force(128) = 1838.71718401_ark
  force(129) = 1228.67769932_ark
  force(130) = -9203.50369834_ark
  force(131) = -72.61344699_ark
  force(132) = -2010.89348137_ark
  force(133) = -36101.05321086_ark
  force(134) = 651.10471974_ark
  force(135) = 713.21904158_ark
  force(136) = -75851.09626298_ark
  force(137) = 1265.64336598_ark
  force(138) = 7387.49575662_ark
  force(139) = -30807.03785277_ark
  force(140) = -543.30934523_ark
  force(141) = 3957.36507511_ark
  force(142) = -12489.42081079_ark
  force(143) = 1115.09792451_ark
  force(144) = 6279.60902928_ark
  force(145) = 7931.12088763_ark
  force(146) = -413.11293396_ark
  force(147) = -1064.80580848_ark
  force(148) = 21688.64197463_ark
  force(149) = -782.61631703_ark
  force(150) = -107.90395931_ark
  force(151) = -17552.46651165_ark
  force(152) = 547.03268025_ark
  force(153) = 2357.7782005_ark
  force(154) = 7817.66034913_ark
  force(155) = 800.06925086_ark
  force(156) = -2977.57627915_ark
  force(157) = 8011.33617867_ark
  force(158) = -198.54775243_ark
  force(159) = 1502.44958123_ark
  force(160) = -3080.61606902_ark
  force(161) = 462.71236662_ark
  force(162) = 142.11407361_ark
  force(163) = 11222.24465189_ark
  force(164) = 616.24632207_ark
  force(165) = -1753.79820274_ark
  force(166) = 16381.39787382_ark
  force(167) = 83.75138515_ark
  force(168) = 1255.77982407_ark
  force(169) = -11744.10252583_ark
  force(170) = -300.73267666_ark
  force(171) = 5924.22538647_ark
  force(172) = -11899.54686114_ark
  force(173) = -26.80584922_ark
  force(174) = -4483.78711529_ark
  force(175) = 3280.21077816_ark
  force(176) = 200.23322027_ark
  force(177) = 1079.34785858_ark
  force(178) = -3264.05719147_ark
  force(179) = -140.88990597_ark
  force(180) = -2665.17177672_ark
  force(181) = 31845.86741569_ark
  force(182) = -32.36833953_ark
  force(183) = 1414.69478188_ark
  force(184) = 17966.4569633_ark
  force(185) = 99.00260023_ark
  force(186) = 3693.86676349_ark
  force(187) = 33257.84307644_ark
  force(188) = 169.95689004_ark
  force(189) = 1933.41274832_ark
  force(190) = -5814.14629737_ark
  force(191) = 853.52196388_ark
  force(192) = 7779.03389984_ark
  force(193) = -9639.09736622_ark
  force(194) = -702.9721338_ark
  force(195) = -6963.52923108_ark
  force(196) = 13384.46040176_ark
  force(197) = 679.7481677_ark
  force(198) = -10384.59866879_ark
  force(199) = -7492.4630135_ark
  force(200) = 1316.65549175_ark
  force(201) = 7091.71989127_ark
  force(202) = -30903.10095551_ark
  force(203) = -888.54503946_ark
  force(204) = -21544.8780423_ark
  force(205) = -12569.49567596_ark
  force(206) = -303.18870584_ark
  force(207) = -9714.02000006_ark
  force(208) = 25817.45043529_ark
  force(209) = 647.06680537_ark
  force(210) = -532.84597845_ark
  force(211) = 64456.63967531_ark
  force(212) = -789.2173675_ark
  force(213) = -4060.27026694_ark
  force(214) = 36773.52160623_ark
  force(215) = -501.12603234_ark
  force(216) = -1181.27071875_ark
  force(217) = -60947.30127871_ark
  force(218) = -134.1545898_ark
  force(219) = 362.8034058_ark
  force(220) = 36589.430187_ark
  force(221) = -285.1142287_ark
  force(222) = 5657.33832349_ark
  force(223) = -37508.83677115_ark
  force(224) = 298.41978602_ark
  force(225) = 13497.28389863_ark
  force(226) = -130581.5827212_ark
  force(227) = 34.33604649_ark
  force(228) = -13456.35462792_ark
  force(229) = 95037.82662869_ark
  force(230) = -118.55281453_ark
  force(231) = -20971.56363359_ark
  force(232) = 53772.32818868_ark
  force(233) = 968.98568284_ark
  force(234) = -5130.94399516_ark
  force(235) = 2987.00542126_ark
  force(236) = -1347.7513573_ark
  force(237) = -4309.11943158_ark
  force(238) = -87383.84205555_ark
  force(239) = -2403.39106197_ark
  force(240) = -13184.42654906_ark
  force(241) = 6767.91147272_ark
  force(242) = -324.53226778_ark
  force(243) = 2453.93446714_ark
  force(244) = -23420.23407669_ark
  force(245) = -325.14869145_ark
  force(246) = -1949.48155107_ark
  force(247) = 37284.84940845_ark
  force(248) = -1483.57552588_ark
  force(249) = -31110.79975732_ark
  force(250) = 48571.52950016_ark
  force(251) = -416.65892977_ark
  force(252) = -2311.17088761_ark
  force(253) = 8208.53950925_ark
  force(254) = 348.15815946_ark
  force(255) = -1693.44030453_ark
  force(256) = 57622.89249343_ark
  force(257) = 87.55692536_ark
  force(258) = 6115.03490154_ark
  force(259) = -9332.32706069_ark
  force(260) = -150.34584451_ark
  force(261) = -406.93457383_ark
  force(262) = -1853.76517929_ark
  force(263) = -717.2100212_ark
  force(264) = 8839.31234783_ark
  force(265) = -47352.74030676_ark
  force(266) = 1273.4084933_ark
  force(267) = 12643.64942667_ark
  force(268) = -19713.23934397_ark
  force(269) = 412.59023065_ark
  force(270) = 8412.13458899_ark
  force(271) = 11829.7331284_ark
  force(272) = -780.6678776_ark
  force(273) = 1298.18955331_ark
  force(274) = 118650.99738297_ark
  force(275) = -104.47974179_ark
  force(276) = -8974.97212459_ark
  force(277) = 55132.64100449_ark
  force(278) = -776.45809819_ark
  force(279) = -1436.75662891_ark
  force(280) = -21829.18601199_ark
  force(281) = -544.273084_ark
  force(282) = 0.0_ark
  force(283) = 13127.93316546_ark
  force(284) = -391.78207633_ark
  force(285) = 3616.80559954_ark
  force(286) = 10615.88100752_ark
  force(287) = -1126.0531986_ark
  force(288) = 17208.25229045_ark
  force(289) = -71582.17953913_ark
  force(290) = 436.49059976_ark
  force(291) = -9456.87252504_ark
  force(292) = 35059.02484299_ark
  force(293) = -592.26160094_ark
  force(294) = 5354.93739874_ark
  force(295) = 5824.09141375_ark
  force(296) = 566.39864077_ark
  force(297) = -12396.84213888_ark
  force(298) = 30426.94208954_ark
  force(299) = -626.84279115_ark
  force(300) = 4921.04842876_ark
  force(301) = -6131.13737817_ark
  force(302) = -52.82349407_ark
  force(303) = -2216.11513467_ark
  force(304) = 2327.73215452_ark
  force(305) = 0.0_ark   ! disable second-order correction (absent in Python)

  ! ── Evaluate PES ────────────────────────────────────────────────────────────
  pot = MLpoten(6, 4, local, xyz, force)

end subroutine poten_nh3
