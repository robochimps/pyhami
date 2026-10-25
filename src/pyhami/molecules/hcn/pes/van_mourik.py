"""HCN van Mourik et al. (2001) VQZANO+ potential energy surface — JAX-native implementation.

``_potv`` is the module-level scalar PES function (internal, Bohr/cos convention).
The :class:`VanMourik` class wraps it in the standard :class:`~pyhami.core.pes.PES`
interface using the canonical Å/rad input convention.

Reference:
    T. van Mourik, G. J. Harris, O. L. Polyansky, J. Tennyson,
    A. G. Császár, P. J. Knowles,
    J. Chem. Phys. 115, 3706 (2001).
    https://doi.org/10.1063/1.1383586

Public interface (canonical framework convention):
    q  = (r [Å], R [Å], gamma [rad])
         r     — CN bond length in Ångström
         R     — H-to-CN-COM distance in Ångström
         gamma — angle (0 = linear HCN, π = linear CNH) in radians
    output — cm⁻¹

Internal convention (``_potv`` only — do not call directly):
    _potv takes (smallr [Bohr], bigR [Bohr], cos(gamma))
    The :class:`VanMourik` and :class:`VanMourikFortran` wrappers perform the
    conversion transparently.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from pyhami.core.pes import PES
from pyhami.coords import JacobiXYZ

jax.config.update("jax_enable_x64", True)

# Ångström → Bohr conversion factor
_ANG2BOHR = 1.8897261246257702
# Hartree → cm⁻¹
_EH2CM = 219474.624


def _plgndr(l, m, x):

    def _pmm_f_true(pmm):
        def loop_f(_, val):
            pmm, fact = val
            pmm = pmm * (-fact * somx2)
            fact = fact + 2
            return (pmm, fact)
        somx2 = jnp.sqrt((1 - x) * (1 + x))
        (pmm, _) = jax.lax.fori_loop(1, m + 1, loop_f, (pmm, 1.0))
        return pmm

    def _pmm_f1_true(pmm):
        def _pmm_f_true(pmm):
            pmmp1 = x * (2 * m + 1) * pmm
            return pmmp1

        def _pmm_f_false(pmm):
            def loop_f(ll, val):
                pmm, pll, pmmp1 = val
                fm = m
                fll = ll
                pll = ((x * ((2 * fll) - 1) * pmmp1)
                       - ((fll + fm - 1) * pmm))
                temp = (fll - fm)
                pll = pll / temp
                pmm = pmmp1
                pmmp1 = pll
                return (pmm, pll, pmmp1)
            pmmp1 = x * (2 * m + 1) * pmm
            (_, pll, _) = jax.lax.fori_loop(
                m + 2, l + 1, loop_f, (pmm, 0.0, pmmp1))
            return pll
        return jax.lax.cond(l == m + 1, _pmm_f_true, _pmm_f_false, pmm)

    pmm = 1.0
    pmm = jax.lax.cond(m > 0, _pmm_f_true, lambda x: x, pmm)
    pmm = jax.lax.cond(l != m, _pmm_f1_true, lambda x: x, pmm)

    return pmm


def _rmorsecoord(R, beta, requalib, n):
    ratio = -beta * ((R - requalib) / requalib)
    temp = (1 - jnp.exp(ratio))
    rmor = temp**n
    return rmor


def _DBOC_corr(smallr, bigR, cosgamma):

    EH = 219474.624

    coeff = jnp.array([
        61300.7135899,
        895.886162423,
        -70565.8990549,
        4773.9817209,
        8856.65590136,
        -80797.3926551,
        -1682.1616785,
        92565.9091745,
        -5602.42892746,
        -9198.09369058,
        35939.9687435,
        929.150781931,
        -40169.8574301,
        2130.09338513,
        2704.67838662,
        -5313.95221068,
        -157.566257215,
        5780.36035164,
        -260.350322598,
        -167.44015843,
        -55370.316994,
        4754.39164204,
        83030.3122802,
        -8281.26766355,
        -26969.0665816,
        74094.2408883,
        -5925.76456913,
        -110370.495912,
        10527.0804951,
        34834.6549419,
        -33001.6947725,
        2471.70897939,
        48649.3467107,
        -4437.80010694,
        -14790.4934647,
        4887.37761221,
        -345.374981145,
        -7117.25664686,
        620.415816354,
        2062.69994319,
        12554.0937029,
        -1936.70511436,
        -21736.5239009,
        2472.52194725,
        9092.30843229,
        -16808.5214793,
        2498.58479994,
        29077.903879,
        -3205.61349595,
        -12071.3921973,
        7489.67926539,
        -1077.32941536,
        -12914.6546977,
        1383.34822742,
        5304.19453882,
        -1109.80874249,
        155.135287705,
        1905.01555022,
        -198.680122409,
        -771.435653363,
    ])

    pot = -840.6019631  # averge value of correction

    ijk = [(i, j, k) for i in range(3) for j in range(4) for k in range(5)]
    def bigmorse(i): return bigR**i
    def smallmorse(j): return smallr**j
    def apolynom(k): return cosgamma**k

    pot += jnp.sum(jnp.array([coeff[l] * bigmorse(i) * smallmorse(j) * apolynom(k)
                              for l, (i, j, k) in enumerate(ijk)]))

    pot = pot / EH  # CONVERT FORM CM-1 TO HARTREE

    return pot


def _rel_corr(smallr, bigR, cosgamma):

    coeff = jnp.array([
        -0.0805585205815292,
        0.0950673303720766,
        -0.253364906126069,
        -0.084129451710227,
        -0.0745419772100667,
        0.0477227356064123,
        -0.130026022694324,
        0.335629886457965,
        0.107905706720457,
        0.0993733461559782,
        -0.0237612599129882,
        0.0595297964464055,
        -0.149509867823676,
        -0.0460734392042994,
        -0.0439643487346239,
        0.00388436986158473,
        -0.00906898001283882,
        0.0221602015192701,
        0.0065691932071385,
        0.00645621168784551,
        0.0266090487964399,
        -0.115552391578968,
        0.252922948126617,
        0.0870075200551087,
        0.0506809331899964,
        -0.041492313771614,
        0.156584563160005,
        -0.332335667002259,
        -0.111669707104665,
        -0.06770235689405,
        0.0220056679462455,
        -0.0710958741686161,
        0.146735654274853,
        0.047768960584727,
        0.0298863818957252,
        -0.00375993578145236,
        0.0107485671294735,
        -0.021583118481192,
        -0.00682587066702194,
        -0.00437935957298068,
        -0.0131085901581377,
        0.0460835147852451,
        -0.0826635630451006,
        -0.0312833158935659,
        -0.00904915849992159,
        0.0193658221974871,
        -0.0618956123071639,
        0.107774673538991,
        0.040184308696244,
        0.0123015451000135,
        -0.00973451656341789,
        0.0278651342014908,
        -0.0471541574047327,
        -0.0172250650594388,
        -0.00546984649469844,
        0.001602231058765,
        -0.00418032677019256,
        0.00687897584843289,
        0.00246635113824095,
        0.000805450828032454,
        0.00229338173792963,
        -0.00610190383854349,
        0.00863846660156985,
        0.00393643841031911,
        0.000202814342030121,
        -0.00323246774517316,
        0.00812760212687042,
        -0.011178025856714,
        -0.00505844398525825,
        -0.000330146921869386,
        0.00154631457145571,
        -0.0036279978431523,
        0.00484658611284714,
        0.00217108938922934,
        0.000160901000351014,
        -0.000244921320434022,
        0.000539999643014766,
        -0.000700947801549237,
        -0.000311210335395826,
        -2.53086031415751e-5,
    ])

    pot = 0.0472411971073
    ijk = [(i, j, k) for i in range(4) for j in range(4) for k in range(5)]
    def bigmorse(i): return bigR**i
    def smallmorse(j): return smallr**j
    def apolynom(k): return cosgamma**k

    pot += jnp.sum(jnp.array([coeff[l] * bigmorse(i) * smallmorse(j) * apolynom(k)
                              for l, (i, j, k) in enumerate(ijk)]))

    return pot


def _potv(coords):

    smallr, bigR, xgamma = coords

    coeff = jnp.array([
        0.14940421045032473,
        0.217900654326183458,
        -0.327392028888569882,
        0.835149682488571383,
        -0.661914417213925382,
        0.459971320763026929,
        -0.273866303732020775,
        -4.44011996836376689,
        11.092776718502913,
        -13.9524491007917121,
        11.012961975027332,
        -7.26313371323174033,
        2.22448398431496846,
        -0.567318455569261296,
        -11.9640827597094234,
        32.8653804821333301,
        -34.0404066146125822,
        26.4703151786085983,
        -10.2448811590431805,
        4.32881481015119248,
        0.630240096316927718,
        -12.8165844409942811,
        35.0125449481178856,
        -27.870513172896129,
        24.1683798317469438,
        -3.07770877307937299,
        2.18326384079993883,
        2.46114066751500652,
        -5.09487215547354142,
        17.597963501201852,
        -7.99277500160802139,
        10.4884249553040064,
        2.66301409632960294,
        0.996764643446198058,
        2.09946959256891876,
        -0.703740212541100076,
        3.27905614092978895,
        -0.306076218649636794,
        1.87568055546004295,
        0.933946587021956015,
        0.278425171895907322,
        0.65792221319690957,
        4.79670129410093857,
        -13.1800600884948861,
        13.4840914735171191,
        -11.9580853105867104,
        6.42577079074903925,
        -2.49123707146380389,
        0.607472235122679231,
        -7.89849133799544658,
        25.1589820523135178,
        -22.2888265767286886,
        23.1929301464181875,
        -7.30009638305873811,
        4.1865822852996565,
        1.46836639793191452,
        -50.5330802775276632,
        114.406187033876383,
        -133.041030039099562,
        80.6240317074125061,
        -41.4342872689681454,
        5.32954162529848163,
        -1.05787093721719226,
        -60.2851896270153013,
        108.032425862793044,
        -144.568192050097044,
        52.2262947988976505,
        -38.5488354429517188,
        -6.43052804920155153,
        -0.247080415183886974,
        -29.720097128681807,
        24.865213190357119,
        -68.4487383668746743,
        -0.0251946841118654547,
        -24.2008817437959262,
        -9.85201778163083597,
        1.55839015596968458,
        -5.0047676699041352,
        -3.43858035544414142,
        -12.2039861533350778,
        -2.25814109580532698,
        -8.13283230977259383,
        -3.99117790275047103,
        1.25279897438148715,
        20.8036047668437169,
        -47.5279621339239009,
        60.2300636622413646,
        -43.9793450716278635,
        27.1038177803201726,
        -9.40221067114798413,
        3.13434570006633654,
        -11.1163350222532166,
        11.7792174719772819,
        -36.6636632117557018,
        10.9186893345684749,
        -20.3231652982557202,
        -0.113407046159886923,
        -3.91167981684250297,
        -108.38148996906446,
        249.010701131692587,
        -284.970366750339567,
        185.408326698166527,
        -109.874292113305107,
        33.7297262519754285,
        -19.1135372402709026,
        -98.1310653318854648,
        257.18609219016259,
        -250.524805629300039,
        189.957003395679738,
        -102.598875479190147,
        24.4409064516133971,
        -22.4419254439761535,
        -4.23469120278782542,
        85.5239709588279186,
        -49.9962123601848539,
        114.159219655855833,
        -45.3333409447954793,
        -1.45266945791890963,
        -10.2409789131196286,
        14.0046926224722434,
        0.228389578366991434,
        0.592139306963308471,
        39.0750420262782737,
        -9.49856667268513727,
        -6.4021519862004659,
        -0.451235768817357659,
        15.5677024289479361,
        -42.8526104991173929,
        37.5848122640195081,
        -28.3655343569062971,
        5.19581160700064373,
        -2.38014608559048141,
        -2.52584705312179486,
        -61.7257431194142384,
        195.435978585348013,
        -190.552420901440047,
        195.786024883592538,
        -92.9815589243333036,
        51.0648967354336233,
        -12.3539356971417142,
        -226.05258154251356,
        654.334735212995248,
        -562.970034173071587,
        534.327791258369423,
        -209.946943298766379,
        132.124388708316738,
        -19.7837592205861324,
        -167.856639772833117,
        567.436843943118731,
        -426.493408394709266,
        524.714925632482882,
        -125.400907528039235,
        136.816986685874855,
        -19.4639342702480096,
        6.92965254059776948,
        120.353749310575446,
        -158.21889462617053,
        287.134527967565371,
        -15.721708590422863,
        59.6370591713209051,
        -9.65069174642444399,
        37.5086851831762387,
        -17.2820167523175888,
        -43.4876566190562057,
        81.670913965896217,
        7.98616268395208555,
        3.5915178003836471,
        -1.31084971183005057,
        -8.49338556661102412,
        28.4499305965348798,
        -38.0055315627361919,
        44.7421989870746499,
        -28.5021543517553095,
        16.4652733581730212,
        -3.9702076094434707,
        -154.26878299291816,
        337.283260656237265,
        -446.478135789661496,
        295.150552411495791,
        -181.669803091897394,
        53.1698460567440208,
        -6.68633327469084964,
        -392.559366501732743,
        697.148899455349974,
        -950.292339165103396,
        453.846744674231419,
        -327.950331825650804,
        66.7420024502840966,
        -5.60423992400915793,
        -341.855063951868785,
        435.685071018598849,
        -896.920052715331572,
        209.915919841349364,
        -282.977076772405832,
        55.3632684162478713,
        -5.49938828126457749,
        -67.0029167154898878,
        15.4353939881417699,
        -487.506148168839836,
        26.6401499628514139,
        -112.609855324789777,
        23.8420323212550498,
        -3.8907626415968107,
        24.4021330289898155,
        -50.0559916368805536,
        -143.002841315594935,
        8.15036150283440724,
        -6.25375080821558273,
        1.30917207719287929,
        -1.36035423758027847,
        -11.4223709641714344,
        30.2573863334748862,
        -38.6980457616891423,
        32.5476707701009811,
        -19.6140444249989411,
        7.70543274621848194,
        -0.259930351577392869,
        -73.8642627982317255,
        213.266441880770153,
        -199.017958243210714,
        167.152490923235094,
        -60.4156462971610874,
        14.4818513843296322,
        1.54144204733481677,
        -140.528331123614929,
        465.913406208203455,
        -285.722301436150354,
        260.989603824715535,
        -68.6547591363068364,
        14.6775390967586618,
        5.32361174537634982,
        -67.1037226424881053,
        467.555923121107807,
        -130.191942382774234,
        188.706186094361021,
        -42.6384789693953906,
        15.784078931513617,
        6.04338941414585238,
        49.314791519219286,
        234.004630307177036,
        -28.3706394384382075,
        71.6637535185337326,
        -9.17026849397892469,
        9.93611164655507751,
        2.6669742312744035,
        40.506711919631071,
        51.9245838131337154,
        -16.4333079845281006,
        11.1712491707103627,
        3.95529588005568118,
        1.78716569984616024,
        0.0708944545076405778,
    ])

    bigReC = jnp.array([
        3.3088409915851508813,
        -2.4563416322017199711,
        -1.0989512458800640982,
        0.8804973060435498100,])

    BbigRC = jnp.array([
        0.83389452953072795705,
        -0.063550404733614548891,
        0.28431597260435503838,])

    smallreC = jnp.array([
        2.2535051699746539988,
        -0.89102535433330598558,
        2.228022014935958417,])

    BsmallrC = jnp.array([1.6606332738405520377])
    pot = 0.0
    icoefref = 1

    # Least Energy Isomerisation PATH COEFFICENTS

    R_co = jnp.array([
        2.06021279535746,
        0.206149293036705,
        1.38850960996447,
        -0.0678082821258994,
        -0.412935160444408,])

    # HNC R MOPRHING COEFFIECNTS

    m_co = jnp.array([
        -0.000303673553151895,
        0.00435465925587477,
        0.00402462914869603,
        0.0139187573949336,
        0.0416697727891190,
        0.0264801392783952,
        -0.0216034082004957,
        -0.0493168970474053,
        -0.0297172762227854,])

    gamma = jnp.arccos(xgamma)

    # CRITCIAL POINT COORDINATE REMAPPING.

    sr = smallr + 0.001635 + \
        (0.0018646949949 * ((jnp.sin(gamma) + (0.131325005 * jnp.sin(gamma * 2.0)))**4))

    bR = bigR + 0.002205 - \
        (0.014287178436 * ((jnp.sin(gamma) + (0.131325005 * jnp.sin(gamma * 2.0)))**4))

    gamma = gamma + (0.0105990601023 * ((jnp.sin(gamma)
                     + (0.131325005 * jnp.sin(gamma * 2.0)))**16))

    cosgamma = jnp.cos(gamma)

    # BEGIN HNC R MORPHING

    Rmin = jnp.sum(jnp.array([R_co[j] * (cosgamma**j) for j in range(5)]))

    tempR = bR - Rmin
    shift1 = jnp.sum(jnp.array([m_co[j + (i * 3)] * tempR**i * cosgamma
                                ** j for i in range(3) for j in range(3)]))

    bR = bR + (shift1 * jnp.exp(-((0.6 * (jnp.arccos(cosgamma) - 3.1415927))**6)))

    # NEXT THE MAIN FIT CALCULATION

    rLEbigR = bigReC[0] + (bigReC[1] * cosgamma) + (bigReC[2]
                                                    * cosgamma * cosgamma) + (bigReC[3] * cosgamma * cosgamma * sr)

    rLEsmallr = smallreC[0] + (smallreC[1] * cosgamma) + \
        (smallreC[2] * cosgamma * cosgamma)

    betabigR = BbigRC[0] + (BbigRC[1] * cosgamma) + \
        (BbigRC[2] * cosgamma * cosgamma)

    betasmallr = BsmallrC[0]

    ijk = [(i, j, k) for i in range(6) for j in range(6) for k in range(7)]
    def bigmorse(i): return _rmorsecoord(bR, betabigR, rLEbigR, i)
    def smallmorse(j): return _rmorsecoord(sr, betasmallr, rLEsmallr, j)
    def apolynom(k): return _plgndr(k, 0, cosgamma)
    pot += jnp.sum(jnp.array([coeff[l] * bigmorse(i) * smallmorse(j) * apolynom(k)
                              for l, (i, j, k) in enumerate(ijk)]))

    # CRITICAL POINT ENERGY SCALING NEXT

    pot = pot + ((-1.2381427e-7 * (jnp.arctan(15.0 * (gamma - 1.2)) + 1.5708))
                 + (1.2115228e-04 * ((jnp.sin(gamma) + (0.131325005 * jnp.sin(gamma * 2)))**16)))

    # lower limits to potential (hole patches)

    # general low R patch
    pot = jnp.where(bigR <= 1.0, jnp.ones_like(pot) * 100, pot)

    # Patch for irritating holes at higher low R
    aprxRbig = 2.113058664103 + \
        (cosgamma * 0.1544661511693) + (cosgamma * cosgamma * 0.9706585547594)

    pot = jnp.where(cosgamma <= 0.969, jnp.where(cosgamma > 0.071, jnp.where(
        bigR <= (aprxRbig - 0.8), jnp.ones_like(pot) * 100, pot), pot), pot)

    # pot = jax.lax.cond(cosgamma <= 0.969 and cosgamma > 0.071, lambda: jax.lax.cond(
    #     bigR <= (aprxRbig - 0.8), lambda: 100.0, lambda: pot), lambda: pot)

    # small r patch
    pot = jnp.where(smallr <= 1.7, jnp.ones_like(pot) * 100.0, pot)

    # patch for large smallr
    pot = jnp.where(smallr >= 3.5, jnp.ones_like(pot) * 100.0, pot)

    # patch for large R
    # general upper limit
    pot = jnp.where(bigR >= 7.0, jnp.ones_like(pot) * 100.0, pot)

    # angular conditions upper limit patchs

    pot = jnp.where(bigR >= 6.5, jnp.where(
        cosgamma <= 0.35, jnp.ones_like(pot) * 100, pot), pot)

    pot = jnp.where(bigR >= 6.0, jnp.where(
        cosgamma <= 0.3, jnp.ones_like(pot) * 100, pot), pot)

    pot = jnp.where(bigR >= 5.5, jnp.where(
        cosgamma <= 0.23173, jnp.ones_like(pot) * 100, pot), pot)

    pot = jnp.where(bigR >= 5.0, jnp.where(
        cosgamma <= 0.12945, jnp.ones_like(pot), pot), pot)

    pot = jnp.where(bigR >= 4.8, jnp.where(
        cosgamma <= -0.12944, jnp.ones_like(pot) * 100, pot), pot)

    pot = pot - 4.250289e-5  # zero potential at HCN minimum

    # call relativistic  correction

    rcor = _rel_corr(smallr, bigR, cosgamma)
    pot = pot + rcor

    # call DBOC correction

    DBOCcor = _DBOC_corr(smallr, bigR, cosgamma)
    pot = pot + DBOCcor

    return pot


class VanMourik(PES):
    """HCN van Mourik et al. (2001) VQZANO+ PES — JAX-native implementation.

    Accepts coordinates in the canonical framework convention (Å, rad) and
    returns energy in cm⁻¹.  Internal conversion to Bohr/cos(gamma) is
    performed transparently before calling ``_potv``.

    Parameters
    ----------
    coord_system : JacobiXYZ
        Jacobi coordinate system for the HCN molecule.  Must be a
        :class:`~pyhami.coords.JacobiXYZ` instance
        (typically built with H, C, N masses).

    Examples
    --------
    ::

        from pyhami.masses import molecular_masses, Atom
        from pyhami.coords import JacobiXYZ
        from pyhami.molecules.hcn.pes import VanMourik
        import jax, jax.numpy as jnp

        coords = JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N]))
        pes    = VanMourik(coords)

        q = jnp.array([1.1528, 1.6857, 0.0])      # r [Å], R [Å], gamma [rad]
        energy   = pes(q)                           # scalar [cm⁻¹]
        gradient = jax.grad(pes)(q)                 # (3,) [cm⁻¹/Å, cm⁻¹/Å, cm⁻¹/rad]
        batch_e  = jax.jit(jax.vmap(pes))(q[None]) # (N,) [cm⁻¹]
    """

    _coord_system_type = JacobiXYZ

    def __init__(self, coord_system: JacobiXYZ) -> None:
        super().__init__(coord_system)

    def __call__(self, q: jax.Array) -> jax.Array:
        """Return potential energy in cm⁻¹.

        Parameters
        ----------
        q : jax.Array, shape (3,)
            ``(r [Å], R [Å], gamma [rad])`` — CN bond length, H-to-CN-COM
            distance, and bending angle.  gamma=0 is linear HCN;
            gamma=π is linear CNH.

        Returns
        -------
        jax.Array
            Scalar potential energy in cm⁻¹.
        """
        # Convert canonical Å/rad to the internal Bohr/cos(gamma) convention
        # used by _potv.  JAX traces through this conversion so gradients
        # w.r.t. q are in cm⁻¹/Å and cm⁻¹/rad, as expected.
        q_internal = jnp.array([
            q[0] * _ANG2BOHR,   # r : Å → Bohr
            q[1] * _ANG2BOHR,   # R : Å → Bohr
            jnp.cos(q[2]),       # gamma [rad] → cos(gamma)
        ])
        return _potv(q_internal) * _EH2CM


if __name__ == '__main__':
    from pyhami.masses import molecular_masses, Atom
    _coords = JacobiXYZ(molecular_masses([Atom.H, Atom.C, Atom.N]))
    pes = VanMourik(_coords)
    # Reference geometry: (smallr=2.228551927 Bohr, bigr=2.411733056 Bohr,
    # xgamma=0.428692561) — converted here to the canonical Å/rad convention.
    import numpy as np
    smallr_ang = 2.228551927 / _ANG2BOHR
    bigr_ang   = 2.411733056 / _ANG2BOHR
    gamma_rad  = float(np.arccos(0.428692561))
    q = jnp.array([smallr_ang, bigr_ang, gamma_rad])
    v = pes(q)
    # Expected value in cm⁻¹ (near-zero energy ≈ equilibrium)
    print("passed single-geometry test:",
          bool(jnp.abs(v - 7.1128437522311E-2) < 1e-7))
