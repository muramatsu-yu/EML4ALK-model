from .name2idx import C, V
from .reaction_network import ReactionNetwork


class DifferentialEquation(ReactionNetwork):
    def __init__(self, perturbation):
        super(DifferentialEquation, self).__init__()
        self.perturbation = perturbation

    def diffeq(self, t, y, *x):
        """Kinetic equations"""
        v = self.flux(t, y, x)

        if self.perturbation:
            for i, dv in self.perturbation.items():
                v[i] = v[i] * dv

        dydt = [0] * V.NUM
        dydt[V.GF1] = - v[1]
        dydt[V.ErbB1] = - v[1]
        dydt[V.GF_ErbB1] = + v[1] - v[2]
        dydt[V.pErbB1] = + v[2] - v[3] + v[5] - v[6] + v[8] - v[47] + v[52]
        dydt[V.PI3K] = - v[3] - v[12] - v[20] + v[30]
        dydt[V.pErbB1_PI3K] = + v[3] - v[4]
        dydt[V.pErbB1_aPI3K] = + v[4] - v[5]
        dydt[V.aPI3K] = + v[5] + v[14] + v[22] - v[30]
        dydt[V.Shc] = - v[6] - v[15] - v[23] + v[29]
        dydt[V.pErbB1_Shc] = + v[6] - v[7]
        dydt[V.pErbB1_pShc] = + v[7] - v[8] - v[52]
        dydt[V.GS] = - v[8] - v[17] - v[25] + v[27]
        dydt[V.pShc_GS] = + v[8] + v[17] + v[25] - v[27]
        dydt[V.GF2] = - v[10]
        dydt[V.ErbB2_3] = - v[10]
        dydt[V.GF_ErbB2_3] = + v[10] - v[11] + v[55]
        dydt[V.pErbB2_3] = + v[11] - v[12] + v[14] - v[15] + v[17] - v[48] + v[53]
        dydt[V.pErbB2_3_PI3K] = + v[12] - v[13]
        dydt[V.pErbB2_3_aPI3K] = + v[13] - v[14]
        dydt[V.pErbB2_3_Shc] = + v[15] - v[16]
        dydt[V.pErbB2_3_pShc] = + v[16] - v[17] - v[53]
        dydt[V.ALK] = - v[19]
        dydt[V.pALK] = + v[19] - v[20] + v[22] - v[23] + v[25] - v[49] + v[54]
        dydt[V.pALK_PI3K] = + v[20] - v[21]
        dydt[V.pALK_aPI3K] = + v[21] - v[22]
        dydt[V.pALK_Shc] = + v[23] - v[24]
        dydt[V.pALK_pShc] = + v[24] - v[25] - v[54]
        dydt[V.pShc] = + v[27] - v[29] + v[52] + v[53] + v[54]
        dydt[V.Ras_GDP] = - v[32] + v[34]
        dydt[V.Ras_GTP] = + v[32] - v[34]
        dydt[V.Raf] = - v[35] + v[36]
        dydt[V.aRaf] = + v[35] - v[36]
        dydt[V.MEK] = - v[37] + v[38]
        dydt[V.pMEK] = + v[37] - v[38]
        dydt[V.ERK] = - v[39] + v[40]
        dydt[V.pERK] = + v[39] - v[40]
        dydt[V.PI] = - v[42] + v[43]
        dydt[V.PIP3] = + v[42] - v[43]
        dydt[V.AKT] = - v[44] + v[45]
        dydt[V.pAKT] = + v[44] - v[45]
        dydt[V.HRG] = - v[55]
        dydt[V.V3_ErbB] = - v[55]

        return dydt


def param_values():
    """Parameter values"""
    x = [1] * C.NUM
    x[C.kf1] = 0.1
    x[C.kr1] = 0.1
    x[C.kf2] = 0.1
    x[C.kr2] = 0.1
    x[C.kf3] = 0.1
    x[C.n_COND_V1] = 2
    x[C.n_COND_V3] = 2
    x[C.K_COND_V1] = 5
    x[C.K_COND_V3] = 5
    x[C.kf4] = 0.1
    x[C.kf5] = 0.1
    x[C.kr5] = 0.00
    x[C.kf6] = 0.1
    x[C.kf7] = 0.1
    x[C.kf8] = 0.1
    x[C.kf10] = 0.1
    x[C.kr10] = 0.1
    x[C.kf11] = x[C.kf2]
    x[C.kr11] = x[C.kr2]
    x[C.kf12] = 0.1
    x[C.kf13] = x[C.kf4]
    x[C.kf14] = x[C.kf5]
    x[C.kr14] = x[C.kr5]
    x[C.kf15] = 0.1
    x[C.kf16] = x[C.kf7]
    x[C.kf19] = 0.1
    x[C.kr19] = 0.1
    x[C.k20_V1] = 0.1
    x[C.k20_V3] = 0.1
    x[C.kf21] = 0.1
    x[C.kf22] = 0.1
    x[C.kr22] = 0.00
    x[C.k23_V1] = 0.1
    x[C.k23_V3] = 0.1
    x[C.kf24] = 0.1
    x[C.kf25] = 0.1
    x[C.kf27] = 0.1
    x[C.kr27] = 0.00
    x[C.V29] = 0.1
    x[C.K29] = 5
    x[C.V30] = 0.1
    x[C.K30] = 5
    x[C.V32] = 0.1
    x[C.K32] = 5
    x[C.V34] = 0.1
    x[C.K34] = 5
    x[C.V35] = 0.1
    x[C.K35] = 5
    x[C.V36] = 0.1
    x[C.K36] = 5
    x[C.V37] = 0.1
    x[C.K37] = 5
    x[C.V38] = 0.1
    x[C.K38] = 5
    x[C.V39] = 0.1
    x[C.K39] = 5
    x[C.V40] = 0.1
    x[C.K40] = 5
    x[C.V42] = 0.1
    x[C.K42] = 5
    x[C.V43] = 0.1
    x[C.K43] = 5
    x[C.V44] = 0.1
    x[C.K44] = 5
    x[C.V45] = 0.1
    x[C.K45] = 5
    x[C.kf47] = 0.1
    x[C.kf48] = x[C.kf47]
    x[C.kf49] = 0.1
    x[C.kf52] = 0.00
    x[C.kr52] = 0.00
    x[C.kf53] = 0.00
    x[C.kr53] = 0.00
    x[C.kf54] = 0.00
    x[C.kr54] = 0.00
    x[C.kf55] = 0
    x[C.kr55] = 0

    return x


def initial_values():
    """Values of the initial condition"""
    y0 = [0] * V.NUM
    y0[V.GF1] = 1
    y0[V.ErbB1] = 10.0
    y0[V.PI3K] = 10.0
    y0[V.Shc] = 10.0
    y0[V.GS] = 10.0
    y0[V.GF2] = 1
    y0[V.ErbB2_3] = 10.0
    y0[V.ALK] = 10.0
    y0[V.Ras_GDP] = 10.0
    y0[V.Raf] = 10.0
    y0[V.MEK] = 10.0
    y0[V.ERK] = 10.0
    y0[V.PI] = 10.0
    y0[V.AKT] = 10.0
    y0[V.HRG] = 1
    y0[V.V3_ErbB] = 10

    return y0
