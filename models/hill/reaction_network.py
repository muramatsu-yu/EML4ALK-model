from typing import Dict, List

from .name2idx import C, V


class ReactionNetwork(object):
    """
    Reaction indices grouped according to biological processes.
    This is used for sensitivity analysis (``target``='reaction').
    """

    def __init__(self) -> None:
        super(ReactionNetwork, self).__init__()
        self.reactions: Dict[str, List[int]] = {}

    @staticmethod
    def flux(t, y, x, *, maximum=max):
        """
        Flux vector; pass an elementwise maximum for array-valued trajectories.
        """

        v = {}
        v[1] = x[C.kf1] * y[V.GF1] * y[V.ErbB1] - x[C.kr1] * y[V.GF_ErbB1]
        v[2] = x[C.kf2] * y[V.GF_ErbB1] - x[C.kr2] * y[V.pErbB1]
        v[3] = x[C.kf3] * y[V.pErbB1] * y[V.PI3K] * (1-maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) / (maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) + (x[C.K_COND_V1]+x[C.K_COND_V3])**(x[C.n_COND_V1]+x[C.n_COND_V3])))
        v[4] = x[C.kf4] * y[V.pErbB1_PI3K]
        v[5] = x[C.kf5] * y[V.pErbB1_aPI3K] - x[C.kr5] * y[V.pErbB1] * y[V.aPI3K]
        v[6] = x[C.kf6] * y[V.pErbB1] * y[V.Shc] * (1-maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) / (maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) + (x[C.K_COND_V1]+x[C.K_COND_V3])**(x[C.n_COND_V1]+x[C.n_COND_V3])))
        v[7] = x[C.kf7] * y[V.pErbB1_Shc]
        v[8] = x[C.kf8] * y[V.pErbB1_pShc] *y[V.GS]
        v[10] = x[C.kf10] * y[V.GF2] * y[V.ErbB2_3] - x[C.kr10] * y[V.GF_ErbB2_3]
        v[11] = x[C.kf11] * y[V.GF_ErbB2_3] - x[C.kr11] * y[V.pErbB2_3]
        v[12] = x[C.kf12] * y[V.pErbB2_3] * y[V.PI3K] * (1-maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) / (maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) + (x[C.K_COND_V1]+x[C.K_COND_V3])**(x[C.n_COND_V1]+x[C.n_COND_V3])))
        v[13] = x[C.kf13] * y[V.pErbB2_3_PI3K]
        v[14] = x[C.kf14] * y[V.pErbB2_3_aPI3K] - x[C.kr14] * y[V.pErbB2_3] * y[V.aPI3K]
        v[15] = x[C.kf15] * y[V.pErbB2_3] * y[V.Shc] * (1-maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) / (maximum((y[V.pALK_PI3K]+y[V.pALK_aPI3K]+y[V.pALK_Shc]+y[V.pALK_pShc]),0)**(x[C.n_COND_V1]+x[C.n_COND_V3]) + (x[C.K_COND_V1]+x[C.K_COND_V3])**(x[C.n_COND_V1]+x[C.n_COND_V3])))
        v[16] = x[C.kf16] * y[V.pErbB2_3_Shc]
        v[17] = x[C.kf8] * y[V.pErbB2_3_pShc] *y[V.GS]
        v[19] = x[C.kf19] * y[V.ALK] * y[V.ALK] - x[C.kr19] * y[V.pALK]
        v[20] = (x[C.k20_V1] + x[C.k20_V3])* y[V.PI3K]* y[V.pALK]
        v[21] = x[C.kf21] * y[V.pALK_PI3K]
        v[22] = x[C.kf22] * y[V.pALK_aPI3K] - x[C.kr22] * y[V.pALK] * y[V.aPI3K]
        v[23] = (x[C.k23_V1] + x[C.k23_V3])* y[V.Shc]* y[V.pALK]
        v[24] = x[C.kf24] * y[V.pALK_Shc]
        v[25] = x[C.kf25] * y[V.pALK_pShc] *y[V.GS]
        v[27] = x[C.kf27] * y[V.pShc_GS] - x[C.kr27] * y[V.GS] * y[V.pShc]
        v[29] = x[C.V29] * y[V.pShc] / (x[C.K29] + y[V.pShc])
        v[30] = x[C.V30] * y[V.aPI3K] / (x[C.K30] + y[V.aPI3K])
        v[32] = x[C.V32] * y[V.pShc_GS] * y[V.Ras_GDP] / (x[C.K32] + y[V.Ras_GDP])
        v[34] = x[C.V34] * y[V.Ras_GTP] / (x[C.K34] + y[V.Ras_GTP])
        v[35] = x[C.V35] * y[V.Ras_GTP] * y[V.Raf] / (x[C.K35] + y[V.Raf])
        v[36] = x[C.V36] * y[V.aRaf] / (x[C.K36] + y[V.aRaf])
        v[37] = x[C.V37] * y[V.aRaf] * y[V.MEK] / (x[C.K37] + y[V.MEK])
        v[38] = x[C.V38] * y[V.pMEK] / (x[C.K38] + y[V.pMEK])
        v[39] = x[C.V39] * y[V.pMEK] * y[V.ERK] / (x[C.K39] + y[V.ERK])
        v[40] = x[C.V40] * y[V.pERK] / (x[C.K40] + y[V.pERK])
        v[42] = x[C.V42] * y[V.aPI3K] * y[V.PI] / (x[C.K42] + y[V.PI])
        v[43] = x[C.V43] * y[V.PIP3] / (x[C.K43] + y[V.PIP3])
        v[44] = x[C.V44] * y[V.PIP3] * y[V.AKT] / (x[C.K44] + y[V.AKT])
        v[45] = x[C.V45] * y[V.pAKT] / (x[C.K45] + y[V.pAKT])
        v[47] = x[C.kf47] * y[V.pErbB1]
        v[48] = x[C.kf48] * y[V.pErbB2_3]
        v[49] = x[C.kf49] * y[V.pALK]
        v[52] = x[C.kf52] * y[V.pErbB1_pShc] - x[C.kr52] * y[V.pErbB1] * y[V.pShc]
        v[53] = x[C.kf53] * y[V.pErbB2_3_pShc] - x[C.kr53] * y[V.pErbB2_3] * y[V.pShc]
        v[54] = x[C.kf54] * y[V.pALK_pShc] - x[C.kr54] * y[V.pALK] * y[V.pShc]
        v[55] = x[C.kf55] * y[V.HRG] * y[V.V3_ErbB] - x[C.kr55] * y[V.GF_ErbB2_3]

        return v
