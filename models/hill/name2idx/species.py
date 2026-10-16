from dataclasses import make_dataclass
from typing import Dict, List

NAMES: List[str] = [
    "GF1",
    "ErbB1",
    "GF_ErbB1",
    "pErbB1",
    "PI3K",
    "pErbB1_PI3K",
    "pErbB1_aPI3K",
    "aPI3K",
    "Shc",
    "pErbB1_Shc",
    "pErbB1_pShc",
    "GS",
    "pShc_GS",
    "GF2",
    "ErbB2_3",
    "GF_ErbB2_3",
    "pErbB2_3",
    "pErbB2_3_PI3K",
    "pErbB2_3_aPI3K",
    "pErbB2_3_Shc",
    "pErbB2_3_pShc",
    "ALK",
    "pALK",
    "pALK_PI3K",
    "pALK_aPI3K",
    "pALK_Shc",
    "pALK_pShc",
    "pShc",
    "Ras_GDP",
    "Ras_GTP",
    "Raf",
    "aRaf",
    "MEK",
    "pMEK",
    "ERK",
    "pERK",
    "PI",
    "PIP3",
    "AKT",
    "pAKT",
    "HRG",
    "V3_ErbB",
]

NUM: int = len(NAMES)

Species = make_dataclass(
    cls_name="Species",
    fields=[(name, int) for name in NAMES],
    namespace={"NAMES": NAMES, "NUM": NUM},
    frozen=True,
)

name2idx: Dict[str, int] = {k: v for v, k in enumerate(NAMES)}

V = Species(**name2idx)

del name2idx
