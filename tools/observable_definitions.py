"""The 38 natural-scale observables used by the emulator."""

import numpy as np


SECTION_THICKNESS_UM = 4.0

# All other outputs are positive and use a log channel during training.
LOGIT_OUTPUTS = (1, 4, 5, 6, 7, 12, 13, 17, 20, 22,
                 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 37)
ASINH_OUTPUTS = (24,)
IDENTITY_OUTPUTS = ()


def safe_fraction(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator),
                     where=denominator > 0)


def section_density(species, numerator, cell_diameter_um, fraction=1.0):
    cells_per_ml = species[numerator] / species["V_T"]
    return cells_per_ml * fraction * (SECTION_THICKNESS_UM + cell_diameter_um) * 1e-6


def il6(species):
    return species["V_T.IL6"]


def ccl2(species):
    return species["V_T.CCL2"]


def apc_maturation(species):
    return species["mDC_total_T"] / species["DC_total_T"]


def cd8_density(species):
    return section_density(species, "CD8_total_T", 7.0)


def cd8_exhausted_fraction(species):
    return safe_fraction(species["CD8_exh_total_T"], species["CD8_total_T"])


def cd8_terminal_fraction(species):
    return safe_fraction(species["V_T.CD8_exh"], species["CD8_total_T"])


def cd8_tpex_fraction(species):
    return safe_fraction(species["V_T.CD8_pex"], species["CD8_total_T"])


def cd8_treg_ratio(species):
    return species["CD8_total_T"] / species["V_T.Treg"]


def cdc1_density(species):
    return section_density(species, "cDC1_lineage_T", 13.0)


def cdc2_density(species):
    return section_density(species, "cDC2_lineage_T", 13.0)


def circulating_cd8(species):
    return species["CD8_total_C"] / species["V_C"] * 1e-6


def collagen_fraction(species):
    return species["phi_collagen"]


def icaf_fraction(species):
    return species["V_T.iCAF"] / species["CAF_total_T"]


def m1_m2_ratio(species):
    return species["V_T.Mac_M1"] / species["V_T.Mac_M2"]


def mdsc_density(species):
    return species["V_T.MDSC"] / species["V_T"]  # cells/g at 1 g/mL


def stromal_fraction(species):
    cancer_volume = species["V_T.C1"] * 2.572e-9 / 0.37
    cellularity = np.divide(cancer_volume, species["V_T"],
                            out=np.full_like(cancer_volume, np.nan),
                            where=species["V_T"] > 0)
    return 1.0 - cellularity


def tam_density(species):
    return section_density(species, "Mac_total_T", 20.0)


def th0_density(species):
    return section_density(species, "Th_total_T", 7.0, fraction=0.875)


def th_exhausted_fraction(species):
    return safe_fraction(species["V_T.Th_exh"], species["Th_total_T"])


def treg_density(species):
    return section_density(species, "V_T.Treg", 7.0)


def treg_cd4_fraction(species):
    return safe_fraction(species["V_T.Treg"], species["CD4_total_T"])


def vegf_tissue_concentration(species):
    return species["V_T.VEGF"] * 0.01  # pg/mL to pg/mg protein


def fraction_of_nucleated(species, numerator):
    return species[numerator] / species["nucleated_total_T"]


def cd4_fraction(species):
    return fraction_of_nucleated(species, "CD4_total_T")


def cd8_fraction(species):
    return fraction_of_nucleated(species, "CD8_total_T")


def cd8exh_fraction(species):
    return fraction_of_nucleated(species, "CD8_exh_total_T")


def m1_fraction(species):
    return fraction_of_nucleated(species, "V_T.Mac_M1")


def m2_fraction(species):
    return fraction_of_nucleated(species, "V_T.Mac_M2")


def treg_fraction(species):
    return fraction_of_nucleated(species, "V_T.Treg")


# target_id: (readout time in days, natural-scale observable function)
# None means the reduced table already contains the complete readout.
TARGETS = {
    "PDAC_VT_IL6_tumor_tissue_diagnosis_GhassemZadeh2017": (0.0, il6),
    "apc_maturation_ratio": (0.0, apc_maturation),
    "cd8_density_baseline_jansen2021_dog1neg": (0.0, cd8_density),
    "cd8_density_baseline_jansen2021_dog1pos": (0.0, cd8_density),
    "cd8_exhausted_fraction_shen2017": (0.0, cd8_exhausted_fraction),
    "cd8_pct_baseline_li2022": (0.0, cd8_fraction),
    "cd8_terminal_exhausted_fraction_freedpastor2021": (0.0, cd8_terminal_fraction),
    "cd8_tpex_fraction_freedpastor2021": (0.0, cd8_tpex_fraction),
    "cd8_treg_ratio_golesworthy2022": (0.0, cd8_treg_ratio),
    "cdc1_density_baseline": (0.0, cdc1_density),
    "cdc2_density_baseline": (0.0, cdc2_density),
    "pdac_peripheral_blood_total_cd8_preoperative_sierzega2016_pooled": (0.0, circulating_cd8),
    "collagen1_protein_level": (0.0, collagen_fraction),
    "icaf_fraction_of_caf": (0.0, icaf_fraction),
    "m1_m2_ratio": (0.0, m1_m2_ratio),
    "mdsc_density_baseline": (0.0, mdsc_density),
    "pdac_tumor_ccl2_mcp1_concentration_ghassemzadeh2017": (0.0, ccl2),
    "stromal_fraction": (0.0, stromal_fraction),
    "tam_density": (0.0, tam_density),
    "th0_density_baseline": (0.0, th0_density),
    "th_exhausted_fraction": (0.0, th_exhausted_fraction),
    "treg_density_baseline": (0.0, treg_density),
    "treg_fraction_cd4_pearce2023": (0.0, treg_cd4_fraction),
    "vegf_tissue_concentration": (0.0, vegf_tissue_concentration),
    "tumor_diameter_growth_cm_per_year": (90.0, None),
    "cd4_pct_nonLA_gvax_d21": (21.0, cd4_fraction),
    "cd8_pct_nonLA_gvax_d21": (21.0, cd8_fraction),
    "cd8exh_pct_nonLA_gvax_d21": (21.0, cd8exh_fraction),
    "m1tam_pct_nonLA_gvax_d21": (21.0, m1_fraction),
    "m2tam_pct_nonLA_gvax_d21": (21.0, m2_fraction),
    "treg_pct_nonLA_gvax_d21": (21.0, treg_fraction),
    "cd4_pct_nonLA_gvax_nivo_d21": (21.0, cd4_fraction),
    "cd8_pct_nonLA_gvax_nivo_d21": (21.0, cd8_fraction),
    "cd8exh_pct_nonLA_gvax_nivo_d21": (21.0, cd8exh_fraction),
    "m1_m2_ratio_gvax_nivo_d21": (21.0, m1_m2_ratio),
    "m1tam_pct_nonLA_gvax_nivo_d21": (21.0, m1_fraction),
    "m2tam_pct_nonLA_gvax_nivo_d21": (21.0, m2_fraction),
    "treg_pct_nonLA_gvax_nivo_d21": (21.0, treg_fraction),
}
