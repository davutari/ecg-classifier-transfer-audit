"""Common label space: PTB-XL SCP statements and PhysioNet/CinC Challenge 2021 SNOMED-CT codes.

Equivalences follow the Challenge 2021 scoring rules (CRBBB = RBBB, CLBBB = LBBB, SVPB = PAC, VPB = PVC).
A class is evaluated on a database only if it has enough positives there (see evaluate.py --min_pos).
"""

# class -> SNOMED-CT codes (the #Dx field of Challenge 2021 headers)
SNOMED = {
    "AF": {"164889003"},
    "AFL": {"164890007"},
    "IAVB": {"270492004"},
    "RBBB": {"59118001", "713427006"},  # RBBB, CRBBB
    "IRBBB": {"713426002"},
    "LBBB": {"164909002", "733534002"},  # LBBB, CLBBB
    "LAnFB": {"445118002"},
    "LQRSV": {"251146004"},
    "LQT": {"111975006"},
    "NSIVCB": {"698252002"},
    "NSR": {"426783006"},
    "PAC": {"284470004", "63593006"},  # PAC, SVPB
    "PVC": {"427172004", "17338001", "164884008"},  # PVC, VPB, ventricular ectopics (the CPSC 2018 PVC class)
    "SB": {"426177001"},
    "STach": {"427084000"},
    "SA": {"427393009"},
    "TAb": {"164934002"},
    "TInv": {"59931005"},
    "PR": {"10370003"},  # pacing rhythm
    "STD": {"429622005"},  # ST depression (CPSC 2018 class)
    "STE": {"164931005"},  # ST elevation (CPSC 2018 class)
}

# class -> PTB-XL SCP statements
SCP = {
    "AF": {"AFIB"},
    "AFL": {"AFLT"},
    "IAVB": {"1AVB"},
    "RBBB": {"CRBBB"},
    "IRBBB": {"IRBBB"},
    "LBBB": {"CLBBB"},
    "LAnFB": {"LAFB"},
    "LQRSV": {"LVOLT"},
    "LQT": {"LNGQT"},
    "NSIVCB": {"IVCD"},
    "NSR": {"SR"},
    "PAC": {"PAC"},
    "PVC": {"PVC"},
    "SB": {"SBRAD"},
    "STach": {"STACH"},
    "SA": {"SARRH"},
    "TAb": {"NT_"},
    "TInv": {"INVT"},
    "PR": {"PACE"},
    "STD": {"STD_"},
    "STE": {"STE_"},
}

CLASSES = list(SNOMED)
assert set(SNOMED) == set(SCP)

# the nine CPSC 2018 classes (for literature comparison)
CPSC9 = ["NSR", "AF", "IAVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE"]

STANDARD_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def snomed_to_vector(codes):
    codes = {c.strip() for c in codes}
    return [int(bool(SNOMED[c] & codes)) for c in CLASSES]


def scp_to_vector(scp_codes):
    codes = set(scp_codes)
    return [int(bool(SCP[c] & codes)) for c in CLASSES]


# SPH (Liu et al 2022): AHA statement codes -> classes, frozen in notes/confirmation_sph_mapping_2026-12-19.md
# before the labels were read. Entries are (primary code, required modifier or None).
SPH = {
    "AF": {("50", None)}, "AFL": {("51", None)}, "IAVB": {("82", None)}, "RBBB": {("106", None)},
    "IRBBB": {("105", None)}, "LBBB": {("104", None)}, "LAnFB": {("101", None)}, "LQRSV": {("125", None)},
    "LQT": {("148", None)}, "PAC": {("30", None), ("31", None)}, "PVC": {("60", None)}, "SB": {("22", None)},
    "STach": {("21", None)}, "SA": {("23", None)}, "TAb": {("147", None)}, "TInv": {("147", "367")},
    "STD": {("145", "362")}, "STE": {("145", "363")},
}
SPH_NOT_NSR = {"21", "22", "50", "51", "54", "108"}  # derived NSR: none of these primary codes
SPH_NOT_EVALUABLE = ["NSIVCB", "PR"]


def sph_statements(aha):
    """'22;23' or '30+308;60' -> list of (primary, set of modifiers)."""
    out = []
    for s in filter(None, (t.strip() for t in str(aha).split(";"))):
        p = s.split("+")
        out.append((p[0], set(p[1:])))
    return out


def sph_to_vector(aha, nsr_code20):
    """Class vector of one SPH record. nsr_code20: True when code 20 is used for NSR (mapping rule, branch 1)."""
    st = sph_statements(aha)
    prim = {p for p, _ in st}
    v = []
    for c in CLASSES:
        if c == "NSR":
            v.append(int("20" in prim) if nsr_code20 else int(not (prim & SPH_NOT_NSR)))
        elif c in SPH:
            v.append(int(any(p == code and (mod is None or mod in m) for p, m in st for code, mod in SPH[c])))
        else:
            v.append(0)
    return v
