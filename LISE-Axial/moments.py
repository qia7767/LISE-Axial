"""Axisymmetric mass moments with the conventions of postprocess.c and deform.c."""
import numpy as np

COLUMNS = 'zcm_fm zcm_n_fm zcm_p_fm rms_n_fm rms_p_fm beta Q20_fm2 Q30_fm3 Q40_fm4'


def moments(grid, rho):
    wt = grid.w*rho
    total = wt.sum(axis=0)
    zcm = total @ grid.z / total.sum()
    zn,zp = wt @ grid.z / wt.sum(axis=1)
    z = grid.z-zcm
    r2 = grid.r**2
    s = z*z+r2
    rn,rp = np.sqrt((wt @ s)/wt.sum(axis=1))
    q20 = total @ (2*z*z-r2)
    q30 = total @ (z*(2*z*z-3*r2))
    q40 = total @ (35*z**4-30*z*z*s+3*s*s)
    beta = np.sqrt(np.pi/5)*q20/(total @ s)
    return [zcm,zn,zp,rn,rp,beta,q20,q30,q40]


def form(grid, mode):
    z,r = grid.z,grid.r
    if mode == 'is0':
        return z*z+r*r
    if mode == 'is2':
        return 2*z*z-r*r
    if mode == 'is3':
        return z*(2*z*z-3*r*r)
    raise ValueError(mode)
