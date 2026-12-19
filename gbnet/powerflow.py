"""Linear (DC) power flow with a PTDF matrix, for replaying a year of metered injections.

Branch reactances are per unit on 100 MVA: lines x_pu = x_ohm / (V^2 / 100); transformers
use the ETYS value on 100 MVA (x_pu100). Embedded HVDC links are represented as branches
with an equivalent reactance (AC emulation), x_eq = k * 0.3 ohm/km * length / (400^2/100),
with k calibrated so that the Western HVDC link's mean utilisation matches a target.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def branch_table(buses, lines, trafos, links, hvdc_k=1.0):
    rows = []
    for n, l in lines.iterrows():
        x = l.x / (l.v_nom ** 2 / 100.0)
        rows.append((n, 'line', l.bus0, l.bus1, max(x, 1e-5)))
    for n, t in trafos.iterrows():
        rows.append((n, 'transformer', t.bus0, t.bus1, max(abs(t.x_pu100), 1e-5)))
    for n, k in links.iterrows():
        x = hvdc_k * 0.3 * max(k.length, 1.0) / (400.0 ** 2 / 100.0)
        rows.append((n, 'hvdc', k.bus0, k.bus1, x))
    br = pd.DataFrame(rows, columns=['name', 'kind', 'bus0', 'bus1', 'x']).set_index('name')
    return br


def ptdf(buses, br, slack=None):
    """Dense PTDF (n_branch x n_bus); the slack column is zero (injections are assumed
    balanced, so the slack choice does not change flows)."""
    idx = pd.Series(np.arange(len(buses)), index=buses.index)
    f, t = idx[br.bus0].values, idx[br.bus1].values
    m, n = len(br), len(buses)
    A = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)],
                                                         np.r_[f, t])), shape=(m, n))
    bvec = 1.0 / br.x.values
    B = (A.T @ sp.diags(bvec) @ A).tocsc()
    s = 0 if slack is None else idx[slack]
    keep = np.r_[0:s, s + 1:n]
    Bred = B[keep][:, keep]
    lu = spla.splu(Bred.tocsc())
    X = np.zeros((n, n))
    X[np.ix_(keep, keep)] = lu.solve(np.eye(n - 1))
    return (sp.diags(bvec) @ A @ X)                                    # (m, n) dense


def flows(PTDF, P_inj):
    """P_inj: (n_time, n_bus) MW, balanced per hour. Returns (n_time, n_branch) MW."""
    return P_inj @ PTDF.T
