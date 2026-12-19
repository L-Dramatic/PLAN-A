"""主计算之外的交叉检查。循环取补集、显式半组和 190 对删除身份差。"""
from itertools import combinations
import numpy as np

from metrics013 import check, close


def loop_score(g, m):
    n = g.shape[1]
    acc = np.zeros((4, g.shape[-1]))
    for count, i in enumerate(combinations(range(n), m), 1):
        j = [r for r in range(n) if r not in i]
        pred = np.sign(g[:, i].mean(1))
        val = g[:, j].mean(1)
        acc[:2] += pred*(val[0]+val[1])/4
        acc[2:] += (pred[1]-pred[0])*val/2
    acc /= count
    c, f, single_c, single_f = acc.mean(1)
    return np.array([c, f, f-c, single_c, single_f]), acc[1]-acc[0]


def cross_score(g, row, bt):
    ref, target = loop_score(g, row["m"])
    values = np.array([row[k] for k in ("U_C", "U_F", "B", "B_score_C", "B_score_F")])
    close(ref, values)
    close(target, bt)
    return float(max(abs(ref-values).max(), abs(bt-target).max()))


def cross_splits(y, a, b, d, rows):
    # 分别计算两种相关，按半组即时累积共同有效掩码。
    values = []
    for i in combinations(range(12), 6):
        if 0 not in i:
            continue
        sides = []
        for j in (i, [r for r in range(12) if r not in i]):
            z = y[:, j].mean(1)
            z -= z.mean(1, keepdims=True)
            norm = np.sqrt((z*z).sum(1))
            rho = np.einsum("mkt,lkt->mlt", np.stack([a, b]), z)/np.where(norm > 1e-12, norm, np.nan)
            sides.append([rho[0]-rho[1], d[:, j].mean(1)])
        values.append(sides)
    data = np.array(values)
    valid = np.isfinite(data).all((0, 1, 2, 3))
    for row, halves in zip(rows, data[..., valid].mean(-1).transpose(2, 3, 0, 1)):
        check(row["targets"] == valid.sum(), "独立分半列")
        m = halves.mean(2)
        h = np.diff(halves, axis=2)[..., 0]/2
        for l, side in enumerate("CF"):
            close(row[side+"_half_mse"], 2*np.mean(h[l]**2))
            shared = m.mean(0)
            check(row[side+"_common"] == int(((shared+h[l])*(shared-h[l]) < 0).sum()), "共同中点")
            for k, other in enumerate("CF"):
                opposite = int(((m[l]+h[k])*(m[l]-h[k]) < 0).sum())
                check(row["N_"+side+other] == opposite, "反序矩阵")


def cross_swaps(u, v, labels, parts):
    # 不枚举交换。独立等概率的二元交换对投影的增量为 q，
    # 其方差期望等于平均投影的方差加上每项增量方差的 1/4。
    i, j = np.tril_indices(20, -1)
    dif = (u[:, :, i]-u[:, :, j]).var(1, ddof=1)
    obs = -(v[i]*v[j]*dif).sum(1)
    ref = (v*v).sum(0)*dif.mean(1)/2
    proj = (u*v).sum(2)
    extra = np.zeros_like(obs)
    for k in range(10):
        left, right = np.where(labels == k)[0]
        q = (u[:, :, left]-u[:, :, right])*(v[right]-v[left])
        proj += q/2
        extra += q.var(1, ddof=1)/4
    alt = np.stack([obs, ref, proj.var(1, ddof=1)+extra])
    close(alt, parts)
    return float(np.max(abs(alt-parts)))
