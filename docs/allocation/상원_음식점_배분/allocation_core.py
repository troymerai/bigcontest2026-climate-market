import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
K = None
shape_lookup = {}

def norm(v):
    v = np.maximum(np.asarray(v, float), 0)
    return v / v.sum() if v.sum() > 0 else np.ones(len(v)) / len(v)

def train(bs, end):
    data = []
    den = 0
    for b in bs:
        y = b['y'][b['dates'].day <= end].sum(0)
        total = y.sum()
        data.append((b['C'], y / max(total, 1), total))
        den += total

    def objective(theta):
        co = np.exp(theta)
        value = 0.0
        gradient = np.zeros(K)
        for C, y, total in data:
            w = C * co
            raw = w.sum(1) + 1e-08
            prob = raw / raw.sum()
            r = prob - y
            mag = np.sqrt(r * r + 1e-08)
            value += total / max(den, 1) * mag.sum()
            jac = (w - prob[:, None] * w.sum(0)) / raw.sum()
            gradient += total / max(den, 1) * (r / mag) @ jac
        return (value + 0.001 * np.mean(theta ** 2), gradient + 0.002 * theta / K)
    result = minimize(objective, np.zeros(K), jac=True, method='L-BFGS-B', bounds=[(-5, 5)] * K, options={'maxiter': 400, 'ftol': 1e-10})
    assert result.success, result.message
    return np.exp(result.x)

def pack(entries, validation):
    ss = []
    obs = []
    ys = []
    gids = []
    totals = []
    labels = []
    stat_offset = 0
    gid_offset = 0
    lr = []
    for b, co in entries:
        n = len(b['dongs'])
        base = b['C'] @ co + 1e-08
        F = np.maximum(b['st'].flow_value.to_numpy(float), 0)
        H = b['H']
        area = np.maximum(b['st'].area_m2.to_numpy(float), 1)
        count = b['C'].sum(1)
        profiles = np.column_stack([F, H.mean(1), H[:, 9:21].mean(1), H[:, 11:15].mean(1), H[:, 17:22].mean(1), H[:, 8:19].mean(1), H.max(1), np.quantile(H, 0.75, axis=1), b['age20_39'], b['age20_59']])
        night = H[:, :6].mean(1)
        meta = {'city': b['city'], 'month': b['month'], 'start': stat_offset, 'end': stat_offset + n, 'base': base, 'count': count, 'area': area, 'profiles': profiles, 'night': night, 'dongs': list(map(str, b['dongs']))}
        ss.append(meta)
        take = (b['dates'].day >= 15) & (b['dates'].day <= 21) if validation else b['dates'].day >= 22
        yy = b['y'][take]
        ts = yy.sum(1)
        nd = len(ts)
        obs.extend(np.tile(np.arange(stat_offset, stat_offset + n), nd))
        ys.extend(yy.ravel())
        lr.extend(np.log(np.maximum(b['ratio'][take], 1e-10)).ravel())
        gids.extend(np.repeat(np.arange(gid_offset, gid_offset + nd), n))
        totals.extend(ts)
        for ti, date in enumerate(b['dates'][take]):
            labels.extend(((b['city'], str(date.date()), str(dc)) for dc in b['dongs']))
        stat_offset += n
        gid_offset += nd
    return {'static': ss, 'obs': np.array(obs, int), 'y': np.array(ys, float), 'lr': np.array(lr, float), 'groups': np.array(gids, int), 'total': np.array(totals, float), 'labels': labels, 'den': sum(totals)}

def shares(data, param, noise=0):
    profile = int(param[0])
    bg, power, sat, rankmix, areaexp, storeexp, beta, gamma, clip, floor = param[1:]
    scores = []
    for s in data['static']:
        base = s['base']
        v = s['profiles'][:, profile].copy()
        if profile < 8:
            v = np.maximum(v - bg * s['night'], 0)
        elif bg > 0:
            v = v / (1 + bg)
        if noise:
            v = v * np.exp(noise * np.sin(np.arange(len(v)) * 1.618 + int(s['month'][-2:])))
        v = v / np.maximum(s['area'], 1) ** areaexp / np.maximum(s['count'], 1) ** storeexp
        scale = np.median(v[v > 0]) if (v > 0).any() else 1.0
        v = v / max(scale, 1e-10)
        if sat > 0.0001:
            v = np.log1p(sat * v) / sat
        v = np.maximum(v, 1e-10) ** power
        ranked = rankdata(v, method='average') / len(v)
        v = (1 - rankmix) * norm(v) + rankmix * norm(ranked)
        v = (1 - floor) * v + floor / len(v)
        bp = norm(base)
        logscore = np.log(np.maximum(bp, 1e-12)) + beta * np.clip(np.log(np.maximum(v, 1e-12) / np.maximum(bp, 1e-12)), -6, 6)
        scores.extend(logscore)
    logits = np.array(scores)[data['obs']] + gamma * np.clip(data['lr'], -clip, clip)
    raw = np.exp(np.clip(logits, -40, 40))
    den = np.bincount(data['groups'], weights=raw, minlength=len(data['total']))
    return raw / den[data['groups']]

def shape_prediction(d, z):
    profile, shape, power, beta, eta, gamma, areaexp = z
    logits = []
    for s in d['static']:
        v = s['profiles'][:, int(profile)] / s['area'] ** areaexp
        v = np.maximum(v, 1e-10) ** power
        vp = norm(v)
        bp = norm(s['base'])
        r = shape_lookup[s['city'], s['month']][:, int(shape)]
        r = r / max(np.median(r[r > 0]) if (r > 0).any() else 1, 1e-10)
        logits.extend(np.log(np.maximum(bp, 1e-12)) + beta * np.clip(np.log(np.maximum(vp, 1e-12) / np.maximum(bp, 1e-12)), -6, 6) + eta * np.clip(np.log(np.maximum(r, 1e-10)), -2, 2))
    raw = np.exp(np.clip(np.array(logits)[d['obs']] + gamma * np.clip(d['lr'], -3, 3), -40, 40))
    den = np.bincount(d['groups'], weights=raw)
    return raw / den[d['groups']] * d['total'][d['groups']]

