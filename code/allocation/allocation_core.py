import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata
K = None
shape_lookup = {}

def norm(v):
    """
    값 배열을 합 1이 되게 나눔 (음수는 0, 합이 0이면 균등)
    입력: v 값 배열 (길이 n, 단위 상관없음: 점포 점수·유동인구 등)
    출력: 배열 (길이 n, 합 1)
    알고리즘
    1. 음수를 0으로 바꿈
    2. 합이 0보다 크면 합으로 나눔, 아니면 모두 1/n
    """
    v = np.maximum(np.asarray(v, float), 0)
    return v / v.sum() if v.sum() > 0 else np.ones(len(v)) / len(v)

def train(bs, end):
    """
    블록들의 1~end일 행정동 매출 몫을 점포 점수 몫으로 맞추는 세세분류 무게를 배움
    입력: bs 블록 dict 목록 (시 × 달마다 하나: y 날 × 행정동 매출(원), dates 그 달의 날, C 행정동 × 세세분류 점포 수)
      / end 배우는 마지막 날(일, 1~end일을 씀) / 모듈 전역 K 세세분류 수
    출력: 세세분류 무게 배열 (K,), 양수 (exp(theta), theta는 −5~5)
    알고리즘
    1. 블록마다 1~end일 매출을 행정동별로 더해 실제 몫 y(합 1)와 블록 매출 합 total을 만듦
    2. 목적 함수 objective: 블록 매출 비중으로 가중한 |점포 점수 몫 − 실제 몫| 합 + 0.001 × theta² 평균
    3. L-BFGS-B로 theta(세세분류 계수 log)를 −5~5 안에서 최소화 (0에서 시작, 최대 400번), 실패하면 멈춤
    4. exp(theta)를 냄
    """
    data = []
    den = 0
    for b in bs:
        y = b['y'][b['dates'].day <= end].sum(0)
        total = y.sum()
        data.append((b['C'], y / max(total, 1), total))
        den += total

    def objective(theta):
        """
        세세분류 계수 theta에서 매출 가중 몫 오차와 그 기울기를 냄
        입력: theta 세세분류 계수 log (K,) / 바깥의 data(블록마다 C 행정동 × 세세분류 점포 수, 실제 몫 y, 매출 합 total(원))
          / den 모든 블록 매출 합(원)
        출력: (목적값 float, 기울기 배열 (K,))
        알고리즘
        1. 블록마다 w = C × exp(theta) (행정동 × 세세분류), 점포 점수 raw = w 행 합 + 1e-8, 예측 몫 prob = raw ÷ raw 합
        2. r = prob − y, 매끄러운 절댓값 sqrt(r² + 1e-8)의 합에 total ÷ den을 곱해 더함
        3. 기울기: 몫의 야코비안 (w − prob × w 열 합) ÷ raw 합에 r ÷ 절댓값을 곱하고 같은 무게로 더함
        4. 벌점 0.001 × theta² 평균과 그 기울기 0.002 × theta ÷ K를 더함
        """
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
    """
    블록과 세세분류 무게를 shares가 읽는 긴 모양(행 = 블록 × 고른 날 × 행정동)으로 묶음
    입력: entries (블록 dict, 세세분류 무게 (K,)) 쌍 목록 — 블록 = 시 × 달: C 행정동 × 세세분류 점포 수, y 날 × 행정동 매출(원), dates, dongs,
      st 행정동 표(flow_value 월평균 유동인구, area_m2 면적 m²), H 행정동 × 24시각 유동인구, age20_39·age20_59 행정동 연령 유동인구,
      ratio 날 × 행정동 요일 비 R / validation True면 15~21일, False면 22일~말일
    출력: dict — static 블록 정보 dict 목록(base 점포 점수, count 점포 수, area m², profiles 행정동 × 10, night 밤 인구, start·end 행 위치),
      obs 행정동 위치·y 매출(원)·lr log R·groups 시·날 번호는 행마다 (행 = 블록 × 날 × 행정동, 날이 바깥),
      total 시·날마다 시 매출 합(원, 시·날 수), labels (시, 날, 행정동) 목록, den 매출 총합(원)
    알고리즘
    1. 블록마다 점포 점수 base = C @ 무게 + 1e-8, 점포 수 count = C 행 합, 면적은 1 m² 아래를 1로
    2. 유동인구 종류 10개 profiles: 0 월평균(음수 0), 1 24시각 평균, 2 9~20시, 3 11~14시, 4 17~21시, 5 8~18시 평균,
      6 시각 최댓값, 7 시각 75% 분위, 8 20~39세, 9 20~59세
    3. 밤 인구 night = 0~5시 평균
    4. 고른 날의 매출을 날마다 행정동 순서로 펴서 y, log(max(R, 1e-10))를 lr, 행정동 위치를 obs, 시·날 번호를 groups로 쌓음
    5. 시·날마다 매출 합을 total에, 블록의 행정동 위치를 start·end에 적음
    """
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
    """
    점포 점수 비중 S, 유동인구 변환 V, 요일 비 R로 행정동 몫을 냄
    입력: data pack 모양 dict (static 블록 정보 목록, obs 행정동 위치, lr log 요일 비, groups 시·날 번호, total 길이 = 시·날 수;
      행 = 블록 × 날 × 행정동) / param 설정 11개 [유동인구 종류, 밤 인구 빼기 bg, 거듭제곱 power, 포화 sat, 순위 섞기 rankmix,
      면적 지수 areaexp, 점포 수 지수 storeexp, beta, gamma, log 비 자르기 clip, 균등 비중 floor] (settings.md allocation.candidates)
      / noise 흔들림 크기 (0이면 없음)
    출력: 몫 배열 (행 수,) — data의 행 순서, 시·날(groups)마다 합 1
    알고리즘
    1. 블록마다 V = profiles의 유동인구 종류 열 (행정동 수,)
    2. 종류 0~7이면 V = max(V − bg × 밤 인구, 0), 종류 8·9이면 bg > 0일 때 V ÷ (1 + bg)
    3. noise가 있으면 V × exp(noise × sin(행정동 순번 × 1.618 + 달))로 흔듦
    4. V ÷ max(면적, 1)^areaexp ÷ max(점포 수, 1)^storeexp
    5. 양수 V의 중앙값으로 나눔 (양수가 없으면 1)
    6. sat > 0.0001이면 log 포화: V = log(1 + sat × V) ÷ sat
    7. V = max(V, 1e-10)^power
    8. 순위 섞기: V = (1 − rankmix) × V 비중 + rankmix × 순위(평균 순위 ÷ n) 비중
    9. 균등 바닥: V = (1 − floor) × V + floor ÷ n
    10. S = 점포 점수 base 비중, log 점수 = log S + beta × clip(log(V ÷ S), −6, 6)
    11. 행마다 logit = 그 행정동 log 점수 + gamma × clip(lr, −clip, clip)
    12. exp(clip(logit, −40, 40))를 시·날(groups) 합으로 나눠 몫을 냄
    """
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
    """
    점포 점수 비중, 유동인구, 모양 표(shape_lookup), 요일 비로 시·날 매출을 행정동에 나눈 값을 냄
    입력: d pack 모양 dict (static, obs, lr, groups, total 시·날 매출 합(원)) / z 설정 7개 [유동인구 종류, 모양 종류, 거듭제곱 power,
      beta, eta, gamma, 면적 지수 areaexp] / 모듈 전역 shape_lookup ((시, 달) → 행정동 × 모양 종류 배열, 밖에서 채움)
    출력: 나눈 매출 배열 (행 수,), 원 — d의 행(블록 × 날 × 행정동) 순서, 시·날마다 합 = 그 시·날 매출 합
    알고리즘
    1. 블록마다 V = 유동인구 종류 열 ÷ 면적^areaexp, V = max(V, 1e-10)^power의 비중
    2. S = 점포 점수 base 비중
    3. r = shape_lookup의 모양 종류 열 ÷ 양수 r의 중앙값 (양수가 없으면 1)
    4. log 점수 = log S + beta × clip(log(V ÷ S), −6, 6) + eta × clip(log r, −2, 2)
    5. 행마다 logit = 그 행정동 log 점수 + gamma × clip(lr, −3, 3), exp(clip(logit, −40, 40))
    6. 시·날 합으로 나눠 몫을 만들고 그 시·날 매출 합(total)을 곱함
    """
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

