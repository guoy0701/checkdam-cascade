#!/usr/bin/env python3
"""checkdam-cascade：淤地坝坝系汛前体检与串联溃坝预警阈值（只用标准库）。

依据 GB 51018-2014《水土保持工程设计规范》：
  表 5.2.1  淤地坝等别与建筑物级别（按总库容）
  表 5.2.4  淤地坝建筑物设计标准（设计/校核洪水重现期）
  附录 A.2.3 设计洪水总量 Wp = α·Hp·F，Hp = Kp·H24（Kp 由皮尔逊Ⅲ型曲线求）
  7.1.5     放水建筑物应满足 7 天抽完库内滞留洪水
串联溃决按“漫顶即溃、从上游到下游逐坝计算”的简化思路（见 README 参考文献）。

子命令：
  template  生成坝系表模板
  check     汛前体检：每座坝的剩余库容、能扛的临界 24h 雨量、等效重现期、是否满足校核标准、连锁溃坝链
  forecast  给定预报 24h 雨量（全流域一个数或逐坝），列出会漫顶的坝和连锁链
  kp        查皮尔逊Ⅲ型模比系数 Kp
"""
import argparse
import csv
import json
import math
import os
import sys

__version__ = '0.1.0'

# ---------------------------------------------------------------- 标准表
# GB 51018-2014 表 5.2.1：总库容（万 m³）→ 规模、等别、主要建筑物级别
GRADES = [
    (100, 500, '大(1)型', 'Ⅰ', 1),
    (50, 100, '大(2)型', 'Ⅰ', 2),
    (10, 50, '中型', 'Ⅱ', 3),
    (0, 10, '小型', 'Ⅲ', 4),
]
# GB 51018-2014 表 5.2.4：建筑物级别 → (设计重现期下限, 上限, 校核下限, 上限)
FLOOD_STD = {1: (30, 50, 300, 500), 2: (20, 30, 200, 300), 3: (20, 30, 50, 200), 4: (10, 20, 30, 50)}

COLS = ['坝号', '坝名', '下游坝号', '坝控面积km2', '总库容万m3', '已淤积库容万m3', '蓄水量万m3',
        '拦泥库容万m3', '有溢洪道', '溢洪道最大泄量m3s', '放水能力m3s', '下游有人',
        '径流系数', 'H24均值mm', 'Cv', 'CsCv', '提高一级', '坝高m']
YES = {'是', 'y', 'yes', 'true', '1', '有', '√'}


def grade_of(total, raise_one=False):
    """按总库容定规模和级别；raise_one 对应 5.2.2“失事后损失巨大……经过论证，可提高一级”（只对 2、3 级）。"""
    if total > 500:  # 第5.2.6条：总库容大于500万m³或坝高大于30m的，按水利工程土石坝等规范设计
        return None
    for lo, hi, name, rank, lvl in GRADES:
        if total >= lo:
            if raise_one and lvl in (2, 3):
                lvl -= 1
            return {'规模': name, '等别': rank, '级别': lvl}
    return None


# ---------------------------------------------------------------- 皮尔逊Ⅲ型
def _gser(a, x):
    s = term = 1.0 / a
    ap = a
    for _ in range(1000):
        ap += 1
        term *= x / ap
        s += term
        if abs(term) < abs(s) * 1e-15:
            break
    return s * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gcf(a, x):
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gamma_q(a, x):
    """正则化上不完全伽马函数 Q(a, x) = P(X > x)。"""
    if x <= 0:
        return 1.0
    if x < a + 1:
        return 1.0 - _gser(a, x)
    return _gcf(a, x)


def phi_p(cs, p):
    """皮尔逊Ⅲ型离均系数 Φp（p 为超过概率，0～1）。"""
    if not 0 < p < 1:
        raise ValueError('频率 p 要在 0～1 之间')
    if abs(cs) < 1e-6:
        return _norm_ppf(1 - p)
    if cs < 0:
        return -phi_p(-cs, 1 - p)
    a = 4.0 / (cs * cs)
    lo, hi = 0.0, max(10.0, a * 20 + 200)
    for _ in range(200):
        mid = (lo + hi) / 2
        if gamma_q(a, mid) > p:
            lo = mid
        else:
            hi = mid
    g = (lo + hi) / 2
    return (g - a) / math.sqrt(a)


def _norm_ppf(q):
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 0.5 * math.erfc(-mid / math.sqrt(2)) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def kp(cv, cs, period):
    """重现期 period 年对应的模比系数 Kp = 1 + Cv·Φp（下限截到 0）。"""
    return max(0.0, 1 + cv * phi_p(cs, 1.0 / period))


def period_of(h, h24, cv, cs):
    """24h 点雨量 h（mm）相当于几年一遇（反算）。超出 1～10000 年范围时返回边界并标记。"""
    if h <= 0:
        return 1.0, '<'
    lo, hi = math.log(1.0001), math.log(10000.0)
    if kp(cv, cs, math.exp(lo)) * h24 >= h:
        return 1.0, '<'
    if kp(cv, cs, math.exp(hi)) * h24 <= h:
        return 10000.0, '>'
    for _ in range(80):
        mid = (lo + hi) / 2
        if kp(cv, cs, math.exp(mid)) * h24 < h:
            lo = mid
        else:
            hi = mid
    return math.exp((lo + hi) / 2), ''


# ---------------------------------------------------------------- 读表
def _f(v, default=None):
    v = (v or '').strip()
    if v == '':
        return default
    return float(v)


class Dam:
    def __init__(self, row, opts):
        self.id = row['坝号'].strip()
        self.name = (row.get('坝名') or '').strip() or self.id
        self.down = (row.get('下游坝号') or '').strip() or None
        self.area = _f(row.get('坝控面积km2'))
        self.total = _f(row.get('总库容万m3'))
        if self.area is None or self.total is None:
            raise ValueError('坝 %s 缺坝控面积或总库容' % self.id)
        self.silted = _f(row.get('已淤积库容万m3'), 0.0)
        self.stored = _f(row.get('蓄水量万m3'), 0.0)
        self.silt_cap = _f(row.get('拦泥库容万m3'))
        self.spillway = (row.get('有溢洪道') or '').strip().lower() in YES
        self.spill_q = _f(row.get('溢洪道最大泄量m3s'))
        self.outlet_q = _f(row.get('放水能力m3s'))
        self.people = (row.get('下游有人') or '').strip().lower() in YES
        self.alpha = _f(row.get('径流系数'), opts.alpha)
        self.h24 = _f(row.get('H24均值mm'), opts.h24)
        self.cv = _f(row.get('Cv'), opts.cv)
        self.cscv = _f(row.get('CsCv'), opts.cscv)
        self.raise_one = (row.get('提高一级') or '').strip().lower() in YES
        self.height = _f(row.get('坝高m'))
        if self.cscv is not None and self.cscv < 0:
            raise ValueError('坝 %s 的 Cs/Cv 不能为负（暴雨系列是正偏）' % self.id)
        self.grade = grade_of(self.total, self.raise_one)
        self.remain = self.total - self.silted - self.stored
        self.ups = []
        self.local_area = None

    @property
    def cs(self):
        return self.cv * self.cscv


def load_dams(path, opts):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get('坝号') or '').strip() and not r['坝号'].startswith('#')]
    dams = {}
    for r in rows:
        d = Dam(r, opts)
        if d.id in dams:
            raise ValueError('坝号重复：%s' % d.id)
        dams[d.id] = d
    for d in dams.values():
        if d.down:
            if d.down not in dams:
                raise ValueError('坝 %s 的下游坝号 %s 不在表里' % (d.id, d.down))
            dams[d.down].ups.append(d.id)
    order = topo(dams)
    for did in order:
        d = dams[did]
        up_area = sum(dams[u].area for u in d.ups)
        d.local_area = d.area - up_area
        if d.local_area < -1e-9:
            raise ValueError('坝 %s 坝控面积 %.3f 小于上游各坝坝控面积之和 %.3f' % (d.id, d.area, up_area))
        d.local_area = max(0.0, d.local_area)
    return dams, order


def topo(dams):
    """从上游到下游排序；发现环就报错。"""
    indeg = {k: len(v.ups) for k, v in dams.items()}
    ready = sorted(k for k, n in indeg.items() if n == 0)
    out = []
    while ready:
        k = ready.pop(0)
        out.append(k)
        dn = dams[k].down
        if dn:
            indeg[dn] -= 1
            if indeg[dn] == 0:
                ready.append(dn)
    if len(out) != len(dams):
        raise ValueError('下游坝号成环：%s' % ', '.join(sorted(set(dams) - set(out))))
    return out


# ---------------------------------------------------------------- 洪水演算
def flood_volume(alpha, h, area):
    """A.2.3：Wp（万 m³）= α·Hp（mm）·F（km²）× 0.1。"""
    return 0.1 * alpha * h * area


def spill_release(w_in, q_spill, hours):
    """有溢洪道时，用概化三角形过程线估算：入库洪峰 Qp = 2W/T，需要的滞洪库容 Vz = W(1 - q/Qp)，泄走 W - Vz。"""
    if not q_spill or w_in <= 0:
        return 0.0
    qp = 2 * w_in * 1e4 / (hours * 3600)
    if q_spill >= qp:
        return w_in
    return w_in * q_spill / qp


def route(dams, order, rain, opts):
    """rain: 坝号 → 24h 点雨量（mm）；返回每座坝的演算结果（从上游到下游）。"""
    res = {}
    for did in order:
        d = dams[did]
        h = rain[did]
        w_local = flood_volume(d.alpha, kp_rain(h, d), d.local_area) * (1 + opts.sed_ratio)
        w_up = sum(res[u]['下泄万m3'] for u in d.ups)
        broke_up = [u for u in d.ups if res[u]['状态'] not in ('拦住', '满库')]  # 上游拦住了，它上游溃下来的水也被它兜住
        w_in = w_local + w_up
        released = 0.0
        if d.spillway:
            # 堰顶以下还空着的库容先装水，装满后溢洪道才开始泄（没填拦泥库容就当堰顶以下已满）
            v0 = max(0.0, (d.silt_cap or 0.0) - d.silted - d.stored) if d.silt_cap else 0.0
            if w_in > v0:
                released = spill_release(w_in - v0, d.spill_q, opts.flood_hours)
        need = w_in - released
        r = {'入库万m3': w_in, '区间来水万m3': w_local, '上游来水万m3': w_up, '需滞蓄万m3': need,
             '剩余库容万m3': d.remain, '上游溃决链': sorted(set(sum(([u] + res[u]['上游溃决链'] for u in broke_up), [])))}
        if need <= 1e-12:
            r['状态'] = '拦住' if d.remain > 0 else '满库'
        elif d.remain <= 0:
            r['状态'] = '已无库容'
        elif need > d.remain + 1e-9:
            r['状态'] = '漫顶溃决' if opts.mode == 'breach' else '漫顶'
        else:
            r['状态'] = '拦住'
        if r['状态'] in ('漫顶溃决', '已无库容') and opts.mode == 'breach':
            out = w_in + max(0.0, d.stored)  # 溃决：库里原有蓄水 + 本次来水全部下泄
        elif r['状态'] in ('漫顶', '已无库容'):
            out = released + max(0.0, need - max(d.remain, 0.0))
        else:
            out = released
        r['下泄万m3'] = out
        r['被占比例'] = need / d.remain if d.remain > 0 else float('inf')
        res[did] = r
    return res


def kp_rain(h, d):
    return h  # 输入已是 24h 点雨量；留口子以后加面雨量折减


def critical_rain(dams, order, target, opts):
    """全流域同一个 24h 点雨量时，让 target 坝漫顶的最小雨量（mm）。"""
    def bad(h):
        res = route(dams, order, {k: h for k in dams}, opts)
        return res[target]['状态'] not in ('拦住', '满库')
    if bad(0.0):
        return 0.0
    hi = 50.0
    while not bad(hi):
        hi *= 2
        if hi > 5000:
            return float('inf')
    lo = hi / 2 if hi > 50 else 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bad(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ---------------------------------------------------------------- check
def _fmt_t(t_eq, flag):
    if flag == '>':
        return '>10000'
    if t_eq < 2:
        return '<2'
    return '%.0f' % t_eq if t_eq >= 10 else '%.1f' % t_eq


def _uniform(dams, h):
    return {k: h for k in dams}


def do_check(args):
    dams, order = load_dams(args.dams, args)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    issues = []
    chain_rows = []
    for did in order:
        d = dams[did]
        g = d.grade
        hc = critical_rain(dams, order, did, args)
        if hc == float('inf'):
            t_eq, flag = 10000.0, '>'
        else:
            t_eq, flag = period_of(hc, d.h24, d.cv, d.cs)
        std = FLOOD_STD.get(g['级别']) if g else None
        row = {'坝号': d.id, '坝名': d.name, '下游坝号': d.down or '', '规模': g['规模'] if g else '超出淤地坝范围',
               '级别': g['级别'] if g else '', '总库容万m3': d.total, '已淤积万m3': d.silted, '蓄水万m3': d.stored,
               '剩余库容万m3': round(d.remain, 3), '区间面积km2': round(d.local_area, 3),
               '临界24h雨量mm': '' if hc == float('inf') else round(hc, 1),
               '相当于几年一遇': _fmt_t(t_eq, flag)}
        notes = []
        if not g:
            notes.append('总库容大于500万m³，GB 51018 第5.2.6条要求按水利工程土石坝、浆砌石坝等规范设计，本工具结果仅供参考')
        if d.height and d.height > 30:
            notes.append('坝高大于30m，GB 51018 第5.2.6条要求按水利工程土石坝、浆砌石坝等规范设计，本工具结果仅供参考')
        if std:
            row['设计重现期'] = '%d～%d' % std[:2]
            row['校核重现期'] = '%d～%d' % std[2:]
            if t_eq < std[2] and flag != '>':
                notes.append('能扛的雨只相当于 %s 年一遇，低于表5.2.4 校核标准下限 %d 年' % (_fmt_t(t_eq, flag), std[2]))
            if t_eq < std[0] and flag != '>':
                notes.append('连设计标准下限 %d 年一遇都不到' % std[0])
            # 全流域统一按本坝设计/校核标准下限下雨，看本坝和上游链
            for name, idx in (('设计', 0), ('校核', 2)):
                h = kp(d.cv, d.cs, std[idx]) * d.h24
                r = route(dams, order, _uniform(dams, h), args)[did]
                if r['状态'] not in ('拦住', '满库'):
                    chain_rows.append({'坝号': did, '情景': '%s下限 %d 年一遇' % (name, std[idx]), '24h雨量mm': round(h, 1),
                                       '状态': r['状态'], '入库万m3': round(r['入库万m3'], 2),
                                       '剩余库容万m3': round(r['剩余库容万m3'], 2), '上游链': '、'.join(r['上游溃决链'])})
        if d.remain <= 0:
            notes.append('剩余库容≤0（已淤满或蓄满）')
        if d.stored > 0:
            notes.append('汛前仍蓄水 %.2f 万m³，请核实蓄水天数：GB 51018 条文说明7.1.5 写明严禁淤地坝长时间（超过7天）蓄水运行' % d.stored)
        if d.silt_cap and not d.spillway and d.silted / d.silt_cap >= 0.5:
            notes.append('无溢洪道、拦泥库容已淤 %.0f%%：GB 51018 条文说明7.1.1～7.1.4 写明淤积库容淤满至50%%时应配套溢洪道设施'
                         % (d.silted / d.silt_cap * 100))
        if d.silt_cap and d.silted >= d.silt_cap:
            notes.append('已达设计淤积高程（拦泥库容淤满）：SL/T 804-2020 第4.1.3条要求及时配套建设坝体泄洪设施及坝地排洪渠')
        if g and g['规模'].startswith('大') and not d.spillway:
            notes.append('大型淤地坝没有溢洪道：GB 51018 第7.1.4条规定大型淤地坝由坝体、放水建筑物、溢洪道组成，'
                         '不具备设置溢洪道条件时应对其安全进行论证')
        if d.outlet_q and std:
            h = kp(d.cv, d.cs, std[0]) * d.h24
            r = route(dams, order, _uniform(dams, h), args)[did]
            if r['状态'] not in ('拦住', '满库'):
                row['设计洪水放空天数'] = '设计洪水下即漫顶'
            else:
                days = r['需滞蓄万m3'] * 1e4 / (d.outlet_q * 86400)
                row['设计洪水放空天数'] = round(days, 1)
                if days > 7:
                    notes.append('放水能力 %.2f m³/s 抽完设计洪水滞留水量 %.2f 万m³（含上游来水）要 %.1f 天，'
                                 '超过 GB 51018 第7.1.5条的7天' % (d.outlet_q, r['需滞蓄万m3'], days))
        if d.ups:
            row['上游坝'] = '、'.join(d.ups)
        if d.people:
            row['下游有人'] = '是'
        row['问题'] = '；'.join(notes)
        rows.append(row)
        if notes:
            issues.append(d.id)
    _write_csv(os.path.join(args.out, 'check.csv'), rows)
    _write_md_check(os.path.join(args.out, 'check.md'), rows, chain_rows, dams, args)
    print('体检 %d 座坝，%d 座有问题；结果在 %s' % (len(rows), len(issues), os.path.join(args.out, 'check.md')))
    return 1 if issues and args.strict else 0


def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _md_table(rows, keys):
    out = ['| ' + ' | '.join(keys) + ' |', '|' + '---|' * len(keys)]
    for r in rows:
        out.append('| ' + ' | '.join(str(r.get(k, '')).replace('|', '/') for k in keys) + ' |')
    return '\n'.join(out)


def _params_line(args):
    return ('参数：全局 H24 均值 %.1f mm、Cv %.2f、Cs/Cv %.1f、径流系数 %.2f、泥沙体积比 %.2f、溢洪道洪水历时 %.1f h、'
            '漫顶处理 %s（表里填了的逐坝值优先）' % (args.h24, args.cv, args.cscv, args.alpha, args.sed_ratio,
                                          args.flood_hours, '漫顶即溃' if args.mode == 'breach' else '只溢不溃'))


def _write_md_check(path, rows, chain_rows, dams, args):
    L = ['# 淤地坝坝系汛前体检', '', _params_line(args), '',
         '“临界24h雨量”= 全流域同时下同一个 24 小时点雨量时，这座坝刚好装不下（含上游坝漫顶溃决的来水）的雨量。'
         '“相当于几年一遇”按本坝 H24 均值、Cv、Cs 用皮尔逊Ⅲ型曲线反算。', '',
         '## 逐坝结果', '',
         _md_table(rows, ['坝号', '坝名', '规模', '级别', '剩余库容万m3', '临界24h雨量mm', '相当于几年一遇',
                          '校核重现期', '上游坝', '下游有人', '问题']), '']
    L += ['## 按本坝标准下限下雨时会漫顶的坝', '',
          '每座坝单独算一次：全流域统一下本坝设计（或校核）标准下限对应的 24h 雨量，看本坝会不会漫顶、上游哪些坝先'
          + ('溃了冲下来' if args.mode == 'breach' else '漫出来') + '。', '']
    if chain_rows:
        L.append(_md_table(chain_rows, ['坝号', '情景', '24h雨量mm', '状态', '入库万m3', '剩余库容万m3', '上游链']))
    else:
        L.append('每座坝在自己的设计、校核标准下限雨量下都不漫顶。')
    L += ['', '## 建议的预警分级（本工具的建议，不是标准条文）', '',
          '预报 24h 雨量达到临界雨量的 50% 关注、70% 警戒、90% 危险，达到 100% 就是漫顶。黄委专家复盘 2022 年 29 座出险淤地坝时说过，'
          '因为预报雨量偏小，这些坝没有一座触发预警；所以危险线留一成余量，预报打七折就到临界的坝也应提前叫应。', '']
    warn = [{'坝号': r['坝号'], '关注mm': _mul(r['临界24h雨量mm'], 0.5), '警戒mm': _mul(r['临界24h雨量mm'], 0.7),
             '危险mm': _mul(r['临界24h雨量mm'], 0.9), '漫顶mm': r['临界24h雨量mm']} for r in rows]
    L.append(_md_table(warn, ['坝号', '关注mm', '警戒mm', '危险mm', '漫顶mm']))
    L += ['', '> 简化计算：洪量用 GB 51018 附录 A.2.3 Wp=α·Hp·F（式中 0.1 是 mm·km²→万m³ 的单位换算），未做面雨量折减和产流损失细算；漫顶即溃是土坝的保守假定；'
          '有溢洪道的坝用概化三角形过程线估泄量。结果用来排查哪几座坝先看、预警阈值先设多少，不能代替安全鉴定和调洪演算。', '']
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L))


def _mul(v, k):
    return '' if v == '' else round(v * k, 1)


# ---------------------------------------------------------------- forecast
def do_forecast(args):
    dams, order = load_dams(args.dams, args)
    rain = {k: args.rain24 for k in dams} if args.rain24 is not None else {}
    if args.rain_csv:
        with open(args.rain_csv, encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                k = (r.get('坝号') or '').strip()
                if k in dams:
                    rain[k] = float(r['雨量mm'])
    miss = [k for k in dams if k not in rain]
    if miss:
        raise ValueError('这些坝没有预报雨量：%s（用 --rain24 给全流域默认值）' % '、'.join(miss))
    res = route(dams, order, rain, args)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for did in order:
        d, r = dams[did], res[did]
        hc = critical_rain(dams, order, did, args)
        ratio = rain[did] / hc if hc not in (0.0, float('inf')) else (0.0 if hc == float('inf') else float('inf'))
        if r['状态'] not in ('拦住', '满库'):
            level = '漫顶'
        else:
            level = '危险' if ratio >= 0.9 else '警戒' if ratio >= 0.7 else '关注' if ratio >= 0.5 else ''
        rows.append({'坝号': did, '坝名': d.name, '预报24h雨量mm': rain[did], '入库万m3': round(r['入库万m3'], 2),
                     '剩余库容万m3': round(d.remain, 2), '库容被占': '%.0f%%' % (r['被占比例'] * 100) if d.remain > 0 else '—',
                     '雨量/临界': '' if ratio == float('inf') else '%.0f%%' % (ratio * 100),
                     '状态': r['状态'], '级别': level, '上游链': '、'.join(r['上游溃决链']),
                     '下游有人': '是' if d.people else '', '临界24h雨量mm': '' if hc == float('inf') else round(hc, 1)})
    _write_csv(os.path.join(args.out, 'forecast.csv'), rows)
    L = ['# 淤地坝坝系预报雨量推演', '', _params_line(args), '',
         '级别按“预报雨量 / 临界雨量”分：50% 关注、70% 警戒、90% 危险。临界雨量按全流域统一下雨算，逐坝给雨量时只作近似参考。', '',
         _md_table(rows, ['坝号', '坝名', '预报24h雨量mm', '临界24h雨量mm', '雨量/临界', '级别', '状态', '入库万m3',
                          '剩余库容万m3', '库容被占', '上游链', '下游有人']), '']
    hit = [r for r in rows if r['状态'] not in ('拦住', '满库')]
    if hit:
        L.append('会漫顶 %d 座：%s。下游有人的优先叫应。' % (len(hit), '、'.join(r['坝号'] for r in hit)))
    with open(os.path.join(args.out, 'forecast.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(L) + '\n')
    print('预报推演：%d 座会漫顶；结果在 %s' % (len(hit), os.path.join(args.out, 'forecast.md')))
    return 1 if hit and args.strict else 0


# ---------------------------------------------------------------- 其它
def do_template(args):
    path = args.path or '坝系表.csv'
    with open(path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerow(['#示例', '某沟1号坝', '', '2.5', '30', '12', '0', '20', '否', '', '0.3', '是', '', '', '', '', ''])
    print('已生成模板 %s（以 # 开头的行会被忽略）' % path)
    return 0


def do_kp(args):
    cs = args.cv * args.cscv
    for t in args.periods:
        k = kp(args.cv, cs, t)
        line = '%g 年一遇（P=%.4g%%）：Φ=%.3f  Kp=%.3f' % (t, 100.0 / t, phi_p(cs, 1.0 / t), k)
        if args.h24:
            line += '  H24=%.1f mm' % (k * args.h24)
        print(line)
    return 0


def _common(p):
    p.add_argument('--h24', type=float, default=50.0, help='流域最大 24h 暴雨均值（mm），查当地水文手册')
    p.add_argument('--cv', type=float, default=0.5, help='24h 暴雨变差系数 Cv')
    p.add_argument('--cscv', type=float, default=3.5, help='Cs/Cv（暴雨常用 3.5）')
    p.add_argument('--alpha', type=float, default=0.5, help='洪水总量径流系数 α（当地经验值）')
    p.add_argument('--sed-ratio', type=float, default=0.0, help='洪水携带泥沙占用库容 / 洪水体积，默认 0')
    p.add_argument('--flood-hours', type=float, default=6.0, help='概化三角形洪水总历时（h），只用于有溢洪道的坝')
    p.add_argument('--mode', choices=['breach', 'spill'], default='breach', help='漫顶后：breach=漫顶即溃（默认）；spill=只溢不溃')
    p.add_argument('--out', default='out')
    p.add_argument('--strict', action='store_true', help='有问题时退出码为 1（方便放进定时任务）')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='checkdam_cascade', description='淤地坝坝系汛前体检与串联溃坝预警阈值')
    ap.add_argument('--version', action='version', version=__version__)
    sub = ap.add_subparsers(dest='cmd')
    p = sub.add_parser('template', help='生成坝系表模板')
    p.add_argument('path', nargs='?')
    p = sub.add_parser('check', help='汛前体检')
    p.add_argument('dams')
    _common(p)
    p = sub.add_parser('forecast', help='预报雨量推演')
    p.add_argument('dams')
    p.add_argument('--rain24', type=float, help='全流域 24h 预报点雨量（mm）')
    p.add_argument('--rain-csv', help='逐坝预报雨量表（列：坝号,雨量mm）')
    _common(p)
    p = sub.add_parser('kp', help='查皮尔逊Ⅲ型 Kp')
    p.add_argument('--cv', type=float, required=True)
    p.add_argument('--cscv', type=float, default=3.5)
    p.add_argument('--h24', type=float)
    p.add_argument('periods', type=float, nargs='+')
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 2
    try:
        return {'template': do_template, 'check': do_check, 'forecast': do_forecast, 'kp': do_kp}[args.cmd](args)
    except ValueError as e:
        print('出错：%s' % e, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
