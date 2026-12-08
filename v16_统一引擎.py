# -*- coding: utf-8 -*-
"""
双色球纯红球三层联动引擎 V16（统一重构版）
================================================================
合并 v15-133期封盘等验证.py (正推 V14.1) 与 v15逆自身.py (V14-nizishen)，
单球权重 / 静态底座 / 梅花阵 / 选注规则 与原版 100% 保持一致，主要修复与增强：

  1. 两个文件约 70% 代码复制粘贴 -> 抽成一个核心，--mode zheng / ni / both 切换
  2. 删除写死的 2026131/132 "自动补齐" 数据（数据只认 kaijiang.txt，杜绝重复/错期）
  3. 新增数据校验：列数、红球排序、出球顺序与红球集合一致、期号重复与倒序
  4. 新增 --add 一行命令追加新一期（自动排序、校验、保留真实蓝球、保持原编码）
  5. 新增严格 walk-forward 体检：24码池每档命中 vs 超几何理论值、Lift、Z 值，
     并分段检查跨时代稳定性；逆自身 2~3 红射程同样给出理论对照
  6. 新增对话中提出的"自然年重号规则"（本年与已开期重>=4球的期数上限），可选启用
  7. 修复 Top10000 在候选不足 1 万注时 argpartition 崩溃；修复复盘排名口径不一致
  8. 如实统计正推/逆推大底的重叠（原注释"完全零重叠"并不成立）
用法：
  python v16_统一引擎.py                       # 正推+逆推，输出下一期
  python v16_统一引擎.py --mode ni             # 只跑逆自身
  python v16_统一引擎.py --backtest 1000       # 先做近1000期防穿越体检
  python v16_统一引擎.py --year-rule 1         # 启用"本年重4+ <=1期"过滤
  python v16_统一引擎.py --add "2026135,2026-11-24,1,2,3,4,5,6,9,3,1,2,6,5,4"
"""
import os
import sys
import time
import math
import argparse
import numpy as np
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
ENCODINGS = ["utf-16", "utf-8-sig", "gb18030", "utf-8"]


# =============================================================================
# 一、数据层：读取 + 校验 + 追加
# =============================================================================
def find_data_file(path=None):
    cands = [path] if path else []
    cands += [os.path.join(HERE, "kaijiang.txt"), "kaijiang.txt",
              os.path.join(HERE, "..", "kaijiang.txt")]
    for p in cands:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("未找到 kaijiang.txt，请放在本程序同一目录，或用 --data 指定路径")


def read_text(path):
    for enc in ENCODINGS:
        try:
            with open(path, "r", encoding=enc) as f:
                txt = f.read()
            if "," in txt and "\x00" not in txt:
                return txt, enc
        except Exception:
            continue
    raise RuntimeError("kaijiang.txt 无法识别编码")


def parse_row(parts, where=""):
    if len(parts) < 15:
        raise ValueError(f"{where} 列数不足15列: {parts}")
    period = int(parts[0])
    reds = [int(x) for x in parts[2:8]]
    blue = int(parts[8])
    order = [int(x) for x in parts[9:15]]
    if any(not 1 <= r <= 33 for r in reds) or len(set(reds)) != 6:
        raise ValueError(f"{where} 红球非法: {reds}")
    if reds != sorted(reds):
        raise ValueError(f"{where} 红球1~6未按从小到大排序: {reds}")
    if sorted(order) != reds:
        raise ValueError(f"{where} 出球顺序与红球不一致: {order} vs {reds}")
    return period, parts[1].strip(), reds, blue, order


def load_data(path):
    txt, enc = read_text(path)
    rows = []
    for i, line in enumerate(txt.splitlines()[1:], start=2):
        line = line.strip()
        if not line:
            continue
        rows.append(parse_row([x.strip() for x in line.split(",")], f"第{i}行"))
    ps = [r[0] for r in rows]
    if len(set(ps)) != len(ps):
        dup = sorted({p for p in ps if ps.count(p) > 1})
        raise ValueError(f"期号重复: {dup[:10]}")
    if ps != sorted(ps):
        raise ValueError("期号不是从早到晚排列")
    return {
        "periods": np.array(ps, dtype=np.int64),
        "dates": [r[1] for r in rows],
        "reds": np.array([r[2] for r in rows], dtype=np.int16),
        "orders": np.array([r[4] for r in rows], dtype=np.int16),
        "enc": enc,
    }


def add_draw(path, line):
    parts = [x.strip() for x in line.replace("，", ",").split(",")]
    # 允许红球乱序输入：自动排序
    parts[2:8] = [str(x) for x in sorted(int(v) for v in parts[2:8])]
    p, *_ = parse_row(parts, "新数据")
    txt, enc = read_text(path)
    last = int(txt.strip().splitlines()[-1].split(",")[0])
    if p <= last:
        raise ValueError(f"期号 {p} 不大于文件最后一期 {last}，未写入（防重复）")
    with open(path, "a", encoding=enc, newline="") as f:
        if not txt.endswith("\n"):
            f.write("\r\n")
        f.write(",".join(parts[:15]) + "\r\n")
    print(f"[+] 已追加第 {p} 期到 {path} (编码 {enc})")


# =============================================================================
# 二、全空间静态特征（与 V14.1 / nizishen 完全一致）
# =============================================================================
u1 = np.uint64(1)
ALL = np.array(list(combinations(range(1, 34), 6)), dtype=np.int16)
M = len(ALL)
ALL_MASK = np.bitwise_or.reduce(u1 << (ALL.astype(np.uint64) - u1), axis=1)
POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)


def popcount(x):
    x = np.asarray(x, dtype=np.uint64)
    return (POP16[(x & np.uint64(0xFFFF)).astype(np.uint32)]
            + POP16[((x >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint32)]
            + ((x >> np.uint64(32)) & u1).astype(np.uint8))


def to_mask(balls):
    m = np.uint64(0)
    for b in balls:
        m |= u1 << np.uint64(int(b) - 1)
    return m


A_PAIRS = np.stack([np.sum((ALL - 1) % 5 == g, axis=1) for g in range(5)], axis=1)
A_SUMS = ALL.sum(axis=1)
NO_CONSEC = np.all(np.diff(ALL, axis=1) > 1, axis=1)
MOD3 = np.stack([np.sum(ALL % 3 == r, axis=1) for r in range(3)], axis=1)
MOD3_OK = np.all((MOD3 >= 1) & (MOD3 <= 3), axis=1)
PRIME_CNT = np.sum(np.isin(ALL, [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]), axis=1)

ROW_DEFS = [[1, 11, 21, 6, 16, 26], [2, 12, 22, 31, 7, 17, 27], [3, 13, 23, 32, 8, 18, 28],
            [4, 14, 24, 33, 9, 19, 29], [5, 15, 25, 10, 20, 30]]
COL_DEFS = [[1, 2, 3, 4, 5], [11, 12, 13, 14, 15], [21, 22, 23, 24, 25], [31, 32, 33],
            [6, 7, 8, 9, 10], [16, 17, 18, 19, 20], [26, 27, 28, 29, 30]]
ROW_MAP = np.zeros(34, dtype=np.int8)
COL_MAP = np.zeros(34, dtype=np.int8)
for i, arr in enumerate(ROW_DEFS):
    ROW_MAP[arr] = i
for i, arr in enumerate(COL_DEFS):
    COL_MAP[arr] = i
KR = sum(np.all(ROW_MAP[ALL] != r, axis=1).astype(np.int8) for r in range(5))
KC = sum(np.all(COL_MAP[ALL] != c, axis=1).astype(np.int8) for c in range(7))
MH_PASS = ~(((KR == 0) & (KC == 4)) | (KC == 1) | ((KR == 0) & (KC == 3)) | (KR >= 3) | ((KR == 1) & (KC == 5)))
MH_RICH = ((KR == 1) & (KC >= 2) & (KC <= 4)) | ((KR == 2) & (KC == 4))

FRONT = np.zeros(M, dtype=np.float32)
FRONT += np.where(A_PAIRS[:, 1] >= 1, 1.3, -1.3) + np.where(A_PAIRS[:, 1] >= 2, 0.9, 0.0)
FRONT += np.where(A_PAIRS[:, 3] >= 3, -2.8, 0.0) + np.where(A_PAIRS[:, 3] == 2, 1.0, 0.0)
FRONT += np.where(A_PAIRS[:, 2] == 0, 0.9, 0.0) + np.where(A_PAIRS[:, 2] >= 2, -0.8, 0.0)
FRONT += np.where(MOD3_OK, 0.65, -0.45)
FRONT += np.where(A_SUMS >= 125, -2.0, 0.6) + np.where((A_SUMS >= 75) & (A_SUMS <= 115), 0.5, 0.0)
FRONT += np.where(NO_CONSEC, 0.45, 0.0)
_h33, _h32 = np.any(ALL == 33, axis=1), np.any(ALL == 32, axis=1)
FRONT += np.where(_h33 & ~_h32, -1.2, 0.0) + np.where(_h33 & _h32, 1.1, 0.0)
FRONT += np.where(MH_RICH, 0.40, 0.0)
NO_TAIL_PILE = np.all(A_PAIRS <= 3, axis=1)
BASE_STRUCT = NO_TAIL_PILE & (PRIME_CNT >= 1) & (PRIME_CNT <= 3) & (A_SUMS >= 68) & (A_SUMS <= 122)


# =============================================================================
# 二·五、真实投注热度（由 重算投注热度.py 从历年中奖注数反推，文件不存在则不启用）
#   组合热度 = 6个红球热度系数之和；越高 = 买的人越多 = 中奖后分奖金的人越多
#   只影响"中奖后拿多少"，不影响中奖概率
# =============================================================================
def load_heat(name, n):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return None
    w = np.zeros(n + 1, dtype=np.float32)
    with open(p, encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            a = line.strip().split(",")
            if len(a) >= 2:
                w[int(a[0])] = float(a[1])
    return w

RED_HEAT = load_heat("红球真实投注热度.csv", 33)
BLUE_HEAT = load_heat("蓝球真实投注热度.csv", 16)

# ---- 结构性撞号风险（2026-12-01 用四/五等奖真实中奖数据回归得出，按影响力排序）：
#   1) 组合不含32、33（全部号码在1~31内）     corr=0.222，撞号倍数 0.87(含) vs 1.04(不含)
#   2) 组合里"月份号"(1~12)的个数            corr=0.181，0个时0.78倍，6个全月份号时1.19倍
#   这两项与 RED_HEAT 的单号热度是互补关系（单号热度已含01、32、33等单号偏好，
#   这里额外补的是"组合层面"的结构效应），一起计入 HEAT_Z，避免只看单号热度漏掉结构风险。
NO_3233 = ~(np.any(ALL == 32, axis=1) | np.any(ALL == 33, axis=1))   # True=不含32/33（历史上更热更易被买）
MONTH_CNT = np.sum((ALL >= 1) & (ALL <= 12), axis=1)                 # 组合里月份号(1~12)个数，0~6
STRUCT_RISK = (NO_3233.astype(np.float32) * 0.222
               + (MONTH_CNT.astype(np.float32) - 3) / 3 * 0.181)     # 以月份号=3(平均水平)为基准，上下线性加减
STRUCT_RISK_Z = ((STRUCT_RISK - STRUCT_RISK.mean()) / STRUCT_RISK.std()).astype(np.float32)

if RED_HEAT is not None:
    HEAT = RED_HEAT[ALL].sum(axis=1)
    HEAT_Z = ((HEAT - HEAT.mean()) / HEAT.std()).astype(np.float32)          # 单号热度标准化
    HEAT_Z = (HEAT_Z + STRUCT_RISK_Z).astype(np.float32)                     # 叠加组合结构风险（等权）
    HEAT_PCT = np.argsort(np.argsort(HEAT_Z)) / (M - 1)                      # 0=最冷 1=最热（含结构项后重新排名）
else:
    HEAT_Z = STRUCT_RISK_Z                                                   # 没有单号热度文件时，仍用结构风险做冷门打分
    HEAT_PCT = np.argsort(np.argsort(HEAT_Z)) / (M - 1)


# =============================================================================
# 三、第一层单球权重（逻辑与原版一致；遗漏改为增量计算，结果相同）
# =============================================================================
class Engine:
    def __init__(self, data):
        self.d = data
        self.reds = data["reds"]
        self.orders = data["orders"]
        self.N = len(self.reds)
        self.h_masks = np.bitwise_or.reduce(u1 << (self.reds.astype(np.uint64) - u1), axis=1)
        self.years = data["periods"] // 1000
        # 预计算：每期截至前一期的出现次数、最近出现位置（严格只用 t 之前的数据）
        self.cum_counts = np.zeros((self.N + 1, 34), dtype=np.int32)
        self.last_seen = np.full((self.N + 1, 34), -1, dtype=np.int32)
        for t in range(self.N):
            self.cum_counts[t + 1] = self.cum_counts[t]
            self.last_seen[t + 1] = self.last_seen[t]
            self.cum_counts[t + 1, self.reds[t]] += 1
            self.last_seen[t + 1, self.reds[t]] = t

    def weights(self, t):
        """只使用 [0, t) 的数据推演第 t 期；t == N 表示预测下一期"""
        assert t >= 3, "至少需要3期历史"
        reds, orders = self.reds, self.orders
        gaps = (t - 1) - self.last_seen[t]
        w = np.zeros(34, dtype=np.float32)
        tags = {b: [] for b in range(1, 34)}

        st1 = 0
        for k in range(t - 1, 0, -1):
            if int(orders[k - 1, 0]) in reds[k]:
                break
            st1 += 1
        bp = [int(x) for x in orders[t - 1]]

        def add(b, v, s):
            w[b] += v
            tags[b].append(s)
        if st1 < 8:
            add(bp[0], 2.35, "首球活跃胆+2.35"); add(bp[1], 0.25, "第2出球+0.25")
        else:
            add(bp[0], 1.35, f"首球休眠({st1}期)+1.35"); add(bp[1], 0.85, "第2出球替补+0.85")
        add(bp[3], 0.80, "第4出球次胆+0.80")
        add(bp[2], -2.35, "第3出球黑洞-2.35")
        add(bp[5], -0.45, "第6出球弱势-0.45")
        for nb in (bp[1] - 1, bp[1] + 1):
            if 1 <= nb <= 33:
                add(nb, 0.50, f"第2球({bp[1]:02d})邻号+0.50")
        for nb in (bp[2] - 1, bp[2] + 1):
            if 1 <= nb <= 33:
                add(nb, -0.85, f"黑洞({bp[2]:02d})邻号-0.85")
        recent2 = set(reds[t - 1].tolist()) | set(reds[t - 2].tolist())
        for b in range(2, 33):
            if (b - 1 in recent2) and (b + 1 in recent2):
                add(b, 0.45, "近2期夹码+0.45")

        past = self.cum_counts[t]
        expected = t * 6.0 / 33.0
        top5_hot = set((np.argsort(past[1:]) + 1)[-5:].tolist())
        for b in range(1, 34):
            gv = int(gaps[b])
            if 1 <= gv <= 2:
                add(b, 0.68, f"遗漏{gv}期回头+0.68")
            elif 3 <= gv <= 5:
                if b in top5_hot:
                    tags[b].append(f"遗漏{gv}期(热王豁免)")
                else:
                    add(b, -0.52, f"遗漏{gv}期死亡谷-0.52")
            elif 6 <= gv <= 9:
                add(b, 0.32, f"遗漏{gv}期潜伏+0.32")
            elif gv >= 10:
                add(b, 0.40, f"遗漏{gv}期破冰+0.40")
            else:
                tags[b].append("遗漏0期")
            w[b] += ((past[b] / expected) - 1.0) * 5.2

        last_p = [int(np.sum((reds[t - 1] - 1) % 5 == g)) for g in range(5)]
        prev2_p = [int(np.sum((reds[t - 2] - 1) % 5 == g)) for g in range(5)]
        for b in range(1, 34):
            g = (b - 1) % 5
            if g in (3, 4) and last_p[g] == 0:
                add(b, 0.50, "小对码断组回补+0.50")
            if g == 1 and last_p[1] == 0:
                v = 1.10 if prev2_p[1] == 0 else 0.75
                add(b, v, f"2-7尾断组回补+{v:.2f}")
            if last_p[g] >= 3 and prev2_p[g] >= 3:
                add(b, -0.60, "对码连热降温-0.60")

        rk = [int(x) for x in (np.argsort(w[1:], kind="stable") + 1)[::-1]]
        core21 = rk[:21]
        ice3 = [x for x in rk[21:] if (x >= 24 or gaps[x] >= 7) and x != bp[2]][:3]
        for x in rk[21:]:                     # 不足3个时按得分补齐（原 while 逻辑）
            if len(ice3) >= 3:
                break
            if x not in ice3:
                ice3.append(x)
        pool24 = sorted(core21 + ice3)
        return dict(w=w, tags=tags, bp=bp, st1=st1, gaps=gaps, rk=rk,
                    pool24=pool24, pool18=sorted(rk[:18]),
                    kill9=sorted(set(range(1, 34)) - set(pool24)))

    def full_scores(self, t, w):
        u3 = self.h_masks[t - 1] | self.h_masks[t - 2] | self.h_masks[t - 3]
        ov3 = (ALL_MASK & u3) != 0
        sc = FRONT + w[ALL].sum(axis=1) + np.where(ov3, np.float32(3.2), np.float32(-3.5)) - np.float32(getattr(self, "heat_w", 0.0)) * HEAT_Z
        return sc.astype(np.float32), ov3

    # ---- 自然年重号规则：候选与"本年已开各期"重>=4球的期数 ----
    def year_repeat_count(self, t):
        yr = self.years[t - 1] if t == self.N else self.years[t]
        # 预测下一期时：若下一期跨年(第1期)则本年已开为0，这里按最后一期所在年处理
        idx = [i for i in range(t) if self.years[i] == yr]
        cnt = np.zeros(M, dtype=np.uint8)
        for i in idx:
            cnt += (popcount(ALL_MASK & self.h_masks[i]) >= 4).astype(np.uint8)
        return cnt


# =============================================================================
# 四、防穿越体检（只评估底池，不需全空间打分，速度快）
# =============================================================================
def hyper(k, pool=24):
    return math.comb(pool, k) * math.comb(33 - pool, 6 - k) / math.comb(33, 6)


def backtest(eng, span):
    start = max(3, eng.N - span)
    hits = np.array([len(set(eng.reds[t].tolist()) & set(eng.weights(t)["pool24"]))
                     for t in range(start, eng.N)])
    n = len(hits)
    print("\n" + "=" * 96)
    print(f" 【防穿越体检】第 {eng.d['periods'][start]} ~ {eng.d['periods'][-1]} 期，共 {n} 期（每期只用开奖前数据）")
    print("=" * 96)
    print("  24码池命中分布 (实际 vs 纯随机超几何理论):")
    for k in range(6, -1, -1):
        a = float(np.mean(hits == k)); th = hyper(k)
        print(f"    中{k}红: {int(np.sum(hits == k)):5d} 期  实际 {a:6.2%} | 理论 {th:6.2%} | Lift {a / th if th else 0:5.3f}")

    def report(name, mask, th):
        c = int(mask.sum()); z = (c - n * th) / math.sqrt(n * th * (1 - th))
        verdict = "显著(|Z|>3)" if abs(z) > 3 else ("弱信号(2<|Z|<3)" if abs(z) > 2 else "与随机无差别")
        print(f"  ▸ {name:<14}: {c}/{n} = {c / n:6.2%} | 理论 {th:6.2%} | Lift {c / n / th:5.3f} | Z={z:+.2f} → {verdict}")
    print()
    report("全包6红", hits == 6, hyper(6))
    report("中>=5红", hits >= 5, hyper(5) + hyper(6))
    report("逆自身2~3红射程", (hits == 2) | (hits == 3), hyper(2) + hyper(3))
    print("  注意：V14 的权重本身就是在这批历史数据上反复调出来的，Z≈2~3 属于“样本内”结果，")
    print("        存在多重检验/过拟合偏差；只有未来新开期次持续保持 Lift>1 才算真正有效。")
    seg = np.array_split(np.arange(n), 3)
    print("  跨时代稳定性 (6红 Lift): " + " | ".join(
        f"段{i + 1}:{np.mean(hits[s] == 6) / hyper(6):.3f}" for i, s in enumerate(seg)))


# =============================================================================
# 五、选注（正推 / 逆推规则与原版一致）
# =============================================================================
def topk(idx, sc, k=10000):
    k = min(k, len(idx))
    if k == 0:
        return idx[:0]
    part = idx[np.argpartition(sc[idx], -k)[-k:]]
    return part[np.argsort(sc[part])[::-1]]


def run_zheng(eng, P, sc, ov3, extra):
    p24mask = to_mask(P["pool24"]); pos1 = to_mask([P["bp"][0]])
    base = ((ALL_MASK & p24mask) == ALL_MASK) & MH_PASS & ov3 & BASE_STRUCT & extra
    cA = np.where(base & ((ALL_MASK & pos1) != 0) & MOD3_OK & MH_RICH)[0]
    cB1 = np.where(base & ((ALL_MASK & pos1) == 0) & MH_RICH & MOD3_OK & (A_PAIRS[:, 1] >= 1))[0]
    upper = np.sum(ALL >= 22, axis=1)
    cB2 = base & ((ALL_MASK & pos1) == 0) & (upper >= 2) & (A_PAIRS[:, 1] >= 1)
    srt = lambda c: c[np.argsort(sc[c])[::-1]]
    sel, use = [], np.zeros(34, dtype=np.int32)

    def pick(c, n, max_u=4, cnt=None):
        cnt = use if cnt is None else cnt
        res = []
        for i in c:
            if any(cnt[b] >= max_u for b in ALL[i]):
                continue
            if all(int(popcount(ALL_MASK[i] & ALL_MASK[s])) <= 2 for s in sel):
                res.append(i); sel.append(i); cnt[ALL[i]] += 1
                if len(res) == n:
                    break
        return res
    A = pick(srt(cA), 3); B1 = pick(srt(cB1), 6)
    cu = np.zeros(34, dtype=np.int32); B2 = []
    for kr, kc in [(2, 3), (2, 2), (0, 2)]:
        B2 += pick(srt(np.where(cB2 & (KR == kr) & (KC == kc))[0]), 1, 2, cu)
    if len(B2) < 3:
        B2 += pick(srt(np.where(cB2 & ~MH_RICH)[0]), 3 - len(B2), 2, cu)
    return [("A 轨 首球防守+梅花富矿", "A", A), ("B1轨 去首球·富矿主力", "B", B1),
            ("B2轨 去首球·平稳三态+大号反弹", "C", B2)], MH_PASS & ov3 & extra


def run_ni(eng, P, sc, ov3, extra):
    p24 = set(P["pool24"]); in24 = popcount(ALL_MASK & to_mask(P["pool24"]))
    valid = ((in24 == 2) | (in24 == 3)) & MH_PASS & ov3 & extra
    pos1 = to_mask([P["bp"][0]])
    base = valid & BASE_STRUCT
    srt = lambda c: c[np.argsort(sc[c])[::-1]]
    cA = srt(np.where(base & (in24 == 3) & ((ALL_MASK & pos1) != 0) & MOD3_OK & MH_RICH)[0])
    cB = srt(np.where(base & (in24 == 3) & ((ALL_MASK & pos1) == 0) & MOD3_OK & MH_RICH & (A_PAIRS[:, 1] >= 1))[0])
    cC = base & (in24 == 2) & (A_PAIRS[:, 1] >= 1)
    sel, sel_set, use = [], set(), np.zeros(34, dtype=np.int32)

    def pick(c, n, mu24, mu9, cnt=None):
        cnt = use if cnt is None else cnt
        res = []
        for lim in (2, 3):
            for i in c:
                if i in sel_set:
                    continue
                if any(cnt[b] >= (mu24 if int(b) in p24 else mu9) for b in ALL[i]):
                    continue
                if all(int(popcount(ALL_MASK[i] & ALL_MASK[s])) <= lim for s in sel):
                    res.append(i); sel.append(i); sel_set.add(i); cnt[ALL[i]] += 1
                    if len(res) == n:
                        return res
        return res
    A = pick(cA, 3, 3, 5); B = pick(cB, 6, 3, 5)
    cu = np.zeros(34, dtype=np.int32); C = []
    for cond in [cC & MH_RICH & MOD3_OK, cC & (KR == 2) & (KC == 3), cC & (KR == 2) & (KC == 2)]:
        C += pick(srt(np.where(cond)[0]), 1, 2, 2, cu)
    if len(C) < 3:
        C += pick(srt(np.where(cC)[0]), 3 - len(C), 2, 2, cu)
    return [("逆A轨 [3+3] 含首球", "NA", A), ("逆B轨 [3+3] 去首球", "NB", B),
            ("逆C轨 [2+4] 冷门防守", "NC", C)], valid


def show(tracks, sc, p24):
    for title, pre, picks in tracks:
        print(f"\n  【{title}】({len(picks)}注，*为9码杀区球)")
        for i, idx in enumerate(picks, 1):
            bs = " ".join(f"{b:02d}{'*' if b not in p24 else ' '}" for b in ALL[idx])
            tag32 = "" if NO_3233[idx] else "*含32/33"
            print(f"    {pre}{i:02d} | {bs}| 分:{sc[idx]:6.2f} | 热度:{HEAT_PCT[idx]:4.0%} | 月份号:{int(MONTH_CNT[idx])}个{tag32} | 和:{int(A_SUMS[idx]):3d} | 梅花:杀{KR[idx]}行{KC[idx]}列 | 对码:{A_PAIRS[idx].tolist()} | 012路:{MOD3[idx].tolist()}")


def export(path, idx, sc, title):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n")
        for i in idx:
            f.write(",".join(f"{b:02d}" for b in ALL[i]) + f"  # 分:{sc[i]:.2f} | 梅花:杀{KR[i]}行{KC[i]}列\n")
    print(f"  [+] 已导出 {len(idx):,d} 注 -> {path}")


# =============================================================================
# 六、主程序
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--add")
    ap.add_argument("--mode", default="both", choices=["zheng", "ni", "both"])
    ap.add_argument("--backtest", type=int, default=500, help="体检期数，0=跳过")
    ap.add_argument("--year-rule", type=int, default=1, help="本年重4+期数上限(默认1)，-1=关闭")
    ap.add_argument("--topk", type=int, default=10000)
    ap.add_argument("--heat", type=float, default=1.0, help="冷门奖励强度(0=关闭, 1=默认, 3=强)")
    ap.add_argument("--heat-max", type=float, default=0.7, help="只保留热度百分位低于此值的组合(1=不限)")
    ap.add_argument("--blue", type=int, default=3, help="推荐冷门蓝球个数")
    a = ap.parse_args()

    t0 = time.time()
    path = find_data_file(a.data)
    if a.add:
        add_draw(path, a.add)
    data = load_data(path)
    eng = Engine(data)
    eng.heat_w = a.heat if RED_HEAT is not None else 0.0
    print(f"[*] V16 统一引擎 | 数据 {path} ({data['enc']}) | {eng.N} 期 "
          f"{data['periods'][0]}~{data['periods'][-1]} | 校验通过")

    if a.backtest > 0:
        backtest(eng, a.backtest)

    # 上期复盘（与预测同一口径：梅花终审A + 前3期交集）
    Pp = eng.weights(eng.N - 1); scp, ov3p = eng.full_scores(eng.N - 1, Pp["w"])
    act = sorted(eng.reds[-1].tolist()); ai = int(np.where(ALL_MASK == eng.h_masks[-1])[0][0])
    gate = MH_PASS & ov3p
    print("\n" + "=" * 96)
    print(f" 【上期 {data['periods'][-1]} 复盘】开奖 {act} | 顺序 {eng.orders[-1].tolist()}")
    print(f"  ▸ 24码中 {len(set(act) & set(Pp['pool24']))} 红 | 18码中 {len(set(act) & set(Pp['pool18']))} 红 | "
          f"9码杀区爆出 {sorted(set(act) & set(Pp['kill9']))}")
    if gate[ai]:
        rk = int(np.sum(scp[gate] >= scp[ai]))
        print(f"  ▸ 通过梅花终审A+前3期交集，池内排名 {rk:,d}/{int(gate.sum()):,d} (Top {rk / gate.sum():.2%})")
    else:
        print(f"  ▸ 被终审拦截 (梅花:{'过' if MH_PASS[ai] else '拦'} / 前3期交集:{'过' if ov3p[ai] else '拦'})")

    # 下一期
    P = eng.weights(eng.N); sc, ov3 = eng.full_scores(eng.N, P["w"])
    nxt = int(data["periods"][-1]) + 1
    extra = np.ones(M, dtype=bool)
    if a.year_rule >= 0:
        yc = eng.year_repeat_count(eng.N)
        extra = yc <= a.year_rule
        print(f"\n  [自然年重号规则] 本年重4+ <= {a.year_rule} 期：保留 {extra.mean():.2%} 全空间"
              f"（历史验证其真实通过率≈理论值，Lift≈1，只减注不增益，请按需使用）")
    if a.heat_max < 1:
        extra = extra & (HEAT_PCT <= a.heat_max)
        src_note = "单号热度+结构风险(含32/33、月份号个数)" if RED_HEAT is not None else "仅结构风险(无单号热度文件)"
        print(f"  [冷门过滤] 只保留综合热度最冷的 {a.heat_max:.0%} 组合 | 口径: {src_note} | 冷门奖励强度 {eng.heat_w}"
              f"（不改变中奖概率，只减少中奖后与他人分奖金）")
    print("\n" + "=" * 96)
    print(f" 【第 {nxt} 期 单球态势】首球 {P['bp'][0]:02d} (连空{P['st1']}期) | 黑洞 {P['bp'][2]:02d}")
    print("=" * 96)
    for i, b in enumerate(P["rk"][:10], 1):
        print(f"    Top{i:2d} | {b:02d} | {P['w'][b]:+6.2f} | {', '.join(P['tags'][b])}")
    print(f"  ├─ 24码池: {' '.join(f'{b:02d}' for b in P['pool24'])}")
    print(f"  ├─ 18码池: {' '.join(f'{b:02d}' for b in P['pool18'])}")
    print(f"  └─ 9码杀区: {' '.join(f'{b:02d}' for b in P['kill9'])}")
    if BLUE_HEAT is not None and a.blue > 0:
        border = [int(b) for b in np.argsort(BLUE_HEAT[1:]) + 1]
        print(f"  ◆ 冷门蓝球推荐: {' '.join(f'{b:02d}(热度x{np.exp(BLUE_HEAT[b]):.2f})' for b in border[:a.blue])}"
              f" | 最热(避开): {' '.join(f'{b:02d}' for b in border[::-1][:3])}")
        print("    (16个蓝球中奖概率相同，选冷门只为中一/二/六等奖时少与人分奖)")

    big = {}
    for mode, fn, tag in [("zheng", run_zheng, "v16_zheng"), ("ni", run_ni, "v16_ni")]:
        if a.mode not in (mode, "both"):
            continue
        tracks, pool = fn(eng, P, sc, ov3, extra)
        print("\n" + "=" * 96)
        print(f" 【第 {nxt} 期 {'正推' if mode == 'zheng' else '逆自身'} 12注矩阵】候选池 {int(pool.sum()):,d} 注")
        print("=" * 96)
        show(tracks, sc, set(P["pool24"]))
        idx = topk(np.where(pool)[0], sc, a.topk); big[mode] = set(idx.tolist())
        export(os.path.join(HERE, f"ssq_{nxt}_{tag}_top{len(idx)}.txt"), idx, sc,
               f"第{nxt}期 V16 {mode} Top{len(idx)}")
    if len(big) == 2:
        ov = len(big["zheng"] & big["ni"])
        print(f"\n  [*] 正推/逆推大底重叠 {ov:,d} 注（正推大底不限定于24码池，所以并非零重叠）")
    print(f"\n[完成] 总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
