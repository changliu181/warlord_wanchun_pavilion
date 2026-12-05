"""racing() 输出概率的极简实现：预表化精确 K 分布 + O(1) 查询。

为什么用表而不是闭式近似：定义域很小且是整数（stamina∈[1,120]，might∈[6,22]），
K 分布每张只有几到几十项。预表后单次查询 ≈ 30 项乘加（~1.5µs），比任何
「正态近似」都快，且误差为 0（闭式近似在此域反而不准又慢）。

口径（与 racing() 一致）：
  - 单次伤害 ~ U{1..2*might} 的均匀整数。
  - 每回合双方同时结算、回合末统一判死；同回合双双 <=0 记平局。
  - A 掉血由 bmight 决定，B 掉血由 amight 决定。
  - A 需要 K_A 次被打死、B 需要 K_B 次；K_B < K_A ⇒ A 胜。
  - 1 打 2 见 probs_1v2：A 先单挑 B（C 旁观，不参与），赢了再打 C，血量结转。
"""

import numpy as np

S_MIN, S_MAX = 1, 120
M_MIN, M_MAX = 6, 22
_EPS = 1e-16


def _k_surv(S, dm):
    """s[k] = P(K > k)，K = 累计伤害 >= S 所需的攻击次数，单次伤害 ~ U{1..dm}。

    step: nxt[x] = (1/dm)·Σ_{d=1..dm} cur[x-d]，用前缀和向量化。
    """
    cur = np.zeros(S)
    cur[0] = 1.0
    s = [1.0]
    idx = np.arange(1, S)
    lo = np.maximum(0, idx - dm)
    while True:
        cs = np.concatenate(([0.0], np.cumsum(cur)))
        nxt = np.zeros(S)
        nxt[1:] = (cs[idx] - cs[lo]) / dm
        cur = nxt
        s.append(float(cur.sum()))
        if s[-1] < _EPS:
            break
    return s


def _pmf_of_k(surv):
    """由生存函数 s[k]=P(K>k) 还原 p[k]=P(K=k)，返回 p[1..]（下标 0 对应 k=1）。"""
    return np.array([surv[k - 1] - surv[k] for k in range(1, len(surv))])


def _sum_pmf(k, dm, cap):
    """k 次 iid U{1..dm} 之和的 pmf，只看 [0, cap)，长尾丢弃（**不重新归一**）。

    m[x] = P(和 = x)，x < cap。Σ_x m[x] = P(和 < cap)，正是「还没被打死」的概率，
    所以调用方拿到的就是未归一化的原始质量，无需再做条件化。
    """
    cur = np.zeros(cap)
    cur[0] = 1.0
    if k == 0:
        return cur
    idx = np.arange(1, cap)
    lo = np.maximum(0, idx - dm)
    for _ in range(k):
        cs = np.concatenate(([0.0], np.cumsum(cur)))   # cs[j] = Σ_{i<j} cur[i]
        nxt = np.zeros(cap)
        nxt[1:] = (cs[idx] - cs[lo]) / dm
        cur = nxt
    return cur


class RacingProbs:
    """预表化 racing 概率查询器。域的每个 (stamina, might) 组合都预存 K 生存函数。"""

    def __init__(self, s_min=S_MIN, s_max=S_MAX, m_min=M_MIN, m_max=M_MAX):
        self.s_min, self.s_max = s_min, s_max
        self.m_min, self.m_max = m_min, m_max
        self._tab = {}
        for S in range(s_min, s_max + 1):
            for m in range(m_min, m_max + 1):
                self._tab[(S, 2 * m)] = _k_surv(S, 2 * m)
        self._build_mats()

    def _build_mats(self):
        """把 K 生存函数堆成矩阵，供 probs_1v2 做向量化（避免逐 h 调 probs）。

        _surv_mat[dm][k, S] = P(K_{S,dm} > k)，_pmf_mat[dm][k, S] = P(K_{S,dm} = k)。
        超出该 (S,dm) 实际项数的位置补 0——那里的真实概率 < _EPS，误差可忽略。
        共 kmax+1 × 121 × 26 个浮点数 ≈ 1.2 MB。
        """
        self._kmax = max(len(s) for s in self._tab.values()) - 1
        nS = self.s_max + 1
        self._surv_mat, self._pmf_mat, self._sp_tab = {}, {}, {}
        for dm in range(2 * self.m_min, 2 * self.m_max + 1, 2):
            M = np.zeros((self._kmax + 1, nS))
            for S in range(self.s_min, self.s_max + 1):
                s = self._tab[(S, dm)]
                M[: len(s), S] = s
            self._surv_mat[dm] = M
            P = np.zeros_like(M)
            P[1:] = M[:-1] - M[1:]     # P(K=k) = P(K>k-1) - P(K>k)
            self._pmf_mat[dm] = P

            # 累加伤害 pmf：T[k,x] = P(k 次 U{1..dm} 之和 = x)，x < s_max+1。
            # 值本身与 cap 无关，故一次算好、各处切片复用。
            T = np.zeros((self._kmax + 1, nS))
            T[0, 0] = 1.0
            idx = np.arange(1, nS)
            lo = np.maximum(0, idx - dm)
            for k in range(1, self._kmax + 1):
                cs = np.concatenate(([0.0], np.cumsum(T[k - 1])))
                T[k, 1:] = (cs[idx] - cs[lo]) / dm
            self._sp_tab[dm] = T

    def _surv(self, S, m):
        """取生存函数；域外按需现算（保证任意输入都正确）。"""
        key = (S, 2 * m)
        v = self._tab.get(key)
        if v is None:
            v = _k_surv(S, 2 * m)
        return v

    def probs(self, amight, astamina, bmight, bstamina):
        """返回 (P_A胜, P_B胜, P_平局)，O(回合数) 但常数极小。"""
        sA = self._surv(astamina, bmight)   # K_A：B 打 A
        sB = self._surv(bstamina, amight)   # K_B：A 打 B
        n = min(len(sA), len(sB))
        pa = pb = pt = 0.0
        for k in range(1, n):
            a_prev, a_k = sA[k - 1], sA[k]
            b_prev, b_k = sB[k - 1], sB[k]
            pka, pkb = a_prev - a_k, b_prev - b_k
            pa += pkb * a_k      # P(K_B=k)·P(K_A>k)
            pb += pka * b_k
            pt += pka * pkb
        return pa, pb, pt

    def probs_batch(self, am, Sa, bm, Sb):
        """批量查询：入参为 numpy 数组，返回三条 (n,) 数组。"""
        am, Sa, bm, Sb = map(np.asarray, (am, Sa, bm, Sb))
        pa = np.zeros(len(am)); pb = np.zeros(len(am)); pt = np.zeros(len(am))
        for i in range(len(am)):
            a, b, c = self.probs(int(am[i]), int(Sa[i]), int(bm[i]), int(Sb[i]))
            pa[i], pb[i], pt[i] = a, b, c
        return pa, pb, pt

    def probs_1v2(self, amight, astamina, bmight, bstamina, cmight, cstamina):
        """1 打 2（顺序单挑）：A 先单挑 B —— **C 全程旁观、不参与、不掉血** ——
        A 若胜，带着剩余 stamina 立刻再单挑满血的 C。返回 (P_A胜, P_B/C胜, P_平局)。

        每场单挑沿用 racing() 口径（同时结算、回合末判死、同回合双双 <=0 记平局）。
        整体判定：
          - 第一场平局（K_A == K_B，A、B 同回合归零）⇒ C 还活着 ⇒ B/C 方胜。
          - 第一场负（K_B > K_A）⇒ B/C 方胜。
          - 第一场胜（K_B < K_A）⇒ 带剩余血量打第二场：胜 ⇒ A 胜；平 ⇒ 整体平局
            （A、C 同回合归零，B、C 全灭）；负 ⇒ B/C 方胜。

        核心：A 第一场打完的剩余血量分布，和「A 是否取胜」是同一个量算出来的。
          K_B = k 表示 A 用 k 刀打死 B，那么这 k 个回合里 A 挨了 B 的 k 刀，
          剩余血量 = astamina - Y_k，其中 Y_k ~ (U{1..2*bmight}) 的 k 次和。
          K_B 只取决于 A 的刀、Y_k 只取决于 B 的刀，两者独立，于是

              P(K_B = k 且 A 共挨 x 点) = P(K_B = k) · P(Y_k = x)

          对 k 求和得「A 第一场获胜且挨了 x 点」的分布 q[x]，
          Σ_x q[x] = P(A 胜第一场)，与 probs(amight,astamina,bmight,bstamina)[0] 相等。

        等价性结论（已用独立逐回合 DP 复核，误差 ~1e-12）：
          - **P_A胜 与出场顺序无关**：先打 B 还是先打 C，P_A胜 完全相同（差 <1e-15）。
            直觉：A 要赢必须连胜两场，而「两场各挨多少刀」只由 K_B、K_C 决定，
            与先后无关；顺序只影响中间那场的过程，不影响最终能否连胜。
          - **P_BC胜 与 P_平局 与顺序强相关**，且差异可以很大（实测可达 ±0.5）。
            因为平局要求「最后一名敌人与 A 同回合倒下」，谁最后倒下、它挨了几刀
            会随顺序改变。要报平局就必须先明确顺序。
          - 仅当 (bmight,bstamina) == (cmight,cstamina) 时三项才都相同。

        实现（O(回合数)，向量化）：
          q[x] = P(A 第一场胜 且 共挨 x 点)，由「A 挥 k 刀」与「B 打 k 刀」独立
          卷出来；第二场结果只依赖开局血量 h = astamina - x，于是预先按 h 加权，
          把第二场要用的 A 生存函数压成一条向量 Q，再和 C 的 pmf 做一次内积。
          全程只有几次 O(kmax) 的向量乘加，不再逐 h 调 probs。
        """
        dmA, dmB = 2 * amight, 2 * bmight          # B 挨 A 的刀 / A 挨 B 的刀
        pB = self._pmf_mat[dmA][:, bstamina]       # P(K_B = k)：A 打 B 需 k 刀
        pC = self._pmf_mat[dmA][:, cstamina]       # P(K_C = k)：A 打 C 需 k 刀

        # q[x] = P(A 第一场胜 且 共挨 x 点伤害)，x ∈ [0, astamina)
        T = self._sp_tab[dmB][:, :astamina]        # T[k,x] = P(k 刀共打掉 x 点)
        q = pB @ T                                 # Σ_k P(K_B=k)·P(Y_k=x)
        # 注：q.sum() = P(A 胜第一场) = probs(amight,astamina,bmight,bstamina)[0]

        # r[h] = P(第一场胜 且 第二场开局血量恰为 h)，h ∈ [1, astamina]
        r = np.zeros(self.s_max + 1)
        r[1:astamina + 1] = q[::-1]

        # 第二场：A 血量 h vs 满血 C。A 挨 C 的刀（dm = 2*cmight），C 挨 A 的刀。
        # Q[k] = Σ_h r[h]·P(K_A^C(h) > k)  —— 按 h 加权后的 A 生存函数
        Q = self._surv_mat[2 * cmight][:, : astamina + 1] @ r[: astamina + 1]
        R = np.zeros_like(Q)
        R[1:] = Q[:-1] - Q[1:]                     # R[k] = Σ_h r[h]·P(K_A^C(h) = k)
        n = min(len(pC), len(Q))
        p_a = float(pC[1:n] @ Q[1:n])              # K_C < K_A^C → 第二场也胜
        p_t = float(pC[1:n] @ R[1:n])              # K_C = K_A^C → 同回合归零
        return p_a, 1.0 - p_a - p_t, p_t           # 其余（第一场没赢 / 第二场也没赢）

    def probs_1v2_c_first(self, amight, astamina, bmight, bstamina, cmight, cstamina):
        """同 probs_1v2，但**先集火 C，再打 B**（B、C 互换角色）。

        用途：检验集火顺序是否影响结果。结论——**P_A胜 与顺序无关，
        但 P_平局 / P_BC胜 与顺序强相关**（见 probs_1v2 文档）。
        """
        return self.probs_1v2(amight, astamina, cmight, cstamina, bmight, bstamina)


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    rp = RacingProbs()
    build = time.perf_counter() - t0
    n_nodes = sum(len(v) for v in rp._tab.values())
    print(f"建表 {build:.2f}s，{len(rp._tab)} 张，{n_nodes:,} 个浮点数 "
          f"(≈{n_nodes * 8 / 1e6:.2f} MB)")

    print("\n自检 vs 精确 DP：")
    import racing_sim_and_exact as slow
    for combo in [(20, 100, 18, 100), (20, 100, 20, 100), (6, 30, 22, 120),
                  (22, 120, 6, 1), (9, 7, 21, 3)]:
        pa, pb, pt = rp.probs(*combo)
        ea, eb, et = slow.exact(*combo)
        print(f"  {str(combo):>22}  表={pa:.6f} DP={ea:.6f}  |Δ|={abs(pa-ea):.1e}")

    print("\n计时（全域 4,161,600 个组合）：")
    allc = [(am, Sa, bm, Sb)
            for am in range(M_MIN, M_MAX + 1) for bm in range(M_MIN, M_MAX + 1)
            for Sa in range(1, S_MAX + 1) for Sb in range(1, S_MAX + 1)]
    t0 = time.perf_counter()
    for c in allc:
        rp.probs(*c)
    dt = time.perf_counter() - t0
    print(f"  {dt:.3f}s / {len(allc):,} = {dt / len(allc) * 1e6:.2f} µs 每次")

    print("\n1 打 2 自检（先打 B，C 旁观；A 胜后带残血再打 C）：")
    from racing_fast import _pmf_of_k, _sum_pmf

    def ref_1v2(am, Sa, bm, Sb, cm, Sc):
        """朴素参考实现：逐 h 调 probs。慢，但逻辑直白，用来对拍。"""
        pB = _pmf_of_k(rp._surv(Sb, am))
        q = np.zeros(Sa)
        for k, pk in enumerate(pB, start=1):
            if pk:
                q += pk * _sum_pmf(k, 2 * bm, Sa)
        pa = pt = 0.0
        for x in range(Sa):
            if q[x] == 0.0:
                continue
            w, _, t = rp.probs(am, Sa - x, cm, Sc)
            pa += q[x] * w
            pt += q[x] * t
        return pa, 1.0 - pa - pt, pt

    for combo in [(20, 100, 14, 102, 9, 80), (20, 100, 18, 100, 18, 100),
                  (20, 100, 10, 60, 22, 120), (15, 100, 20, 100, 10, 60),
                  (20, 10, 6, 7, 18, 5), (22, 120, 6, 120, 6, 120)]:
        pa, pbc, pt = rp.probs_1v2(*combo)
        ra, rb, rt = ref_1v2(*combo)
        lone = rp.probs(combo[0], combo[1], combo[2], combo[3])[0]
        assert max(abs(pa - ra), abs(pbc - rb), abs(pt - rt)) < 1e-12, "与参考实现不符"
        assert pa <= lone + 1e-12, "P(1v2 胜) 不可能超过单挑胜 B"
        assert abs(pa + pbc + pt - 1.0) < 1e-12, "三项和应为 1"
        print(f"  {str(combo):>32}  A={pa:.6f} BC={pbc:.6f} 平={pt:.6f}"
              f"  |Δref|={max(abs(pa-ra),abs(pbc-rb),abs(pt-rt)):.1e}")

    print("\n  出场顺序的影响（先打 B vs 先打 C）：")
    for combo in [(20, 100, 14, 102, 9, 80), (20, 100, 20, 100, 20, 100),
                  (20, 100, 10, 60, 22, 120)]:
        a = rp.probs_1v2(*combo)
        b = rp.probs_1v2_c_first(*combo)
        print(f"  {str(combo):>32}  ΔP_A={a[0]-b[0]:+.1e}  "
              f"ΔP_BC={a[1]-b[1]:+.4f}  ΔP_平={a[2]-b[2]:+.4f}")
    print("  → P_A胜 与顺序无关；P_BC胜/P_平 随顺序变化（对称时除外）。")

    print("\n1v2 计时（域内典型组合）：")
    for combo in [(20, 100, 14, 102, 9, 80), (20, 120, 20, 120, 20, 120)]:
        n = 2000
        t0 = time.perf_counter()
        for _ in range(n):
            rp.probs_1v2(*combo)
        d1 = (time.perf_counter() - t0) / n * 1e6
        t0 = time.perf_counter()
        for _ in range(20):
            ref_1v2(*combo)
        d2 = (time.perf_counter() - t0) / 20 * 1e6
        print(f"  {str(combo):>32}  向量化={d1:.1f}µs  朴素={d2:.0f}µs"
              f"  ({d2/d1:.0f}× 加速)")
