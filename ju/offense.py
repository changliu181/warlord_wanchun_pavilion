# -*- coding: utf-8 -*-
"""**进攻回合策略**：这一回合全军怎么走，局面分才最高。

做法是**回合级模拟规划**：一个候选 = 让某名还有移动力的武将走一件**有意义的动作**（强攻 / 走位
到关键落脚点），落在局面**副本**上（`_fork`）；子节点 = 新副本上让别人接着动；
宽搜 + 剪枝取最优，**一次只落实第一步**，走完再重新
规划，直到谁都动不了、或再动也没实质收益。

规划分两半，**一半是搜索、一半是走位寻优**：

  * **锚点林**（`_search_forest`）仍然是**搜索树**：锚定每名活着的敌将，逐层展开、`ANCHOR_BEAM`
    收窄，挑累计收益最高的那条链；
  * **走位**（`_move_plan`）**不再是搜索树**：它是"对全体武将的**联合落点采样评估**"——枚举每名
    能动的将的全部落脚格、采样 `MOVE_PLAN_SEEDS` 份联合落点、各评一次 `standstill_eval`、取最高的MOVE_PLAN_STARTS份，
    再贪心摊成逐步的 move 序列（理由见那个函数）。计划**一个回合只算一次**，之后逐步执行。

三步走，顺序就是 `plan_step` 里的顺序，但吃粮仍然有可能穿插在后两步内部：
  1. **吃粮**（`_eat_pick`）：按"吃粮换来的战力 vs 这批粮在粮草分里的价值"，该吃就直接返回
     那一步，不进规划（独立的一档）；
  2. **规划**：先搜锚点林，**有正收益（`> OFFENSE_GAIN_THRESHOLD`）就直接落它**；没有才转走位计划
     （`_next_move_step` 按缓存好的计划往下发）；
  3. **落地**：锚点林那条链由 `_landing_step` 挑"该现在落地的那一步"（见那个函数）；走位计划
     每一步都是算好的，直接返回。

`raid_cities`（待攻城门槛）给两边的攻击候选把关（见 `_moves`）。

依赖单向：tactics.py <- defense.py <- offense.py <- ai.py。
只读 game 的公开状态、不 import pygame，可以脱离图形环境单独测试。
"""

import random
from collections import deque
from itertools import count

from constants import ATTACK_COST, CELL_CAPACITY, CITY, GRAIN_HEAL, LOSS_MAX_PER_MIGHT, OBSTACLE
from .tactics import (
    SimBattle, _eval_parts, _front_cells, _grain_capacity, _grain_score, _live,
    _NEIGHBORS, atk_should_hold_fast, battle_seed, child_seed, death_risk,
    defender_stamina, grain_unit_worth, path_steps,
    MODE_FOREST, MODE_WALK,
    position_eval, prob_field, resolve_assault, sigma, standstill_eval, PROB_WEIGHT,
)
from .racing_fast import RacingProbs
from . import defense

# **无撤退死战时的规则门槛（规则 2）**：进攻方**打完撤不了**（只剩 1 点行动力，`ATTACK_COST` 花完就走不动）时，
# 按照假设"守将**死战不退**的情况下，进攻者的胜率"超过 `ATK_WIN_FLOOR` 才敢启动。
# 胜率由 `racing_fast` 精确算：守军一名 -> `probs`，两名 -> `probs_1v2`。
ATK_WIN_FLOOR = 0.75     # 这一档的最低胜率（0~1）；判据是"胜率 <= 它就不打"，调到 0 等于只剩"必输"才拦
OFFENSE_GAIN_THRESHOLD = 0
# === 旋钮：只剩锚点林的（走位那一半不再是搜索树，见 `_move_plan`）===
# 锚点林（N 个锚，每个锚一员敌将）：收窄只剩 `ANCHOR_BEAM`（每层名额）—— 走法已被锚点区圈住
# （见 `_anchor_pass`），每节点的候选**全部展开**（不再截断、也不再有排序分）；
#
# **锚点林**（N 个锚共用一条 frontier；只有被某锚放行的走法才进得来）
# `ANCHOR_BEAM` 是**整片林每层**的名额（不是"每个锚 12 条"）——所以它比从前 N 棵独立树时紧得多：
# 同一层的所有节点（不分锚）一起排序、一起抢这 12 个位置。好处是"好棋无论属于哪个锚都留得下来"，
# 代价是弱的锚占不到专属名额。要放宽就调大它（36 左右约等于回到"每锚各 12"的松紧度）。
ANCHOR_BEAM = 12      # 每层保留几条分支（整片林共用；走法已被锚点圈住，可以放得宽些）
# **每个节点展开全部候选动作、不再截断**（原先是 `ANCHOR_BRANCH = 5`）。
# 经过实测认为限制ANCHOR_BRANCH意义已经不大。
# **锚点树 `_narrow` 的排序键**（见 `_anchor_score`）：不再只按累计 gain 排，而是
# `gain + A项 − B项`，好让"现在分低、但后面有戏"的节点活下来（长链的价值集中在链尾一刀，
# 中间那些准备步 gain 全是负的——按纯 gain 排必然被砍，这就是长链搜不到的根）。
#   * **A 项**（`ANCHOR_HOT_W`）：**我方投送到锚点区的加权战力**（连续量，见 `_anchor_hot`）。
#   * **B 项**（`ANCHOR_HURT_W`）：锚点区敌将的 `Σ(武力×体力)`，**越残分越高**（负权）。
#     补上它，可以让"对面快死了"的节点浮上来。
#   两项都不碰战斗推演（只查距离表 / 相邻格），所以几乎不增加开销。
ANCHOR_HOT_W = 0.1    # A 项的系数（按"投送到锚点区的加权战力"加分，见 `_anchor_hot`；0 = 关掉）
ANCHOR_HURT_W = 0.25   # B 项的系数（按 Σ(武力×体力) 扣；0 = 关掉这一项）

# **城池战略盘点的门槛**（见 `city_raid_targets`）：只有"我方攻入战力 B > 守军战力 A × 这个比例"
# 的城才进待攻名单——要的是**留有余量**地打得下，攻下后仍能大概率守住下回合。
# 注意 A 里**已经含**守城那 1.2 倍（`sigma` 用 `defender_stamina`）——所以这里乘的是**额外的**
# 余量，不是把守城加成算两遍。
RA_EDGE_RATIO = 1.4
# 锚点树最多往下几层（一层 = 一名武将走一步）。
# **2026-11-13 的真值对照（在旧的"两棵树"设计上做的）**：拿"全放开搜一遍"当高分链真值，结论是
# **深度是主瓶颈、宽度不是**——宽度放开提升恰好全是 0，深度 4->6 平均 +49.0 而节点只 1.38 倍。
# 多出来的那几层捞到的**正是"局部组合"**：形如"甲打残守将 -> 乙补刀清空 -> 丙进占跟进"的接力，
# 一条要 5~6 步才兑现——4 层在中间就断了。抽查过 4 个提升最大的局面，3 个是明确的局部接力、
# 1 个是"用局部链换掉并发链"。（那批数字对应旧设计里的 `BEAM`/`BRANCH`/`DEPTH`，那套旋钮已拆。）
#
# **锚点林现在不设上限**（`None`）：不按层数砍，让搜索**自然终止**。终止靠两条，都是一定的：
#   * 每层节点数被 `_narrow` 收到 `ANCHOR_BEAM` 条、候选被 `_anchor_pass` 锁在锚点区附近——不会发散；
#   * 每个动作都消耗行动力（强攻扣 `ATTACK_COST`），武将 `exhausted`（行动力 <= 0）就不再展开
#     他——所以链长有限，`nxt` 终会空、循环 `break`。
# 层数上限因此由"这片战场还能动几步"决定，而不是一个拍出来的常数。
ANCHOR_DEPTH = None    # 锚点树最多往下几层；None = 不设上限（自然终止，见上）

# === 一次规划：先搜锚点林，没有正收益再做走位的爬山优化 ===
#   * **一片"锚点林"**：锚定每一名**敌方武将**各一个根，只搜"冲着这名将去"的走法（挪到他边上、
#     从边上撤、打他、追打他撤退后的新位置，见 `_anchor_pass`）。收窄用 `ANCHOR_BEAM` /
#     每节点候选全部展开（不再截断——走法已被锚点圈住，候选本来就不多）。
#   * **走位**：不再走搜索树，换成 `_move_plan` 的"联合落点采样评估"（铺点 + 爬山）。
# 落地：**锚点林里有正收益的链，就优先从它们里挑最优；一条都没有，就降级到走位规划**（见 `plan_step`）。

# **走位计划**（见 `_move_plan`）的两个旋钮。一个**向量** = "每名能动的将这一回合走到哪一格"
# 的完整指派；全体能动的武将的落点**叉乘**就是这一回合的方案全空间（实测 10⁵~10¹¹ 量级，
# 枚举不动），所以用"**铺点 + 爬山**"去够高分（见 `_move_plan` 的说明）。
MOVE_PLAN_SEEDS = 20     # 先**平衡铺**这么多点（每维取值轮着用，铺得比纯随机均匀；
                          # 第 0 个点固定是「全体原地不动」，见 `_balanced_points`）
MOVE_PLAN_STARTS = 3      # 再从其中**分最高的这么多个**出发做爬山（多起点防局部最优）

# 搜索追踪：`trace` 非 None 时，`plan_step` 会把每个展开的节点记进去（见 analysis/offense_bench.py）。
# 平时它是一个空壳（只存一个字典），开销可以忽略——只在想看清"AI 到底搜了些什么"时才填。
class _Trace:
    """一次 `plan_step` 的流水：**搜索树的节点** + **走位计划的摘要**。

    `nodes` 是搜索树（锚点林）的每个节点：动作文字、累计收益、父子关系、层号、分项。
    `parts` 是**这一节点的局面分拆成哪几项**（见 `_eval_parts`），测试台拿它把最优链逐步
    拆开看。只有 `trace` 非 None 时才记（拆解要额外推一遍概率场，不该拖慢平时的搜索）。

    `plan` 是**走位计划**那一路的摘要（铺点 / 各起点的爬山终点 / 采用哪个 / 落地几步），
    dict 或 None（这一回合没落到走位计划时）。**走位不是树**（见 `_move_plan`），所以它不进
    `nodes`——硬套父子关系会别扭；测试台单独给一屏。
    """

    def __init__(self):
        # 每个节点：{i: 编号, action: 动作文字, gain: 累计收益, delta: 这一步的单步收益,
        #           depth: 层号, parent: 父节点编号, best: 是否最优链, parts: 分项拆解}
        self.nodes = []
        # 走位计划的摘要（见 `_move_plan`）；这一回合没走位就是 None
        self.plan = None

    def add(self, action, gain, delta, depth, parent, parts=None):
        self.nodes.append({"i": len(self.nodes), "action": action, "gain": gain, "delta": delta,
                           "depth": depth, "parent": parent, "best": False, "parts": parts})
        return len(self.nodes) - 1

trace = None                     # 由调用方（测试台）临时挂上一个 _Trace 来收集

# === 一、局面打分：已经挪到tactics.py ===

# === 二、局面的副本：模拟在副本上做，真局面一个字节都不动 ===

def _clone(obj):
    """浅复制一个纯 `__dict__` 对象 -> 同类型的新对象（属性逐个照搬，值本身不深拷）。

    **为什么不用 `copy.copy`**：`copy.copy` 要过 `__reduce_ex__` -> `_reconstruct` 那一整套协议，
    对一个只有 `__dict__` 的简单对象来说纯属绕远路。实测慢 **3 倍**（36µs vs 11µs 一次 `_fork`），
    而 `_fork` 一局要调 **250 万次**（搜索每展开一个节点就复制一次局面），这是整局第二大热点。

    `Game` / `General` 都是**没有 `__slots__`、也没有自定义 `__copy__`/`__reduce__`** 的纯数据类，
    所以"新建同类实例 + `__dict__` 照搬"与 `copy.copy` **完全等价**——都只做一层浅拷贝，
    嵌套的容器（`generals` 列表、`grain` 字典）仍是同一个引用，得由调用方另行处理（见 `_fork`）。
    """
    new = obj.__class__.__new__(obj.__class__)
    new.__dict__.update(obj.__dict__)
    return new


def _fork(game, gens):
    """从 game 复制一个局面：新的武将列表（全是副本）+ 一份粮草副本。"""
    sim = _clone(game)
    sim.generals = [_clone(g) for g in gens]
    sim.grain = dict(game.grain)
    return sim


def _garrison(sim):
    """把"格子 -> 站着谁"摊成一张表 -> {格: [武将]}（只含活着的）。

    **为什么要有它**：`Game.compute_reachable` 内部的 BFS 每展开一格都要问两次"这格站着谁"
    （`can_transit` / `can_stop`），而它们调的是 `Game.generals_at`——那是**逐个武将扫一遍全场
    （O(26)）**，还要为每名武将现造一个 `pos` 元组。一局下来这个函数被调近 400 万次、占整局墙钟
    的四分之一（实测 profile）。摊成表之后，查一格是 O(1)。

    表的**寿命**只在"同一个局面副本不变"的那一小段里——搜索展开一个节点时局面是不动的，所以
    每个节点建一次、把这一节点的所有走位候选算完就丢（见 `_moves` 的 `gar` 参数）。
    """
    out = {}
    for gen in sim.generals:
        if gen.alive:
            out.setdefault(gen.pos, []).append(gen)
    return out


def _reach(sim, gen, gar):
    """`Game.compute_reachable` 的**等价快版**：只把"格上取人"换成查 `gar`。

    走法、预算、收录规则（停不下就只当路过）逐条照抄原版，所以结果**完全一致**——
    差别只在 `can_transit` / `can_stop` 那两处不再做 O(n) 全场扫描。
    """
    if gen.exhausted:
        return {}
    budget = gen.move_points
    result, seen = {}, {gen.pos}
    q = deque([(gen.row, gen.col, 0)])
    grid, owner = sim.grid, gen.owner
    while q:
        r, c, d = q.popleft()
        if d >= budget:
            continue
        for nr, nc in _NEIGHBORS[(r, c)]:
            if (nr, nc) in seen or grid[nr][nc] == OBSTACLE:
                continue
            others = gar.get((nr, nc))
            if others:
                if any(g is not gen and g.owner != owner for g in others):
                    continue                          # 有敌人：过不去
                blocked = len([g for g in others if g is not gen]) >= CELL_CAPACITY
            else:
                blocked = False
            seen.add((nr, nc))
            if not blocked:                           # 停得下才算落脚点
                result[(nr, nc)] = d + 1
            q.append((nr, nc, d + 1))
    return result


def _attackable(sim, gen, gar):
    """`Game.compute_attackable` 的等价快版（相邻的敌方武将格）。"""
    if gen.exhausted:
        return set()
    owner = gen.owner
    return {(nr, nc) for nr, nc in _NEIGHBORS[(gen.row, gen.col)]
            if any(g.owner != owner for g in gar.get((nr, nc), ()))}


def _blow_gate(game, gen, cell, garrison=None):
    """规则 1：面对**任何一位**守将，只要"我第一刀更容易死"就别发起这次进攻。

    守军最多两名、谁先上场选择权在对方，所以**每一位**都得过这个准则(不能只看最硬的那位)。
    `garrison` 给了就用它取守军（见 `_garrison`），省掉一次全场扫描。
    """
    defs = (garrison.get(cell, ()) if garrison is not None
            else game.generals_at(*cell))
    return any(death_risk(gen.stamina, dfd.might)
               > death_risk(defender_stamina(game, dfd, cell), gen.might)
               for dfd in defs if dfd.owner != gen.owner)


# `racing_fast` 的概率查询器：**全域预表一次**（建表约 0.3s），之后再问就是查表（`probs` ~3µs、
# `probs_1v2` ~11µs）。表的定义域正好盖住实战值（体力 1..120 = 上限 100 × 守城 1.2 取整；
# 武力 6..22），域外它会现算，所以不必担心越界的武将。
_RACING = None


def _racing():
    """懒建那个预表查询器（第一次真要用到时才付建表的钱，import 本身不付）。"""
    global _RACING
    if _RACING is None:
        _RACING = RacingProbs()
    return _RACING


def _attack_win_prob(game, gen, cell):
    """这一刀"守将**死战不退**"时，进攻者的胜率 -> 0~1。

    口径就是 `racing_fast` 那一套（单次伤害 ~ U{1..2×武力}、每回合同时结算、回合末统一判死）：
      * 守军 **1 名** -> `probs(atk, dfd)` 取攻方胜率；
      * 守军 **2 名** -> `probs_1v2(atk, dfd1, dfd2)`——先单挑先出场的那位（`ai_pick_defender`
        的排序，见下），赢了带残血接着打第二位，第三项（平局）不算胜。
      * 守军 0 名 -> 1.0（没守军，自然算拿下）。

    **守军的体力用 `defender_stamina`**（城内 ×1.2、四舍五入）：真实交战开打前就是先把守军体力
    抬上去的（`_simulate` 里的 `apply_city_boost`），这里口径要一致。

    **出场顺序照 `defense.ai_pick_defender`**（守方先挑"更难一刀打死、再按战力更强"的那位）。
    注意 `probs_1v2` 的文档结论：**P(攻方胜) 与出场顺序无关**，所以这里排不排序都不影响这个
    判据；仍旧照着排，是为了和真实交战的顺序对齐、将来若要报"平局/守方胜"也用得上。
    """
    defenders = [g for g in game.generals_at(*cell) if g.owner != gen.owner]
    if not defenders:
        return 1.0
    order = sorted(defenders, key=lambda g: _def_key(game, g, cell, gen.might), reverse=True)
    rp = _racing()
    if len(order) == 1:
        d = order[0]
        return rp.probs(gen.might, gen.stamina,
                        d.might, defender_stamina(game, d, cell))[0]
    a, b = order[0], order[1]
    return rp.probs_1v2(gen.might, gen.stamina,
                        a.might, defender_stamina(game, a, cell),
                        b.might, defender_stamina(game, b, cell))[0]


def _def_key(game, dfd, cell, foe_might):
    """守将出场序的排序键，和 `defense.ai_pick_defender` 用同一套：先"更不易一刀死"、再战力强。"""
    top = LOSS_MAX_PER_MIGHT * foe_might
    stamina = defender_stamina(game, dfd, cell)
    survive = 1.0 if top <= 0 else min(top, max(0, stamina - 1)) / top
    return (survive, dfd.might * stamina)

def carry_amount(sim, gen, cell):
    """走这一步会顺路搬几石粮 -> 石数（0 = 不搬）。

    **搜索里能搬就搬，全带**——判断"该搬多少"不在这里做，留到落地那一步的后处理（见
    `_pick_carry`）。理由是搜索要的是一个**统一口径**的分数：搬走的粮会跟着人挪到落点，落点的
    归属概率不同，粮草分 `_grain_score` 就不同，于是"带还是不带"本来就会影响 `position_eval`。
    让搜索替每一档搬粮量各展开一个候选，等于给每个走位乘上好几倍——而它最后只落一步盘。

    **它只在这里算一次**，算出的值随动作一起带走（进 `info`，见 `_moves`）。这样搜索里推演
    （`_do`）和真落实（`apply_step`）用的是**同一个数**，不会各算一遍算出不一致的结果——那会让
    搜索按错误的收益挑棋。
    """
    return sim.grain_at(*gen.pos)

def _pick_carry(sim, index, kind, cell, info, player):
    """落地那一步的**后处理**：这趟搬粮到底带几石 -> 新的搬粮数（0 = 一点不带）。

    只对**走位、且出发格真的有粮**（`info` 里的搬粮数 > 0）的落地步做，别的（强攻 / 没粮的走位 /
    吃粮）原样返回。

    **`index` 是那名武将在 `sim.generals` 里的下标**（调用方从链节点上取，见 `_landing_step`）。
    一度这里收的是**武将对象**、再拿 `g is gen` 去 `sim` 里找下标——那**永远找不到**：`sim` 是
    `_fork` 出来的**副本**，而链上记的是**真**武将，`is` 对不上，于是每次都从"找不到下标"那条
    早退路原样返回，**整个函数等于没生效**（枚举中间档的设计全白费）。改成传下标就没有这个歧义；
    `_fork(game, game.generals)` 保证副本与真表**同序同下标**，所以下标可以直接用。判据是"**哪一档的粮草分最高**"：把这一步在**根局面上**按 `0, 1, ..., n` 各走
    一遍（n = 出发格的粮数），各算一次 `tactics._grain_score`，取最高的那一档。**只看 `_grain_score`
    这一项**，不看 `position_eval` 的合计——搬粮只挪动粮草、不动人不动地，其余各项（将领分 / 地盘分 /
    据城分 / 暴露罚分）两边一模一样，比合计等于比这一项，还省掉重复算的概率场和据城分。

    **为什么要枚举中间档，而不是只比"全带 / 不带"两个端点**：`_grain_score` 是**带容量的**可分运输
    贪心（每名将吃满缺口为止、每格的粮只卖一次），所以它对"这一趟搬多少石"是**凹**的——峰值常在
    中间。实测（夏侯渊带 6 石走一步）：`0:614 3:708 5:723(峰) 6:704`——前几石把粮从归我 0.76 的
    出发格挪到归我 0.93 的落点，一路加分；到第 6 石落点那批人的**容量吃满了**，再搬只是让出发格
    的人饿着，分数掉头向下。所以两点法会稳定地漏掉这座峰：在真实录像局面上扫过一遍，粮堆 8 石时
    **52%** 的走位最优档在中间（12 石时 65%）。

    **代价可以忽略**：`_pick_carry` 每次 `plan_step` 只对**落地的那一步**跑一遍，最多 `n + 1` 次
    `_grain_score`（每次约 8µs）加一份概率场（约 72µs）——单格粮堆实测最大 31 石，也就 30 来次，
    相对一次 `plan_step` 的 800ms 完全在噪声里。

    **平局取大档**（从 `n` 往 0 枚举、只在**严格更高**时替换）：分一样时把粮往前挪没有坏处
    （`_grain_score` 已经把"落点归谁的概率"算进去了，真吃亏的都会算成低分），而且粮本来就是要
    往前送的。

    **这是一处落地层的修正，不回头改搜索**：搜索里 `_do` 已经按"全带"推演过、那条链的分也是
    按"全带"算的，所以这里改的只是**真落盘那一步的搬粮数**——`map_step` -> `ai.apply_step` 照抄
    返回的 `info`。链的排序不受影响（要改排序得让搜索替每一档展开候选，那是另一笔账）。
    """
    steps, carry = info
    if kind != "move" or carry <= 0:
        return carry
    if index is None or index >= len(sim.generals):
        return carry                                  # 下标对不上（理论上不会）：不折腾
    best, best_score = carry, None
    for amount in range(carry, -1, -1):                # 从全带往不带枚举；平局保留更大的那一档
        trial = _fork(sim, sim.generals)               # 根局面上只走这一步（步数照原样，粮按本档）
        _do(trial, trial.generals[index], kind, cell, (steps, amount), 0)
        score = _grain_score(trial, prob_field(trial)[0], player)
        if best_score is None or score > best_score:
            best, best_score = amount, score
    return best

def _is_atk(kind):
    """这一步是不是"打进敌格开打"（`attack` 或 `strike`）。

    两者对搜索树来说只在**攻方的收手时机**上不同（见 `_do`），其余处处一样：都是战斗动作、
    都吃姿态分、`_landing_step` 都优先落它。所以凡是"是不是一次
    战斗"的判断，一律走这个函数，别写死 `== "attack"`——否则 strike 会掉进制之外的缝里。
    """
    return kind in ("attack", "strike")

def _moves(sim, index, player, gar=None, raid_cities=None):
    """sim 里 index 号武将现在能做的候选动作 -> [(类型, 目标格, 附带信息)]。

    `附带信息` 按类型装不同的东西：强攻 / 偷袭是 `None`（没什么可带的）；走位是 `(步数, 搬几石粮)`——
    步数用来扣移动力，粮数由 `carry_amount` 在**这一刻**算好（见那里的说明）。

    `gar` 是这一节点局面的"格子 -> 站着谁"表（见 `_garrison`）：给了就用快版的
    `_reach` / `_attackable` / `_blow_gate`（都靠它 O(1) 取人）；不给就落回引擎原版
    `compute_reachable` 等（结果一致，只是慢——profile 里 `generals_at` 那近 400 万次调用
    基本都出在这里）。

    **每个可打的格子出两类候选**：`attack`（打到分出胜负为止）与 `strike`（偷袭，见 `_do`）。
    两者共用规则 1；`strike` 还要**行动力 ≥ 2**（付得起冲锋费 `ATTACK_COST` + 撤退费
    `ATK_RETREAT_COST`，否则"打完就跑"根本跑不掉）。

    `raid_cities` 是**本回合的待攻城池名单**（`city_raid_targets` 的结果，只取城格）：
    **目标格是城池、又不在名单里，就不出攻击候选**（走位照旧——路还是可以走的）。
    `None` 表示**不设这条门槛**（`_moves` 的独立调用/测试走这条）。理由：打城是"这一回合
    战略上值不值得"的判断，不该由每名武将各自看着眼前这一格临时决定；名单是回合开始算好的
    （见 `_raid_targets`），攻方这一回合就只打名单上的城，免得把兵往打不动的坚城上撞。
    **只挡 attack/strike，不挡 move**：兵的调动、绕路、占位都还要走。
    """
    gen = sim.generals[index]
    out = []
    attackable = sim.compute_attackable(gen) if gar is None else _attackable(sim, gen, gar)
    for cell in attackable:
        # 规则 0：**打城要有战略许可**——目标格是城池、又不在本回合的待攻名单里，就不打
        # （见 `raid_cities` 的说明）。走位不受此限。
        if (raid_cities is not None and sim.grid[cell[0]][cell[1]] == CITY
                and cell not in raid_cities):
            continue
        # 规则 1：这一刀我更可能先倒，不打
        if _blow_gate(sim, gen, cell, gar):
            continue
        # 规则 2：只剩 1 点移动力（打完就撤不了），要"守将死战不退时我仍然大概率赢"才启动——
        # 胜率按 `racing_fast` 精确算（守军 1 名 `probs`、2 名 `probs_1v2`），要 > `ATK_WIN_FLOOR`。
        # 多于 1 点移动力时不受这条约束（还能撤，撤了就不必赢）。
        if gen.move_points <= 1 and _attack_win_prob(sim, gen, cell) <= ATK_WIN_FLOOR:
            continue
        out.append(("attack", cell, None))
        # **偷袭**：打到第一回合结束就收手，守方因此**来不及撤**（见 `_do` / `_strike_hold`）。
        # 守军几名都出——单守将时正是这个战术的主场（磨掉一些血、换个人再上来磨，
        # 靠"守方撤不了"把突出在前的敌将一点点耗死），两名守将的格子同理。行动力不够 2 点跑不掉，不出。
        if gen.move_points > ATTACK_COST:
            out.append(("strike", cell, None))
    reach = sim.compute_reachable(gen) if gar is None else _reach(sim, gen, gar)
    for cell, steps in reach.items():
        if cell != gen.pos:
            out.append(("move", cell, (steps, carry_amount(sim, gen, cell))))
    # 这里**不产出 "eat"**：吃粮不进下游搜索，它由 `_eat_pick` 在 `plan_step` 里单独处理
    # （见那里的说明）。所以搜索的候选只有走位、强攻、偷袭三类。
    return out

# === 三、模拟规划：宽搜 + 剪枝，挑本回合该走的下一步 ===
class _Branch:
    __slots__ = ("sim", "real", "gain", "before", "seed", "tid", "last",
                 "last_gain", "kind", "parent", "front", "anchor_gen",
                 "anchor_members", "anchor_hurt0", "anchor_home", "effective_atk")

    def __init__(self, sim, real, gain, before, seed, tid=None):
        self.sim = sim            # 这个分支的局面副本
        self.real = real          # 真武将列表（与 sim.generals 同下标）
        self.gain = gain          # 累计收益
        self.before = before      # 本节点位置分
        self.seed = seed          # 这个分支的战斗随机种子（随机推演用）
        self.tid = tid            # 追踪用：这个节点在 trace.nodes 里的下标（不追踪时是 None）
        self.last = None          # 追踪用：这个节点**这一步**走的是什么动作
        self.last_gain = 0.0      # 追踪用：这一步本身赚了多少分（不是累计）
        self.kind = None          # 这一步的类型（move / attack）——`_chain_moved_gen` 与 `_landing_step` 要看
        # **这一步的强攻有没有战果**（击毙 / 逼退守军，见 `_do` / `_chain_has_atk`）。根节点没有
        # "这一步"，设 False。
        self.effective_atk = False
        # **锚定的敌方武将下标的集合**（见 `_anchor_pass`）：这棵树只搜"冲着集合里任一锚去"的走法，
        # 锚的"战场区域"每节点现算（他会撤退，区就跟着挪）。空集 = 不锚（走位树）。
        # **它沿链单调不增**：子节点只继承"放行了这一步"的那些锚（见 `_expand`），所以越走越聚焦。
        self.anchor_gen = frozenset()
        # **本节点所服务的那一个锚**（见 `_anchor_score`）：`anchor_gen` 里 B 项分最高的那个。
        # 只存这**一个**的账（`anchor_members` / `anchor_hurt0`），不在算分时逐锚遍历——算分比
        # 展开频繁得多，把"逐锚取最大"摊到建节点时更划算（见 `_expand`）。
        # **不取并集**：并集会把 `Σ(武力×体力)` 抬高、B 项跟着虚高，而各锚的账各有自己的基线。
        # `anchor_members` = 该锚在**根节点**上锁死的锚点区敌将下标（见 `_anchor_members`）。
        self.anchor_members = None
        # 该锚在根局面上的 `Σ(武力×体力)`（见 `_anchor_score`）：B 项取"现状 − 这个基线"，
        # 让各锚的分数从同一起点（0）起算——不然弱将锚天生少扣分、会挤掉强将锚的好链。
        self.anchor_hurt0 = 0
        # **各锚在搜索开始那一刻所在的格**（见 `_anchor_zone`）：{锚下标: 格}。整棵树共用同一份，
        # 让"旧战场"在新战场之外仍然有效——敌将退远了，链还能留在旧战场上收尾。
        self.anchor_home = None
        self.parent = None        # 父节点——`_landing_step` 要从 best 回溯出整条动作序列
        # 根节点定下的"哪些城算前线"名单（见 `_front_cells`）：整棵树**共用同一份**，
        # 所以据城分的前线档在一次搜索里不会变。只有根节点填，子节点从父节点继承。
        self.front = None

def _anchor_zone(sim, index, start_pos=None):
    """锚定 `index` 号（敌方）武将时，他的"战场区域" -> set；取不到就 `None`。

    区域 = 他**此刻**所在格 + 它的 4 邻，**并上**他**搜索开始那一刻**所在的格 + 它的 4 邻
    （`start_pos`，见下）。**他撤退了，此刻那一份就跟着挪到他新位置**——所以调用方必须在每个
    节点上现算（这正是"锚在将身上、不锚在格上"的意思）。

    **为什么要并上开局那一份**：链会追着撤退的敌将走。敌将退得很远时，那片**旧战场**上往往还有
    别人的仗在打（我方跟着进占、补刀留下的守军），而"追着新位置"的那份区已经够不着了——于是
    链上"跟着进入旧战场"的那几步就被 `_anchor_pass` 挡在门外，**这条链辛苦攒的收益就断在这里**。
    并上开局那一份，旧战场在新战场之外**仍然有效**，链可以继续在那边收尾。

    `start_pos` 是 `{敌将下标: 开局格}`（`_search_forest` 在根节点建一次、整棵树传下来）。
    不传时退化成"只有此刻那一份"（旧行为）。

    他阵亡了也照样返回（阵亡不挪窝，位置还是那一刻的）——那一仗的余波（补刀别的敌人、进占）
    仍绕着这片区域发生，链不该因为锚点没了就断掉。
    """
    if index is None or index >= len(sim.generals):
        return None
    zone = set(_NEIGHBORS[sim.generals[index].pos]) | {sim.generals[index].pos}
    if start_pos is not None:
        home = start_pos.get(index)
        if home is not None:
            zone |= set(_NEIGHBORS[home]) | {home}
    return zone

def _anchor_zones(sim, anchors, start_pos=None):
    """**这一节点**上、这些锚各自的战场区域 -> {锚下标: 区}（见 `_anchor_zone`）。

    **一个节点算一次、这一节点的所有候选共用**。为什么能这样：一个节点里，`sim` 是**这一节点
    专属的副本**（`_fork` 出来的），而展开时所有动作都落在**子节点的副本**上、**不改这个 `sim`**
    ——所以"敌将此刻在哪"在这整个节点的展开过程中**不会变**（只有 `_expand` 生成子节点时才动，
    而子节点有自己的 `sim`）。于是每个 `(节点, 锚)` 的区是恒定的。

    实测：原先 `_anchor_pass` 对**每一个** `(锚, 走法)` 都现算一次区，同一 `(节点, 锚)` 平均
    **重复算 88 次**。收进这里之后 `_search_forest` 每节点只算一次。
    """
    out = {}
    for a in anchors:
        z = _anchor_zone(sim, a, start_pos)
        if z:
            out[a] = z                                 # 区取不到（下标越界）就不进表 -> 该锚不认任何一步
    return out


def _anchor_pass(kind, gen_pos, move, zones):
    """这一步被**哪几个锚**放行 -> frozenset（空集 = 一个都不放行）。

    口径：走位看**出发格或落点**任一落在该锚的区内、
    强攻 / 偷袭看**目标格**落在区内。这里对集合里每个锚各判一次，**回的是通过的那些锚**——
    子节点的锚集合就是它（见 `_expand`），于是"这个动作还能从哪些战场角度继续"这件事
    一路带着走，不必等到下一层再去重。

    `zones` 是**本节点已算好**的 `{锚下标: 区}`（见 `_anchor_zones`）——这里只查、不再现算。
    """
    cell = move[1]
    atk = _is_atk(kind)
    ok = set()
    for a, zone in zones.items():
        if (cell in zone) if atk else (cell in zone or gen_pos in zone):
            ok.add(a)
    return frozenset(ok)

def _anchor_members(sim, index, player):
    """**根节点**上、锚点区里的敌将下标 -> frozenset（见 `_anchor_hurt`）。

    **在根节点锁定成员**，之后整棵树沿用这一份名单——这是有意的：区域随锚点移动而移动，
    若每节点现算"区里现在有谁"，那么某将被打退/移走时会突然掉出名单，B 项（`_anchor_hurt`）
    就出现**突变**（一次跳变几百点），排序跟着抖。锁死名单后，只跟踪这几名将的**现值**体力，
    分数连续变化——被磨血就平滑上升，不会因为"他挪出区了"而跳。
    """
    zone = _anchor_zone(sim, index) or ()
    return frozenset(i for i, g in enumerate(sim.generals)
                     if g.owner != player and g.pos in zone)

def _anchor_hot(sim, members, player):
    """A 项：**我方投送到锚点区的加权战力** -> 分（连续量，越大越该留）。

        Σ_{我方活将 g}  g.武力 × g.体力 × 距离衰减( g 到锚点区的最近通路步数 )

    距离衰减直接用 `PROB_WEIGHT`（0/1/2/3 步 = 1.0/0.5/0.35/0.21，>=4 算 0）——和概率场同一把尺子，
    不另拍一个衰减表。于是"贴着锚点区的人"全额计入、"还在两三步外赶路的人"按折计入、
    "在半个地图外的人"几乎不计。

    **它补的是排序键里唯一缺的那一维：展望。** `_anchor_score` 的另两项都是**回顾**的——
    `gain` 是"已经赚到的分"、B 项是"已经磨掉的血"——所以它们分不出这两种状态：
      * "这一刀砍下去有分，但砍完这个锚就没戏了"（回顾项很高、前景其实是 0）；
      * "这一步只是走位、没有分，但它是把兵送到位的**中继**，后面几步才兑现"（回顾项很低）。
    实测（局面库里某个局面、某次 plan_step 的第 2 层）：B 项把"砍一刀"的节点顶到 2120 分、
    而真正的最优链（要 6 步才兑现 755 分）排第 43 名——第 2 层就被 `ANCHOR_BEAM` 砍掉。
    换成这一项之后，那条链节点排到第 **1** 名。

    **为什么不是"布尔版"**（曾经是"有将能下刀就 +300"）：布尔量在一层里要么人人 300、要么人人 0，
    **天然无法在层内排序**——放大到 3000 也一样没用（这是它当年"影响分太少"的真因，不是量级问题）。

    **为什么是"投送战力"而不是"战力差"**（`我方投送 − 区内敌方`）：两者在实测里都把最优链顶到
    第 1 名，但"差"多一个减法、多一个要对齐量纲的常数；而锚点区内的敌方战力已经由 B 项
    （`_anchor_hurt` 的现值）表达了，再扣一遍是重复计账。所以这里只报我方的投送能力。

    **代价**：对"锚集合里每个锚"各算一次（锚区不同、衰减不同），每个锚还要对每名我方武将查一次
    `path_steps`（O(1) 查表）。比原来的布尔版贵，但仍不碰战斗推演；而且节点数比从前少得多
    （见 `_search_forest`），整体反而更快。
    """
    if not members:
        return 0.0
    zone = {sim.generals[j].pos for j in members
            if sim.generals[j].alive and sim.generals[j].owner != player}
    if not zone:
        return 0.0                                    # 区里的敌将都阵亡了：没什么可投送的
    total = 0.0
    for g in sim.generals:
        if not g.alive or g.exhausted or g.owner != player:
            continue
        d = min(path_steps(g.pos, c) for c in zone)   # 到这个区的最近通路步数
        if d >= len(PROB_WEIGHT):
            continue                                  # 太远（表外）：这一项按 0 算
        total += g.might * g.stamina * PROB_WEIGHT[d]
    return total

def _anchor_hurt(sim, members, player):
    """B 项：锚点区（**根节点锁定**的那几名敌将）的 `Σ(武力×体力)` -> 分（**越低越该留**）。

    `position_eval` 只认生死、**看不到体力**（见 `_roster_score`），所以"把对面磨到残血"
    在现有评分里完全不体现——只有真打死那一刻才有阶跃。这一项补上那个隐形维度：
    体力越低，返回值越小，`_anchor_score` 里做减法之后该节点分越高。

    成员在根节点锁死（`_anchor_members`），这里只取他们的**现值**：被磨血就平滑降下来，
    不会因为某将挪出区而突变。名单里的将全阵亡时该项为 0（`might×0`），正是"已经打完了"。
    """
    total = 0
    for j in members:
        g = sim.generals[j]
        total += g.might * max(0, g.stamina)          # 阵亡者 stamina <= 0 -> 自然归 0
    return total

def _anchor_term(sim, members, hurt0, player):
    """一个锚对一个节点的贡献 -> 分（`_anchor_score` 里除 `gain` 之外的那一坨）。

        `ANCHOR_HOT_W × _anchor_hot(...) − ANCHOR_HURT_W × (_anchor_hurt(...) − hurt0)`

    单独提出来，是因为"多锚共享一个节点"时要**逐锚比这个值、留最大的那个**（见 `_best_anchor`）。
    """
    if members is None:
        return 0.0
    return (ANCHOR_HOT_W * _anchor_hot(sim, members, player)
            - ANCHOR_HURT_W * (_anchor_hurt(sim, members, player) - hurt0))


def _best_anchor(sim, anchors, player, members_of, hurt0_of):
    """`anchors` 里**贡献最大**的那个锚 -> (members, hurt0)（见 `_anchor_term`）。

    一个节点可以同时服务多个锚（"落在任一锚区内"的走法只生成一个节点，见 `_anchor_pass`），
    但**只存这一个**锚的账：`_anchor_score` 要按它算分，而算分比建节点频繁得多（每层 `_narrow`
    都要排一遍），逐锚遍历摊在建节点时更划算。

    **取最大而不是求和 / 取并集**：求和会让"服务多个锚"的动作凭空多拿分（集合大小成了隐藏加分项）；
    并集则会把 `Σ(武力×体力)` 抬高、B 项跟着虚高（各锚的账各有自己的基线，混在一起没有意义）。
    取最大 = "按最有利的那个战场角度评价这个局面"，与单锚时的量纲完全一致。

    空集（走位树）或取不到时回 `(None, 0)`——`_anchor_score` 见到 `members is None` 就只按 `gain` 排。
    """
    if not anchors:
        return None, 0
    best, best_term = (None, 0), None
    for a in anchors:
        m = members_of[a]
        t = _anchor_term(sim, m, hurt0_of[a], player)
        if best_term is None or t > best_term:
            best_term, best = t, (m, hurt0_of[a])
    return best

def _anchor_score(br, player):
    """锚点林 `_narrow` 的排序键 -> 分（越大越该留，见 `ANCHOR_HOT_W` / `ANCHOR_HURT_W`）。

        gain + [A 项] − ANCHOR_HURT_W × (本锚现状 − 本锚根局面)

    那一坨由 `_anchor_term` 算，**用节点自己存的那个锚**（`br.anchor_members` / `br.anchor_hurt0`）
    ——多锚共享节点时，存的已经是"贡献最大的那个锚"（见 `_best_anchor`），所以这里不必再逐锚比。

    **B 项必须取"相对本锚根节点的增量"，不能取绝对值**：一片林里各锚的成员不同，`Σ(武力×体力)`
    的**基线**也天差地别（锚一个弱将，B 天生就小；锚一个许褚，B 天生就大）。拿绝对值跨锚比较等于
    拿两把不同起点的尺子比长短——弱将锚的节点会**凭空**排到前面，把强将锚的好链挤掉（这正是
    "N 锚共享名额"最初带来的退化：实测第 4/6/15 行的长链就是这么丢的）。改成增量之后，每个锚的
    分数都从自己的 0 基线起算，含义也回到本来的意思——"**本锚**被磨掉了多少血"。
    """
    members = br.anchor_members
    if members is None:
        return br.gain
    return br.gain + _anchor_term(br.sim, members, br.anchor_hurt0, player)


def _strike_hold(battle):
    """**偷袭专用**的攻方收手钩子：**整场进攻只砍这一刀**，砍完就撤。

    偷袭的用法见 `_do` 的说明。原理是真实 `Battle` 的状态机**每回合打完，先问攻方"接着打还是
    退"、再问守方**（`CHOOSE_ATK -> CHOOSE_DFD`）——所以攻方在这里说"退"，**守方根本没机会被
    问到**，也就**撤不了**（它只能被动挨这一刀）。

    **判据是"这一刀砍过没有"，不是"打了几回合"**（`battle.struck`）：

      * 用 `round` 判是错的——`round` 一换守将就归零（照真实 `begin_fight`），于是"第一刀砍倒
        第一位守将、轮到第二位开打前"那次询问会看到 `round == 0`、误判成"还没打过"，攻方就会
        接着砍第二刀，违反"只砍一刀"。`struck` 一置 True 就不再清，所以第二刀一定砍不出去。
      * 攻方**付不起撤退费**（`ATK_RETREAT_COST`）时不强制——真对局里那时根本没有撤退按钮，
        只能接着缠斗（`Battle.can_retreat` 就是这么判的），硬说"退"会和下游对不上。
      * 还没交过手（`struck` 还是 False）时按常规判——偷袭的意图是"打一下再跑"，不是到了就掉头。
    """
    if battle.struck and battle.can_retreat():
        return False                                  # 这一刀已经砍过：说"收手"-> 攻方撤退
    return atk_should_hold_fast(battle)


def _do(sim, gen, kind, cell, info, rng_seed):
    """在副本上真的走一步：走位 / 吃粮 / 强攻 / 偷袭 -> **这一步的强攻有没有战果**（bool）。

    返回值只对强攻 / 偷袭有意义：**守军是否被击毙、或被逼退离开了这一格**（见 `_chain_has_atk`，
    用它筛锚点林的最优链）。走位 / 吃粮一律回 `False`。

    **只改 `sim`**（除这个回值）：强攻的后果（打死的守将、被逼退的、攻方就地进占、阵亡）都由
    `resolve_assault` 直接落在 `sim` 上了，调用方（`_expand`）读改动后的局面即可。

    `"eat"` 这一支搜索里其实用不到（吃粮由 `_eat_pick` 在 `plan_step` 开头就定掉、不进搜索树），
    留着是为了和 `Game` 的三类动作对齐、也让这个函数自成一份"一步怎么走"的完整说明。

    走位的 `info` 是 `(步数, 搬几石粮)`——**粮数不在这里算**，它是 `_moves` 生成候选时就带上的
    （见 `carry_amount`），真落实时 `apply_step` 也照抄同一个数，两边不会各算一遍。

    **`"strike"`（偷袭）与 `"attack"` 的唯一区别是攻方的收手钩子**：attack 用常规的
    `atk_should_hold_fast`（打到它自己想收手为止），strike 用 `_strike_hold`（**打完第一回合
    就退**）。有了这条，"打一下就跑"就成了一条**能在搜索里被评估**的走法——它磨掉守将一些血而不
    让守将撤走，于是可以换个人再磨，反复消耗突出的敌将。落了地也一样（见 `apply_step` 把
    `strike` 传下去）。
    """
    if kind == "move":
        steps, carry = info
        picked = sim.take_grain(gen.row, gen.col, carry) if carry > 0 else 0
        gen.row, gen.col = cell
        gen.move_points = max(0, gen.move_points - steps)
        if picked:
            sim.add_grain(cell[0], cell[1], picked)
        return False
    if kind == "eat":
        sim.take_grain(gen.row, gen.col, info)
        gen.move_points = max(0, gen.move_points - info)
        gen.add_stamina(info * GRAIN_HEAL)
        return False
    # **战前站在这一格上的守军**：打完回来看"位置/生死变了没有"。
    # **不能拿 `resolve_assault` 的返回值当判据**——它第 2 项 `driven` 的名字是误导的：那是
    # "被打掉血、人还活着"（`tactics._mark_driven` 只要 `stamina < start` 就记一笔，**攻方撤退时
    # 也照记**），**不是**"被逼退"。实测拿它当"有战果"，100% 的强攻都算命中，等于没筛。
    #
    # **有效战果 = 守军战后"死了、或已不在这格上"**：阵亡（`not alive`）或被逼退（`pos != cell`）。
    # 这一格被清空、攻方就地进占也自然含在内。只掉血、人还站在原地的**不算**。
    defenders = [g for g in sim.generals_at(*cell) if g.owner != gen.owner]
    # 钩子取自真实对局那一套（攻方的收手、守方的点将与撤退），所以搜索里这一仗的攻守决策
    # 与实战一致。**三处用简化版**（`ai_should_hold_fast` / `ai_pick_retreat_fast` /
    # `atk_should_hold_fast`，见各自函数的说明），它们比完整版便宜一个量级——搜索里这几个
    # 钩子每回合都要问上千次，是这一整块最贵的地方。`strike` 把攻方那一个换成 `_strike_hold`。
    should_hold = _strike_hold if kind == "strike" else atk_should_hold_fast
    #
    # **行动力不在这里扣**：强攻的两笔账（`ATTACK_COST` + 没进占时的 `ATK_RETREAT_COST`）
    # 都由 `tactics._simulate` 结清，理由见那里——关键是**扣款必须发生在"打"之前**，
    # 那一仗里的 `can_retreat` 才看得到攻方付完冲锋费之后还剩多少行动力（照真对局的顺序）。
    resolve_assault(
        sim, gen, cell, random.Random(rng_seed),
        should_hold, defense.ai_pick_defender,
        defense.ai_should_hold_fast, defense.ai_pick_retreat_fast)
    return any((not d.alive) or d.pos != cell for d in defenders)

def _chain_moved_gen(br):
    """从 `br` 往上，**这一串连续走位**里已经派谁走过 -> set（真武将）。

    一路往上回溯，只要那一步是走位（`kind == "move"`）就收下它的武将；**撞上别的动作就停**——
    强攻 / 吃粮把链断开了，之前那段的历史不再算数（"甲走 -> 打一仗 -> 甲再走"是正常的，
    不等于"甲在一段走位里连着挪两格"）。

    用途见 `plan_step` 的展开循环：同一段走位链上不放同一名武将进来两次——一层 = 一名武将走一步，
    他再走就是同一件事摊成了两层，白占一个节点名额。
    """
    moved = set()
    cur = br
    while cur is not None and cur.kind == "move" and cur.last is not None:
        moved.add(cur.last[0])
        cur = cur.parent
    return moved

def _expand(br, index, move, player, passed, members_of, hurt0_of):
    """在 br 的副本上走 index 号武将的 move，回一个新分支。

    `passed` = **放行这一步的那些锚**（`_anchor_pass` 的返回值，见 `_anchor_pass`）：它直接成为子节点
    的 `anchor_gen`。于是"这个动作还能从哪些战场角度继续"一路带着走——**多锚命中同一步时只生成
    这一个节点**，重复从源头就没了（不必等事后再去重）。集合沿链单调不增（子集），越走越聚焦。

    `members_of` / `hurt0_of` 是各锚的账（根节点定死），用来给子节点挑出"贡献最大的那个锚"
    （`_best_anchor`）——只存它一个，见那里的说明。
    """
    sim = _fork(br.sim, br.sim.generals)
    gen = sim.generals[index]
    kind, cell, info = move
    seed = child_seed(br.seed, gen, cell)             # 子节点的战斗随机种子（和"动的是谁"绑定）
    before_gain = br.gain
    effective_atk = _do(sim, gen, kind, cell, info, seed)
    # **分按 `position_eval` 算**（不把本方行动力清零）。锚点林是"逐步走、逐步比"的搜索，
    # 而 `position_eval` 会把"这一步**花掉的行动力**"自然带进局面（不受控城池的到达回合读
    # `move_points`，见 `_arrival_turn`）——花掉行动力换个更前的站位，正是这一步想换的东西，
    # 所以让它进 gain 比抹掉它更直白。根节点参照分同口径（见 `plan_step`），`gain` 的望远镜
    # 求和仍然自洽：`gain = position_eval(节点) − position_eval(根)`。
    after = position_eval(sim, player, front=br.front, mode=MODE_FOREST)
    # 每一步的收益**一律**取局面分的差分（走位 / 吃粮 / 强攻同一口径）。强攻真正值钱的地方在于
    # **打完之后的局面**（逼退守将、打开通路、歼灭），那些本来就在 `position_eval` 里。
    # （曾经这里还有一笔"从城里出发进攻就罚分"，那个旋钮常年是 0、等于没生效，已删——真要恢复
    # "别把兵从城里拉出去野战"这个意思，就在这一步按"出发格是不是城池"再从 `gain` 里扣一笔。）
    gain = br.gain + (after - br.before)
    br2 = _Branch(sim, br.real, gain, after, seed)
    br2.last = (br.real[index], kind, cell, info)     # 这一步**本身**的动作（追踪显示用）
    br2.last_gain = gain - before_gain
    br2.kind = kind
    # **这一步的强攻有没有战果**（击毙 / 逼退守军，见 `_do`）：`_chain_has_atk` 用它筛最优链。
    # 走位 / 吃粮恒为 False。
    br2.effective_atk = effective_atk
    br2.front = br.front                        # 整棵树共用根节点那份前线名单（见 `_front_cells`）
    br2.anchor_home = br.anchor_home            # 整棵树共用"各锚开局格"（见 `_anchor_zone`）
    # **锚集合**：这一步放行的那些锚（子集，沿链单调不增）。走位树不锚人 -> 空集合。
    # **对方的账只留贡献最大的那一个**——子节点在自己的局面上重新挑（位置变了，最优的锚也可能换），
    # 不是照抄父节点的。
    br2.anchor_gen = passed or frozenset()
    br2.anchor_members, br2.anchor_hurt0 = _best_anchor(sim, br2.anchor_gen, player,
                                                        members_of, hurt0_of)
    br2.parent = br
    return br2

def step_text(game, step):
    """把 offense 的一个 step 译成人能读的一句（供追踪 / 测试台显示）。"""
    if step is None:
        return "（不动了，收工交回合）"
    gen, kind, cell, info = step
    where = game.describe(*cell)
    if _is_atk(kind):
        foes = [g.name for g in game.generals_at(*cell) if g.owner != gen.owner]
        move_word = "偷袭" if kind == "strike" else "进攻"
        return f"{gen.name} {move_word} {where}（守军：{'、'.join(foes) or '无'}）"
    if kind == "eat":
        return f"{gen.name} 吃粮 {info} 石（{where}）"
    return f"{gen.name} 走到 {where}"


def _in_move_mode(game, player):
    """本回合**是否已经进过走位模式** -> bool（见 `_set_move_mode` / `plan_step`）。

    一旦本回合有一次 `plan_step` 落到**走位计划**（锚点林没有正收益），就置上；之后本回合余下
    的 `plan_step` **直接发计划、不再搜锚点林**。

    **失效口径**：挂在 `game` 上、按 `turn` + `player` 判断——换回合或换行动方自然作废，
    不必谁去清。
    """
    rec = getattr(game, "_move_mode", None)
    return bool(rec) and rec.get("turn") == game.turn and rec.get("player") == player


def _set_move_mode(game, player):
    """本回合进入走位模式（见 `_in_move_mode`）。"""
    game._move_mode = {"turn": game.turn, "player": player}


def _narrow(nodes, beam, key=None):
    """把这一层展开的节点收成下一层的 frontier：按 `key` 排序、留前 `beam` 条。

    `key` 是排序键（`None` = 按累计收益 `-b.gain`）。锚点林传 `_anchor_score`——它把"后续有没有
    潜力拿高分"也算进去（见 `ANCHOR_HOT_W` / `ANCHOR_HURT_W`），因为长链的价值集中在链尾那一刀，
    中间的准备步按纯 `gain` 排会被系统性砍掉。**只有排序用 `key`；节点自身的 `b.gain` 不变**
    （`best` 仍按真实 gain 认）。

    **没有任何保底**。历史上曾有三条，都已删：

      * **首层的强攻 / 偷袭一律留下、不占名额**（`keep_all`）：`_landing_step` 现在从 best 那条链里
        **挑一步**落盘（不是只落链首），想打的那一刀要么就在 best 链上被整条链一起捞住，要么它
        没能让 best 排到前面——首层单独留个名额救不回后一种。
      * **每个首层节点至少留一条链**（`root1`）：理由同前；"首步白搜"的代价已被"best 按整条链的
        价值选、落盘又从整条链里挑"抵消。它顺带覆盖的"每个锚至少活一条"随之取消——那是**有意的**，
        因为"多锚"现在不再各占一个根（见 `_search_forest`），而是**共享节点、各锚的账取最大**
        （见 `_best_anchor`），所以"某个锚整层被挤光"不再是失误，只是这个锚在本层竞争不过别人。
      * **多锚产生的重复节点**：从前每个锚各有一个根，同一个动作会被多个锚的区各放行一次、被
        展开成多个完全相同的节点（实测只有 66% 的名额装了不同的动作）。现在一个动作在展开时只
        生成**一个**节点、锚集合取并集（见 `_anchor_pass`），重复从源头就没有了，不必事后去重。

    `beam=None` 表示全留（当前无人这样调用，留作接口）。
    """
    sorter = key or (lambda b: -b.gain)
    nodes.sort(key=sorter)
    return nodes if beam is None else nodes[:beam]

def _eat_pick(game, player):
    """这一回合要不要吃粮 -> 那一步 (武将, "eat", 格, 石数)；不吃就是 None。

    吃粮是**独立的一档**（在 `plan_step` 里先于搜索处理，且一步只吃一次）：进了这一档就**不再把
    "吃粮"当候选丢进搜索**（搜索的候选只有走位与强攻两类）。

    **该不该吃，按"增益/代价"算**（这是相对旧版的关键改动——旧版看的是"吃完补不满就吃"，
    没有和粮的价值比过）：

      * **增益（吃粮换来的战力）** = `该将武力 × 实际回的血`。回的血按 `add_stamina` 的口径算
        （夹回上限），所以吃得过满时多余的那几石不算增益。除以石数得**单位增益**（每石换来多少战力）。
      * **代价（吃掉这批粮，粮草分要少多少）** = 该格粮的**单位价值**，见
        `tactics.grain_unit_worth`：取该格上我方**最佳接粮人**的效率（`GRAIN_HEAL × 衰减^步 × 武力 ×
        归属概率`）。**用最佳接粮人而不是吃粮者自己**：粮是"这一格的一份资源"，吃掉它损失的是
        "这格粮本来能换到的最大战力"——如果那位最佳接粮人比我强/比我近，我去吃就是亏。
      * **增量** = 单位增益 − 单位代价。**只有增量 > 0 才进这一档**；多个候选之间按**单位增量**
        从大到小排（每石性价比最高的先吃）。

    **几石那一口**：正常情况下沿用旧规矩——**从大吃起，挑第一个"吃完仍补不满"的档**，避免把体力
    顶过上限白扔粮。**例外**：当前体力在 `[上限−GRAIN_HEAL, 上限)` 之间（就是 `91~99` 这种"再吃一石
    就满"的当口）时，旧规矩会把这位武将整个排除在外（哪一档都会吃满），这里破例**只吃 1 石**、
    按**实际回血**计增益——只吃 1 石是因为这种将最多也就差 10 点体力，再多吃纯属浪费（既不回更多血，
    又白扣行动力）。上面那个"单位增益"用的就是**实际回血**，所以"最后一石有折损"的情形已被算进
    性价比里（例如体力 72 吃 3 石会折损，于是只吃 2 石）。

    只在 `plan_step` 开头调一次；`own` 概率场在这里现推一份（不吃时不做，省掉这笔钱）。
    """
    own, _ = prob_field(game)                          # 归属概率场（粮草价值要用）
    best = None
    for gen in _live(game, player):
        if gen.exhausted:
            continue
        amounts = game.eat_amounts(gen)               # 空 = 这格没粮 / 没行动力 / 已动完
        if not amounts:
            continue
        gap = gen.stamina_cap - gen.stamina           # 还差多少到上限
        if gap <= 0:
            continue                                  # 满血：不需要吃
        # 该吃几石、每石算几点体力：口径与 `_grain_score` 完全一致（见 `tactics._grain_capacity`），
        # 再受"这一口最多吃几石"（粮 / 行动力 / GRAIN_EAT_MAX）约束。
        want, _pts = _grain_capacity(gap)
        top = min(want, max(amounts))
        if top <= 0:
            continue
        # 单位增益：实际回的血（夹回上限）折算的战力，再除以石数。
        healed = min(top * GRAIN_HEAL, gap)           # `add_stamina` 会把体力夹回上限
        gain_unit = gen.might * healed / top
        cost_unit = grain_unit_worth(game, own, player, gen.pos)
        delta = gain_unit - cost_unit
        if delta <= 0:
            continue                                  # 吃了不划算：留给搜索 / 留给别人
        if gap < GRAIN_HEAL and gap * gen.might < 150:
            continue                                  # 体力90以上的，只给强力武将留一点充满的机会
        if best is None or delta > best[0]:
            best = (delta, gen, top)
    if best is None:
        return None
    _delta, gen, top = best
    return (gen, "eat", gen.pos, top)

def _dfd_retreats(sim, index, cell, player):
    """这个局面上、`index` 号我方武将打 `cell` 时，`cell` 上的守将能撤到哪几格 -> set。

    只用来做"退路有没有被堵"的比较（见 `_landing_step`）：借用 `SimBattle.retreat_paths`，
    和真实对局 / `resolve_assault` 里算退路的是**同一段代码**。
    """
    defenders = [g for g in sim.generals_at(*cell) if g.owner != player]
    if not defenders:
        return set()
    battle = SimBattle(sim, sim.generals[index], defenders, None, cell)
    battle.dfd = defenders[0]
    return set(battle.retreat_paths())

def _legal_at_root(root_sim, step, player):
    """这一步在**根局面**上做得了吗？（做不了，`apply_step` 就是空操作。）

    链上的第 i 步是在第 i-1 步推算出来的局面上生成的，所以越深的步越可能"在根局面上还不成立"
    （那名武将还没走过去、落脚格还占着人、移动力也不够）。而 `map_step` **一次只落实一步**、
    落实完立刻重新规划——所以返回的那一步必须在根局面上就合法。

    这一条非有不可：返回一步非法的动作，`apply_step` 什么都不会做 -> 局面不变 -> 下一帧又规划出
    同一个结果 -> **原地空转**（实测过：一步非法就空转上千次，整局卡死）。

    **走位还多查一条"粮够不够搬"**：这个动作带着"搬几石"（见 `carry_amount`），而那是在它的**生成
    局面**上算的。若它的出发格在根局面上没那么多粮（多半是前面某步已经先把粮搬走了），照搬就会
    搬空——真落实的手感与搜索里推演的对不上。所以粮不够就判它**在根局面上做不了**，由调用方
    回退（见 `_landing_step`）。
    """
    gen, kind, cell, info = step
    if not gen.alive or gen.exhausted or gen.owner != player:
        return False                                  # 人没了 / 行动力用光
    if _is_atk(kind):
        return cell in root_sim.compute_attackable(gen)
    _steps, carry = info
    return (cell != gen.pos and cell in root_sim.compute_reachable(gen)
            and root_sim.grain_at(*gen.pos) >= carry)   # 出发格的粮还够搬那么多

def _chain_of(br):
    """从 `br` 往上回溯到根，返回这条链的节点序列 `[c1, c2, ...]`（根不在内）。

    `br` 是根或链为空时返回 `[]`。`_landing_step` 要把一条链原样摊开，摊法必须
    一致（都是从"选中节点的父节点"往上走），所以提到这里只写一份。
    """
    chain = []
    cur = br
    while cur is not None and cur.parent is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()                                   # [c1, c2, ...]
    return chain


def _chain_has_atk(br):
    """这条链（`br` 一路到根）里有没有**打出了战果**的强攻 / 偷袭 -> bool（见 `_search_forest` 的收尾）。

    锚点树收尾要用它筛掉"全程走位"的链：那类链是走位树的活，锚点树交出来就是抢邻居的饭碗。

    **只认"有效战果"**（`effective_atk`，见 `_do`）——守军**阵亡、或被逼退离开这一格、
    或这一格被清空进占**才算。只掉血、人还站在原地的**不算**：那种链在 `position_eval` 里几乎
    看不见（将领分只认生死、不认血），是一条**假收益链**——它其实是"走位链里夹了一刀"，
    交出去等于用锚点林的名义送一条走位链，正好是这条筛选想挡的事。

    **对 `strike`（偷袭）的影响要说清楚**：偷袭单看**自己那一步**几乎打不出战果（只砍一刀就撤），
    但它的设计用途恰恰是**给链上后面的强攻铺垫**——先削一刀（守方还撤不了），后面某一步 `attack`
    收掉。实测（5 局菊vs菊、28 万条被考察的链）**落地的链里 32% 含 strike，其中 96.8% 正是
    "strike 在前、战果在后"**；而"只有 strike、交不出战果"的落地链是 **0 条**。所以这条筛选
    挡掉的是"纯磨血、交不出战果"的链（占含 strike 链的 56.7%），**不伤铺垫型偷袭**。

    一趟往上走，最坏 O(链长)（链长被 `ANCHOR_DEPTH` / 行动力兜住，实测平均不到 2）。
    """
    cur = br
    while cur is not None and cur.parent is not None:
        if cur.effective_atk:
            return True
        cur = cur.parent
    return False


def _landing_step(best, root_sim, player):
    """把 `best` 那条链翻译成"**现在该落地的那一步**"。

    链 = 从根到 `best` 的动作序列（`c1 -> c2 -> ... -> ck`）。旧做法是返回链的第一层（`best.first`），
    那等于认定"链的价值就在第一步"。可搜索真正想拿下的通常是链里的**第一刀强攻**——前面那些走位
    不过是把它送上去、或把守将的退路堵上。所以选哪一步落，分两种情形：

      * **链里有强攻**：默认落**第一个 attack**，两种例外改落它前面的一步：
          1. **这一刀的武将自己先动过** —— 这一刀直接落不了地（他还没到位置），得先把他送上去，
             落**这名武将的第一条移动**；
          2. **前面某一步堵了守将的退路** —— 那正是这一刀能"歼灭"而非"打残"的原因，不先把路堵上
             链的价值就没了，落**那条堵路动作**。
      * **链里全是走位**：落**单步收益最大的那一步**（`last_gain` 最高的）——没有强攻时，链的收益
        就是这几步走位各自挣来的，哪一步最值钱就落哪一步。

    **落到根局面上必须合法**：链上第 i 步是在第 i-1 步推算出来的局面上生成的，越深的步越可能
    "在根局面上还不成立"（那名武将还没走过去、落脚格还占着人、移动力不够）。而 `map_step` **一次
    只落实一步**、落实完立刻重新规划，所以返回的那一步得现在就做得了。**选中的那一步不合法时，
    直接落 `c1`**——`c1` 就是从根局面上生成的，一定合法；不在这里逐步往回试（那要多摊几趟判断，
    而且试出来的步往往已经不是链想要的那一步了）。

    链为空（`best` 就是根）时返回 `None`：这一回合不动。
    """
    chain = _chain_of(best)
    if not chain:
        return None                                   # best 就是根：这一回合不动

    k = next((i for i, b in enumerate(chain) if _is_atk(b.kind)), None)
    if k is None:
        # 链里没有强攻：落单步收益最大的那一步。
        want = max(range(len(chain)), key=lambda i: chain[i].last_gain)
    else:
        gen = chain[k].last[0]                        # 这一刀是谁砍的（真武将）
        index = chain[k].real.index(gen)
        cell = chain[k].last[2]
        want = k
        # 例外 1：这一刀的武将在砍之前先动过 -> 落"他的第一条移动"。
        for i, b in enumerate(chain[:k]):
            if b.kind == "move" and b.last[0] is gen:
                want = i
                break
        else:
            # 例外 2：前面某一步把守将的**退路堵了** -> 落"那条堵路动作"。
            # 逐步施加 chain[:k]，看哪一步让守方的可退落脚点**变少**（少一个都算堵上了）。
            states = [root_sim] + [b.sim for b in chain[:k]]
            prev = _dfd_retreats(states[0], index, cell, player)
            for i in range(1, len(states)):
                cur = _dfd_retreats(states[i], index, cell, player)
                if prev - cur:
                    want = i - 1
                    break
                prev = cur

    # 落得下去就落它；落不下去就落第一步（`c1` 一定合法）。
    step = chain[want].last if _legal_at_root(root_sim, chain[want].last, player) else chain[0].last
    # **落地后处理**：走位那一步顺路带的粮，带多少粮草分更高（见 `_pick_carry`）。
    gen, kind, cell, info = step
    if kind == "move":
        # 那名武将在副本局面里的下标：从这条链节点的**真武将表**上取（`real.index`，根表与副本同序，
        # 见 `_fork`）。**不能传武将对象**——副本里的不是同一个对象，`is` 对不上（见 `_pick_carry`）。
        idx = chain[want].real.index(gen)
        step = (gen, kind, cell,
                (info[0], _pick_carry(root_sim, idx, kind, cell, info, player)))
    return step

def _gather_anchors(sim0, player):
    """这一回合要锚定的敌方武将下标 -> [i, ...]（锚点林的锚集合，见 `plan_step`）。

    只取**活着的敌方武将**：阵亡的没有"战场"可言（`_anchor_zone` 会退化成一个点）。
    下标直接用于 `sim.generals`——`_fork(game, game.generals)` 保证 sim 与真武将表**同序同下标**。

    **同格的两个敌将都留着，不再随机舍弃一个**。从前每个锚各起一个根，叠在一格上的两员将
    "锚点区完全相同"，各自的树会逐节点展开出一模一样的链（"孪生树"，纯白烧算力），所以留一个
    就够。现在**只有一个根、锚集合里各锚共享节点**（见 `_search_forest` / `_anchor_pass`）：叠在
    一格上的两个锚区确实相同，但它们只是往同一个集合里多放一个元素——不会各长一棵树，也不会
    重复展开，**不必**再牺牲一个。而且他俩是不同的人：一个撤了、死了、被磨血，另一个都还在，
    B 项的账（`_anchor_members` 按锚分别算）也不一样，留着更准。
    """
    return [i for i, g in enumerate(sim0.generals) if g.alive and g.owner != player]


def _can_enter(sim, gen, city, gar):
    """`gen` 这一回合**能不能踏进** `city`（城里可以有敌军——那正是要打的目标）-> bool。

    BFS，预算 `gen.move_points`，4 邻。**只有敌军挡路**——中途的格子上有敌方武将就走不过去
    （和引擎的 `can_transit` 同一条规矩）；**终点 `city` 例外**，因为踏进去就是发起进攻
    （引擎里 `compute_attackable` 管的就是这件事）。**己方站了几个人一概不管**：引擎明确
    "己方满了也能穿过"（`can_transit` 的注释：判终态），所以两名自家兵堵在路口**不影响**能否
    走到——最多影响"能不能停在那儿"，而那是 `can_stop` 的事，与本函数无关。

    为什么不用 `path_steps`：那是**忽略占位的最短路**，看不见"路被敌军挡住"，于是"这一回合
    够得着"会被高估。这个函数每个回合只算一次（见 `_raid_targets`），BFS 那点开销可以忽略，
    就按真实走法判。
    """
    if city == gen.pos:
        return True                                   # 就站在城里（行动力耗尽也算——他没得走）
    if gen.exhausted:
        return False                                  # 行动力用光、又不在城里：来不了
    budget = gen.move_points
    seen = {gen.pos}
    q = deque([(gen.row, gen.col, 0)])
    while q:
        r, c, d = q.popleft()
        if d >= budget:
            continue
        for nb in _NEIGHBORS[(r, c)]:
            if nb in seen or sim.grid[nb[0]][nb[1]] == OBSTACLE:
                continue
            others = gar.get(nb, ())
            if any(g is not gen and g.owner != gen.owner for g in others):
                if nb != city:
                    continue                          # 有敌军挡路：过不去（终点除外）
            seen.add(nb)
            if nb == city:
                return True
            q.append((nb[0], nb[1], d + 1))
    return False


def city_raid_targets(sim0, player):
    """**城池战略盘点** -> [(城格, 守军战力 A, 我方攻入战力 B), ...]（不排序）。

    一个回合开始时过一遍**站有敌方武将的城池**，先粗判"这一座打不打得起"，供上层挑目标。
    逐城两个量：

      * **A = 守军战力**：`Σ 武力 × 守城加成后的体力`（`tactics.sigma`——守方站在这一格上，
        那 1.2 倍加成已经算在 A 里了，所以这里乘的是**额外的**余量比例，不是把守城加成算两遍）；
      * **B = 我方攻入战力**：这一回合**真能踏进这座城**的我方武将的 `Σ 武力×体力`
        （**不加**守城加成——他们是攻方，不站在这格上）。"能踏进"按**真实走法**判
        （见 `_can_enter`：中途的敌方格和己方满员都算数，只有终点可以是敌格）。

    **门槛**：`B > A * RA_EDGE_RATIO` 才把这座城记进名单——要的是"**留有余量**地打得下"，
    不是平手就行：推演里的运气、守方点将与撤退都会吃掉一点优势，平手等于赌。

    **为什么放在回合开始算一次**（上层在 `_raid_targets` 里缓存）：它是"这回合的战略态势"，
    不该随搜索自己摆出来的局面一变再变；而且它是**粗判**（不看姿态分、不算胜率），
    只用来**圈定值得细看的目标**，真正的取舍交给搜索。

    `sim0` 传的是**根局面**（或它的副本）——只用得到武将的位置/体力/行动力，不写任何字段。
    """
    garrison = _garrison(sim0)
    out = []
    for cell, gens in garrison.items():
        defenders = [g for g in gens if g.owner != player]
        if not defenders:
            continue                                     # 没驻敌的城不必盘（本函数只问"打不打得起"）
        if sim0.grid[cell[0]][cell[1]] != CITY:
            continue                                     # 只看城池
        a = sigma(sim0, defenders, cell)
        b = sum(g.might * g.stamina for g in sim0.generals
                if g.alive and g.owner == player and _can_enter(sim0, g, cell, garrison))
        if b > a * RA_EDGE_RATIO:
            out.append((cell, a, b))
    return out


def _raid_targets(game, player):
    """**本回合的待攻城池名单**（见 `city_raid_targets`）-> [(城格, A, B), ...]。

    一个回合**只盘一次**（首次问到时算，之后整个回合沿用），键是 `turn` + `player`——
    照抄 `_in_move_mode` 那套"挂在 `game` 上、换回合或换行动方自然作废"。
    理由：这是**回合开始那一刻的战略态势**，不该随本回合棋子越走越少而变（一支部队动过之后
    行动力就没了，再算一遍"还能不能攻进去"只会越来越悲观，没有意义）。

    只读局面（位置/体力/行动力/地形），不写任何字段，所以直接读真 `game` 即可、不必 `_fork`。
    """
    rec = getattr(game, "_raid_targets", None)
    if rec is None or rec.get("turn") != game.turn or rec.get("player") != player:
        rec = {"turn": game.turn, "player": player, "list": city_raid_targets(game, player)}
        game._raid_targets = rec
    return rec["list"]


def _search_forest(sim0, real0, player, seed0, front, *,
                   root_before, anchor_gens, raid_cities=None):
    """搜**一片锚点林** -> best 节点。`anchor_gens` **必须非空**。

    `root_before` 是**根节点的参照分**（`plan_step` 算的根局面 `position_eval`）：`gain` 量的是
    "比它高多少"，所以它**定义**了"什么算收益"。必传，没有默认值。

    **锚集合挂在根上、各锚共享节点**：只搜"落在集合里任一锚区内"的走法（挪到某名将边上 /
    从边上撤 / 打他 / 追打他撤退后的新位置，见 `_anchor_pass`）。一个动作只生成**一个**子节点，
    它的锚集合 = 放行它的那些锚，于是**重复从源头就没了**（从前每个锚各一个根，同一动作会被
    各展开一遍，实测只有 66% 的名额装了不同的动作），也不再有"某个锚整层被挤光"这种失误。

    **为什么并成一片林**：从前是 N 棵独立树、各自搜到底，最后只挑一棵的最优链落地——那 N-1 棵
    的搜索量**全是陪跑**（实测整局 4668 次锚点树搜索，落地只取 208 次）。并成一片之后，同一层
    的所有节点（不分锚）放进**同一个 `_narrow`**、共享 `ANCHOR_BEAM` 个名额：省算力，且
    **更容易找到最优解**（名额是全局的，好东西无论属于哪个锚都留得下来）。

    **收窄**：`ANCHOR_BEAM`（每层名额）/ `ANCHOR_DEPTH`（深度上限，`None` = 靠行动力耗尽自然收敛）。
    **每节点的候选全部展开**（不再截断、也没有排序分——见 `ANCHOR_BEAM` 上面那段实测）。
    层间排序键是 `_anchor_score`（gain + A项 − B项）。
    **best 还要求"链里有刀"**（`_chain_has_atk`）：全程走位那种链是走位树的活，落在锚点林里
    往往是"锚点区里绕两步"的假收益（见那里的说明）。
    """
    # **每个锚的"锚点区成员"在根节点各自锁死**：之后整片林沿用这些名单，B 项（`_anchor_hurt`）
    # 才不会因为某将被打退/挪走而突变（见 `_anchor_members`）。`hurt0_of` 是各锚在**根局面**上的
    # `Σ(武力×体力)`（B 项的基线，见 `_anchor_score`）。
    members_of = {i: _anchor_members(sim0, i, player) for i in anchor_gens}
    hurt0_of = {i: _anchor_hurt(sim0, members_of[i], player) for i in anchor_gens}
    # **一个根，锚集合 = 全部锚**。根的 `before` 取"停手"参照分（`root_before`），`gain` 从 0 起算。
    root = _Branch(sim0, real0, 0.0, root_before, seed0)
    root.front = front
    root.anchor_gen = frozenset(anchor_gens)
    # **各锚开局格**（见 `_anchor_zone`）：这里在根局面取一次、整棵树沿用——"旧战场"是**开局那一刻**
    # 的事实，不该随搜索自己把敌将打退而漂移。
    root.anchor_home = {i: sim0.generals[i].pos for i in anchor_gens
                        if i < len(sim0.generals)}
    root.anchor_members, root.anchor_hurt0 = _best_anchor(
        sim0, root.anchor_gen, player, members_of, hurt0_of)
    if trace is not None:
        root.tid = trace.add(f"（根局面·锚 ×{len(anchor_gens)}）", 0.0, 0.0, 0, None,
                             parts=_eval_parts(sim0, player, front))  # 根此刻=节点分基准，见下
    best, frontier = root, [root]
    for _depth in (range(ANCHOR_DEPTH) if ANCHOR_DEPTH is not None else count()):
        nxt = []
        for br in frontier:
            # 这一节点局面的"格子 -> 站着谁"表：**一个节点建一次**，供这一节点所有候选共用。
            gar = _garrison(br.sim)
            # **一条连续的走位链上，同一名武将不重复走**（见 `_chain_moved_gen`）：一层 = 一名武将
            # 走一步，所以"甲走、甲再走"等于把两步摊成两层、白占一个节点。强攻不受这条限制——
            # "走到位再打"正是这种链的用处。
            moved_gen = _chain_moved_gen(br)
            # **本节点各锚的区，算一次共用**（见 `_anchor_zones`）：原先每个 `(锚, 走法)` 都现算，
            # 同一 `(节点, 锚)` 平均重复 88 次。本节点不移动敌将（动作都落在子节点副本上），
            # 所以这一份在整节点展开期间恒定。
            zones = _anchor_zones(br.sim, br.anchor_gen, br.anchor_home)
            picked = []
            for index in range(len(br.real)):
                gen = br.sim.generals[index]
                if not gen.alive or gen.exhausted or gen.owner != player:
                    continue                              # 只规划我方武将
                gpos = gen.pos
                for move in _moves(br.sim, index, player, gar, raid_cities):
                    # 只放行"冲**锚集合里任一锚**去"的走法（见 `_anchor_pass`）。`passed` = 放行
                    # 这一步的那些锚，直接成为子节点的锚集合（见 `_expand`）——一个动作只入队
                    # 一次，所以这里算好并原样传下去。
                    passed = _anchor_pass(move[0], gpos, move, zones)
                    if not passed:
                        continue
                    if move[0] == "move" and br.real[index] in moved_gen:
                        continue                          # 这一段走位链上他已经走过：不再展开他
                    picked.append((index, move, passed))
            # **全部候选都展开**（走位 + 强攻 + 偷袭），不再按"一眼分"截断——理由见文件开头
            # `ANCHOR_BEAM` 上面那段（8 成的节点本来就"全收"，截断只在剩下的 2 成上砍，
            # 而放开只多 1.31× 节点）。
            for index, move, passed in picked:
                br2 = _expand(br, index, move, player, passed, members_of, hurt0_of)
                if trace is not None:
                    br2.tid = trace.add(step_text(br2.sim, br2.last), br2.gain, br2.last_gain,
                                        _depth + 1, br.tid,
                                        parts=_eval_parts(br2.sim, player, br2.front,
                                                           mode=MODE_FOREST))
                nxt.append(br2)
        if not nxt:
            break
        # **本层 best**：只在"链里有刀"的节点里挑（见函数头）。挑不出就保持 `best` 不动、`gain`
        # 停在根的 0——于是 `plan_step` 那边"锚点林全无正收益"自然成立、交回走位树。
        top = max((b for b in nxt if _chain_has_atk(b)), key=lambda b: b.gain, default=None)
        if top is not None and top.gain > best.gain:
            best = top
        # **层间收窄**：排序键 `_anchor_score`（gain + A项 − B项）——长链的价值集中在链尾那一刀，
        # 中间那些准备步的 gain 全是负的，按纯 gain 排必然被砍。
        frontier = _narrow(nxt, ANCHOR_BEAM, key=lambda b: -_anchor_score(b, player))
    if trace is not None and best.tid is not None:
        trace.nodes[best.tid]["best"] = True
    return best


def _landing_cells(sim, gen, gar):
    """`gen` 这一回合**所有可能的落脚格** -> {格: 步数}（**含原位**，步数 0）。

    BFS，4 邻，预算 `gen.move_points`。**只把障碍和敌将当障碍**：

      * 障碍格过不去（`grid == OBSTACLE`）；
      * 敌将占的格过不去（"踏进去开打"是强攻，不是走位）。

    **不看己方容量**：这里是"理论上能到哪"的全集；容量那道门槛留到 `_move_plan` 的**向量过滤**
    里统一判（容量是"这几个人一起往哪走"的约束，单看一个人得不出）。

    **含原位**是有意的：`(gen.pos, 0)` 也在候选里，于是"这名将原地不动"永远可行——采样时不会
    因为"某个人无处可去"而整个向量作废。
    """
    if gen.exhausted:
        return {gen.pos: 0}
    out = {gen.pos: 0}
    budget = gen.move_points
    seen = {gen.pos}
    q = deque([(gen.row, gen.col, 0)])
    grid, owner = sim.grid, gen.owner
    while q:
        r, c, d = q.popleft()
        if d >= budget:
            continue
        for nb in _NEIGHBORS[(r, c)]:
            if nb in seen or grid[nb[0]][nb[1]] == OBSTACLE:
                continue
            if any(g.owner != owner for g in gar.get(nb, ())):
                continue                              # 敌格：走位过不去（那是强攻的事）
            seen.add(nb)
            out[nb] = d + 1
            q.append((nb[0], nb[1], d + 1))
    return out


def _move_plan(sim0, player, seed0, front):
    """**整个回合的走位计划** -> [(武将下标, 目标格, 步数, 搬几石粮), ...]（按顺序落地）。

    不再是搜索树，而是"**对全体武将的联合落点采样评估**"：

      1. **枚举**：每名**能动的**我方武将（活着、有行动力）取它 `_landing_cells` 的全部落脚格
         （含原位）；全体能动武将的落点**叉乘**就是"本回合全体走位方案"的全空间。
      2. **铺点 + 过滤**：在这个空间里**平衡铺 `MOVE_PLAN_SEEDS` 个点**（见 `_balanced_points`——
         比纯随机铺得均匀，同样的点数覆盖更广），按 `CELL_CAPACITY` 过滤掉自方超容的点。
         **其中第 0 个点固定是「全体原地不动」**（见 `_balanced_points`）：平衡铺点抽不到它，
         而它是"没便宜可占"时的正解，抽不到会挑出比不动更差的方案。
      3. **多起点爬山**：先给所有存活点评分，再从**分最高的 `MOVE_PLAN_STARTS` 个**出发各做一遍
         爬山（见 `_hill_climb`：每步只改一处——单点移动 或 两将**互换**，涨到没得涨为止）。
         取所有山路里最高的那个终点。**因为样本里有"全体原地"、且只取最高的**，最终分
         **恒不低于不动**。
      4. **落地**：那个终点交给 `_greedy_land` 摊成逐步的 move 序列。

    **为什么是"铺点 + 爬山"，不是纯随机采样**（实测，5 个局面、对齐 eval 预算）：
      * 纯随机采样：**1.00×**（基准）；多起点**逐将**贪心：1.056×（3 胜 2 负）；块状贪心（同时动
        2 名将）：1.071×（5 胜 0 负，但 eval 要 1.6 万）；**本方法：1.166×（5 胜 0 负，eval 几千）**。
      * 关键在**局部性**：实测"只换 1 名将"平均只让分数动 55~152 分，而整份重抽动 250~520 分
        ——所以**沿"换一两个人的落点"爬坡是有效的**，不需要枚举配对（块状贪心就是枚举配对，
        贵 5 倍而收益更低）。
      * **多起点是必需的**：单起点爬山会陷进局部最优（实测 5 个局面里 2 个反而输给随机），
        而"铺得均匀 + 从好几个高点各爬一遍"能把这一条补上。

    **`seed0` 只给铺点定种**（同一局面/同一回合逐字节可复现）；**粮草不参与评估**（摆终局局面
    只挪人），搬多少由落地时的 `_pick_carry` 单独定。
    """
    gar = _garrison(sim0)
    movable = [i for i, g in enumerate(sim0.generals)
               if g.alive and not g.exhausted and g.owner == player]
    if not movable:
        return []
    options = {i: list(_landing_cells(sim0, sim0.generals[i], gar).items()) for i in movable}
    # 不能动的自己人：他们原地不动，容量里各占一个坑（低估容量会放进落不下的方案）。
    parked = [g.pos for g in sim0.generals
              if g.alive and g.owner == player and g.exhausted]
    evaluate = _plan_evaluator(sim0, movable, parked, player, front)
    rng = random.Random(seed0 ^ 0x0DDBA11)
    # —— 铺点 + 评分 ——
    scored = []
    for point in _balanced_points(rng, movable, options, MOVE_PLAN_SEEDS):
        score = evaluate(point)
        if score is not None:
            scored.append((score, point))
    if not scored:
        return []                                     # 全被容量滤掉（理论上不会）
    # —— 分最高的几个点各爬一遍山，取最高的终点 ——
    # 每步的邻域 = 单点移动 ∪ 两将互换（见 `_swap_dirs`：互换只加 ~23% 的 eval，换来 +4.9 分）。
    scored.sort(key=lambda sp: -sp[0])
    best, best_score = None, None
    trails = [] if trace is not None else None        # 每条山路 (起点分, 终点分)，只在追踪时记
    for start_score, point in scored[:MOVE_PLAN_STARTS]:
        point, score = _hill_climb(evaluate, point, movable, options, rng)
        if trails is not None:
            trails.append((start_score, score))
        if score is not None and (best_score is None or score > best_score):
            best, best_score = point, score
    land = _greedy_land(sim0, player, best)
    if trace is not None:
        _record_move_plan(trace, scored[0][0], best_score, trails, land)
    return land


def _record_move_plan(trace, best_seed, best_score, trails, land):
    """把这次走位计划折成一份摘要挂到 `trace.plan` 上（供 `analysis/offense_bench.py` 显示）。

    **只在追踪时调**（`trace` 非 None）——平时搜索一点钱都不花。记的是"铺点最高分 / 各起点的
    起终分 / 采用多少 / 落地几步"，好让测试台把走位这一屏铺出来（见那边的 `moving_lines`）。
    走位**不是树**（见 `_move_plan`），所以不进 `trace.nodes`——硬套父子关系会别扭。
    """
    trace.plan = {
        "best_seed": best_seed,                       # 铺点里的最高分（不爬山能拿到多少）
        "best": best_score,                           # 爬山后的终局分
        "start_scores": [s for s, _e in trails],      # 各起点的铺点分
        "end_scores": [e for _s, e in trails],        # 各起点爬到哪
        "land": [(i, cell, steps) for i, cell, steps, _c in land],
    }


def _plan_evaluator(sim0, movable, parked, player, front):
    """给"全体落点方案"打分 -> 分或 `None`（自方超容，判为不可行）。

    **一次算分 = 一次 `_fork` + 一点位置赋值 + 一次 `standstill_eval`**（约 160µs），而爬山要
    问几千次，所以顺手**按落点向量缓存**（同一份方案只算一遍：爬山里"换回去"很常见）。
    """
    cache = {}

    def evaluate(targets):
        key = tuple(targets[i][0] for i in movable)
        if key in cache:
            return cache[key]
        occupy = {}
        for cell in key:
            occupy[cell] = occupy.get(cell, 0) + 1
        for cell in parked:
            occupy[cell] = occupy.get(cell, 0) + 1
        if any(n > CELL_CAPACITY for n in occupy.values()):
            cache[key] = None
            return None
        trial = _fork(sim0, sim0.generals)
        for i in movable:
            trial.generals[i].row, trial.generals[i].col = targets[i][0]
        value = standstill_eval(trial, player, front=front, mode=MODE_WALK)
        cache[key] = value
        return value

    return evaluate


def _origin_cell(options, i):
    """`i` 号武将的**原位格**（`_landing_cells` 里**步数为 0** 的那个；BFS 只在原位给 0 步）。"""
    return next((cell for cell, steps in options[i] if steps == 0), options[i][0][0])


def _origin_point(movable, options):
    """「**全体原地不动**」那个默认向量 -> {武将下标: (原位, 0)}。

    `_landing_cells` 保证**原位**（步数 0）永远在候选里，所以这里一定取得到（见 `_origin_cell`）。
    """
    return {i: (_origin_cell(options, i), 0) for i in movable}


def _balanced_points(rng, movable, options, count):
    """在叉乘空间里**平衡铺 `count` 个点** -> [{武将下标: (格, 步数)}, ...]。

    **每一维各自把自己的取值抽洗、循环取用**（第 t 个点在该维取 `pool[t]`），于是**每个取值在
    整个点集里出现的次数尽量均等**。这比"每维独立纯随机"铺得均匀——同样的点数覆盖更广，
    后面爬山能拿到更好的起点。

    **第 0 个点钉死为「全体原地不动」**（见 `_origin_point`），剩下的 `count - 1` 个才平衡铺。
    **为什么非钉不可**：平衡铺点**几乎永远抽不到这个向量**——各维的"原位"落在**不同的 t** 上，
    "全体原位同时出现在同一个 t"要所有维的相位恰好对齐。实测（13 名能动将、每维 6~10 个取值）
    铺 **50/100/300/1000** 点时它出现 **0 次**。抽不到的代价很大：铺出来的点大多是"大家一起
    散开"的形态，**散开就丢掉据城分**，于是"其实没什么便宜可占"的局面上会挑出一个**比一步不走
    还差**的方案（实测常为负几百到负上千分）。

    钉住它顺带给了一条**硬保证**：调用方都取"样本里分最高的那份"（B 直接取，C 再从最高的几个
    爬山、爬山只升不降），所以**任何方案的分都不会低于「全体原地不动」**——"越优化越差"这一整类
    结果从源头没有了。**总评估次数不变**（仍是 `count` 个点），只是把其中 1 个从"平衡铺"换成原点。

    **它不是唯一来源**：能动将少、或某维只有 1 个取值时，原点本来就会自然出现（实测 2 名能动将
    的局面铺 300 点出现 55 次）——因为那一维退化成了常数、别的维循环几轮就回到原位。**但维数一多
    就抽不到了**（见上），所以这条"钉"是必需的兜底，不是锦上添花。

    各维取值数不等时（实测 3~13 个），循环取用会让短的那几维提前回头重取，于是点与点之间**并非
    严格正交**；但"每维取值都铺满一遍"这件事仍成立，这就够用（那条严格覆盖的推论依赖"维数、
    取值数都整齐"，这里不成立——见 `_move_plan` 的说明）。
    """
    if count <= 0:
        return []
    points = [_origin_point(movable, options)]         # 钉住默认解（见 docstring）
    rest = count - 1
    pools = {}
    for i in movable:
        values = list(options[i])
        picked = []
        while len(picked) < rest:
            rng.shuffle(values)
            picked += values[:rest - len(picked)]
        pools[i] = picked
    points += [{i: pools[i][t] for i in movable} for t in range(rest)]
    return points


def _move_dirs(current, movable, options):
    """**单点移动邻域**：把某一维（某名将）换成它别的落点 -> [(武将下标, (格,步数)), ...]。

    产出的是**完整的 `(格, 步数)` 值**（不是光一个格）：它要直接盖进落点向量，
    而向量各处都按 `(格, 步数)` 取（见 `_plan_evaluator` 的 `targets[i][0]`）。
    """
    return [(i, val) for i in movable for val in options[i] if val[0] != current[i][0]]


def _swap_dirs(current, movable, options):
    """**互换邻域**：两将对调落点 -> [(i, (格,步数), j, (格,步数)), ...]。

    对每一对 `(i, j)`：把 `i` 那格让给 `j`、`j` 那格让给 `i`（即 `i → j的位置`、
    `j → i的位置`）。**只有两人**都能走到**对方那格**时才成立——`_landing_cells` 里查得到就有。

    同格（`cur[i] == cur[j]`）跳过：对调等于没动。

    **为什么只加这一种子集**（而不是所有"同时换两名将"的配对）：实测（100 局面、
    `seeds=3/starts=3`）全枚举 2-opt 是 **+6.7 分、但 eval ×30**；而只取"互换"这一种是
    **+4.9 分、eval 仅 ×1.23**——换掉了 99.7% 的配对、保住了 73% 的收益。道理是**对调位置**
    恰好是战场上真正有用的那种双人调整（一个往前顶、一个往后撤，或腾格子给强将），
    而"两人各去一个无关格"的配对多数只是噪声（实测：等数量的**随机**双点反而 **−6.8 分**）。
    """
    out = []
    for a in range(len(movable)):
        for b in range(a + 1, len(movable)):
            i, j = movable[a], movable[b]
            ci, cj = current[i][0], current[j][0]
            if ci == cj:
                continue                                  # 同格：对调无意义
            vi = _cell_value(options, i, cj)
            vj = _cell_value(options, j, ci)
            if vi is None or vj is None:
                continue                                  # 对方那格自己够不着，换不成
            out.append((i, vi, j, vj))
    return out


def _cell_value(options, i, cell):
    """`options[i]` 里 `cell` 对应的 `(格, 步数)`；到不了就是 `None`。"""
    for v in options[i]:
        if v[0] == cell:
            return v
    return None


def _hill_climb(evaluate, start, movable, options, rng, swaps=True):
    """爬山：每步只改**一处**，走到最好的邻居，直到没得涨 -> (终点, 分)。

    邻域由两部分组成（都取**严格更高**的那一个，best-improvement）：

      1. **单点移动**（`_move_dirs`）：把某一维（某名将）换成它别的落点（实测约 54 个/轮）。
      2. **互换**（`_swap_dirs`）：两将对调落点（实测约 20 个/轮）。**这一项只加约 23% 的
         eval，换来 +4.9 分**——全枚举双点贵 30 倍才多 1.8 分（见 `_swap_dirs`）。

    **为什么以"只换一维"为主**：实测分数对"换 1 名将"敏感度低（55~152 分）、对"整体重抽"高
    （250~520 分），所以"小步爬"能找到相邻的好解。

    `swaps=False` 时退化成纯 1-opt（调试/对照用）。
    """
    current = dict(start)
    best = evaluate(current)
    if best is None:
        return current, None                              # 起点不可行：别爬（否则下面比较会炸）
    while True:
        win = None                                        # (类型, 分, 改动)
        win_score = best
        # —— ① 单点移动 ——
        for i, cand in _move_dirs(current, movable, options):
            trial = dict(current)
            trial[i] = cand
            score = evaluate(trial)
            if score is not None and score > win_score:
                win_score, win = score, ("one", i, cand, None, None)
        # —— ② 互换（两将对调落点）——
        if swaps:
            for i, vi, j, vj in _swap_dirs(current, movable, options):
                trial = dict(current)
                trial[i], trial[j] = vi, vj
                score = evaluate(trial)
                if score is not None and score > win_score:
                    win_score, win = score, ("swap", i, vi, j, vj)
        if win is None:
            return current, best
        _kind, i, vi, j, vj = win
        current[i] = vi
        if j is not None:
            current[j] = vj
        best = win_score


def _greedy_land(sim0, player, targets):
    """把一份**目标落点**摊成逐步的 move 序列 -> [(武将下标, 格, 步数, 搬几石粮), ...]。

    **贪心**：反复扫"还没走到目标的将"，**谁此刻能走到自己那一格就先走**。走不了的多半是
    "目标格正被别人占着"（那人还没挪走）——下一轮他走了就轮得到。一轮下来一个都走不动就收手，
    **能落多少落多少**（实测极少见）。

    **`gar` 必须每步现建，不能在轮顶建一次**（这一处曾是**真 bug**）：同一轮里前面的人已经
    挪过窝，轮顶那份表就过期了——两种后果都在实测里出现过（`situation.jsonl` 第 1 个局面）：
      * **误判"停得下"**：(6,9) 上原本只有庞统（1 < `CELL_CAPACITY`），轮顶的表说"能停"，
        于是把**关羽**排了进去；可同一轮前面**马良**也往 (6,9) 走、已经站上了第 2 个位子，
        关羽这一步到真盘上就**落不下去**（`_next_move_step` 用真引擎执行时被拒）。
      * **排错步序**：关羽要去的格子正被**庞统**占着、得庞统先让位，可关羽在 `left` 里排在
        庞统**前面**，轮顶建表让第一轮就把关羽判成"可走"。每步现建之后，轮到关羽时 (6,9) 已满
        → 跳过、留到下一轮；庞统挪走后他才补上——**"能落的先落"这才真正生效**。
    **内部模拟必须与真执行同口径**：`_do` 会无条件改位置（它不知道超容），所以只要 `gar` 过期，
    `_greedy_land` 自己看"到位了"，而 `plan_step` 拿真引擎执行时那一步会被静默丢掉——两边不一致。

    粮草走 `_pick_carry`（在**根局面** `sim0` 上按这一档算最优），与从前落地那一步同一口径。
    """
    work = _fork(sim0, sim0.generals)
    left = [i for i in targets if targets[i][0] != work.generals[i].pos]
    steps = []
    while left:
        again = False
        for i in list(left):
            gen = work.generals[i]
            cell = targets[i][0]
            gar = _garrison(work)                     # **每步现建**：work 刚被上一步改过（见 docstring）
            reach = _reach(work, gen, gar)
            if cell not in reach:
                continue                              # 这会儿过不去（多半有人挡）-> 等下一轮
            carry = _pick_carry(sim0, i, "move", cell,
                                (reach[cell], carry_amount(sim0, gen, cell)), player)
            steps.append((i, cell, reach[cell], carry))
            _do(work, gen, "move", cell, (reach[cell], carry), 0)
            left.remove(i)
            again = True
        if not again:
            break
    return steps


def plan_step(game, player):
    """规划这一回合 -> 第一步该执行的动作；不值得动就返回 None。

    **先看这一回合该不该吃粮**（见 `_eat_pick`）：该吃就返回那一步，**不进搜索**（独立的一档）。

    过了这一关就把一次规划拆成 **1 片锚点林 + 1 个走位最优化计算（贪心盘山算法）**：

      * **一片"锚点林"**（`_search_forest(anchor_gens=…)`）：把每名**活着的敌将**都收进**一个锚
        集合**（一个根，见 `_search_forest`），只搜"落在集合里任一锚区内"的走法——挪到他身边、
        从身边撤开、打他、追击他撤退后的新位置。**各锚共享一条 frontier、共享 `ANCHOR_BEAM`
        名额**。锚的是**将**不是格：他撤退了，战场区域跟着挪；叠在一格上的敌将**都留着**
        （见 `_gather_anchors`）。
      * **"走位"那一半不再是搜索树**：换成 `_move_plan` 的"联合落点采样评估"（见那个函数）。
        锚点林搜不出正收益时才用它，且**整份计划一个回合只算一次**（`_next_move_step` 逐步发）。

    落地：**锚点林里挑出累计收益最高的那条链，只要 > `OFFENSE_GAIN_THRESHOLD` 就用它**；
    够不着这个门槛才转走位计划。这么排是因为锚点林才回答"这一回合能不能占到便宜"，走位那一半
    只回答"没便宜可占时向哪里固防准备接受对方的进攻"。

    **本回合已经进过走位模式之后，余下的每一次 `plan_step` 直接发计划、不再搜锚点林**
    （见 `_in_move_mode`）：实测（7 局）"走位树落地之后、下一轮锚点林又冒出正收益"只有每局
    1~3 例，其中大约一半的 gain ≤ 7（基本是噪声），真正有价值的不到每局一例——为这点收益让
    锚点林在余下的每一步（往往十几步）都重搜一遍（它占总搜索耗时 63%）不划算。
    **吃粮这一档不受影响**：它在本函数最前面，先于走位模式的判断（标记只决定阶段 2/3 的取舍）。
    所以仍有很大量的吃粮动作会穿插在走位过程中。
    """
    
    # 把吃粮短路放到走位模式按计划往下发模块之前，理论上是有一个错误可能的，吃粮动作可能破坏走位计划
    # 但实测一局，共有 132 例吃粮，其中7例确实破坏了该武将后续的动作（其中1例还波及到了后续其他人的移入动作）；
    # 另有1例是有后续移动的武将但move_points还够
    # 115例是已走过武将的吃粮：无坏处、有好处，9例是计划里不存在的武将：同样有好处、无坏处
    # 总体结论是应该保持成这样
    eat = _eat_pick(game, player)
    if eat is not None:
        return eat
    
    # **吃粮之后、搜树之前**：本回合进过走位模式就直接**按计划往下发**（见 `_in_move_mode`）。
    if _in_move_mode(game, player):
        sim0 = _fork(game, game.generals)
        return _next_move_step(game, player, sim0, _front_cells(sim0, player))

    sim0, real0 = _fork(game, game.generals), list(game.generals)
    seed0 = battle_seed(game)
    # **归属概率场在树根算一次、整棵树共用**（见 `defense.ai_pick_retreat_fast`）：搜索里"撤到哪一格"
    # 每棵树要被问上千次，而 `prob_field` 算一次要遍历全场武将做 BFS（约 150µs）。挂在 `sim0` 上，
    # 靠 `_fork` 的浅拷贝（`_clone` 照搬 `__dict__`）自动传给整棵树——所以每次搜索只为它付一次钱。
    # **这是一处近似**：场上写的是**树根那一刻**的归属，不随搜索里自己走的这几步更新（正是要的：
    # 撤退落脚点的价值该按"这盘棋的大势"判，而不是按搜索临时摆出来的局面）。
    sim0._owner_prob = prob_field(sim0)[0]
    # **前线名单在根节点定一次**，整棵树沿用（见 `_front_cells` / `_city_near_front`）：
    # 让"这座城算不算前线"在一次搜索里固定下来，据城分才不会因为搜索自己把兵推进去而中途翻档。
    front = _front_cells(sim0, player)

    # **收益的参照分：根局面自己的 `position_eval`**。树的 `gain` 从 0 起算、每步累加
    # `子分 − 父分`，而每个节点的分也走同一个 `position_eval`（见 `_expand`），所以摊平
    # （望远镜求和）就回到 `gain(节点) = position_eval(节点) − position_eval(根)`——基准钉在
    # "根局面"上，`plan_step` 那句 `best.gain > OFFENSE_GAIN_THRESHOLD` 问的才是
    # "**动一手，比什么都不做强吗**"。
    root_before = position_eval(sim0, player, front=front, mode=MODE_FOREST)
    anchors = _gather_anchors(sim0, player)
    # **城池战略盘点**：本回合哪些"有敌驻的城"值得打（见 `city_raid_targets`）。整回合算一次、
    # 挂 `game` 上（`_raid_targets`）——它是回合开始的态势，不该随棋子越走越少而变化。
    # 结果**当门槛喂给两棵树**（见 `_moves` 的 `raid_cities`）：只取城格，攻打城池时用它过滤。
    raid_cities = frozenset(c for c, _a, _b in _raid_targets(game, player))

    # **一整片锚点林搜一次**（不是每个锚各搜一棵）：N 个锚共用一条 frontier、共享 `ANCHOR_BEAM`
    # 名额（见 `_search_forest`）。从前是 N 棵独立树各搜到底、最后只挑一棵落地——那 N-1 棵的搜索量
    # 全是陪跑（实测整局 4668 次锚点树搜索，落地只取 208 次）。
    # **场上没有活敌将时**（锚集合为空）`_search_forest` 拒收（它要求锚非空），直接算"无正收益"，
    # 于是照常落到下面的走位计划。
    best_atk = None
    if anchors:
        best_atk = _search_forest(sim0, real0, player, seed0, front,
                                  root_before=root_before, anchor_gens=tuple(anchors),
                                  raid_cities=raid_cities)

    if best_atk is not None and best_atk.gain > OFFENSE_GAIN_THRESHOLD:
        # **锚点林有正收益**：直接落它。锚点林才回答"这一回合能不能占到便宜"；有便宜可占时
        # 走位那一侧（`_move_plan`）整个不参与决策。
        return _landing_step(best_atk, sim0, player)

    # **锚点林全无正收益**（或一个锚都没有）：走位是唯一的答案来源，这时才用计划。
    # 进入走位模式：本回合余下的 `plan_step` 不再搜锚点林（见 `_in_move_mode`），改为按计划往下发。
    _set_move_mode(game, player)
    return _next_move_step(game, player, sim0, front)


def _move_plan_cached(game, player, sim0, front):
    """本回合走位计划的缓存记录 -> 那个 dict（`steps` / `i` / `trace`）。

    **一个回合只算一次**（键是 `turn` + `player`，照 `_in_move_mode` 那套"挂 `game` 上、换回合或
    换行动方自然作废"）：计划是**整个回合的目标落点**，本回合余下的每一步只是**按顺序执行**
    （见 `_next_move_step`），不该因为"走到一半了"就重算。

    `sim0` 只在**缓存未命中**时用得上——要拿根局面算可达性与评估。

    **计划摘要随缓存一起留着**（`rec["trace"]`）：计划一回合只算一次，可测试台是**每一步都重
    铺面板**的（`trace` 每次都换新的）。不把它存下来，本回合第二步起面板那屏就走位计划一片空白
    ——测试台只需照抄这份摘要（见 `analysis/offense_bench.py` 的 `_plan_with_trace`）。
    """
    rec = getattr(game, "_move_plan", None)
    if rec is None or rec.get("turn") != game.turn or rec.get("player") != player:
        rec = {"turn": game.turn, "player": player, "i": 0, "trace": None, "steps": []}
        game._move_plan = rec                       # **先挂上**：`_move_plan` 里要用 `trace` 判追踪
        rec["steps"] = _move_plan(sim0, player, battle_seed(game), front)
        rec["trace"] = trace.plan if trace is not None else None
    return rec


def _next_move_step(game, player, sim0, front):
    """**按计划顺序取下一条还没执行的走位步** -> `step` 或 `None`（计划走完/为空）。

    每次 `plan_step` 都调它（`sim0` 是这回**现 fork** 的副本，就是**当前真局面**——已经执行过的
    计划步都落在它上面了，所以"这一步现在还做得了吗"直接读它即可，不必另维护进度）。

    跳过：那名武将**死了** / **行动力不够**这一步了 / **已经在目标格上**（别人替他走到了）。
    """
    rec = _move_plan_cached(game, player, sim0, front)
    while rec["i"] < len(rec["steps"]):
        idx, cell, steps, carry = rec["steps"][rec["i"]]
        rec["i"] += 1
        gen = sim0.generals[idx]
        if not gen.alive or gen.move_points < steps or cell == gen.pos:
            continue
        return (game.generals[idx], "move", cell, (steps, carry))
    return None
