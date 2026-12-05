# -*- coding: utf-8 -*-
"""战术推演的原语：只放算分一类的工具。

包含的都是**不带倾向**的东西；倾向（守还是撤、打还是不打）在 defense.py 与
offense.py 里。依赖单向：tactics.py <- defense.py <- offense.py <- ai.py。只读 game / battle 的公开状态、
不 import 它们，所以不依赖 pygame。

**本模块有什么**（按用途分堆）：
  * 距离：`path_steps`（通路步数查表）、`_BFS_FAR`；
  * 分数：`terrain_value`、`death_risk` / `defender_stamina` / `sigma`；
  * 归属概率场：`prob_field` 那一摊（`owned_territory` 等）；
  * 一仗的推演：`SimBattle` / `_simulate` / `resolve_assault`；
  * 局面缓存：`_ReachBoard`（按需算）、`can_strike`；
  * 攻方的"继续还是收手"：`atk_should_hold`（真实对局与搜索**共用**这一套）。

**一仗到底怎么算**（`resolve_assault`）是**逐回合随机推演**：
  * 每回合双方各掷一个 [1, 2×对方武力] 的伤害（和真实 `Battle.roll` 同一套）；
  * 守将一位一位上，顺序走"守方自己那套点将"（`pick`）——**歼灭入口**就在"把他打倒"这一刻；
  * **每回合打完，攻守双方各问一句自己那套"接着打还是退"**（攻方先问、守方后问，照真实
    `Battle` 的状态机）：攻方问 `atk_should_hold`（说不打了就整场撤退，不占格、也不接着打后面的
    守将），守方问 `dfd_should_hold`（说不打了就退到某一格，见 `dfd_pick_retreat`，那一格同样
    不再挡路）。所以搜索里的撤退时机**两边都是真实对局里那一套**，不再另拍。
  * **第二场开打前**也各给一次机会（这时攻方已经打了一场、守方却是生力军）；第一场开打前不给，
    必须打满 1 回合才能撤。细节见 `SimBattle.resolve`。

因为伤害是掷出来的，一仗推出来的局面是**随机的那一种可能**；但随机数由局面派生（见 `battle_seed`），
同一局面每次都推演到同一个结果，搜索照样可复现。
"""

import math
import random
from collections import deque

from config import neighbors, parse_map
from constants import (
    ATK_RETREAT_COST, ATTACK_COST, CITY, CITY_DEFENSE_MULT, GRAIN_HEAL, GRID, LOSS_MAX_PER_MIGHT,
    MAP_FILE, MOVE_POINTS, OBSTACLE, P1, P2, PLAIN, RETREAT_MAX,
)
SCORE_GENERAL_BASE_JU = 30
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


# 全图每格的四邻（越界的自然不在里面）：含障碍格的**全图**邻接（障碍格由调用方自己滤）。
_NEIGHBORS = {(r, c): tuple((r + dr, c + dc) for dr, dc in DIRS
                            if 0 <= r + dr < GRID and 0 <= c + dc < GRID)
              for r in range(GRID) for c in range(GRID)}

# === 强攻推演的"多试几把"（见 `resolve_assault`）===
# 一遍掷骰的运气成分太大：同一个局面可能"全歼守军"、也可能"攻方倒在第一刀"。而搜索是拿这一遍的
# 结果当"这一刀值多少分"的——运气一抖，选出来的棋就跟着抖。所以推演 `ASSAULT_TRIES` 遍、取
# **运气第 `ASSAULT_RANK` 好**的那一遍落进局面。5 遍取第 3 正好是**中位**：既不赌最顺的那一遍
# （乐观），也不认最背的那一遍（悲观）。把 `ASSAULT_RANK` 调到 1 就是取最好、调大就更保守。
ASSAULT_TRIES = 5       # 一场仗推演几遍
ASSAULT_RANK = 3        # 取运气第几好的那一遍（1 = 最好；5 遍取 3 = 中位）
# "运气"到底怎么排：见 `_trial_key`——把一遍的战果折成一个**标量分**（守军的损失 − 我方的损失，
# 两边都按"身价 + 掉的血×武力"同一口径），越大越好运。


# 两格之间的**通路步数**（4 邻 BFS 绕障碍，和 `Game.compute_reachable` / `distance_field` 同一套走法）。
# 地图固定，所以整张表**只算一次**（每格各做一趟 BFS，10×10 也就五十几个通路格），之后纯查表——
# O(1)。表是**懒建**的（`_bfs_distances` 第一次被问时才读 map.txt），好处是纯逻辑测试不 import 也不吃亏。
_BFS_MAP = None
_BFS_FAR = GRID * GRID      # 兜底值：起终点不连通（或表里没有）时用。比任何真实距离都大，
                            # 所以"够不够得着""离多远"这类比较一律会把它判成"太远"。

# 可通行格的名单（`prob_walkable`）：**只跟地图有关**，而地图一局之内不变，所以按地图**缓存一次**
# （懒建：第一次问到时才建）。概率场一次搜索要问上千次，每次现扫 100 格纯属白费。键用 `id(grid)`
# ——一局里 `grid` 是同一个列表对象；换图（重开一局 / 复盘换个录像）会是新对象，键自然不同。
_WALK_CACHE = {}

# ==========================================================================
# 局面打分（`position_eval`）及其依赖 —— 从 `offense.py` 搬过来的
# --------------------------------------------------------------------------
# 放在这一层（tactics）的理由：它只用"格子的状态"（谁站在哪、概率场 `prob_field`、通路步数
# `path_steps`），**不碰搜索树的任何东西**——是纯粹的"这个局面值多少分"。而 `offense.py` 是
# 搜索（`plan_step` / `_Branch` / 展开剪枝），属于更高一层。摆在这一层，`position_eval` 就能被
# 别处（防守、其它版本）直接用，不必先把自己拖进"搜索"这个概念里。
# ==========================================================================

CITY_W = 0.8              # 据城分的倍率

# 据城分（一）：每个我方武将站在城池里加多少分（最终还要乘 CITY_W）。**按"这座城靠不靠近前线"分两档**
# ——城在前线是据点（要争、要守），城在后方只是歇脚的地方（回体力、收官），不值得为它把兵钉在后头
# （"后方将领据城分导致不去前线"就是这个毛病）。
CITY_HOLD_FRONT = 60   # 靠近前线的城：每名驻将加这么多
CITY_HOLD_BACK = 20    # 后方的城：每名驻将加这么多（低得多，别把兵留在后方）
FRONT_STEPS = 2         # "靠近前线"的视野：有敌将走到本格的通路步数 ≤ 这么多。

# 弱将杵在**对方占着的格子**上的惩罚（见 `_weak_exposure_score`）：按对方在该格的归属概率加权扣分。
# 这一项直接看**概率场里这一格归谁**（而不是"最近的敌人离我几步"），所以判的是
# "我脚下这块地到底是谁的"，而不是"最近的敌人离我几步"——站在 0.98 归对方的格子上，哪怕敌人
# 还隔着几格，也已经是在人家地盘里挨着（下回合就要被打、撤退还会欠行动力）。
# 目前也合并了强将在后方的罚分
WEAK_EXPOSE_W = 0.6    # 每名这样站的弱将，扣他身价的几成

# **弱将判定不再是非 0 即 1 的阈值**（见 `weak_weight`）：体力比例（体力 / 上限）高到 `WEAK_RATIO_HI`
# 就完全不算弱将（权重 0），低到 `WEAK_RATIO_LO` 就完全按弱将罚（权重 1），中间**线性过渡**。
# 罚分随血量连续变化：0.6 以上安全，0.10 以下吃满。
WEAK_RATIO_HI = 0.60   # 体力比例 >= 它 -> 权重 0（不当弱将看）
WEAK_RATIO_LO = 0.10   # 体力比例 <= 它 -> 权重 1（完全按弱将罚）
STRONG_RATIO_LO = 0.65 # 体力比例 <= 它 -> 权重 0（不算强将扣分）
STRONG_RATIO_HI = 0.90 # 体力比例 >= 它 -> 权重 1（完全按强将扣分）
# **强将离敌太远**的惩罚（见 `_weak_exposure_score`）：`距离 > STRONG_FAR_FREE` 才扣，
# 每多 1 格多扣 `身价 × STRONG_FAR_W`。距离取"到最近敌的通路步数"（`foe_field`，每回合算一次）。
# `STRONG_FAR_FREE = 3` 与概率场的射程（`len(PROB_WEIGHT)`）对齐：3 格内算"够得着"，不罚。
STRONG_FAR_FREE = 3      # 到这个距离为止不扣（含）
STRONG_FAR_W = 0.03       # 每远 1 格扣身价的几成

# 地盘分的权重（见 `position_eval`）：概率场里每格按"归谁"加权后的地盘分之差，乘上它。
TERR_W = 0.20
# 地盘分：**本版自己一份**，不再跟着 `constants` 走。
# `constants.SCORE_TERRAIN` 是**游戏结算**用的（计分板、终局判定），改它等于改规则；这里的数只进
# `terrain_value` / `owned_territory`（搜索和防守评估看的"一格值多少分"），属于**本版自己的估值口径**。
# 城池最值钱（回体力、守城加成、收官）；通路不计分（遍地都是，给分只是噪声）。
SCORE_TERRAIN_JU = {OBSTACLE: 0, PLAIN: 0, CITY: 1000}


# **粮草分**（见 `_grain_score`）：
GRAIN_W = 0.5          # 粮草分的权重（粮草分本身是粮草格数 × GRAIN_HEAL × 武将战力）

# ——只对"我方占优（p > 0.5）"的格子上的粮草算分，而且**跟接粮的武将挂钩**。
# 谁算"想去接粮的"由**容量**决定（缺多少体力就吃几石，满血者容量 0），不再另设体力阈值——
# 旧版那道 `GRAIN_EATER_HP` 只是个 0/1 粗切，现在缺口本身就是门槛。
# 距离权重按 `GRAIN_DIST_WEIGHT` 查表：`dist` 次方逐格列出（脚下 1.0，每远一格打一折），
# 超过表长就是 0（够不着 = 不计）。
# 逐个设定（不再写成 `0.8 ** dist`）：这样每一格的折扣能单独调，不必死守同一个公比。
GRAIN_DIST_WEIGHT = (0.95, 0.7, 0.56, 0.48, 0.41, 0.35)   # 距离 0/1/2/3/4/5 格的权重（距离 >= 6 一律 0）


def _walk_cached(game):
    """可通行格的名单，按地图缓存。"""
    key = id(game.grid)
    hit = _WALK_CACHE.get(key)
    if hit is None:
        hit = _WALK_CACHE[key] = [(r, c) for r in range(GRID) for c in range(GRID)
                                  if game.grid[r][c] != OBSTACLE]
    return hit

def prob_walkable(game):
    """可通行格（障碍格不参与归属判定，和 `Game.territory_scores` 一样跳过）。"""
    return _walk_cached(game)

def _bfs_distances():
    """{起点格: {终点格: 通路步数}}；只含通路/城池格（障碍格不参与）。"""
    global _BFS_MAP
    if _BFS_MAP is None:
        grid, _places = parse_map(MAP_FILE)
        walkable = [(r, c) for r in range(GRID) for c in range(GRID)
                    if grid[r][c] != OBSTACLE]
        table = {}
        for src in walkable:
            dist = {src: 0}
            q = deque([src])
            while q:
                r, c = q.popleft()
                for nb in neighbors(r, c):
                    if nb in dist or grid[nb[0]][nb[1]] == OBSTACLE:
                        continue
                    dist[nb] = dist[(r, c)] + 1
                    q.append(nb)
            table[src] = dist
        _BFS_MAP = table
    return _BFS_MAP

def _flat_distances():
    """**拍平**的通路步数表 `{(起点, 终点): 步数}` -> dict（见 `path_steps`）。

    由 `_bfs_distances()` 派生，只跟地图有关、懒建一次。**为什么要拍平**：原先
    `_bfs_distances().get(a, {}).get(b, _BFS_FAR)` 是**两层 dict 查找 + 一次白造的空字典**，
    而 `path_steps` 每局要问几百万次。拍成一维后是一次 `.get`。
    实测（同一个格反复问 200 万次）：双层 362ms → 扁平 **175ms（约 −52%）**。
    """
    global _FLAT_MAP
    if _FLAT_MAP is None:
        _FLAT_MAP = {(a, b): d for a, inner in _bfs_distances().items()
                     for b, d in inner.items()}
    return _FLAT_MAP

_FLAT_MAP = None

def path_steps(a, b):
    """两格之间的**通路步数**——走几步能从 a 到 b（4 邻、绕障碍）。

    这是"离得远不远 / 够不够得着"该看的那把尺子，不是切比雪夫（`max(|Δ行|,|Δ列|)`——那个把斜着
    走也算一步，跟"实际走几步"差得远）：本图上 (0,9) 到 (9,0) 切比雪夫是 9、通路步数是 18。地图
    固定，所以查一张预先算好的表，仍是 O(1)。

    a / b 得是通路或城池格（要问的那些地方都满足：武将只会站在可通行格上）。
    """
    return _flat_distances().get((a, b), _BFS_FAR)


def nearest_foe(game, cell, player):
    """离 `cell` **通路步数最近的敌人**有多远；场上没敌人就是 `None`。

    和"逐个敌人查 `path_steps` 取最小"完全等价（到不了时都是那张表的兜底值）。**一次一个格**，
    调用方要么已经有一份距离场、要么走 `foe_field`（见下）。

    **为什么要有它**：`_weak_exposure_score` 等处想表达"离敌太远 / 太近"，而 `own`（归属概率场）
    是**连续加权**的、并不直接给距离。用概率场当代理有两个副作用：时间上它要推一遍全场 BFS，
    效果上"远处敌人权重低"和"真的远"并不总是一回事。真距离更直白。
    """
    best = None
    for g in game.generals:
        if not g.alive or g.owner == player:
            continue
        gap = path_steps(g.pos, cell)
        if best is None or gap < best:
            best = gap
    return best


def foe_field(game, player):
    """这一方**本回合**的"敌到各格距离场" -> {格: 步数}。挂在 `game` 上、按 `turn`+`player` 作废。

    **一个回合只算一遍**（首次问到时算，之后整个回合沿用），照抄 `_raid_targets` 那套
    "挂在 `game` 上、换回合或换行动方自然作废"。于是"每个格到最近敌几步"退化成一次查表——
    这就是恢复 `nearest_foe` 却**几乎不花时间**的原因：整场 BFS 每回合只付一次，
    而不是每次 `position_eval`（几万次/局）都付。

    **这是一处近似（有意）**：场里写的是**本回合开始时**的敌我位置，不随搜索里自己走的这几步
    更新。正是要的——"离敌多远"该按"这盘棋的大势"判，不该按搜索临时摆出来的局面；而且搜索里
    自己走一步就让全场距离场失效重算，代价太大。与 `offense` 里 `_owner_prob` 挂根局面同一个思路。
    """
    rec = getattr(game, "_foe_field", None)
    if rec is None or rec.get("turn") != game.turn or rec.get("player") != player:
        rec = {"turn": game.turn, "player": player, "field": game.distance_field(1 - player)}
        game._foe_field = rec
    return rec["field"]


# 同一局面进同一个搜索节点，允许因为随机数不同而走出不同的结果。搜索用的是**专用的一股**随机数
# （绝不碰 game.rng），种子由真实对局的种子派生——所以同一 seed 整局逐字节可复现，而搜索里每次掷骰
# 又确实带随机性。传的是**种子整数**：同一节点"先推演、后落实"两次都能各建一个 `random.Random`
# 而复现同一串骰子，所以推演出来的局面就是真落实进去的那个。
def battle_seed(game):
    """从真实对局的种子派生搜索用的战斗随机种子；同一 seed、同一回合可复现。"""
    return (game.seed or 0) * 1000003 + game.turn * 1009

def child_seed(parent, gen, cell):
    """子节点的战斗随机种子：把"动的是谁、动到哪"揉进父种子（用固定算法，不依赖 hash 的随机盐）。"""
    return (parent * 6364136223846793005
            + ((gen.row * 131 + gen.col) * 131 + cell[0]) * 131 + cell[1]) & 0xFFFFFFFFFFFFFFFF

# === 分数 ===
def general_base_value(gen):
    """一名武将的基础身价 / 存活与否的基础分数估值：100  × (武力 + 5)。

    **只看武力、不看体力**——所以这一项只回答"这个人还在不在"，血多血少不影响它。
    """
    return SCORE_GENERAL_BASE_JU  * (gen.might + 5)

def general_value(gen):
    """一名武将的身价 -> 分。**目前就是 `general_base_value`（只看武力）**。

    留成单独一个名字，是因为"身价"这个口径改过好几轮（曾经想过按体力打折、也想过只算战力已计的
    部分），各调用点（`_roster_score` / `_weak_exposure_score` / 撤退落脚点打分）都按这个名字取——
    将来真要做"残血降权"之类，只改这里一处。
    """
    return general_base_value(gen)


def terrain_value(game, cell):
    """一格地的**地形分** -> 分（`SCORE_TERRAIN_JU` 查表）。

    ju 版里只有**城池**给分（1000）、通路为 0、障碍为 0：通路遍地都是，给分只是给"多占一格"
    加噪声。留下的是**真的稀缺**的地方——城池（回体力、守城加成、收官）。
    """
    return SCORE_TERRAIN_JU[game.grid[cell[0]][cell[1]]]


# === 单挑的解析推演（期望值口径，只给"该不该动"的门槛用） ===
# `death_risk` 按**期望值**算"挨下一刀会不会死"。它只用在粗判的地方（`_blow_gate` 规则一、
# defense 里那几个闸门）——这些是"该不该动"的闸门，不该拿一仗的随机结果去赌；真正的一仗由
# `resolve_assault` 掷骰推演（见上）。
# （`_moves` 的规则二**不走这里**：它用 `racing_fast` 精确算"守将死战不退时的胜率"。）
# 曾经这里还有一组 `average_damage` / `duel_race` / `wins_duel`（"双方死战谁先倒"的赛跑），
# 在 ju 里已经没人调用了，已删。
def death_risk(stamina, foe_might):
    """挨对方**下一刀**阵亡的概率（0~1）。"""
    if stamina <= 0:
        return 1.0
    top = LOSS_MAX_PER_MIGHT * foe_might
    return 0.0 if top <= 0 else (top - min(top, stamina - 1)) / top

def defender_stamina(game, gen, cell):
    """守城加成：守军在城池里开打，体力先 ×CITY_DEFENSE_MULT（四舍五入）。"""
    if game.grid[cell[0]][cell[1]] == CITY and not gen.city_boost:
        return int(math.floor(gen.stamina * CITY_DEFENSE_MULT + 0.5))
    return gen.stamina

def sigma(game, gens, cell):
    """一组武将**站在 cell 上**的战斗力之和 Σ(武力 × 加成后的体力)。

    单回合掉血 ∝ 对方武力、能挨的回合数 ∝ 体力，所以一名武将"能换掉的血量"正比于 武力×体力——
    这个乘积就是他的战斗力。体力取**守城加成后**的（`defender_stamina`，城池 ×1.2）：这一组是
    **驻在 cell 上**的那一方，守城加成该算给他们（规则二比守军，就是这个口径）。

    攻方不站在这一格上，他们的战斗力**不走加成**（直接 `武力×体力`，见 `_take_cell_prob`）。
    """
    return sum(g.might * defender_stamina(game, g, cell) for g in gens)

# === 归属概率场（`offense.position_eval` 的"格子归谁"那一半） ===
# **最简版**：不做任何推演/动态规划，只看**地图上的 BFS 距离**。
#
#   每个格子归谁 = "两方摊到这一格的加权战力"之比（见 `prob_field`）。
#   一方摊到某格的加权战力 = Σ(该格的**距离权重** × 武将战力)，只算够得着的武将。
#
# 距离权重按 `PROB_WEIGHT` 查表：脚下 1.0，往外每远一格降一档，超过表长就是 0（够不着 = 不计）。
# 就这么直白——早先那套"双方各走若干个回合、按步做 DP、逐回合调衰减"的写法虽然更"像"真实推演，
# 但旋钮太多、行为难预期，而且换回合时分数会抖。现在只留这一张固定权重的距离衰减表：
# 它**只跟"谁离得近"有关**，谁走没走过一步都不影响，所以同一局面反复算都是同一个值，天然平滑。
#
# 旋钮：
PROB_WEIGHT = (1.0, 0.25, 0.20, 0.10)   # 距离 0/1/2/3 格的权重（距离 >= 4 一律 0）

def prob_field(game, player=None, turns=None):
    """按**距离权重**算出归属概率场 -> ({格: (P(P1), P(P2))}, None)。

    每一个可通行格：把双方够得着的武将按 `PROB_WEIGHT[距离] × 战力` 摊上去，再比两边之和：

        P(P1 @ cell) = ΣP1[权重(距离) × 战力] / ( ΣP1[...] + ΣP2[...] )

    **两边都是 0 的格子就是 `(0.0, 0.0)`：谁都没控制**（3 步内没有任何一方的兵）。早先这里留着
    `None`、最后交给 `prob_fill_empty` 抄最近的格子填上，那是**假**的——"外围空格仍有合理的归属
    值"听起来平滑，实际是把几格之外某个人的地盘凭空安到了这一格上，于是搜索会以为"那格是我的"。

    改直之后的**唯一代价**在**后方无人可达的城池**上：那 1000 分两边都摊不到（旧版按抄来的概率
    对半分，等于两边各白拿 500）。由 `owned_territory` 里一笔"**谁先到归谁**"的补丁补回来
    （见 `_unclaimed_city_shares`）——那才是这一格真正的价值归属。粮草分 / 弱将分那两处对 `(0.0, 0.0)`
    的反应是**自然**的（一个是 `p <= 0` 直接跳过、一个是乘 0），不必打补丁，见 `_grain_score` /
    `_weak_exposure_score`。

    **两个参数都不参与计算**（`player` 是"起手方"、`turns` 是"推几个回合"）：这个最简模型
    没有先后手、也没有推演，两个都只是**兼容旧调用的占位**，传什么都不影响返回值。
    `analysis/prob_bench.py` 那种"逐回合看演化"的用法因此只会画出同一张图——那是这个模型的
    **固有性质**，不是 bug。

    返回的第二项（可达表）固定是 `None`：旧模型用它做 `detail` 显示，最简版不做这一步。
    """
    pow1 = _side_weight(game, P1)                    # 按 `cells` 下标的 list（见 `_side_weight`）
    pow2 = _side_weight(game, P2)
    _, idx_of, _near = _side_weight_tables()         # 已缓存的元组，取 `idx_of` 零成本
    own = {}
    for cell in prob_walkable(game):
        i = idx_of.get(cell)
        if i is None:                                # 理论上不会：prob_walkable 就是可通行格
            own[cell] = (0.0, 0.0)
            continue
        a, b = pow1[i], pow2[i]
        total = a + b
        own[cell] = (a / total, b / total) if total > 0 else (0.0, 0.0)
    return own, None

def _side_weight(game, player):
    """一方在**每个格子上**的加权战力 -> {格: Σ(距离权重 × 战力)}。

    逐名武将取它的"附近格"（`_near_cells_idx`，**预表化**：只含距离 0..3、权重 > 0 的那几格），
    把 `权重 × 战力` 累加到对应格上。战力取 `might × stamina`，**不加城池加成**：加成是对
    同一格上所有武将统一乘的常数，在"两方占比"里分子分母同乘、约掉了。

    **为什么要预表、且用整数下标累加**：
      1. 现扫 `_bfs_distances()[gen.pos]` 是**九成白干**——那张表每个源格有 50 多个条目，而距离 <4
         （权重非零）的只有 7 个左右；预表之后每名武将只遍历那 7 对，且权重**已经乘好**。
      2. 累加用 **`list` + 整数下标**（`acc[i] += w * weight`）而不是 `dict` 查格子元组：
         实测同样 15.6 万局面，`dict.get` 版 4624ms、本版 **2942ms（−36%）**。
         （顺带一提：`defaultdict(float)` 反而**更慢**——5474ms，它走 Python 层的
         `__missing__` 协议，不如 `dict.get` 的 C 实现。）
    出口是**按 `_side_weight_tables()` 的 `cells` 下标的 list**（不是 `{格: 分}`）：唯一调用方
    `prob_field` 正是按那个顺序取两边、逐个格算占比，于是省掉"建 dict 出口"（实测占本函数
    ~26%）与出口后的两次 `.get`。**返回 list 而不是 numpy 数组**：取用是逐格标量的，
    numpy 标量拆箱比 list 索引慢一倍多（实测 list 10.1µs vs np 23.1µs）。
    """
    cells, idx_of, near = _side_weight_tables()
    acc = [0.0] * len(cells)
    for gen in game.generals:
        if not gen.alive or gen.owner != player:
            continue
        weight = gen.might * gen.stamina
        if weight <= 0:
            continue
        base = idx_of.get(gen.pos)
        if base is None:                                  # 站不在可通行格上（理论上不会）
            continue
        for i, w in near[base]:
            acc[i] += w * weight
    return acc


# "每个格 -> 它附近（距离 0..3）那些格各自的权重"的预表，**只跟地图有关**，懒建一次。
_NEAR_CACHE = None
_SW_TABLES = None

def _near_cells():
    """{源格: [(附近格, 权重), ...]}；只含 `PROB_WEIGHT > 0` 的（距离 0..len(PROB_WEIGHT)-1）。

    概率场要为每个可通行格算一遍，而这一步每局要跑几万次（每名武将 × 每次搜索），所以把
    "按地图定死的"这部分——哪些格在附近、各自权重几何——**预表一次**，之后纯查表。
    """
    global _NEAR_CACHE
    if _NEAR_CACHE is None:
        far = len(PROB_WEIGHT)
        table = {}
        for src, dists in _bfs_distances().items():
            table[src] = [(cell, PROB_WEIGHT[d]) for cell, d in dists.items() if d < far]
        _NEAR_CACHE = table
    return _NEAR_CACHE

def _side_weight_tables():
    """`_side_weight` 的三张相关表 -> (格列表, {格: 下标}, {下标: [(附近格下标, 权重)]})。

    由 `_near_cells()` 派生，把"格子元组"换成"整数下标"，好让累加走 list 索引（见 `_side_weight`）。
    只跟地图有关，懒建一次。
    """
    global _SW_TABLES
    if _SW_TABLES is None:
        near = _near_cells()
        cells = list(near)
        idx_of = {cell: i for i, cell in enumerate(cells)}
        near_idx = []
        for cell in cells:
            near_idx.append([(idx_of[nb], w) for nb, w in near[cell] if nb in idx_of])
        _SW_TABLES = (cells, idx_of, near_idx)
    return _SW_TABLES

def _arrival_turn(game, gen, dist):
    """这名武将走到 `dist` 步外的那格，**最早能站上去的全局回合号** -> int（越小越早）。

    节奏就是游戏那条"每回合回 `MOVE_POINTS` 点行动力、走一格花一点"：

      * **现在轮到的一方**：手上剩的行动力 `move_points` 这一回合立刻能花；之后每个自己的回合
        再来 `MOVE_POINTS` 点；
      * **另一方**：得等下一个回合（那是 `game.turn + 1`），那时按 `reset_turn` 给
        `MOVE_POINTS − move_debt` 点，之后同样每回合 `MOVE_POINTS`。

    双方交替出手，所以"自己的下一个回合"在全局回合号上隔 **2**。够不着（`dist` 比这一回合能走的
    还远）就往后数这些 2 格的轮回。

    **这是一处粗算**：当回合交替的先后手、撤退欠账的累加、以及"路上会不会被人挡住/被打死"都没算，
    只看"谁离得近、谁现在手上的行动力多"。要更准得跑一遍双方 `compute_reachable` 的 BFS 再排回合，
    那是另一笔账（`owned_territory` 每搜一个节点就要调一次，付不起）。
    """
    if gen.owner == game.current:
        first_turn, usable = game.turn, gen.move_points
    else:
        first_turn, usable = game.turn + 1, max(0, MOVE_POINTS - gen.move_debt)
    if dist <= usable:                                # 这一趟就走得到
        return first_turn
    left = dist - usable
    return first_turn + 2 * ((left + MOVE_POINTS - 1) // MOVE_POINTS)


# 无人控制的城池，两边"最早到达"只差**一回合**时，先到那一方拿几成（见 `_unclaimed_city_shares`）。
# 差一回合多半只是先后手/欠账的零头，判不出"这城是谁的"；给 8:2 而不是直接全给，让搜索知道
# "这一格我略有先手、但还没拿下"，不会为了一个回合的差距把它当成稳拿的城去抢。
UNCLAIMED_NEAR_TIE = 0.8


def _unclaimed_city_shares(game, cell, pot):
    """**无人控制**（双方概率都是 0）的城池那一格，`pot` 分该记给谁 -> (P1 那份, P2 那份)。

    判据是"**谁先到**"：各自取本方所有活将里**最早能站上这一格**的那个回合（`_arrival_turn`）。
    差**两回合以上**才认作一方先到、全给那一方（`pot` / 0）；**只差一回合**则按
    `UNCLAIMED_NEAR_TIE` 分（先到方 8 成、另一方 2 成）——一个回合的先后多半只是零头，不足以
    判定归属；两边一样早、或者两边根本都走不到，就 `pot/2` 对半。

    **为什么值得单独补这一条**：`terrain_value` 那 1000 分是靠归属概率摊出去的，而"双方都不控制"
    的格子概率恰好是 `(0.0, 0.0)`——不补的话，一座深处后方、暂时谁都够不着的城池会**凭空值 0 分**。
    它明明还值 1000（能进城回血、能收官），只是"暂时没人占"而已。旧版靠 `prob_fill_empty` 把附近
    的概率抄过来，对半摊成各 500——"各 500"这个数是对的（谁都没占），但**来源是错的**（抄的是几格
    外某人的地盘）。这一版按"谁先到"判，城市该给谁就清清楚楚。
    """
    best = {P1: None, P2: None}
    for gen in game.generals:
        if not gen.alive:
            continue
        dist = path_steps(gen.pos, cell)
        if dist >= _BFS_FAR:
            continue                                  # 走不到（不连通）：这一方指望不上他
        t = _arrival_turn(game, gen, dist)
        if best[gen.owner] is None or t < best[gen.owner]:
            best[gen.owner] = t
    a, b = best[P1], best[P2]
    if a == b:                                        # 同时到；或两边都到不了（None == None）
        return pot / 2, pot / 2
    if a is None:
        return 0.0, pot
    if b is None:
        return pot, 0.0
    if abs(a - b) == 1:                               # 只差一回合：按 8:2 分，先到方多拿
        near = pot * UNCLAIMED_NEAR_TIE
        return (near, pot - near) if a < b else (pot - near, near)
    return (pot, 0.0) if a < b else (0.0, pot)


def owned_territory(game, own, player):
    """按概率加权的地盘分 -> (我方的期望地盘分, 对方的期望地盘分)。

    一格的分值**就是 `terrain_value`**（只剩城池，见那里），乘上"这一格归谁"的概率。和
    `Game.territory_scores` 的**硬归属**（谁近算谁的）不同：这里是概率加权，所以半边格子不会被
    整个判给对方，期望值因此连续。

    **无人控制的城池额外补一笔**（见 `_unclaimed_city_shares`）：这类格子概率是 `(0.0, 0.0)`，
    照上式摊出来是 0，可城池的 1000 分不因为"暂时没人占"就消失。补的这一笔按 P1/P2 算，所以下面
    `unclaimed[player]` / `unclaimed[1 - player]` 各自对号入座。
    """
    mine = theirs = 0.0
    for cell, p in own.items():
        base = terrain_value(game, cell)
        unclaimed = (0.0, 0.0)
        if base > 0.0 and p[P1] <= 0.0 and p[P2] <= 0.0:  # 没人控制的地盘（只有城池 base > 0）
            unclaimed = _unclaimed_city_shares(game, cell, base)
        mine += base * p[player] + unclaimed[player]
        theirs += base * p[1 - player] + unclaimed[1 - player]
    return mine, theirs

class Snapshot:
    """临时把局面改一改再算分用的存档（位置、体力、死活、守城加成、**行动力**、**撤退欠账**、粮草）；算完**必须**原样还回去。

    **行动力要存**（`move_points`）：`_simulate` 现在会结清强攻那两笔账（见那里的说明），而
    `resolve_assault` 要把同一仗**连推好几遍**、每遍之间靠 `restore` 还原——不还行动力，
    几遍的扣费就会累加，"这一刀花几点"越推越多，落进局面的那一遍也就对不上了。

    **`move_debt` 也要存**：守将撤退时欠下的"下回合要还的行动力"（见 `SimBattle.retreat`）。
    多遍推演时，落选那几遍留下的欠账会顺着累积、污染后面所有推演，所以一并还原。
    （原先这一项不在 `Snapshot` 里，靠每个调用方手写 `snap.debts = {...}` 补——四处复制、
    还容易漏，现在收进这里。）
    """

    def __init__(self, game):
        self.game = game
        self.saved = [(g, g.row, g.col, g.stamina, g.alive, g.city_boost, g.move_points,
                       g.move_debt)
                      for g in game.generals]
        self.grain = dict(game.grain)

    def restore(self):
        for gen, row, col, stamina, alive, boost, mp, debt in self.saved:
            (gen.row, gen.col, gen.stamina, gen.alive, gen.city_boost,
             gen.move_points, gen.move_debt) = row, col, stamina, alive, boost, mp, debt
        self.game.grain.clear()
        self.game.grain.update(self.grain)

class SimBattle:
    """一场**搜索用**的模拟交战：带随机伤害，攻守双方都按自己那套账决定"接着打还是退"。

    只 mock 出 `atk_should_hold` / `ai_pick_defender` 会问到的那些公开状态——所以那两套策略能
    **原样**搬进搜索里（这正是要的：搜索里的撤退时机与点将 = 真实对局里那一套）。每掷一次骰子都真的
    改体力、判死活，所以打完就是"随机的那一种可能"，是一个具体的、能继续往下搜的局面。
    """

    def __init__(self, game, attacker, defenders, rng, cell):
        self.game = game
        self.rng = rng
        self.atk = attacker
        self.defenders = list(defenders)
        self.cell = cell
        self.origin = attacker.pos          # 攻方出发格（守方"不能迎着这个方向撤"，见 retreat_paths）
        self.dfd = None
        self.round = 0
        # **这一仗（整场进攻）有没有砍过刀**——`_clash` 一置 True 就不再变，**换守将也不清**。
        # 用于"偷袭"（整场只砍一刀就撤）：不能拿 `round` 判，因为 `round` 一换守将就归零
        # （见 `resolve` 里那句，照真实 `Battle.begin_fight`）——第二场开打前那次问会误判成"还没打过"。
        self.struck = False
        # 现在轮到谁做"接着打 / 退"的决定——`can_retreat` 要看它才知道该问攻方还是守方
        # （照真实 `Battle.chooser` 的做法）。攻方先问、守方后问，与真实对局同一顺序。
        self.chooser = None
        self.retreat_choices = []           # 守方撤退时的候选落脚点，给 `ai_pick_retreat` 读

    def can_retreat(self):
        """**现在该做决定的那一方**有没有撤退的权利 —— 照真实 `Battle.can_retreat` 的两支：

          * 攻方：付得起撤退那笔行动力就行；
          * 守方：得真有退路（见 `retreat_paths`；没退路就只能接着打，`ai_should_hold` 也靠它判）。
        """
        if self.chooser is self.dfd:
            return bool(self.retreat_paths())
        return self.atk.move_points >= ATK_RETREAT_COST

    def _came_direction(self):
        """攻方是从哪个方向来的（从争夺格指向攻方出发格的单位向量）；守方撤退第一步不能迎着它。"""
        dr = self.origin[0] - self.cell[0]
        dc = self.origin[1] - self.cell[1]
        return ((dr > 0) - (dr < 0), (dc > 0) - (dc < 0))

    def retreat_paths(self):
        """守方现在能撤到哪几格、各要几步 -> {落脚格: 步数}（照真实 `Battle.retreat_paths`）。

        从争夺格做 BFS（可以拐弯、不要求走直线），四条约束：第一步不能迎着攻方来的方向；
        中途每格要过得去；落脚那格还要停得下；已撤格数不得超行动力。步数 = BFS 最短距离，
        也就是这一撤要透支的行动力（由 `resolve` 记到 `move_debt` 上）。
        """
        gen = self.dfd
        if gen is None:
            return {}
        limit = min(RETREAT_MAX, gen.retreat_room)
        if limit <= 0:
            return {}                                   # 退满了，没得退
        came = self._came_direction()
        seen = {self.cell}
        dests = {}
        q = deque([(self.cell[0], self.cell[1], 0)])
        while q:
            r, c, d = q.popleft()
            if d >= limit:
                continue
            for dr, dc in DIRS:
                if d == 0 and (dr, dc) == came:
                    continue
                nr, nc = r + dr, c + dc
                if (nr, nc) in seen or not self.game.can_transit(gen, nr, nc):
                    continue
                seen.add((nr, nc))
                if self.game.can_stop(gen, nr, nc):      # 停不下就只当路过
                    dests[(nr, nc)] = d + 1
                q.append((nr, nc, d + 1))
        return dests

    def _clash(self):
        """交手一回合：双方同时各掷一个 [1, 2×对方武力] 的伤害（和真实 Battle.roll 同一套）。"""
        self.round += 1
        self.struck = True                  # 这一仗（整场进攻）已经砍过至少一刀了，见 `_strike_hold`
        self.atk.add_stamina(-self.rng.randint(1, LOSS_MAX_PER_MIGHT * self.dfd.might))
        self.dfd.add_stamina(-self.rng.randint(1, LOSS_MAX_PER_MIGHT * self.atk.might))
        if self.atk.stamina <= 0:
            self.atk.stamina, self.atk.alive = 0, False
        if self.dfd.stamina <= 0:
            self.dfd.stamina, self.dfd.alive = 0, False
        return self.dfd.alive

    def resolve(self, should_hold, pick, dfd_should_hold=None, dfd_pick_retreat=None,
                fight_base=0):
        """把这场仗打到有结果 -> (kills, driven, taken, died, retreated)。

        四个钩子就是真实对局里的那四套判断：
          * `should_hold(battle)`       攻方的"继续还是收手"（真实对局里传 `atk_should_hold`）；
          * `pick(battle)`              守方的"谁先出阵"（传 `defense.ai_pick_defender`）；
          * `dfd_should_hold(battle)`   守方的"继续还是撤"（传 `defense.ai_should_hold`）；
          * `dfd_pick_retreat(battle)`  守方"撤到哪一格"（传 `defense.ai_pick_retreat`，读
                                        `battle.retreat_choices` 的下标）。

        撤退的时机照真实 `Battle` 的状态机，**这是关键**（见 `_want_retreat`）：
          * **每回合打完**（双方都还活着）才轮到"攻方先、守方后"决定要不要撤；
          * **第二场开打前**也各给一次机会（攻方先）——这时攻方已经打了一场、守方却是生力军；
          * **第一场开打前不给**：必须打满 1 回合才能撤（所以"首个守将必挨一回合"）。
        任一方说不打了，其所在这一场就此收场。

        **`fight_base` 是"从第几场接着打"**：正常从头打是 0；但**中途接班**时（守方上一位
        守将刚撤走、下一位顶上来）该从 1 起——那样本轮就是"第 2 场"，于是走
        **"开打前先问双方收不收手"**那一步，而**不是**先互砍一刀（正是真实
        `Battle.begin_fight` 在 `fight_no > 1` 时的起手）。漏掉它，接班的那一仗会凭空多挨一刀。

        传 `None` 表示"这一方永远接着打"——守方那两个钩子不给就退回旧行为（守方死战不退）。

        返回的 `retreated` 是**最后退的是哪一方**：`None` / `"atk"` / `"dfd"`。
        """
        if len(self.defenders) > 1 and pick is not None:   # 出场顺序由守方自己那套点将来定
            first = pick(self)
            self.defenders.insert(0, self.defenders.pop(first))
        kills, driven = [], []
        fight_no = fight_base
        for dfd in self.defenders:
            if not dfd.alive:
                continue
            fight_no += 1                               # 第几场（守军最多两名 -> 最多两场）
            self.dfd = dfd
            # **换守将就把 `round` 归零**——照真实 `Battle.begin_fight`（它每让一名守将上场都
            # `self.round = 0`）。`round` 是"**这位守将**打了几回合"、不是"整仗打了几回合"：
            # 引擎的 `consecutive`（战报"第几回合"）、`pre_round` 都按这个口径算。
            # 漏了这一步，模拟里第二场开打前的 `round` 会是 2、3…（该是 0），凡是读 `round`
            # 判断"打过没有"的钩子都会误判（"偷袭"就是——它现在改读 `self.struck`，不受影响）。
            self.round = 0
            start = dfd.stamina                         # 这一场开打前，他还剩多少
            # **第二场开打前**：双方都能先收手（真实 `Battle.begin_fight`：fight_no > 1 时
            # 从 CHOOSE_ATK 起手）。第一场没有这一步——`READY` 起手，要先打一回合。
            if fight_no > 1:
                who = self._want_retreat(should_hold, dfd, dfd_should_hold, dfd_pick_retreat)
                if who == "atk":
                    self._mark_driven(driven, dfd, start)
                    return tuple(kills), tuple(driven), False, False, "atk"
                if who == "dfd":
                    self._mark_driven(driven, dfd, start)
                    continue                            # 这一位退场；还有别的守将就接着打
            while True:
                if not self._clash():                   # 守将倒下：被歼灭
                    kills.append((dfd, start))          # 带上"这一场开打前他还有多少体力"，见 `_trial_key`
                    break
                if not self.atk.alive:                  # 攻方倒下：后面不打了
                    self._mark_driven(driven, dfd, start)
                    return tuple(kills), tuple(driven), False, True, None
                # **每回合打完**（都还活着）才轮到两边决定收不收手 —— 照真实 `Battle.update()`：
                # 不先判一轮，就会让守方"还没挨打就先跑"（那正是之前把进攻倾向压垮的原因）。
                who = self._want_retreat(should_hold, dfd, dfd_should_hold, dfd_pick_retreat)
                if who == "atk":
                    self._mark_driven(driven, dfd, start)
                    return tuple(kills), tuple(driven), False, False, "atk"
                if who == "dfd":
                    self._mark_driven(driven, dfd, start)
                    break                               # 这一位退场；换下一位（若有）
        return tuple(kills), tuple(driven), True, False, None  # 守军清空、就地进占

    def _want_retreat(self, should_hold, dfd, dfd_should_hold, dfd_pick_retreat):
        """问一轮"接着打还是退"：**攻方先、守方后**（照真实 `CHOOSE_ATK -> CHOOSE_DFD`）。

        返回 `None`（两边都继续）/ `"atk"` / `"dfd"`（谁说不打了）。守方说退时顺手把落脚点选好
        （`ai_pick_retreat` 读 `self.retreat_choices`）。
        """
        self.chooser = self.atk
        if not should_hold(self):
            return "atk"
        self.chooser = dfd
        if dfd_should_hold is not None and not dfd_should_hold(self):
            self.retreat(gen=dfd, pick=dfd_pick_retreat)
            return "dfd"
        self.chooser = None
        return None

    @staticmethod
    def _mark_driven(driven, dfd, start):
        """记一笔"这一场被打残、没打死"的守将（供歼灭/打残统计用）。"""
        if dfd.alive and dfd.stamina < start:
            driven.append((dfd, start - dfd.stamina))

    def retreat(self, gen, pick=None):
        """守方撤退：挑一格落脚、挪过去、把步数记成下回合要还的行动力（照 `Battle.apply_retreat`）。

        候选就是 `self.retreat_choices`（按"先近后远"排好，`ai_pick_retreat` 读它的下标）。
        `pick` 没给（或给的负数/越界）就退到最近的那一格。退完这一位就不在 `self.cell` 上了，
        所以后面"守军清空"的判定自然会把他排除掉。
        """
        options = sorted(self.retreat_paths().items(), key=lambda kv: (kv[1], kv[0]))
        if not options:
            return
        self.retreat_choices = options
        idx = pick(self) if pick is not None else 0
        if not (0 <= idx < len(options)):
            idx = 0
        dest, steps = options[idx]
        gen.row, gen.col = dest
        gen.add_move_debt(steps)                        # 下回合要还的行动力
        self.retreat_choices = []

def _simulate(game, gen, cell, rng, should_hold, pick,
              dfd_should_hold=None, dfd_pick_retreat=None,
              resumed=False, defenders=None, fight_base=0):
    """掷骰推演这一仗（**真的改** gen / 守将 的体力与位置）-> (kills, driven, taken, died, round)。

    这是 `resolve_assault` 的内核，只负责"打"，不负责"收场"：想不动局面，调用方自己拿
    `Snapshot` 包起来（`resolve_assault` 就是靠 `snap.restore()` 在多次推演之间还原的）。

    **`resumed=True` 表示"这一仗不是从头开打、而是接着打"**（调用方给的 `defenders` 就是"接下来
    还在这格的守军"，顺序照真实对局那一刻的样子），于是有两件事与"从头开打"不同，都照真实
    `Battle` 的续战路径：

      * **不扣冲锋费**：踏进这一格的那笔 `ATTACK_COST` 早在最初 `charge` 时付过了；
      * **不再点将**（`pick` 传 `None`）：出场顺序在开战那一刻就定死，不能把正在打的那位换下去。

    再加上 `fight_base` 决定**第一位守将算第几场**（只影响"开打前先不先问双方收不收手"）：

      * `0`（默认，"坚持打"那一支）：当前那位守将**本来就在打着**，接着打下一回合即可——
        没有"开打前问"这一步；
      * `1`（"撤→同伴接班"那一支）：同伴是**新上场**的，照 `begin_fight`（`fight_no > 1`）应当
        **先问双方收不收手**，而不是先互砍一刀。

    不传 `defenders` 就现取格上的守军（从头开打的常规路径）。
    """
    if defenders is None:
        defenders = [g for g in game.generals_at(*cell) if g.owner != gen.owner]
    if not defenders or gen.exhausted:
        return (), (), False, False, None      # 空打：没退过谁，第 5 位与"没退"同义
    if not resumed:
        gen.move_points = max(0, gen.move_points - ATTACK_COST)   # 冲锋费（首战才付）
    city = game.grid[cell[0]][cell[1]] == CITY
    if city:
        for dfd in defenders:
            dfd.apply_city_boost()                    # 守城加成 ×1.2（和真实交战同一刻、同一倍率）
    battle = SimBattle(game, gen, defenders, rng, cell)
    kills, driven, taken, died, retreated = battle.resolve(
        should_hold, None if resumed else pick, dfd_should_hold, dfd_pick_retreat,
        fight_base=fight_base)
    if city:
        for dfd in defenders:
            dfd.drop_city_boost()                     # 打完压回原比例（照真实 finish，活死都压）
    # **就地进占**：守军被清空、攻方没退没死，攻方就挪进这一格——照真实 `Battle.apply()`。
    # 漏掉这一步，搜索里"打赢的强攻"就只体现为"守将掉了血"：`gen.pos` 还停在出发格，
    # 于是"廖化攻下合肥"在搜索树里长得像"廖化走到合肥边上"，下一步怎么走、以及整条链的位置分
    # 都会跟实战对不上。（`Battle.apply` 的另外三条闸门在 `resolve` 的返回值里已经有了：
    # `atk_retreated` -> 返回的 `retreated`；`atk.alive` -> 返回的 `died`；"还有守将" -> `taken`。）
    if taken and not died:
        gen.row, gen.col = cell
    else:
        # 没进占：撤退那一笔也结清（`max(0, …)` 会把"付不起"夹住——行动力 1 只能结第一笔，
        # 与真对局一致：付不起 `ATK_RETREAT_COST` 时本来就不给撤退）。
        gen.move_points = max(0, gen.move_points - ATK_RETREAT_COST)
    return kills, driven, taken, died, retreated

def _trial_key(item, gen):
    """一遍推演的"运气分" -> 分（越大越好运，供 `resolve_assault` 排序）。

    `item` = `(种子, 战果, 攻方这一仗掉的血)`，`战果` = `_simulate` 的
    `(kills, driven, taken, died, rounds)`；`gen` 是攻方武将。

       运气分 = （守军的损失）− （我方的损失）

    两边的损失都按**同一套口径**算——一名武将"没了"= 身价 + 掉掉的血：

        general_base_value(他)  = (武力+5)×30          身价（人还在不在）
      + (他掉掉的血) × 武力                            这一场把他打没了所削掉的战斗力

      * **阵亡**（`kills` 里是 `(武将, 开打前体力)`）：两笔都算——身价 + 从开打前打到 0 的血。
      * **打残 / 被逼退**（`driven` 里是 `(武将, 掉了多少血)`）：只有血那笔（人还在，身价不动）。
      * **我方**同理：我这一仗掉的血 × 我的武力（`hurt`）；**我若阵亡**，再补上我的身价
        （血那笔 `hurt` 这时已等于开打前的体力，无需另算）。

    **为什么两笔都要算**：只按身价算，"把一个满血守将打成一具尸体"和"把一名只剩 1 点血的守将
    收掉"会得到同样的分，可前者削掉的战斗力远大于后者——那份差别正是"这一刀值多少分"里最实的
    一块。补上"掉掉的血 × 武力"之后，两笔合起来才等于"这个人在这一仗里被抹掉的战斗力总量"。

    **为什么我方阵亡不再给 `-inf`**：早先攻方一死就直接判最后一名（人没了是断崖）。但那是个
    **绝对**判断、和守军的损失脱钩——于是"我掉光、把对面两个守将也都打没了"这种同归于尽，
    被算得和"我掉光、对面毫发无伤"一样糟。改成同样按上面两笔扣之后，同归于尽会得到一个
    **接近对消**的分（双方身价相抵），而那才是它真正值多少。**代价**：搜索不再无条件躲开
    "我可能阵亡"的走法，改由这两笔的大小自己说话。
    """
    _seed, (kills, driven, _taken, died, _rounds), hurt = item

    foe_loss = 0.0
    for g, start in kills:                            # 歼灭：身价 + 从开打前打到 0 的血
        foe_loss += general_base_value(g) + start * g.might
    for g, lost in driven:                            # 打残 / 逼退：只算掉掉的血（人还在）
        foe_loss += lost * g.might

    self_loss = hurt * gen.might                      # 我这一仗掉的血（阵亡时即"开打前的体力"）
    if died:                                          # 我阵亡：再补上我的身价
        self_loss += general_base_value(gen)
    return foe_loss - self_loss


def resolve_assault(game, gen, cell, rng, should_hold, pick,
                    dfd_should_hold=None, dfd_pick_retreat=None):
    """把一次强攻**真的打进局面**（供模拟规划用）-> (kills, driven, taken, died, round)。

    后两个钩子是**守方**的"接着打还是撤"与"撤到哪一格"，不传就是守方死战不退（见 `_simulate`）。

    **推演多遍、取运气第 `ASSAULT_RANK` 好的那一遍**（共 `ASSAULT_TRIES` 遍）落进局面，理由见
    那两个常量的注释：一遍的运气成分会让"这一刀值多少分"抖得厉害，搜索挑棋就跟着抖。
    默认 5 遍取第 3（中位）。

    每遍用一个**从 `rng` 派生的种子**（不是直接拿 `rng` 掷）：这样既保证不同遍掷出不同运气，
    又让"选中的那遍"能被**原样重演**落进局面——直接拿 `rng` 掷会把它的状态用掉，之后重演不出来。
    同一个 `rng` 进来，推出的整串结果完全一样，所以同一局面照样逐字节可复现。
    """
    # 空打（没守军 / 行动力用尽）不必推演，直接照 `_simulate` 的空结果返回。
    defenders = [g for g in game.generals_at(*cell) if g.owner != gen.owner]
    if not defenders or gen.exhausted:
        return _simulate(game, gen, cell, rng, should_hold, pick,
                         dfd_should_hold, dfd_pick_retreat)

    # 每遍一个**不同的种子**（都从 `rng` 派生）：不同种子才掷出不同的运气，才有"挑一遍"可言。
    # 全用派生种子（而不是"第一遍直接用 rng"）是必须的：直接从 `rng` 掷会把它的状态用掉，
    # 之后想"把选中的那遍重演一次"就重演不出来了（状态已经往前走了）——那样落进局面的会是**另一仗**，
    # 和刚才排序选中的那遍对不上。
    seeds = [rng.randrange(1 << 62) for _ in range(ASSAULT_TRIES)]

    trials = []                                       # [(这一遍的种子, 战果, 攻方这一仗掉了多少血)]
    snap = Snapshot(game)
    try:
        for seed in seeds:
            start = gen.stamina                        # 这一遍开打前，攻方还剩多少
            result = _simulate(game, gen, cell, random.Random(seed),
                               should_hold, pick,
                               dfd_should_hold, dfd_pick_retreat)
            # 攻方这一仗掉的血：`_simulate` 不返回它，但它是排序键的一半（见 `_trial_key`），
            # 所以在这一步就地量出来（`gen` 就是被打进副本局面的那一名武将）。
            # **必须在 `snap.restore()` 之前读**：那一步会把局面整个打回原样。
            trials.append((seed, result, max(0, start - gen.stamina)))
            snap.restore()                            # 每一遍都以**同一局面**重来
    finally:
        snap.restore()

    trials.sort(key=lambda t: _trial_key(t, gen), reverse=True)   # 运气从好到坏
    pick_seed, _result, _hurt = trials[min(max(1, ASSAULT_RANK), len(trials)) - 1]

    # 把选中的那一遍**原样重演一次**：同一个种子 -> 同一串骰子 -> 同一仗；
    # 这一次不复原，让它真的落进局面（`resolve_assault` 的职责）。
    return _simulate(game, gen, cell, random.Random(pick_seed), should_hold, pick,
                     dfd_should_hold, dfd_pick_retreat)

def can_strike(board, gen, cell):
    """gen 这一回合能不能踏进 cell 跟人开打：先走到隔壁，再花 1 点移动力冲进去。

    `board` 只要能回答"这名武将的 reach 是多少"就行，即带一个 `reach_for(gen)`（见 `_ReachBoard`；
    也可以是个现成的 `{武将: reach}` 字典，那样走 `else` 那支）。
    """
    if gen.exhausted:
        return False
    if path_steps(gen.pos, cell) > gen.move_points:
        return False                                  # 太远，一眼否掉（省下后面的查表）
    if gen.pos in tuple(neighbors(*cell)):            # 已经贴着了，原地就能冲
        return True
    reach = (board.reach_for(gen) if hasattr(board, "reach_for")
             else board.reach[gen])
    return any(reach.get(nb, 99) < gen.move_points for nb in neighbors(*cell))

# === 攻方的"继续还是收手"：真实对局与搜索共用这一套 ===
# 放在 tactics（最底层）里，是为了让 ai.py 和搜索**用同一个函数**：搜索里的撤退时机必须就是真实
# 对局里的那套判断，不能另拍一份。它只读 battle 上的公开状态，所以两边都能调。
#   battle.game / battle.atk / battle.dfd / battle.cell / battle.can_retreat()
ATK_ROLL_SCALE = 1500   # 攻方"能不能拿下这一格"的 sigmoid 陡峭度（σ 差一份满血武将 ≈ 1500）
# 攻方"这一刀值不值得接着砍"的门槛：拿下这一格的概率**不超过**它，就收手、不白耗。
# `atk_should_hold`（真实对局）与 `atk_should_hold_fast`（搜索）共用**同一个**门槛——
# 两边的判据必须一致，否则搜索里"什么时候收手"就和实战对不上。
ATK_HOLD_FLOOR = 0.3

class _ReachBoard:
    """只带 `reach_for` 的最小局面缓存。

    关键是**按需算、且只算被问到的武将**：调用方通常只问一两名武将，若一上来就把全体武将的
    `compute_reachable` 都算一遍（外加两趟全场距离场），那些没被问到的份全是白算——历史上那
    曾是全程序 `compute_reachable` 最大的一处调用来源。

    距离场**不在这个类里**：搜索改用树根那份归属概率场（见 `defense.owner_prob`），
    全场距离场在这条路上已经没人要了。
    """

    __slots__ = ("game", "_reach")

    def __init__(self, game):
        self.game = game
        self._reach = {}

    def reach_for(self, gen):
        if gen not in self._reach:
            r = dict(self.game.compute_reachable(gen))
            r[gen.pos] = 0
            self._reach[gen] = r
        return self._reach[gen]

def _take_cell_prob(game, atk, defenders, cell):
    """本回合我方能不能攻下这一格的概率 -> 0~1（σ 优势过一个 sigmoid）。

    σ = Σ 武力×体力：单回合掉血 ∝ 对方武力、能挨的回合数 ∝ 体力，所以"能换掉的血量"正比于这个乘积。
    守军 σ 按 **`defender_stamina`** 算（守城 ×1.2）——真实对局里守方在城里有加成，搜索里也一样
    （`_simulate` 开打前同样 `apply_city_boost`）。`defenders` 传哪几名就按哪几名算。
    """
    if not defenders:
        return 1.0                                   # 已经没守军了，自然算攻下
    # 用 `_ReachBoard`（按需算）：`can_strike` 头一步就用 `path_steps` 查表把"够不着"的挡掉，
    # 够得着的才会真的去问 `reach_for`——所以只有少数几名武将的 reach 真被算出来。
    board = _ReachBoard(game)
    ours = [g for g in game.generals
            if g.alive and g.owner == atk.owner and can_strike(board, g, cell)]
    our_sigma = sum(g.might * g.stamina for g in ours)   # 攻方不在这一格上，不加守城
    their_sigma = sigma(game, defenders, cell)           # 守军驻此格，城池 ×1.2 算在内
    if our_sigma == 0 and their_sigma == 0:
        return 0.5
    return 1.0 / (1.0 + math.exp(-(our_sigma - their_sigma) / ATK_ROLL_SCALE))

def atk_should_hold(battle):
    """攻方的"这一刀接着砍还是收手" —— 真实对局与搜索**共用这一套**。

    先看一条**最高优先级**：比双方"挨对方下一刀阵亡的概率"——只要**我阵亡的概率大于对方**，说明
    这一刀我更可能先倒，**直接收手**（能撤就撤；没退路只能打）。

    这条不成立时，才看能不能拿下这一格（`_take_cell_prob`）：
      * 概率 > 0.5（有把握拿下）：接着砍——除非我的死险超过他的，否则总不亏；
      * 概率 ≤ 0.5（拿不下）：不白耗，立即收手。
    """
    game = battle.game
    if battle.dfd is None:
        return True                                  # 还没定守将（点将阶段），先接着
    dfd = battle.dfd
    mine = death_risk(battle.atk.stamina, dfd.might)
    theirs = death_risk(defender_stamina(game, dfd, battle.cell), battle.atk.might)
    if mine * battle.atk.might > theirs * dfd.might: # 按武将价值加权
        return not battle.can_retreat()              # 会死且同时死不赚：能撤就撤，没退路只能接着打
    if not battle.can_retreat():
        return True
    defenders = [g for g in game.generals_at(*battle.cell) if g.owner != battle.atk.owner]
    if _take_cell_prob(game, battle.atk, defenders, battle.cell) <= ATK_HOLD_FLOOR:
        return False                                 # 拿不下：立即收手，不白耗
    # 有把握拿下 -> 只要**对方**那一刀的死险不比我小，就接着磨（我更可能先倒的情况，上面那条已经拦掉了）
    return True

def _take_cell_prob_cheap(game, atk, defenders, cell):
    """`_take_cell_prob` 的**便宜版**：把"谁够得着本格"从 `can_strike` 换成 `path_steps` 粗筛。

    两处判据都要求"这一回合能踏进 cell"，差别在粒度：

      * `can_strike`（正式版）：先 `path_steps` 粗筛，再问 `reach` —— 精确，但要为够得着的
        每名武将算一次 `compute_reachable`（一次全场 BFS，约 20µs，人数一多就成主要开销）；
      * 这里：**只用 `path_steps(武将, cell) <= move_points`** —— 一次查表，几乎免费。

    粗筛把"绕着走还能刚好够到"的少数情况放宽/收紧了，实测判据翻转率 5%、一致率 95%。
    搜索里这个函数每次 `ai_should_hold`/`atk_should_hold` 都要问，省下的正是 `compute_reachable`。
    """
    if not defenders:
        return 1.0
    ours = [g for g in game.generals
            if g.alive and g.owner == atk.owner
            and path_steps(g.pos, cell) <= g.move_points]
    our_sigma = sum(g.might * g.stamina for g in ours)   # 攻方不在这一格上，不加守城
    their_sigma = sigma(game, defenders, cell)
    if our_sigma == 0 and their_sigma == 0:
        return 0.5
    return 1.0 / (1.0 + math.exp(-(our_sigma - their_sigma) / ATK_ROLL_SCALE))

def atk_should_hold_fast(battle):
    """**搜索专用**的简化版 `atk_should_hold`：逻辑一样，只把最贵的一步换成便宜版。

    真实对局用 `atk_should_hold`（完整版），搜索里用这个。三道闸门完全一致——没定守将先接着、
    我更易一刀死就收手（能撤就撤）、没退路只能打；只有最后的"能不能拿下"换成
    `_take_cell_prob_cheap`（`path_steps` 粗筛，不再逐个武将算 reach）。

    实测 18116 次真实搜索调用，**判据一致率 95%**（翻转的那 5% 是"够不够得着"的粒度差）。
    """
    game = battle.game
    if battle.dfd is None:
        return True                                  # 还没定守将（点将阶段），先接着
    dfd = battle.dfd
    mine = death_risk(battle.atk.stamina, dfd.might)
    theirs = death_risk(defender_stamina(game, dfd, battle.cell), battle.atk.might)
    if mine * battle.atk.might > theirs * dfd.might: # 按武将价值加权
        return not battle.can_retreat()              # 会死且同时死不赚：能撤就撤，没退路只能接着打
    if not battle.can_retreat():
        return True
    defenders = [g for g in game.generals_at(*battle.cell) if g.owner != battle.atk.owner]
    return _take_cell_prob_cheap(game, battle.atk, defenders, battle.cell) > ATK_HOLD_FLOOR


def grain_dist_weight(dist):
    """距粮 `dist` 步时的权重 -> 系数（超出 `GRAIN_DIST_WEIGHT` 表长就是 0）。"""
    return GRAIN_DIST_WEIGHT[dist] if 0 <= dist < len(GRAIN_DIST_WEIGHT) else 0.0


def _live(game, player):
    return [g for g in game.generals if g.alive and g.owner == player]

def _roster_score(game, player):
    """**存活武将的身价之和**（两方差在 `position_eval` 里取）-> 分。

    用 `tactics.general_value`（= `general_base_value`，`SCORE_GENERAL_BASE_JU ×(武力+5)`），
    **不含体力**——所以这一项只认**谁的人还在**，血多血少不影响。和 `Game.general_score`
    （`(SCORE_GENERAL_BASE + 体力)×武力`，计分板那一套）是两回事：那个还看"剩多少血"，于是
    "用弱将磨强将的血"这种交换也会被算成收益（见 `position_eval` 的说明）。这里只认生死，
    就不再有那种"掉血换分"的账了。
    """
    return sum(general_value(g) for g in _live(game, player))

def _front_cells(game, player):
    """**这一次搜索里**哪些城池算"靠近前线" -> {格子}。

    根节点（`plan_step`）算一次，整棵树沿用同一份，理由见 `_city_near_front`。
    只看得见开局那些敌人，之后敌将怎么挪、死没死，都不再影响这份名单。
    """
    foe = 1 - player
    foes = [g for g in game.generals if g.alive and g.owner == foe]
    return {(r, c) for r in range(GRID) for c in range(GRID)
            if game.grid[r][c] == CITY
            and any(path_steps((r, c), g.pos) <= FRONT_STEPS for g in foes)}

def _city_near_front(board, cell, player, front=None):
    """这座城算不算"靠近前线"：有敌将**走到本格**要 `FRONT_STEPS` 格以内 -> 算。

    距离用**通路步数**（`path_steps`）而不是"隔几格"：这才是"敌人几回合能贴上这座城"的真实距离
    （绕障碍、按 4 邻算）。比原来的曼哈顿半径 2 更准：那时隔着墙、斜角其实走不到的地方也算"前线"
    （如城 (2,4) 西北/东南那两个角，曼哈顿是 2、通路步数却是 4），而真正贴着城的三步内通路格反而
    漏在外面。

    `front` 给了就直接查那份**一次搜索定死的**名单（见 `_front_cells`），不现算。搜索里必须这么用：
    现算的话，"这座城算不算前线"会随着我方把兵推进过去、敌将被打退/打死而**中途翻档**，据城分
    于是忽高忽低（同一座城在父节点按 `CITY_HOLD_FRONT` 算、到子节点按 `CITY_HOLD_BACK` 算），
    搜索就会为了这种**自己造出来的抖动**挑棋。根节点定一次、整棵树不变，这一项才是稳定的。
    """
    if front is not None:
        return cell in front
    foe = 1 - player
    return any(g.alive and g.owner == foe and path_steps(cell, g.pos) <= FRONT_STEPS
               for gens in board.garrison.values() for g in gens)

def _city_hold_score(game, board, player, front=None):
    """据城分 -> 分。两部分：
      1. 每名我方武将站在城池里加一笔（站在城里本身的好处：回体力、收官快）。**分两档**：这座城
         靠前线（见 `_city_near_front`）给 `CITY_HOLD_FRONT`，在后方只给 `CITY_HOLD_BACK`——
         城在前线是据点、在后方只是歇脚处，值不了那么多分；
      2. 靠前线的城里再**加** 城中武将 σ ×(CITY_DEFENSE_MULT − 1)——守城那 1.2 倍只在前线兑现
         （后方没人来打，加成拿不到手），所以把"多出来的那一份体力"折成分记在这儿。

    `front` 是根节点定下的前线名单（见 `_front_cells`）：搜索里一路传下来，整棵树用同一份。
    """
    total = 0.0
    for gen in _live(game, player):
        if game.grid[gen.row][gen.col] != CITY:
            continue
        if _city_near_front(board, gen.pos, player, front):
            total += CITY_HOLD_FRONT
            total += gen.might * gen.stamina * (CITY_DEFENSE_MULT - 1)
        else:
            total += CITY_HOLD_BACK
    return total

def _grain_capacity(gap):
    """一名将还差 `gap` 点体力时，他能吃几石、每石按几点体力算 -> (石数, 每石点数)。

    **口径与 `offense._eat_pick` 挑"吃几石"完全一致**（那边也按这两支走）：

      * `gap <= GRAIN_HEAL`（"再吃一石就到顶"）：只吃 **1 石**，按**实际回血 `gap` 点**算
        （一石回去 10 点但只差 5 点，多出的 5 点被 `add_stamina` 夹掉、不算数）；
      * 否则：吃 `(gap-1)//GRAIN_HEAL` 石——**每一石都完整用掉**（不吃"最后那口会溢出"的那一石，
        与 `_eat_pick` 的"从大吃起、挑第一个吃完仍补不满的档"同一个意思），每石算满 `GRAIN_HEAL` 点。

    旧版 `_grain_score` 只认 `gap >= GRAIN_HEAL` 的将，**把 `gap < GRAIN_HEAL` 这批人整个漏掉了**
    （他们的粮在粮草分里不入账）；抽成这个函数就是为了让"粮草分"和"吃粮的性价比"两处用同一把尺子。
    """
    if gap <= GRAIN_HEAL:
        return 1, gap
    return (gap - 1) // GRAIN_HEAL, GRAIN_HEAL


def grain_unit_worth(game, own, player, cell):
    """某一格上的粮，**归我方时**每石值多少分 -> 分/石（该格最佳接粮人的单位效用）。

    就是 `_grain_score` 里那条"单位效用"，取**该格上我方最高**的那名接粮人：

        最大 over 能吃粮的我方武将：`每石点数 × 衰减^步数 × 该将武力 × 该格归我方的概率`

    "每石点数"见 `_grain_capacity`（缺口小的将只吃得下一石、且按实际回血折价）。

    用途是给 `offense._eat_pick` 当"这批粮留在原地值多少"的参照——吃掉的粮是从这一格里消失的，
    代价就是这一格少掉的粮草分。**口径与 `_grain_score` 一致**（同一个容量口径、同一个衰减、
    同一个概率场），只在**一处**比它严：

      * **只算"这一回合真的来得了"的将**：走过去要 `步数` 点行动力、吃一口还要 1 点，所以要求
        `行动力 ≥ 步数 + 1`。`_grain_score` 是**静态潜力**（那个将下回合还能来吃，所以照算），
        可 `_eat_pick` 问的是"**此刻**吃掉这格粮，代价是多少"——此刻来不了的将，这格粮对他
        这回合就是 0 产出，不该拿来当"别吃，留给他"的理由。少了这一条，一个行动力用光的强将
        会永远霸着那格粮的"最佳接粮人"名分，把真正吃得到的人挡在门外，粮就烂在原地了
        （实测被拦下的候选里 21% 是这种情况）。

    该格没有我方接得动的将（全满血 / 够不着 / 概率为 0 / 这回合来不了）时返回 0：
    没人能接的粮本来就不计分，吃掉它也就没有代价。
    """
    piculs = game.grain_at(*cell)
    if not piculs:
        return 0.0
    prob = own.get(cell)
    if prob is None:
        return 0.0
    prob = min(prob[player], 1.0)
    if prob <= 0.0:
        return 0.0
    best = 0.0
    for gen in _live(game, player):
        gap = gen.stamina_cap - gen.stamina
        if gap <= 0:
            continue                                      # 满血：接不动
        _barrels, pts = _grain_capacity(gap)              # 每石按几点体力算
        dist = path_steps(gen.pos, cell)
        if dist >= _BFS_FAR:
            continue                                      # 够不着
        if gen.move_points < dist + 1:
            continue                                      # 这一回合走不到 / 吃不了这口粮
        w = grain_dist_weight(dist)
        if w <= 0.0:
            continue                                      # 太远（表外）：这格粮对他价值 0
        #含义是w概率吃入，概率之外统一按50基础价值估算
        unit = (pts * gen.might * w + 50 * (1 - w)) * prob
        if unit > best:
            best = unit
    return best


def _grain_score(game, own, player):
    """**粮草分** -> 分：把"我方占优的格子上那些粮"按**能吃到的多少**折成战力。

    地盘分里本来含粮草（一格的分值 = 地形分 + 粮草分），但那样**粮草只按"格归谁"计价**——
    谁占着就算谁的，跟"有没有人去吃、吃不吃得下"无关。这一项改成把它挂到**接粮的武将**身上。

    做法是一趟**带容量的全局贪心**（这是一个可分运输问题：粮可拆、单位效用与运量无关，所以
    按单位效用从大到小贪心就是精确最优）：

      * **候选**：每一个"有粮的格子 × 一名还能吃的我方武将"配一条；
      * **单位效用**（每石粮值多少分）：
            `GRAIN_HEAL × 衰减^步数 × 该将武力 × 该格归我方的概率`
        三件事一起说"这石粮值不值得去拿"——粮本身回体力（`GRAIN_HEAL`）、**离得越远越不值**
        （每远一步打 `GRAIN_DIST_WEIGHT` 折，走过去要花行动力、可能还吃不上）、**接粮的人越强越值**
        （武力高的人回体力换来的战力更多）；
      * **容量**：每名将最多吃"体力缺口 ÷ `GRAIN_HEAL`"石（吃满为止）；每格的粮也只能被搬走一次。
        于是**一个将不会被多格重复计价**，粮也不会凭空多出来；
      * 按单位效用降序分配，谁吃满就退出，粮分完或人吃满即停。

    **两处相对旧版的修正**（旧版是"每格各自就近派一人、整堆计价"，两处都会造成虚高）：
      1. **容量**：旧版假设整堆粮都被吃掉，一个缺 2 点体力的将面前堆 10 石粮也按 10 石计价；
         现在按缺口封顶。满血的将容量为 0，自然出局——所以旧版那道 `GRAIN_EATER_HP` 门槛不再需要
         （它只是"缺血"的 0/1 粗切，还把"缺 1 点"和"缺满额"当成等价）。
      2. **效力最优**（不再是"距离最近"）：旧版只看几何距离，可能把粮派给跟前的**弱将**，
         而把远处那名强将晾着；现在按单位效用挑——距离近的弱将和距离远一些的强将之间，
         由"衰减 × 武力"这个乘积自己决定，不看距离一条线。

    只在 `position_eval` 里用（它手上才有概率场 `own`）。
    """
    # 能吃粮的我方武将 -> 容量（石）与"每石按几点体力算"。满血者容量 0，自然不在表里。
    # **口径与 `offense._eat_pick` 一致**（见 `_grain_capacity`）：缺口小的将只吃得下 1 石、
    # 且那一石按实际回血折价；不再像旧版那样把 `gap < GRAIN_HEAL` 的将整个漏掉。
    cap = {}
    pts_of = {}
    for gen in _live(game, player):
        gap = gen.stamina_cap - gen.stamina               # 还差多少体力到上限
        if gap <= 0:
            continue
        barrels, pts = _grain_capacity(gap)
        if barrels > 0 and pts > 0:
            cap[gen] = barrels
            pts_of[gen] = pts
    if not cap:
        return 0.0

    # 展开成交付对 (单位效用, 格, 将)，按单位效用降序。
    # **外层遍历 `game.grain`（只有几格有粮），不遍历 `own` 的全部可走格**（约 54~70 个）：
    # 那样每格都要 `grain_at` 查一次、再 `continue` 掉九成多的空格。实测同样的结果、
    # `_grain_score` 快约 26%（`position_eval` 的大头之一）。
    jobs = []
    for (r, c), piculs in game.grain.items():
        if not piculs:                                # 字典里可能残留 0（`take_grain` 取空会删，兜底）
            continue
        p = own.get((r, c))
        if p is None:                                 # 概率场没覆盖这格（不可达）：当 0 处理
            continue
        prob = min(p[player], 1.0)
        if prob <= 0.0:
            continue
        for gen in cap:
            dist = path_steps(gen.pos, (r, c))
            if dist >= _BFS_FAR:                          # 够不着：这格粮对他价值 0
                continue
            #含义是weight概率吃入，概率之外统一按50基础价值估算
            w = grain_dist_weight(dist)
            unit = (pts_of[gen] * gen.might * w + 50 * (1 - w)) * prob
            if unit > 0.0:
                jobs.append((unit, (r, c), gen))
    if not jobs:
        return 0.0
    jobs.sort(key=lambda t: -t[0])

    # 贪心分配：粮按格扣、容量按将扣，谁先见底谁退出。
    total = 0.0
    piles = {}                                            # 格 -> 还剩几石（原地销账，不重复卖）
    for unit, cell, gen in jobs:
        room = cap.get(gen, 0)
        if room <= 0:
            continue
        if cell not in piles:
            piles[cell] = game.grain_at(*cell)
        avail = piles[cell]
        if avail <= 0:
            continue
        take = min(avail, room)
        total += unit * take
        piles[cell] = avail - take
        cap[gen] = room - take
    return total

def weak_weight(gen):
    """这名武将"算几成弱将" -> 0~1（0 = 不当弱将看，1 = 完全按弱将罚）。

    看的是**体力 / 上限**（`gen.stamina_cap`，守城加成期间上限抬高，所以加成里那部分血不算"伤"）。

        ratio >= WEAK_RATIO_HI(0.60)  ->  0.0        血厚，不算弱将
        ratio <= WEAK_RATIO_LO(0.10)  ->  1.0        濒死，全额罚
        中间                          ->  线性过渡（0.60 处 0、0.10 处 1）

    斜坡上 0.4 处权重正好 0.4——和旧的硬阈值 0.4 在"同一个比例"上口径相当，只是两侧不再跳变。
    """
    ratio = gen.stamina / gen.stamina_cap if gen.stamina_cap else 0.0
    if ratio >= WEAK_RATIO_HI:
        return 0.0
    if ratio <= WEAK_RATIO_LO:
        return 1.0
    return (WEAK_RATIO_HI - ratio) / (WEAK_RATIO_HI - WEAK_RATIO_LO)

def strong_weight(gen):
    """这名武将"算几成强将" -> 0~1（0 = 不当强将看，1 = 完全按强将加）。

    看的是**体力 / 上限**（`gen.stamina_cap`，守城加成期间上限抬高，所以加成里那部分血不算"伤"）。

        ratio <= STRONG_RATIO_LO(0.65)  ->  0.0        血不够厚，不算强将
        ratio >= STRONG_RATIO_HI(0.90)  ->  1.0        血满，全额加
        中间                          ->  线性过渡（0.65 处 0、0.90 处 1）

    """
    ratio = gen.stamina / gen.stamina_cap if gen.stamina_cap else 0.0
    if ratio <= STRONG_RATIO_LO:
        return 0.0
    if ratio >= STRONG_RATIO_HI:
        return 1.0
    return (ratio - STRONG_RATIO_LO) / (STRONG_RATIO_HI - STRONG_RATIO_LO)

def _weak_exposure_score(game, own, player):
    """**弱将杵在对方地盘上** + **强将离敌太远** 的惩罚 -> 负分（0 表示两项都没触发）。

    逐名我方武将算两笔，各自独立：

      * **弱将**（`weak_weight`，随血量的线性斜坡，越残越算弱将）：按**对方在这一格的归属概率**
        扣 `权重 × own[对方] × 身价`。它管的是**归属**（"我脚下这格归谁"）而不是距离——一名弱将
        站在对方纵深里、最近的敌人还在五格开外时，按距离看挺安全，可那格 0.98 归对方，下回合
        对方从四面八方围上来，撤都没法撤。这一笔专门把这种情况压下去。
      * **强将**（`strong_weight`，血越满越算强将）：按**离最近敌人多远**扣，`距离 4` 起、
        每远 1 格多扣 `身价 × 0.1`（见下）。它管的是**距离**——强将杵在后方等于这一回合的
        战力闲置，越该顶上去。

    **两笔的量纲与触发条件刻意不同**（一笔看归属概率、一笔看真距离），因为要表达的两件事本就
    不同：弱将怕的是"脚下的地不归我"，强将怕的是"离得太远、这回合够不着人"。
    只在 `position_eval` 里用（它手上才有概率场；距离场走 `foe_field`，每回合只算一遍）。

    **同一格上的两名弱将只扣**较小**的那一笔**（不是累加）：弱将罚分里 `cell[1-player]` 是**这一格**
    的属性，两人同格时它被算了两次，等于把"这块地不归我"这一件事重复计价。两人里挑扣得少的那个
    留下，是这个旋钮最保守的读法。（**强将那一笔不这样**——它按"离敌多远"，同格两人距离相同、
    各扣各的，是两员将各自的闲置。）
    """
    foe = foe_field(game, player)                # 本回合的敌到各格距离场（一回合算一次，见那里）
    far = _BFS_FAR
    weak_pen = {}                                # 格 -> 该格上弱将扣分（同格只留最小的那一个）
    total = 0.0
    for gen in _live(game, player):
        cell = own.get(gen.pos)
        if cell is None:
            continue                                     # 障碍格（理论上站不了人）
        value = general_base_value(gen)
        w = weak_weight(gen)
        if w > 0.0:
            pen = w * cell[1 - player] * value           # 弱将扣分（按归属概率）
            if gen.pos not in weak_pen or pen < weak_pen[gen.pos]:
                weak_pen[gen.pos] = pen                  # 同格取**较小**的一笔（见 docstring）
        s = strong_weight(gen)
        if s > 0.0:
            d = foe.get(gen.pos, far)                    # 到最近敌的通路步数
            if d > STRONG_FAR_FREE:                      # 距离 4 起扣（<=3 算"够得着"，不罚）
                total -= s * value * STRONG_FAR_W * (d - STRONG_FAR_FREE)
    return total - sum(weak_pen.values())

def _zero_moves(game, player):
    """把 `player` 方武将的**行动力清零**（原地）-> 存档，交回 `_restore_moves` 还原。

    只清 `player` 自己的：这一方"交出回合"才是要把行动力抹掉；对方这一回合本就不行动，
    他们那份 `move_points` 只是上回合的残留值（对方跨回合真正有意义的是 `move_debt`），
    清它没有含义、还会把假想局面摆错。见 `standstill_eval`。
    """
    saved = [(g, g.move_points) for g in game.generals if g.owner == player]
    for g, _mp in saved:
        g.move_points = 0
    return saved


def _restore_moves(saved):
    """把 `_zero_moves` 的存档还回去 -> None。"""
    for g, mp in saved:
        g.move_points = mp


def standstill_eval(game, player, front=None, mode=None):
    """**"这一回合到此为止"**视角下的局面分 -> 分（把本方行动力清零再 `position_eval`）。

    **为什么要有它**：走位最优化里的收益是终点评分，表示不再继续动作、交出回合。
    若只把棋子挪了、保留剩余行动力，那评估里就混着剩余行动力的价值。
    而行动力是**每回合刷新**的消耗品，
    花掉它本身不创造价值。所以**子节点和父节点都按"交出回合"来算**（都把本方行动力清零），
    差额的语义才干净：

        `gain = "走完这几步之后交出回合" − "一步不走直接交出回合"`

    ——"两种走法都交出回合，哪个更好"。

    **这一步真的有影响**（不是纯语义）：`position_eval` 的地盘分里有一条"**无人控制的城
    按谁先到分配**"（`owned_territory` → `_unclaimed_city_shares` → `_arrival_turn`），而
    `_arrival_turn` 读 `move_points`（"此刻还剩的行动力这一回合就能花"）。清零会让本方对
    那座城的到达回合变晚，份额因此变化（实测一座城能差出上百点）。

    **原地改、马上还原**（不 `_fork`）：调用方传进来的是**它自己那份副本**，
    但清完必须还回去——它是后面继续展开用的局面。所以`try/finally` 一定要还原，
    成本只有一趟遍历（比 `_fork` 便宜）。
    """
    saved = _zero_moves(game, player)
    try:
        return position_eval(game, player, front=front, mode=mode)
    finally:
        _restore_moves(saved)


# `position_eval` 的 `mode`：**谁在问这个分**，决定哪几个子项可以省（见 `position_eval`）。
# 一次整局的实测调用量：走位爬山 次数69%(耗时73%)、锚点林 次数31%(耗时27%)、其余（防御那侧）0.1%。
MODE_WALK = "walk"       # 走位爬山（`offense._plan_evaluator`）：只改落点、不死人
                         #   -> 将领分恒定，可省（**棋风不变**）
MODE_FOREST = "forest"   # 锚点林（`offense._expand`）：会打死/逼退
                         #   -> **只省粮草分**（**有意改棋风**，换提速）；
                         #      弱将罚分**不省**——那是"该不该往前顶"的直接依据


def position_eval(game, player, board=None, front=None, mode=None):
    """局面打分（**按归属概率场**）：将领分 + 概率加权的地盘分 + 据城分 + 粮草分 + 弱将暴露罚分。

    组成：**将领分（看生死）+ 概率加权地盘分 + 据城分 + 粮草分 + 弱将暴露罚分**。和老的
    `position_eval` 的区别有两处：

      * **将领分改看生死**：老版（和游戏计分板）用 `Game.general_score` = `(100+体力)×武力`，
        还看"剩多少血"。这里改成 `_roster_score` = 存活武将的 `tactics.general_value` 之和
        （`100×(武力+5)`，**不含体力**）——只认**谁的人还在**。这么改是因为"看血"会算出一笔
        假的收益：弱将去磨强将的血，掉的血按武力加权，敌方武力高、我方反而赚分（诸葛亮武力 8
        去啃许褚武力 20，掉 5 血换 4 血竟是 +40）。只认生死，那种账就没了。
      * **地盘分按概率场算**：老版是 `distance_field` 的**硬归属**——谁最近的兵走得到就算谁的，
        一格非我即他；新版先按 `tactics.prob_field` 推出**每格归谁的概率场**，再按概率加权。
        一格的分值就是地形分（`terrain_value`，只剩**城池**）——见 `owned_territory`。

    概率场怎么来的见 `tactics.prob_field`（最简模型：只看 BFS 距离权重，不做推演）。

    据城分沿用老版那一套（`_city_hold_score`，要问"谁站在哪座城里、那城离前线多远"），所以这里
    也要一份 `board`；调用方手上没有现成的就现建一份（`_BoardLite` 只是按格归拢武将，很便宜）。

    **粮草分**（`_grain_score`）用的是同一份概率场：把"归我方的格子上那些粮"按**带容量的全局
    贪心**折成战力（谁吃得到、吃得下多少、离几步、武力几何）——见那个函数的说明。

    **弱将暴露罚分**（`_weak_exposure_score`）也用这一份概率场：按**血量算出的弱将权重**
    （`weak_weight`，0.60 以上不罚、0.10 以下罚满、中间线性）乘"那格归对方的概率"再乘身价——
    即"以多弱的身体站在谁的地盘上"。

    **`mode`（可选）= 谁在问这个分**，用来省掉"这一路肯定不变/不要紧"的那几项（见 `MODE_*`）：
    评分对象不同，该算的子项就不同。传 `None`（默认）算全五项，与从前完全一样。

    """
    if board is None:
        board = _BoardLite(game)
    own, _ = prob_field(game, player)                # 距离权重算出的归属场（见那里的说明）
    mine, theirs = owned_territory(game, own, player)
    total = (TERR_W * (mine - theirs)                # 地盘分：概率加权的期望地盘分之差
             # 据城分**只算我方那一半**（对手的城不加也不减）——是有意这样：先前加过对手那一半
             # （`- _city_hold_score(game, board, 1 - player, front)`），实测棋风变差，又撤回了。
             + CITY_W * _city_hold_score(game, board, player, front))
    # **将领分**：只认生死。走位爬山改的都是**落点**（`_do` 的 move 分支），谁也不死，所以这一项
    # 在那一路上**恒定**——丢掉它 argmax 完全不变（实测 200 个候选向量只有 1 个取值）。
    if mode != MODE_WALK:
        total += _roster_score(game, player) - _roster_score(game, 1 - player)
    # **粮草分**：锚点林那一路是"打不打得下这一仗"的搜索，粮草不是那里最关键的分值，省掉它换取提速
    # （会改棋风，是**有意**的取舍）。**弱将罚分不省**：它是锚点林要回答的"该不该往前顶"的直接依据，
    # 省了等于让搜索看不见"顶上去了会不会被吃掉"。
    if mode != MODE_FOREST:
        total += _grain_score(game, own, player) * GRAIN_W
    total += WEAK_EXPOSE_W * _weak_exposure_score(game, own, player)
    return total

def _eval_parts(game, player, front=None, standstill=False, mode=None):
    """`position_eval` 的分项 -> {"将领分","地盘分","据城分","粮草分","弱将罚分"}。

    给**追踪**用（搜索读的是 `position_eval`，所以拆解也必须拆它那一套，否则面板上
    的分项和真实收益对不上号）。它比搜索本身贵（要真推一遍概率场），只在 `trace` 非 None 时调。

    `front` 要和搜索同源（见 `_front_cells`）：拆解里的"据城分"必须和评分时的口径一致，
    否则面板上算出来的分项加不出那个节点的真实分。

    `standstill=True` 时**先清掉本方行动力再算**（见 `standstill_eval`）。

    `mode` 必须和**那一步评分时**传的一致（见 `position_eval` 的 `mode`）：那一档省掉的子项，
    这里也要省——否则面板的分项加出来对不上节点的真实分（虽只是一屏展示，但对不上就没意义）。
    """
    if standstill:
        saved = _zero_moves(game, player)
        try:
            return _eval_parts(game, player, front, mode=mode)
        finally:
            _restore_moves(saved)
    own, _ = prob_field(game, player)                # 距离权重算出的归属场（见那里的说明）
    mine, theirs = owned_territory(game, own, player)
    parts = {
        # 口径必须和 `position_eval` 一致，否则面板上的分项加不出节点真实分
        "地盘分": TERR_W * (mine - theirs),
        # 同上（**只算我方那一半**，对手那半在那边也是注释掉的）
        "据城分": CITY_W * _city_hold_score(game, _BoardLite(game), player, front),
    }
    # 与 `position_eval` 的 `mode` 分支一一对应（省掉的那几项这里也省）
    if mode != MODE_WALK:
        parts["将领分"] = _roster_score(game, player) - _roster_score(game, 1 - player)
    if mode != MODE_FOREST:
        parts["粮草分"] = _grain_score(game, own, player) * GRAIN_W
    # **弱将分不省**（见 `position_eval` 的说明）
    parts["弱将罚分"] = WEAK_EXPOSE_W * _weak_exposure_score(game, own, player)
    return parts

class _BoardLite:
    """搜索用的那一小块局面缓存：**只有**"格子 -> 站着谁"。

    就一件事——把 `garrison` 建好，供 `_city_near_front`（"这座城 `FRONT_STEPS` 格内有没有敌人"）
    与 `_city_hold_score` 按格取人。武将的 reach、双方的距离场都**不在这里**：
    搜索里需要时现算（距离场见 `plan_step` / `_Branch.foe_field`）。
    """

    __slots__ = ("game", "garrison")

    def __init__(self, game):
        self.game = game
        self.garrison = {}                   # 格子 -> [活着的武将]
        for gen in game.generals:
            if gen.alive:
                self.garrison.setdefault(gen.pos, []).append(gen)
