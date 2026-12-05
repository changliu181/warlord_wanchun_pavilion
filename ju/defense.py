# -*- coding: utf-8 -*-
"""**防守回合策略**：被打到一格、该做决定的时候，守方怎么选"打还是撤"。

守城时，在无死亡风险下，守方不动脑子，直接接着打。
非守城时，思路是**磁性战术**：不跟优势之敌硬碰。先用消耗换掉对手一部分体力，再把这片地域让出去、
退到安全的后方喘口气，等下一回合回过头来反击。

"该守还是该让"与"撤到哪一格"这两半：

  * **真实对局**：把"接着打"和"撤到每一格"这两种选择**各推演到底**（`_simulate` + 双方 fast 钩子，
    `RETREAT_TRIES` 遍取平均），比"哪一边打完之后整盘分更高"（见 `_hold_gain` / `_retreat_gain`）。
  * **搜索**：`ai_should_hold_fast` / `ai_pick_retreat_fast`——一个只看前三道闸门、一个只按
    归属概率挑落点。搜索里这两个函数每回合要被问上千次，付不起推演的钱。

依赖单向：`tactics.py` <- `defense.py`。只读 game / battle 的公开状态、**不 import 它们**。
"""

import random

from constants import CITY, LOSS_MAX_PER_MIGHT
from .tactics import (
    Snapshot, _simulate, atk_should_hold_fast, battle_seed,
    death_risk, defender_stamina, position_eval,
)

RETREAT_TRIES = 5       # 估"接着打 / 撤到某格"的终局分时，推演几遍取平均（一仗有随机性）

# === 一、这是给攻方回合搜索中快速决策用的一个函数，来自树根那份归属概率场 ===

def owner_prob(game, cell, player):
    """树根那一刻 cell 归 player 的概率 -> 0~1（查表，见 `offense.plan_step` 里挂在根局面的那份）。

    **这是搜索专用的一条捷径**：`ai_pick_retreat_fast` 每棵树被问上千次，而推一份准确的归属概率
    （原先的 `zone_p`：两趟全场距离场 + 逐格赛跑）每次要 170µs。改成"树根算一次、之后只查表"，
    单次摊下来约 6µs，**一致率反而更高**（实测 96438 次真实搜索调用：61.98% vs 58.62%——见
    `ai_pick_retreat_fast` 的说明）。

    场上没有 `_owner_prob`（比如这个函数被独立调用、或局面不是搜索树里的）时退回 0.5：
    中性值，这一项不加不减，而不是猜一个方向。
    """
    own = getattr(game, "_owner_prob", None)
    if not own:
        return 0.5
    p = own.get(cell)
    return 0.5 if p is None else p[player]


# === 二、对外接口：顶层 ai.py 在交战屏上调这三个 ===
def ai_pick_defender(battle):
    """守方挑谁先出阵 -> 下标。"""
    game, cell, foe_might = battle.game, battle.cell, battle.atk.might
    top = LOSS_MAX_PER_MIGHT * foe_might          # 一刀最狠能砍多少
    best, best_key = 0, None
    for i, gen in enumerate(battle.defenders):
        stamina = defender_stamina(game, gen, cell)          # 守城 1.2 倍算在体力上
        survive = 1.0 if top <= 0 else min(top, max(0, stamina - 1)) / top
        key = (survive, gen.might * stamina)  # 先保命，再按战斗力算谁最强
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best

def _eval_after(battle, trials, setup, resumed=False, defenders=None, fight_base=0):
    """把"这一仗接下来怎么打"**推演 `trials` 遍**，回平均的**守方视角终局分**。

    `setup(game)` 在每遍开打**之前**摆好局面（"撤到某格"就挪人、"坚持打"就什么都不做）。
    **推演里攻守双方都用 fast 钩子**（`atk_should_hold_fast` / `ai_should_hold_fast` /
    `ai_pick_retreat_fast`），一直打到有结果为止——所以阵亡 / 逼退 / 进占 / 撤退**都落进局面**，
    `position_eval` 读到的就是"这一仗之后真实的盘面"。

    **这一仗是"接着打"的**（守方决策发生在**第一回合打完之后**：真实 `Battle` 要打满 1 回合才
    轮到守方决定撤不撤），所以三个参数要照这个前提给（细节见 `tactics._simulate`）：
    `resumed=True`（不重扣冲锋费、不重点将）、`defenders`（还在这格的守军、顺序照旧）、
    `fight_base`（0 = 当前守将继续打；1 = 另一位接班上阵，先问双方收不收手）。

    **为什么"这一轮"不会再问一次守方钩子**：`_simulate` 从 `READY` 起手，第一回合是**直接交手**
    （`SimBattle.resolve` 里第一位守将、`fight_base` 那一步不存在）——也就是说，"守方这一轮
    坚持打"是**推演的前提**，不是再问出来的。之后每回合才轮到两边钩子各问一次。

    每遍用 `_seed_of(battle) + k` 派生的种子，同一局面每次算都一样（可复现）。
    """
    game, dfd = battle.game, battle.dfd
    seed0 = _seed_of(battle)
    total = 0.0
    for k in range(trials):
        snap = Snapshot(game)
        try:
            setup(game)
            _simulate(game, battle.atk, battle.cell, random.Random(seed0 + k),
                      atk_should_hold_fast, ai_pick_defender,
                      ai_should_hold_fast, ai_pick_retreat_fast,
                      resumed=resumed, defenders=defenders, fight_base=fight_base)
            total += position_eval(game, dfd.owner)
        finally:
            snap.restore()
    return total / trials


def _remaining_defenders(battle, drop_dfd=False):
    """这一仗接着打时、**还在这格上的守军**，按"谁在打"的顺序 -> [武将]。

    **当前正在打的那位排在最前**（`SimBattle.defenders[0]` 会被当成"争夺格上的人"，
    见 `SimBattle.__init__` 里 `cell = self.defenders[0].pos`）——真实 `Battle` 也是这么排的
    （点将时把选中的那位挪到第一，见 `Battle.pick_defender`）。`generals_at` 给的是**武将表
    顺序**，不是"谁在打"，直接拿来用会把正在打的人换下去。

    `drop_dfd=True` 时把 `battle.dfd` 排除在外（"他撤走了、接下来由同伴接班"那一支）。
    """
    dfd = battle.dfd
    mates = [g for g in battle.game.generals_at(*battle.cell)
             if g.owner == dfd.owner and g.alive and not (drop_dfd and g is dfd)]
    return ([dfd] + [g for g in mates if g is not dfd]) if not drop_dfd else mates


def _hold_gain(battle):
    """**坚持打**这一支的终局分 -> 分（守方视角）。

    双方都用 fast 钩子把这一仗推到底，跑 `RETREAT_TRIES` 遍取平均（一仗有随机性，单遍会抖）。
    不摆位——"坚持"就是什么都不做，从当前局面接着打：**当前那位守将继续打下一回合**，
    所以 `fight_base=0`（不走"开打前先问"那一步）。
    """
    return _eval_after(battle, RETREAT_TRIES, lambda game: None,
                       resumed=True, defenders=_remaining_defenders(battle), fight_base=0)


def _retreat_gain(battle, dest, hold):
    """**撤到 `dest`** 这一支的终局分，**减去"坚持打"的终局分** -> 分（>0 才值得撤）。

    `hold` 由调用方算好传进来（"坚持打"那支跟退到哪无关，整个 `_retreat_scan` 只该算一次）。

    两支只差开打前那一下摆位：这里把守将挪到 `dest`（并记下撤退透支的行动力，照真实
    `Battle.apply_retreat`）。之后有没有"后续推演"，看**本格还有没有同伴**：

      * **本格还有同伴**：他接着守这一格，所以把这一仗**推演到底**（`RETREAT_TRIES` 遍平均）——
        攻方进占与否、那位同伴打还是退、最后谁站哪，全由推演自己算。他是**新上场的**，
        照 `begin_fight`（`fight_no > 1`）**先问双方收不收手**，所以 `fight_base=1`。
      * **本格已经没有同伴**：守将一走这一格就空了，**这一仗随即结束、攻方进占**，
        没有"后续"可推——直接把攻方摆进这一格、读一次局面分即可（**不推演**，也就没有随机性）。
    """
    game, dfd = battle.game, battle.dfd
    dest_steps = dict(battle.retreat_paths()).get(dest)
    mates = [g for g in game.generals_at(*battle.cell)
             if g.owner == dfd.owner and g.alive and g is not dfd]

    def setup(game):
        dfd.row, dfd.col = dest
        if dest_steps:
            dfd.add_move_debt(dest_steps)                # 撤退透支的行动力（照 real apply_retreat）
        if not mates:
            battle.atk.row, battle.atk.col = battle.cell     # 本格无人接手：攻方随即进占

    if mates:
        return _eval_after(battle, RETREAT_TRIES, setup,
                           resumed=True, defenders=mates, fight_base=1) - hold
    snap = Snapshot(game)
    try:
        setup(game)
        return position_eval(game, dfd.owner) - hold
    finally:
        snap.restore()


def _seed_of(battle):
    """这一仗的推演种子：由局面派生（和搜索里那一套同一个口径），同一局面可复现。"""
    return battle_seed(battle.game) ^ (battle.cell[0] * 131 + battle.cell[1])


def _retreat_scan(battle):
    """扫一遍所有撤退落脚点 -> (最划算的那一格, 它比现在高多少分)；没得撤时 (None, 0.0)。

    `battle.retreat_choices` 这时还没填（那要等守方真的点了"撤"，见 `Battle.request_retreat`），
    所以这里用 `battle.retreat_options()` 现取一份（先近后远，和 `ai_pick_retreat` 读的下标同一顺序）。

    **顺手缓存在 `battle` 上**（`retreat_best` / `retreat_gain`）：`ai_should_hold` 和
    `ai_pick_retreat` 是同一次决策的两半（先问"打还是撤"，再问"撤到哪"），而 `position_eval`
    很贵——所以只扫一遍，两处共用。
    """
    options = battle.retreat_options()
    if not options:
        battle.retreat_best, battle.retreat_gain = None, 0.0
        return None, 0.0
    hold = _hold_gain(battle)               # "坚持打"那一支：跟退到哪无关，整个扫描只算一次
    gains = [_retreat_gain(battle, dest, hold) for dest, _steps in options]
    best = max(range(len(options)), key=lambda i: gains[i])
    battle.retreat_best, battle.retreat_gain = options[best][0], gains[best]
    return battle.retreat_best, battle.retreat_gain

def ai_should_hold(battle):
    """守方这一步是接着打，还是撤？-> True 接着打，False 撤。

    **前三道闸门**（没退路 / 我更易一刀死 / 守城）照旧——这几条是黑白分明的规则，不必算分。

    过完闸门之后算账，比较的是**两支各自的终局分**（见 `_hold_gain` / `_retreat_gain`）：

      * **接着打**：用双方那套 fast 钩子把这一仗**推到底**（守将一位一位上），打完读一次
        `position_eval`——阵亡 / 逼退 / 进占 / 撤退**都落在局面里**了。
      * **撤到某一格**：先把守将挪到那一格（并记下撤退透支的行动力），再照上面推到底。

    两者都**推 `RETREAT_TRIES` 遍取平均**（一仗有随机性，单遍会抖）。`_retreat_gain` 就是
    "撤的终局分 − 打的终局分"，**大于 0 才撤**。

    **比原来好在哪**：原来是把守将摆到落点、**假设攻方立刻进占**，然后读一眼静态局面——那个
    假想局面里双方都还活着、都在原地，阵亡/逼退/进占全没体现；而且它顺手把"前线城"的判定也
    重算了一遍（攻方一挪位，附近城的档位就翻，凭空几百进出）。推到底之后这些都自然落进局面。

    **和 `ai_pick_retreat` 是同一次决策的两半**：这里扫出来的落脚点顺带缓存在 `battle` 上，
    `ai_pick_retreat` 直接读，不重算（推演不便宜）。
    """
    game, dfd, cell = battle.game, battle.dfd, battle.cell
    if not battle.can_retreat():
        battle.retreat_best = None           # 没退路，也就没有"撤到哪"可挑
        return True                          # 没退路，只能接着打
    atk = battle.atk
    mine = death_risk(defender_stamina(game, dfd, cell), atk.might)   # 我挨他一刀的死险
    theirs = death_risk(atk.stamina, dfd.might)                       # 他挨我一刀的死险
    if mine * dfd.might > theirs * atk.might:
        # 我比对方更容易一刀死(按武将价值加权) -> 优先撤退。这条**不走算分**（保命优先于划算），
        # 但还是要扫一遍落脚点：后面 `ai_pick_retreat` 得知道撤到哪，而它不该重算。
        _retreat_scan(battle)
        return False
    if game.grid[cell[0]][cell[1]] == CITY:
        battle.retreat_best = None           # 守城直接打，不需要落脚点
        return True                          # 守城：不做计算，直接接着打
    # 算盘：撤到哪一格最划算？没有任何一格比现在更好就不撤。
    _best, gain = _retreat_scan(battle)
    return gain <= 0

def ai_should_hold_fast(battle):
    """**搜索专用**的简化版 `ai_should_hold`：只留前三道闸门，末了的精算整个不要。

    真实对局用 `ai_should_hold`（完整版），搜索里用这个。两者前三步完全一样——没退路就打、
    我更易一刀死就撤、守城就打；**差别只在最后一步**：

       完整版： 把每个撤退落脚点摆成假想局面跑 `position_eval`，比"撤 vs 不撤"哪个分高（见
                `_retreat_scan`）——那要推好几遍概率场，贵。
       简化版： **不算了**，直接判**接着打**（`return True`）。

    **为什么可以这么粗**：走到这一步的样本（非守城、且有退路、且死险不吃亏），完整版算下来
    多半是"不值得撤"——`position_eval` 那把全局尺子和"死险"这两条闸门已经滤掉了该撤的，
    剩下来再精算的收益有限，不值那个钱。

    代价是它比完整版**更倾向硬顶**（少了"撤走以后整盘更好"这条退路）——但前两道闸门已经保证
    "没退路"和"明显吃亏"两种情况都照旧处理，所以不至于把守军拖进必死之战。
    """
    game, dfd, cell = battle.game, battle.dfd, battle.cell
    if not battle.can_retreat():
        return True                          # 没退路，只能接着打
    atk = battle.atk
    mine = death_risk(defender_stamina(game, dfd, cell), atk.might)
    theirs = death_risk(atk.stamina, dfd.might)
    if mine * dfd.might > theirs * atk.might:
        return False                         # 我比对方更容易一刀死 -> 优先撤退
    if game.grid[cell[0]][cell[1]] == CITY:
        return True                          # 守城：不做计算，直接接着打
    return True                              # 其余：也不算分，接着打

def ai_pick_retreat(battle):
    """守方往哪撤 -> `battle.retreat_choices` 里的下标。

    和 `ai_should_hold` 是**同一次决策的两半**：那一半已经把每个落脚点的分都扫过了（`_retreat_scan`，
    结果缓存在 `battle.retreat_best`），这里直接取它挑出的那一格，**不重算**——`position_eval` 很贵。

    `battle.retreat_best` 没缓存过（比如这个函数被单独调用、或候选集变了）就现扫一遍，保证它
    自己也能站住。缓存里的落脚点不在候选里时回退到第 0 个（`retreat_choices` 按"先近后远"排，
    第 0 个退得最少、透支也最少，是最稳的兜底）。
    """
    options = battle.retreat_choices or battle.retreat_options()
    if not options:
        return 0
    best = getattr(battle, "retreat_best", None)
    if best is None:
        best, _gain = _retreat_scan(battle)
    for i, (dest, _steps) in enumerate(options):
        if dest == best:
            return i
    return 0

def ai_pick_retreat_fast(battle):
    """**搜索专用**的简化版 `ai_pick_retreat`：

    真实对局用 `ai_pick_retreat`（它扫 `_retreat_scan`，把每个落脚点摆成假想局面跑 `position_eval`），
    搜索里用这个——因为这里每回合要被问上千次，只按**归属概率**挑（其余两项旋钮已删）。

    **一致率**（原 `analysis/hold_ab.py`（当时叫 `_retreat_ab.py`）实测，4 局真实搜索、共 96438
    次调用；该脚本现已改成 `ai_should_hold` 的提交前后对比台，数表见它的文件头「历史」一段）：
    本函数挑的落脚点与
    真实对局 `ai_pick_retreat` 相同的比例约 **62%**，单次成本约 **6.5µs**。按候选落点数细分：
    候选越多一致率越低（1 个 100%、2 个 ~92%、3 个 ~75%、4 个 ~47%）——`ai_pick_retreat` 的
    标准答案是一条连续的分，而这里只看归属概率，候选一多越容易差一格。

    **归属概率从哪来**：不是现算，而是读**树根那一刻**的那份（`offense.plan_step` 挂在根局面上，
    见 `owner_prob`）——整棵搜索树共用一份，所以这一项在搜索里几乎是免费的。代价是它不随搜索里
    自己走的这几步更新；这是**有意**的：撤退落脚点的价值该按"这盘棋的大势"判，不该按搜索临时
    摆出来的局面判。
    """
    game, gen = battle.game, battle.dfd
    choices = battle.retreat_choices
    if not choices:
        return 0                                  # 没得撤（原实现的同一行为）
    return max(range(len(choices)),
               key=lambda i: owner_prob(game, choices[i][0], gen.owner))
