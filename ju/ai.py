# -*- coding: utf-8 -*-
"""**菊版**：搜索能力局部剪枝优化，优先据城、优先吃粮草、优先打掉对方将领。

这一包（`tactics` / `defense` / `offense` + 本文件）就是一版完整的电脑，
别的版本是同级目录的另一个包，各版互不 import。**顶层 ai.py 只负责分派**，
它按「此刻该做决定的那一方」取版本，所以菊对竹时攻守各用各的账。

本模块对外只出这几样（顶层会调，改 菊 时这些**名字与签名别动**）：

    map_step(game)              棋盘上走一步、不值得动就收工
    atk_should_hold(battle)     攻方继续缠斗还是收手
    defense.ai_should_hold / ai_pick_defender / ai_pick_retreat   守方那三个选择

交战屏的**状态机**（谁该走哪一支）在顶层 ai.py，不在这里——它要按攻守各自的
版本分派，放在版本包里就会串味。走位规划（`offense`）
用几种规则性计分相加，利用展开决策的搜索进行优选；
防守那摊（`defense`）也利用了局面打分。
"""


from .tactics import atk_should_hold as _atk_should_hold
from . import offense


# 攻方"继续还是收手"那一套（σ 优势过 sigmoid、下一刀有死险就收手）在 tactics.atk_should_hold 里，
# 真实对局与搜索**共用**它（见 tactics.py）——所以推演里那仗什么时候收手，就是实战里什么时候收手。


# --------------------------------------------------------------------------
# 一、进攻回合策略：交给 offense.py 的"回合级模拟规划"
# --------------------------------------------------------------------------
def _mark_strike(game, on):
    """在 `game` 上标/清"这一仗是偷袭"的记号 -> None（见 `atk_should_hold`）。

    记号里连**当前的 `Battle` 对象**一起存：`atk_should_hold` 只在"记号里的那个 battle 就是我
    这次被问的那个"时才认——所以即便某处忘了清它也**不会串到下一场交战**（换了 battle，引用对不上，
    自然当普通进攻）。这样比"靠某个时机去清"稳妥，不必在每条收场路径上都记着清一次。
    """
    game._strike_battle = game.battle if on else None


def apply_step(game, step):
    """把 offense.plan_step 挑出的第一步真的落到棋盘上。

    走位的粮数是**动作自带的**（`info = (步数, 搬几石粮)`，见 `offense._moves` / `carry_amount`）——
    这里照抄，不重算。搜索里推演用的也是同一个数，两边不会算出不一致的结果。

    **`"strike"`（偷袭）与 `"attack"` 走的是同一个入口**（发起的都是"踏进敌格开打"这件事，
    引擎不必区分）：区别只在**落地之后攻方什么时候收手**——偷袭是"打完第一回合就退"（目的正是
    让守方来不及撤，见 `offense._do`）。这个意图靠 `_mark_strike` 记在 `game` 上、由本包的
    `atk_should_hold` 读出来，**完全不改引擎的 `Game.charge` / `Battle`**。
    """
    gen, kind, cell, info = step
    if kind in ("attack", "strike"):
        # **先发起进攻、再挂记号**：`_mark_strike` 存的是"当前的 `game.battle`"，
        # 而那是 `charge` 里才建出来的——挂早了（charge 之前）那时 `game.battle` 还是
        # `None`，记号就存成 None，`atk_should_hold` 里 `is battle` 永远对不上，
        # 偷袭的"只砍一刀"整个失效（实测：改前 0/152 次触发）。
        # 顺序反过来就对了：交战屏要等 `charge` 返回后 `ai_pump` 下一次进来才会问，
        # 所以这里挂完记号**来得及**。
        game.charge(gen, cell[0], cell[1])
        _mark_strike(game, kind == "strike")
    elif kind == "eat":
        game.eat_grain(gen, info)
    else:
        _steps, carry = info
        game.select(gen)                          # 选中一下，让人看得见是谁在动
        game.move(gen, cell[0], cell[1], carry=carry)


def map_step(game):
    """电脑在棋盘上走一步：进攻回合策略规划出"现在该谁动、动什么"，只落实第一步。

    规划是**回合级模拟**（见 offense.plan_step）：先动谁、后动谁、甲一步乙一步
    再甲一步，都在搜索树里比过；这里只执行最优分支的第一步，走完（或打完一仗）
    再重新规划，一直到所有人都动不了、或者再动也没有实质收益，就收工交回合。
    """
    step = offense.plan_step(game, game.current)
    if step is None:
        game.end_turn()                           # 再动也没实质收益：收工，把回合交给对方
        return
    apply_step(game, step)


# --------------------------------------------------------------------------
# 二、交战屏上的决策
# --------------------------------------------------------------------------
def atk_should_hold(battle):
    """攻方的"继续压上还是收手" -> 接着打 True / 收手退 False。

    平时直接用 `tactics.atk_should_hold`（见那里）；搜索里也调**同一个**函数，所以"一仗打到
    什么时候收手"在推演和实战里是同一套判断，不会两边各拍一个。

    **偷袭（strike）时例外**：`apply_step` 发起进攻前会在 `game` 上挂一个记号（`_mark_strike`），
    这里认出来（**必须是同一个 battle 对象**）就改成"**整场进攻只砍这一刀**"——砍完就说"收手"，
    于是**攻方先撤、守方还没来得及被问**（真实 `Battle` 的顺序是 `CHOOSE_ATK -> CHOOSE_DFD`），
    守将因此撤不了、只能挨这一刀。这正是偷袭能"磨血而不放跑"的原理。

    **判据是"这一仗砍过刀没有"，看 `battle.rounds`**（每一次交手都往里追加一条、**换守将也不清**，
    见 `Battle.roll`）——**不能读 `battle.round`**：它一换守将就归零（`Battle.begin_fight`），
    于是"砍倒第一位守将、轮到第二位开打前"那次询问会看到 `round == 0`、误判成"还没打过"，
    攻方就会接着砍第二刀。这与搜索侧 `offense._strike_hold`（读 `SimBattle.struck`）同一口径。

    两处不强制退：
      * **一刀都还没砍**（`battle.rounds` 为空，比如第二场开打前那次问）：偷袭是"打一下再跑"，
        不是到了就掉头；
      * **付不起撤退费**（`battle.can_retreat()` 为假）：真对局里那时根本没有撤退按钮，硬说"退"
        会和引擎对不上。
    """
    game = battle.game
    if getattr(game, "_strike_battle", None) is battle:
        if battle.rounds and battle.can_retreat():
            return False                              # 这一刀已经砍过：收手撤退
    return _atk_should_hold(battle)
