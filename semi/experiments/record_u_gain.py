#!/usr/bin/env python
# record_u_gain.py — the detailed experiment record of the U-gain study.
#
# One card per PLANNED run: what the arm asks, what it changes, what it is
# compared with, how to read it, its status, and every result recorded so far.
# The chain regenerates it after each arm (chain_after_run in
# research_chain_u_gain.sh), so the record is never behind the experiment.
#
#   python semi/experiments/record_u_gain.py [--root ROOT] [--out DIR]
#
# Outputs (default <root>/results_summary):
#   u_gain_experiment_record.md   the record (Chinese, one card per arm)
#   u_gain_experiment_record.csv  one row per planned run: description + results
#   u_gain_*.png                  curves, for every setting with completed runs
#
# The arm catalog is NOT duplicated here: it is read from the chain script in
# list mode (U_GAIN_PRINT=1 -> commands only, nothing is launched), so the
# record lists exactly the arms the chain would run.
import argparse
import csv
import glob
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from semi.experiments import analyze_u_gain as A  # noqa: E402
from semi.experiments.common import file_lock as FL  # noqa: E402

REF_LO, REF_HI, REF_FLOOR = A.REF_LO, A.REF_HI, A.REF_FLOOR
GAIN = f'({REF_HI} − {REF_LO})'
THR = 0.005                                   # the analyzer's default gap threshold
# What profile `all` runs, in execution order. Mirrors scripts/run_u_gain_chain.sh
# (default seeds 1026 2026 1024): per seed the core block then its replicate,
# then the mechanism blocks (quantity per seed; source / routing / pool on the
# first seed only, 2026-12-10), then gt (first seed only), then transfer.
CORE = ('ref', 'dose', 'timing')
MECHANISM = ('quantity', 'source', 'routing', 'pool')
SETTINGS = {
    'FLARE10': dict(blocks=CORE + MECHANISM + ('gt',), seeds=(1026, 2026, 1024), gt_seeds=(1026,)),
    'SYP2': dict(blocks=('ref', 'timing', 'source', 'routing', 'gt'), seeds=(1026,), gt_seeds=(1026,)),
    'FLARE5': dict(blocks=('ref',), seeds=(1026, 2026, 1024), gt_seeds=()),
    'FLARE20': dict(blocks=('ref',), seeds=(1026, 2026, 1024), gt_seeds=()),
}
REPLICAS = (REF_FLOOR, REF_LO, REF_HI)        # profile `noise`: FLARE10, every seed
BLOCK_NO = {'ref': 'U0', 'dose': 'U1', 'timing': 'U2', 'quantity': 'U3',
            'source': 'U4', 'routing': 'U5', 'pool': 'U6', 'gt': 'U7'}
BLOCK_TITLE = {'ref': '参照臂', 'dose': '剂量：λu 的大小', 'timing': '时机：λu=1.0 在哪个阶段起作用',
               'quantity': '数量与质量：选中多少、选得多准、如何归一化',
               'source': '来源：谁来产生目标、目标指向什么',
               'routing': '路由：U 作用在哪些类、哪些体素上',
               'pool': '数据池：无标注数据的数量与身份', 'gt': '真标签臂：伪标签有多准、离上界多远'}
CFG_DS = {'FLARE': 'flare22', 'SYP': 'synapse', 'AMOS': 'amos'}
SMALL = {'FLARE': 'Pancreas、IVC、RAG、LAG、Gallbladder、Esophagus、Duodenum',
         'SYP': 'Gallbladder、Esophagus、IVC、Portal Vein and Splenic Vein、Pancreas、RAG、LAG'}
BIG = {'FLARE': 'Liver、Right kidney、Spleen、Aorta、Stomach、Left kidney',
       'SYP': 'Spleen、Right kidney、Left kidney、Liver、Stomach、Aorta'}
GT_POOL = {'FLARE10': '未用作标注的带标签卷 train_l_hidden（第 11–20 例，共 10 卷；是有标签的同域小池，不是生产用的 2000 卷无标注池）',
           'FLARE5': '未用作标注的带标签卷 train_l_hidden（第 6–20 例，共 15 卷）',
           'SYP2': '真实的无标注划分（14 卷，h5 自带标签）'}
DISJOINT = [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)]
FRESH_SEC = 60 * 60                            # a checkpoint written within the hour => running
HEADER = re.compile(r'===> Epoch: (\d+)/(\d+)')
CSV_COLS = ['id', 'setting', 'seed', 'variant', 'block', 'status', 'title', 'question', 'design',
            'reference', 'reading', 'args', 'final_ema', 'best_ema', 'd_final_vs_lu0.1',
            'd_final_vs_lu1.0', 'd_final_vs_lu0_nofwd', 'd_auc_vs_lu0.1', 'gap_open_vs_lu0.1',
            'share_of_gain', 'grad_share_u_p10', 'grad_share_u_p50', 'grad_share_u_p90',
            'sel_rate_p10', 'sel_rate_p50', 'sel_rate_p90', 'entropy_p10', 'entropy_p50',
            'entropy_p90', 'agree_all_p50', 'train_minus_val_ema', 'n_val_epochs', 'wall_hours']
RESULT_COLS = tuple(c for c in CSV_COLS if c not in (
    'id', 'setting', 'seed', 'variant', 'block', 'status', 'title', 'question', 'design',
    'reference', 'reading', 'args', 'wall_hours'))


def family(setting):
    return setting.rstrip('0123456789')


# ---------------------------------------------------------------------------
# catalog: what the chain would run
# ---------------------------------------------------------------------------

def catalog(setting, blocks, project_root):
    """{(setting, variant): arm-specific args} straight from the chain script
    (list mode prints the commands and exits; it never launches anything)."""
    script = os.path.join(project_root, 'semi', 'scripts', 'research_chain_u_gain.sh')
    env = {**os.environ, 'U_GAIN_PRINT': '1'}
    env.pop('U_GAIN_REPLICA', None)            # the noise chain exports it
    out = subprocess.run(['bash', script, '0', setting, '1026', *blocks], env=env,
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0 or 'REFUSED' in out.stderr:
        raise RuntimeError(f'chain list mode failed for {setting}: {out.stderr[-300:]}')
    cat = {}
    for line in out.stdout.splitlines():
        toks = shlex.split(line)
        if '--exp' not in toks:
            continue
        i = toks.index('--exp')
        cat[(setting, toks[0])] = ' '.join(toks[i + 2:])
    return cat


def plan(project_root):
    """The planned runs of profile `all`, in execution order:
    [(setting, seed, variant, arm args)]."""
    planned = []
    per_seed = {}                               # setting -> [(variant, args)] run for every seed
    first_seed_only = {}
    for setting, spec in SETTINGS.items():
        cat = catalog(setting, spec['blocks'], project_root)
        keys = sorted(cat, key=lambda k: (list(BLOCK_NO).index(A.block_of(k[1])), list(cat).index(k)))
        per_seed[setting] = [(k[1], cat[k]) for k in keys if A.block_of(k[1]) != 'gt']
        first_seed_only[setting] = [(k[1], cat[k]) for k in keys if A.block_of(k[1]) == 'gt']
    for setting in ('FLARE10',):
        for seed in SETTINGS[setting]['seeds']:
            core = [x for x in per_seed[setting] if A.block_of(x[0]) in CORE]
            planned += [(setting, seed, v, a) for v, a in core]
            planned += [(setting, seed, v + '_r2', a) for v, a in core if v in REPLICAS]
    for setting in ('FLARE10',):
        for seed in SETTINGS[setting]['seeds']:
            # source / routing / pool are single-seed: the first seed only
            blocks = MECHANISM if seed == SETTINGS[setting]['seeds'][0] else ('quantity',)
            planned += [(setting, seed, v, a) for v, a in per_seed[setting] if A.block_of(v) in blocks]
    # profile `gt`: FLARE10 gt block, then SYP2 instrumented (its non-gt
    # blocks followed by its gt block), first seed only
    planned += [('FLARE10', 1026, v, a) for v, a in first_seed_only['FLARE10']]
    planned += [('SYP2', 1026, v, a) for v, a in per_seed['SYP2']]
    planned += [('SYP2', 1026, v, a) for v, a in first_seed_only['SYP2']]
    for setting in ('FLARE5', 'FLARE20'):
        for seed in SETTINGS[setting]['seeds']:
            planned += [(setting, seed, v, a) for v, a in per_seed[setting]]
    return planned


# ---------------------------------------------------------------------------
# descriptions
# ---------------------------------------------------------------------------

def _d(title, question, design, reference, reading):
    return dict(title=title, question=question, design=design, reference=reference, reading=reading)


def describe(setting, variant):
    base, rep = A.split_variant(variant)
    if rep:
        return _d(f'{base} 的重复运行（{rep[1:]}）', '噪声底线：同一个配置、同一个 seed 再跑一次，结果会差多少？',
                  f'与参照臂 `{base}` 完全相同的配置，只是独立地再跑一次（训练循环不可逐位复现，同 seed 的两次运行从第 1 个迭代起就有差异）。',
                  f'第一次运行的 `{base}`',
                  '两者 final Dice 之差就是“重跑波动”。任何臂间差异都必须先超过这个波动，才能当作证据；第 1 节把它列为噪声底线。')
    fam = family(setting)
    small, big = SMALL.get(fam, ''), BIG.get(fam, '')
    fr = {'FLARE': ('第 7 个 epoch', '第 18 个 epoch'), 'SYP': ('第 300 个 epoch', '第 750 个 epoch')}[fam]
    if base == REF_FLOOR:
        return _d('监督下限：完全不用无监督项', '不用任何无监督项，只靠有标注数据训练，模型能到多少？',
                  'λu=0，并且跳过学生一侧的 U 前向（不计算、不消耗 dropout 随机数）。有标注损失、优化器、EMA、数据流全部不变。',
                  '无（它是其他所有臂的地板）', '任何带 U 的臂减去它，就是这个臂里 U 带来的总增益。')
    if base == REF_LO:
        return _d('FixMatch 默认 λu=0.1', '默认设置下的 FixMatch（不含 trigger）是多少？默认权重下 U 带来多少？',
                  'λu=0.1，其余全为默认。这是绝大多数对照臂的基准。',
                  f'相对 `{REF_FLOOR}`：默认权重下 U 的增益；相对 `{REF_HI}`：把 λu 提到 1.0 的增益。',
                  f'{GAIN} 就是本研究所说的“U 增益”。')
    if base == REF_HI:
        return _d('TMV2 默认 λu=1.0（不含 trigger）', 'λu=1.0 而不带任何 trigger/mask 机制时是多少？',
                  'λu=1.0，其余全为默认；有标注损失从不被遮蔽。',
                  f'相对 `{REF_LO}`', f'{GAIN} 是本研究要解释的对象：它出现在纯 FixMatch 里，所以与 trigger 无关。')
    if base == 'lu0.5':
        return _d('中间剂量 λu=0.5', '一半剂量是多少？', 'λu=0.5，其余同参照。', f'`{REF_LO}`、`{REF_HI}`',
                  '供剂量曲线使用（seed 1026 的 keep_0.5、mass_0.5_tau0.9 两个配平对照也以它为参照；这两个臂已从计划中去掉）。')
    m = re.fullmatch(r'lu([0-9.]+)', base)
    if m:
        w = m.group(1)
        return _d(f'剂量 λu={w}', '增益随 λu 是单调上升、饱和，还是会反转？',
                  f'常数 λu={w}，其余同参照。', f'`{REF_LO}`、`{REF_HI}` 及各剂量臂之间',
                  '把各剂量的 final Dice 连成曲线：峰值在哪，最优剂量就在哪。λu>1 仍继续上升，说明 1.0 只是“更大”而不是“最优”；明显下降，则说明过强的自训练开始伤害（确认偏差）。')
    m = re.fullmatch(r'win_([0-9.]+)_([0-9.]+)', base)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        kind = '不相交窗口，五个合起来覆盖全程' if (a, b) in DISJOINT else '累积窗口'
        return _d(f'时机：λu=1.0 只在训练进度的 {a:.0%}–{b:.0%}',
                  '把 λu 从 0.1 提高到 1.0，只有在哪个阶段做才产生增益？',
                  f'训练进度在 [{a:.0%}, {b:.0%}) 内 λu=1.0，其余阶段 λu=0.1。学习率日程、迭代数与参照完全相同（{kind}）。',
                  f'`{REF_LO}`（全程 0.1）、`{REF_HI}`（全程 1.0）',
                  '“增益份额” = (本臂 − lu0.1) / (lu1.0 − lu0.1)。不相交窗口里某一个单独就能拿到大部分份额，增益就产生在那个阶段；五个都不行，说明必须贯穿全程。累积窗口回答“早期是否足够、后期是否必要”。')
    m = re.fullmatch(r'tau([0-9.]+)', base)
    if m:
        t = m.group(1)
        return _d(f'伪标签阈值 τ={t}', '选中体素的数量与精度，哪一个决定增益？',
                  f'λu=1.0，选中阈值 τ={t}（默认 0.95）。阈值越低，选中的体素越多、其中错误的也越多。',
                  f'`{REF_HI}`（τ=0.95）',
                  '降低 τ 会增大 U 的有效质量但引入错误伪标签：低 τ 不掉点，说明数量主导；明显掉点，说明精度重要。τ=0.99 几乎不选中任何体素，应接近监督下限。')
    if base == 'mass_2.0_tau0.99':
        return _d('配平质量：(λu=2.0, τ=0.99)', '把权重加倍、同时把阈值提到 0.99，有效质量大致配平之后，结果还一样吗？',
                  'λu=2.0，τ=0.99。', f'`{REF_HI}`（λu=1.0，τ=0.95）',
                  '两者相近，说明只有“λu × 选中率”这个有效质量重要；τ=0.99 更好，说明少而准的伪标签更有效。')
    if base == 'mass_0.5_tau0.9':
        return _d('配平质量：(λu=0.5, τ=0.9)', '把权重减半、同时把阈值降到 0.9，有效质量大致配平之后，结果还一样吗？',
                  'λu=0.5，τ=0.9。', '`lu0.5`（λu=0.5，τ=0.95）',
                  '两者相近，说明只有有效质量重要；τ=0.9 更差，说明多出来的低置信伪标签是噪声。')
    if base == 'soft_gauss':
        return _d('软门控：高斯尾（σ=0.1）', '阈值以下的体素以递减权重纳入，是否有帮助？',
                  '选中权重 w = exp(−(τ−conf)² / 2σ²)，τ=0.95、σ=0.1：阈值以上为 1，以下平滑衰减到 0。λu=1.0。',
                  f'`{REF_HI}`（硬阈值）',
                  '软门控在未训练的网络上有效质量远大于硬阈值，早期动态不可直接类比。优于硬阈值，说明不确定的体素也带信息；否则硬阈值足够。')
    if base == 'soft_lin':
        return _d('软门控：线性坡（宽 0.1）', '阈值以下的体素以线性递减权重纳入，是否有帮助？',
                  '权重在 conf∈[0.85, 0.95] 上从 0 线性升到 1，以上为 1。λu=1.0。', f'`{REF_HI}`（硬阈值）、`soft_gauss`',
                  '与高斯尾同样的读法；两者之差说明尾的形状是否重要。')
    m = re.fullmatch(r'keep_([0-9.]+)', base)
    if m:
        k = float(m.group(1))
        return _d(f'等价检验：λu=1.0 但随机保留 {k:.0%} 的选中体素', 'λu 的作用是否只是缩放“有效质量”？',
                  f'λu=1.0，选中的体素随机保留 {k:.0%}（专用随机数发生器，不扰动训练的随机数流）。被保留体素的置信度分布与全量相同。',
                  f'`lu{k:g}`（λu={k:.0%} 的全量选择）',
                  f'如果只有有效质量重要，本臂应在期望意义下等于 `lu{k:g}`。两者明显不同，说明 λu 还有缩放之外的作用（例如与 Adam 的按幅值归一化有关）。')
    m = re.fullmatch(r'normsel_([0-9.]+)', base)
    if m:
        lam = float(m.group(1))
        return _d(f'分母换成“被选中的体素数”（λu={lam:g}）', 'FixMatch 用“全部有效体素”做分母，把 U 压得多小？换成选中体素的平均会怎样？',
                  f'U 损失 = 被选中体素上的平均交叉熵（分母 Σw 而不是 Σvalid），λu={lam:g}。这样 U 的大小不再随选中率变小。',
                  f'`lu{lam:g}`（原分母）',
                  '原分母在训练早期（选中率很低）让 U 几乎不起作用。若本臂远好于同 λu 的原分母臂，说明“早期 U 被分母压制”才是默认设置下 U 增益小的原因。')
    if base == 'teacher_student':
        return _d('教师换成学生自身', '增益需要 EMA 教师吗？',
                  '伪标签由学生自己在 eval 模式下的预测产生（stop-grad；不消耗随机数、不改变训练态），不再使用 EMA。',
                  f'`{REF_HI}`', '增益保持，说明自训练本身就够；增益下降，说明 EMA 的时序集成（mean-teacher 效应）是来源之一。')
    if base in ('frozen_f10', 'frozen_f25'):
        at = fr[0] if base.endswith('f10') else fr[1]
        return _d(f'教师在{at}冻结', '伪标签需要随训练不断改进吗？',
                  f'EMA 教师在{at}处（训练进度 10% / 25% 之一，见标题对应）冻结，之后的伪标签全部来自这个不再更新的教师。其余同参照。',
                  f'`{REF_HI}`', '增益保持，说明早期注入的信息就足够（课程不重要）；增益下降，说明伪标签随训练变好（课程）是必要的。')
    if base == 'sham_perm':
        return _d('伪对照：目标换成批次内别的样本', '增益来自伪标签的内容，还是仅仅来自这一项损失的存在？',
                  '选中哪些体素不变，但每个样本的目标换成批次中另一个样本的伪标签（目标与图像不对应，类别直方图不变，损失质量相近）。λu=1.0。',
                  f'`{REF_FLOOR}`、`{REF_LO}`',
                  f'若本臂仍高于 `{REF_FLOOR}`，说明增益是正则化效应而非信息；若掉到 `{REF_FLOOR}` 的水平，说明增益来自伪标签携带的信息。')
    if base == 'sham_roll':
        return _d('伪对照：目标在空间上平移半个视野', '与 sham_perm 相同的问题，换一种打乱方式。',
                  '目标伪标签在三个空间方向各平移半个视野，选中体素不变。λu=1.0。',
                  f'`{REF_FLOOR}`、`{REF_LO}`', '读法同 sham_perm；两个伪对照一致，结论更稳。')
    if base == 'view_weak':
        return _d('去掉强增广一致性', '一致性正则需要强增广吗？',
                  '学生在弱增广视图上计算 U 损失（输入与教师看到的相同），不再要求强增广下的预测一致。λu=1.0。',
                  f'`{REF_HI}`', '增益保持，说明不需要强增广下的一致性；下降，说明强增广一致性是必要条件。')
    if base == 'route_nonmastered':
        return _d('U 只作用于“未掌握”的类', 'U 的增益是否全部来自还没掌握的类？',
                  '只保留伪标签属于“未掌握”类的体素（背景始终保留）；“掌握”状态由与参照完全相同的 trigger 状态机判定，但有标注损失不被遮蔽。',
                  f'`{REF_HI}`', f'若本臂 ≈ `{REF_HI}`，U 的增益全部来自未掌握的类——这正是 TriggerMatch 撤标签的互补面（它撤的是已掌握类的标签）。')
    if base == 'route_mastered':
        return _d('U 只作用于“已掌握”的类', '已掌握类上的 U 体素有贡献吗？',
                  '只保留伪标签属于“已掌握”类的体素（背景始终保留）。', f'`{REF_LO}`、`{REF_FLOOR}`',
                  f'若本臂 ≈ `{REF_LO}`，已掌握类上的 U 体素没有贡献。')
    if base == 'route_small':
        return _d('U 只作用于小 / 难器官', '增益是否集中在小器官、难器官上？',
                  f'只保留伪标签属于这些类的体素：{small}。背景不保留。', f'`{REF_HI}`',
                  '旧日志里 λu 的逐类增益集中在难类；本臂直接检验只用这些类的 U 能拿到多少。')
    if base == 'route_nobig':
        return _d('U 排除大 / 易器官', '大器官上的 U 体素是必需的吗？',
                  f'去掉伪标签属于这些类的体素：{big}。其余保留（含背景）。', f'`{REF_HI}`',
                  '不掉点，说明大器官上的 U 可以省掉；掉点，说明它们是必需的。')
    if base == 'balance':
        return _d('按类配平选中质量（含背景）', '体素平均的 U 被大器官和背景主导，配平后是否更好？',
                  '给每个被选中的体素乘以类权重，使每个出现的类（含背景）贡献相同的总权重。λu=1.0。',
                  f'`{REF_HI}`', '配平后提升，说明小器官的 U 信号被淹没是瓶颈；否则类不均衡不是限制因素。')
    if base == 'balance_fg':
        return _d('按类配平选中质量（仅前景）', '与 balance 相同，但背景权重保持为 1。',
                  '前景各类贡献相同的总权重，背景不变。λu=1.0。', f'`{REF_HI}`、`balance`',
                  '与 balance 的差别说明背景是否需要一起配平。')
    if base == 'core_erode1':
        return _d('只保留置信核心（去掉伪标签边界）', '伪标签边界附近的体素是增益来源还是噪声来源？',
                  '去掉伪标签类别边界 1 个体素以内的体素，只保留内部。λu=1.0。', f'`{REF_HI}`',
                  '不掉点，说明边界体素可以省；掉点，说明边界体素携带必要的信号。')
    if base == 'band_only1':
        return _d('只保留伪标签边界带', 'core_erode1 的互补面。', '只保留伪标签类别边界 1 个体素以内的体素。λu=1.0。',
                  f'`{REF_LO}`', f'若 ≈ `{REF_LO}`，只靠边界带的 U 拿不到什么。')
    m = re.fullmatch(r'pool(\d+)', base)
    if m:
        k = m.group(1)
        return _d(f'只用 {k} 个无标注卷', '增益随无标注数据的数量增长吗？',
                  f'无标注池只取前 {k} 个卷，循环使用，所以每个 epoch 的迭代数、学习率日程都与参照相同。',
                  f'`{REF_HI}`（全部无标注卷）',
                  f'若本臂 ≈ `{REF_HI}`，少量卷就够了（U 的作用更像一致性正则，而不是数据信息）；增益随卷数增长，则说明无标注数据的数量本身重要。')
    if base == 'uonL_teacher':
        return _d('U 只用有标注的训练卷（教师目标）', '不用任何无标注数据，只在有标注卷上做同样的 U，能复现增益吗？',
                  'U 池换成有标注训练卷本身（循环使用），目标仍是 EMA 教师的伪标签。这些卷同时照常受有标注损失监督。λu=1.0。',
                  f'`{REF_FLOOR}`', '复现增益，说明 U 的作用是“强增广视图上的一致性正则”，与无标注数据无关；不能，说明无标注数据带来了有标注数据里没有的信息。')
    if base == 'uonL_gt':
        return _d('U 只用有标注的训练卷（真标签目标）', '同上，但目标换成真标签（即有标注数据强增广视图上的监督一致性）。',
                  'U 池为有标注训练卷，目标为其真标签。λu=1.0。', f'`{REF_FLOOR}`、`uonL_teacher`',
                  '这是“一致性正则”的干净版本；它与 uonL_teacher 的差别说明伪标签误差在其中的作用。')
    if base == 'gt_teacher':
        return _d('带真标签的 U 池 + 教师目标', '伪标签随训练有多准？',
                  f'U 项与 `{REF_HI}` 相同，但 U 池是{GT_POOL.get(setting, "带标签的池")}，因此可以逐 epoch 核对伪标签的准确率与召回率。',
                  f'`{REF_HI}`（注意池不同）', '看逐类的伪标签精确率 / 召回率随训练的变化，以及它们与选中率、学生-教师一致性的关系。FLARE 上池只有 10 卷，数值描述的是伪标签质量的动态，不代表生产池。')
    if base == 'gt_oracle':
        return _d('真标签作目标（oracle 上界）', '教师的伪标签有多少信息没有被利用？',
                  '与 gt_teacher 相同的 U 池，但目标直接用真标签。仅作诊断上界，不是一个方法。',
                  '`gt_teacher`', 'oracle − teacher 就是把伪标签换成真标签能多拿的部分：它大，说明改进伪标签质量还有空间；它接近 0，说明这个池上 U 的上限本身有限。')
    return _d(base, '—', '—', '—', '—')


# ---------------------------------------------------------------------------
# status and per-run facts
# ---------------------------------------------------------------------------

def run_dir_of(root, setting, seed, variant):
    ds = CFG_DS.get(family(setting), '')
    hits = glob.glob(os.path.join(root, 'train_u_gain', f'Ep*_{ds}_seed{seed}_label*',
                                  f'thresh*_ug_{setting}_s{seed}_{variant}'))
    return hits[0] if hits else None


def run_facts(run_dir):
    """Status, epoch progress and wall time of one run directory."""
    facts = dict(status='未开始', epoch=None, total=None, wall_hours=None)
    if run_dir is None:
        return facts
    latest = os.path.join(run_dir, 'latest.pth')
    cfgp = os.path.join(run_dir, 'config_effective.json')
    logs = [p for p in glob.glob(os.path.join(run_dir, 'log', '*')) if 'events' not in p]
    if logs:
        try:
            with open(logs[0], 'rb') as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 40000))
                heads = HEADER.findall(fh.read().decode(errors='ignore'))
            if heads:
                facts['epoch'], facts['total'] = int(heads[-1][0]) + 1, int(heads[-1][1])
        except OSError:
            pass
    status, summ = None, os.path.join(run_dir, 'experiment_summary.json')
    if os.path.exists(summ):
        try:
            with open(summ) as fh:
                summary = json.load(fh)
        except (OSError, ValueError):
            summary = {}
        status = summary.get('status')
        if status == 'completed':
            facts['status'] = '已完成'
            facts['wall_hours'] = (summary.get('wall_time_sec') or 0) / 3600.0 or None
            return facts
        if status == 'dry_run':
            facts['status'] = 'dry-run'
            return facts
        if status:                      # the trainer exited and said why (smoke stop, crash caught)
            facts['status'], facts['stop'] = '已停止', str(status)
            facts['wall_hours'] = (summary.get('wall_time_sec') or 0) / 3600.0 or None
            return facts
    try:
        elapsed = (time.time() - os.path.getmtime(cfgp)) / 3600.0
    except OSError:
        elapsed = None
    if os.path.exists(latest):
        facts['status'] = '运行中' if time.time() - os.path.getmtime(latest) < FRESH_SEC else '中断'
    elif elapsed is not None and elapsed < FRESH_SEC:
        facts['status'] = '运行中'
    facts['wall_hours'] = elapsed if elapsed is not None else None
    if status:
        facts['stop'] = str(status)
    return facts


def status_text(f):
    st, ep = f['status'], f.get('epoch')
    prog = f' ep {ep}/{f.get("total")}' if ep else ''
    if st == '运行中':
        return f'运行中{prog}'
    if st == '中断':
        return f'中断（可续跑）{prog}'
    if st == '已停止':
        return f"已停止({f['stop']}){prog}"
    return st


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------

def g(row, key, fmt='%.4f'):
    v = row.get(key) if row else None
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ''
    try:
        return fmt % float(v)
    except (TypeError, ValueError):
        return str(v)


def tri(row, key, fmt='%.4f'):
    return '/'.join(g(row, f'{key}_{t}', fmt) or '–' for t in ('p10', 'p50', 'p90'))


def live_chain_gpus():
    """GPUs whose U-gain chain process is alive right now. Between two arms a
    chain holds no run lock and trains nothing, so counting running arms alone
    under-reports the cards that will pick up the remaining work (2026-12-07:
    the record said "one GPU" while both were between arms)."""
    gpus = set()
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as fh:
                cmd = fh.read().split(b'\0')
            with open(f'/proc/{pid}/environ', 'rb') as fh:
                env = fh.read()
        except OSError:
            continue
        hits = [i for i, c in enumerate(cmd) if c.endswith(b'research_chain_u_gain.sh')]
        if not hits or any(m in env for m in (b'U_GAIN_PRINT=1', b'U_GAIN_DRY_RUN=1',
                                              b'U_GAIN_SMOKE_ARGS=')):
            continue                      # list / dry-run / smoke modes train nothing
        nxt = cmd[hits[0] + 1] if hits[0] + 1 < len(cmd) else b''
        if nxt.isdigit():
            gpus.add(int(nxt))
    return sorted(gpus)


def build(root, out, project_root):
    os.makedirs(out, exist_ok=True)
    planned = plan(project_root)
    facts = {(s, sd, v): run_facts(run_dir_of(root, s, sd, v)) for s, sd, v, _ in planned}
    runs = A.collect_runs(root, THR)
    arm_rows, curve_rows, diag_rows, class_rows = A.outcomes(runs, THR)
    arm_by = {(x['setting'], x['seed'], x['variant']): x for x in arm_rows}
    per_class = defaultdict(lambda: defaultdict(list))
    for c in class_rows:
        if c['d_vs_lu01'] is not None:
            per_class[(c['setting'], c['variant'])][int(c['class_id'])].append(c['d_vs_lu01'])

    # cards: (setting, variant) -> [(seed, args)] in plan order
    cards, order = defaultdict(list), []
    for setting, seed, variant, args in planned:
        if (setting, variant) not in cards:
            order.append((setting, variant))
        cards[(setting, variant)].append((seed, args))

    done = [r for r in runs if A.complete(r)]
    floors = {}
    for setting in sorted({s for s, _, _ in facts}):
        groups = defaultdict(list)
        for r in done:
            if r['setting'] == setting:
                groups[r['base']].append(r)
        floors[setting] = A.noise_floor(groups)[1:]
    mean_h = A.mean([f['wall_hours'] for f in facts.values() if f['status'] == '已完成' and f['wall_hours']])
    n_done = sum(f['status'] == '已完成' for f in facts.values())
    n_run = sum(f['status'] == '运行中' for f in facts.values())

    L = [f'# U-gain 实验记录（自动生成，{datetime.now():%F %T}）', '',
         f'根目录：`{root}` · 计划 {len(planned)} 个 run · 已完成 {n_done} · 运行中 {n_run} · '
         f'未开始或中断 {len(planned) - n_done - n_run}', '',
         '## 0. 怎么读这份记录', '',
         '**问题**：FixMatch/TMV2 把无监督项（U）的权重 λu 从 0.1 提到 1.0 会提升 Dice，而 TriggerMatch 的 trigger/mask 机制在其上没有增益。'
         '本研究要回答：**U 项的增益是怎么产生的——多大、什么时候、通过哪些伪标签、落在哪些类上。**', '',
         '**设计**：所有臂共用同一个训练循环（有标注 CE+Dice、AdamW、EMA、数据批次流都不变），每个臂只改 U 项的一个开关：', '',
         '    loss = loss_l + λu(t) · Σ CE(student(img_s), targets) · W / 分母', '',
         '每张卡片有四行说明——“问题”问的是什么，“做法”具体改了什么，“对照”跟谁比，“判读”各种结果分别意味着什么；下面是状态和结果。', '',
         '**比较单元** =（数据设置, seed, 重复）。训练循环不可逐位复现（同 seed 的两次运行从第 1 个迭代起就有差异），'
         '所以带 `_r2` 的臂是同配置的重跑，用来给出噪声底线。', '',
         '**结果表里的量**：', '',
         '| 量 | 含义 |', '|---|---|',
         '| final / best EMA | 最后一个被验证 epoch 的 EMA 模型 mDice / 全程最高值 |',
         '| Δ vs lu0.1 / lu1.0 / lu0_nofwd | 同一单元内 final Dice 之差 |',
         '| ΔAUC vs lu0.1 | 整条验证曲线上差距的平均（负数表示大部分训练时间落后） |',
         f'| 增益份额 | (本臂 − lu0.1) / {GAIN}：拿到了多少“U 增益” |',
         '| 差距打开 | 从哪个 epoch 起，与 lu0.1 的差距不再低于 0.005 并保持到结束；空白 = 从未持续超过 |',
         '| U 梯度占比 | U 项梯度范数平方 / (L + U)，在训练 10% / 50% / 90% 处 |',
         '| 选中率 | 教师置信度 ≥ τ 的体素比例 |',
         '| train−val | 有标注训练卷上的 Dice − 验证 Dice（泛化差距，EMA） |', '',
         '**纪律**：差异小于第 1 节的噪声底线时不算证据；每个均值后面都写了单元数。记录只陈述数字，结论需要人来下。', '',
         '## 1. 进度与噪声底线', '',
         '| 设置 | 块 | 计划 | 已完成 | 运行中 | 未开始/中断 |', '|---|---|---|---|---|---|']
    for setting, spec in SETTINGS.items():
        for blk in spec['blocks']:
            st = [f['status'] for (s, _, v), f in facts.items()
                  if s == setting and A.block_of(A.split_variant(v)[0]) == blk]
            name = f'{BLOCK_NO[blk]} {BLOCK_TITLE[blk]}' if not (setting in ('FLARE5', 'FLARE20') and blk == 'ref') \
                else 'U8 标注量迁移：参照臂'
            if setting == 'FLARE10' and blk == 'ref':
                name += '（含 9 个重复运行）'
            L.append(f"| {setting} | {name} | {len(st)} | {st.count('已完成')} | {st.count('运行中')} | "
                     f"{sum(x in ('未开始', '中断') for x in st)} |")
    L.append('')
    if mean_h:
        left = sum((1 - (f['epoch'] or 0) / max(f['total'] or 1, 1)) * mean_h
                   for f in facts.values() if f['status'] != '已完成')
        n_gpu = max(n_run, len(live_chain_gpus()))
        eta = f'按此估算，单卡跑完剩余部分约需 **{left / 24:.0f} 天**'
        if n_gpu > 1:
            eta += f'；当前 {n_gpu} 张卡并行（同一条链靠逐 run 锁交替领取任务），约 **{left / n_gpu / 24:.0f} 天**'
        L += [f'已完成 run 的平均用时 {mean_h:.1f} 小时。{eta}。', '']
    L += ['| 设置 | 最大的同 seed 重跑差异（噪声底线） | 最大的 seed 间差异 |', '|---|---|---|']
    for setting in SETTINGS:
        w, b = floors.get(setting, (None, None))
        L.append(f"| {setting} | {'尚未运行（`_r2` 臂）' if w is None else f'{w:.4f}'} | "
                 f"{'只有一个 seed' if b is None else f'{b:.4f}'} |")
    L.append('')

    csv_rows, counter = [], defaultdict(int)
    for setting, variant in order:
        base, rep = A.split_variant(variant)
        blk = 'ref' if rep else A.block_of(base)
        no = 'U0N' if rep else ('U8' if setting in ('FLARE5', 'FLARE20') and blk == 'ref' else BLOCK_NO[blk])
        counter[(setting, no)] += 1
        arm_id = f'{no}.{counter[(setting, no)]}'
        info = describe(setting, variant)
        rows = cards[(setting, variant)]
        args = rows[0][1]
        L += [f'### {arm_id} `{variant}`（{setting}）— {info["title"]}', '',
              '| 项 | 内容 |', '|---|---|',
              f'| 问题 | {info["question"]} |', f'| 做法 | {info["design"]} |',
              f'| 对照 | {info["reference"]} |', f'| 判读 | {info["reading"]} |']
        if not rep:
            L.append(f'| 改动的参数 | `{args or "（无：这就是参照臂）"}` |')
        L += ['', '| seed | 状态 | final EMA | best | Δ lu0.1 | Δ lu1.0 | Δ lu0_nofwd | 增益份额 | 差距打开 | 用时 h |',
              '|---|---|---|---|---|---|---|---|---|---|']
        finals, d_lo, d_hi, d_fl, gopen, shares = [], [], [], [], [], []
        for seed, _ in rows:
            f = facts[(setting, seed, variant)]
            x = arm_by.get((setting, seed, variant))
            if f['status'] != '已完成':
                x = None                                   # partial numbers are not results
            hours = f['wall_hours']
            cells = [str(seed), status_text(f), g(x, 'final_ema'), g(x, 'best_ema'),
                     g(x, 'd_final_vs_lu0.1', '%+.4f'), g(x, 'd_final_vs_lu1.0', '%+.4f'),
                     g(x, 'd_final_vs_lu0_nofwd', '%+.4f'), g(x, 'share_of_gain', '%+.2f'),
                     g(x, 'gap_open_vs_lu0.1', '%.0f'), f'{hours:.1f}' if hours else '']
            L.append('| ' + ' | '.join(cells) + ' |')
            rec = dict(id=arm_id, setting=setting, seed=seed, variant=variant, block=blk,
                       status=status_text(f), args=args, wall_hours=hours, **info)
            if x:       # result columns only: the analyzer's own `status` must not overwrite ours
                rec.update({k: x.get(k) for k in RESULT_COLS if k in x})
                finals.append(x.get('final_ema'))
                d_lo.append(x.get('d_final_vs_lu0.1'))
                d_hi.append(x.get('d_final_vs_lu1.0'))
                d_fl.append(x.get('d_final_vs_lu0_nofwd'))
                gopen.append(x.get('gap_open_vs_lu0.1'))
                shares.append(x.get('share_of_gain'))
            csv_rows.append(rec)
        L.append('')
        if not finals:
            L += ['_还没有已完成的 run。_', '']
            continue
        L += ['| seed | U 梯度占比 10/50/90% | 选中率 10/50/90% | 教师熵 10/50/90% | 师生一致性 50% | train−val |',
              '|---|---|---|---|---|---|']
        for seed, _ in rows:
            x = arm_by.get((setting, seed, variant))
            if facts[(setting, seed, variant)]['status'] == '已完成' and x:
                L.append(f"| {seed} | {tri(x, 'grad_share_u')} | {tri(x, 'sel_rate', '%.2f')} | "
                         f"{tri(x, 'entropy', '%.2f')} | {g(x, 'agree_all_p50', '%.3f')} | {g(x, 'train_minus_val_ema', '%+.4f')} |")
        L.append('')
        pc = per_class.get((setting, variant))
        if pc:
            L += ['逐类 final Dice 相对 lu0.1 的差（Dice 点，单元平均）：', '',
                  '| 类 | ' + ' | '.join(str(k) for k in sorted(pc)) + ' |', '|---|' + '---|' * len(pc)]
            L.append('| Δ | ' + ' | '.join(f'{A.mean(pc[k]) * 100:+.1f}' for k in sorted(pc)) + ' |')
            L.append('')
        L += ['当前读数（只陈述数字）：' + reading(setting, finals, d_lo, d_hi, d_fl, gopen, shares,
                                                 floors.get(setting, (None, None))[0]), '']

    with open(os.path.join(out, 'u_gain_experiment_record.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    with open(os.path.join(out, 'u_gain_experiment_record.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS, extrasaction='ignore')
        w.writeheader()
        w.writerows(csv_rows)
    if curve_rows:
        try:
            A.plot_all(curve_rows, diag_rows, out)
        except Exception as e:
            print(f'[record_u_gain] plots skipped: {e!r}')
    return dict(planned=len(planned), done=n_done, running=n_run, cards=len(order))


def reading(setting, finals, d_lo, d_hi, d_fl, gopen, shares, floor):
    """Numbers only: level, gaps, when the gap opens, how it compares with the
    replicate noise floor. No verdict."""
    lo, hi = A.spread(finals)
    out = [f'已完成 {len(finals)} 个单元，final EMA 均值 {A.mean(finals):.4f}（{lo:.4f}–{hi:.4f}）。']
    m_lo = A.mean(d_lo)
    if m_lo is None:
        return ''.join(out)
    # A unit whose lu0.1 reference is still training has no delta: it is left
    # out and said so. (2026-12-03/05/06: formatting that None as a float
    # crashed the after-run refresh each time the first arm of a new seed
    # finished while the other GPU was still training its lu0.1.)
    have = [v for v in d_lo if v is not None]
    out.append(f'相对 lu0.1 平均 {m_lo:+.4f}（{len(have)}/{len(d_lo)} 个单元有参照臂：'
               + '、'.join(f'{v:+.4f}' for v in have) + '）')
    if len(have) < len(d_lo):
        out.append(f'，其余 {len(d_lo) - len(have)} 个单元的 lu0.1 参照臂尚未完成，未计入')
    if A.mean(d_hi) is not None:
        out.append(f'，相对 lu1.0 {A.mean(d_hi):+.4f}')
    if A.mean(d_fl) is not None:
        out.append(f'，相对 lu0_nofwd {A.mean(d_fl):+.4f}')
    out.append('。')
    if A.mean(shares) is not None:
        out.append(f'平均拿到 {A.mean(shares):.0%} 的 U 增益。')
    go = [v for v in gopen if v is not None]
    if len(go) == len(gopen):
        out.append('与 lu0.1 的差距在 ' + '、'.join(f'ep {int(v)}' for v in go) + ' 打开并保持到结束。')
    elif go:
        out.append('与 lu0.1 的差距只在部分单元中打开（' + '、'.join(f'ep {int(v)}' for v in go) + '），其余单元从未持续超过 0.005。')
    else:
        out.append('与 lu0.1 的差距在任何单元都没有持续超过 0.005。')
    if floor is not None:
        out.append(f'噪声底线 {floor:.4f}：与 lu0.1 的差异{"不小于" if abs(m_lo) >= floor else "小于"}噪声底线。')
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=os.path.join(os.environ.get("OPENSSSS_CKPT") or os.path.abspath("checkpoints"), 'TM_Mechanism_V2'))
    ap.add_argument('--out', default=None, help='default <root>/results_summary')
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, 'results_summary')
    os.makedirs(out, exist_ok=True)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    with FL.exclusive(FL.writer_lock(out)):      # two GPUs refresh this record after every arm
        res = build(args.root, out, project_root)
    print(f"[record_u_gain] planned={res['planned']} done={res['done']} running={res['running']} "
          f"-> {os.path.join(out, 'u_gain_experiment_record.md')}")


if __name__ == '__main__':
    main()
