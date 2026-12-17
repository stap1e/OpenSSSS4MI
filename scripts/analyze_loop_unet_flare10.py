#!/usr/bin/env python
"""Reproducible analysis of the LoopUNet FLARE10 full-supervision runs.

Reads the training metrics and evaluation JSONs of the FLARE10 runs
(R0, R2, R2U, R3, R3U, R4, R4U, R5, R5U, ...), validates them, computes every
table and paired case-bootstrap contrast, renders the six figures, and writes
``report.json`` and ``tables.md``.

Default command (from the repository root on the analysis host):

    python scripts/analyze_loop_unet_flare10.py

Defaults:
  --runs-root    /data/lhy_data/SemiGen/checkpoints/LoopUNet/FLARE10
  --eval-root    every /home/hongyu/SemiGen/results/loop_unet_flare10_* directory
  --pending-root /home/hongyu/SemiGen/results/loop_unet_flare10_4to7
  --semigen-root /home/hongyu/SemiGen
  --out          <repo>/results/loop_unet_flare10_analysis
  --figures-dir  <repo>/docs/figures/loop_unet_flare10

The source data are read-only: nothing is written outside ``--out`` and
``--figures-dir``. Incomplete runs are reported as pending and excluded from
all tables and figures. A completed arm that fails a validation check aborts
the script before anything is written.

One-seed caveat: every arm uses seed 2026. Paired intervals are case-bootstrap
95% CIs (5,000 resamples, seed 2026) computed by
``scripts/analyze_loop_dynamics.py::summarize_pairs``; they cover case sampling
only, not seed variability.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import struct
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = Path('/data/lhy_data/SemiGen/checkpoints/LoopUNet/FLARE10')
DEFAULT_SEMIGEN_ROOT = Path('/home/hongyu/SemiGen')
DEFAULT_EVAL_GLOB = 'loop_unet_flare10_*'
DEFAULT_PENDING_SUBDIR = 'loop_unet_flare10_4to7'
TZ = ZoneInfo('Asia/Shanghai')
SAVE_DPI = 130

# ---------------------------------------------------------------- constants
ARM_ORDER = ['R0', 'R2', 'R2U', 'R3', 'R3U', 'R4', 'R4U', 'R5', 'R5U', 'R6', 'R6U', 'R7', 'R7U']

COLORS = {
    'R0': '#6e7c89', 'R2': '#007b72', 'R2U': '#007b72', 'R3': '#c86316', 'R3U': '#c86316',
    'R4': '#5b53ac', 'R4U': '#5b53ac', 'R5': '#e64980', 'R5U': '#c92a2a',
    'R6': '#8e44ad', 'R6U': '#6c3483', 'R7': '#2e86c1', 'R7U': '#1b4f72',
}
INK = '#182f43'
MUTED = '#5b6b7b'
GRID = '#e3e8ed'
SPINE = '#b8c2cc'
BLUE = '#1f5fbf'
RED = '#c8321e'

ORGANS_EN = ['Liver', 'Right kidney', 'Spleen', 'Pancreas', 'Aorta', 'IVC', 'Right adrenal',
             'Left adrenal', 'Gallbladder', 'Esophagus', 'Stomach', 'Duodenum', 'Left kidney']
ORGANS_ZH = ['肝脏', '右肾', '脾脏', '胰腺', '主动脉', '下腔静脉', '右肾上腺',
             '左肾上腺', '胆囊', '食管', '胃', '十二指肠', '左肾']
N_ORGANS = len(ORGANS_EN)

EXPECTED_LABELED_SHA = '5fb95152a0861b43c46c27fd64e3427d865a9cc7b34b778e9b8e4e308e56fb94'
EXPECTED_VAL_SHA = 'e819856958e4fbb2a0fc9e8a01d41590c2a5456a9fd07f211753e0cf1354d5bf'
EXPECTED_PROTOCOL = {
    'dataset': 'FLARE10', 'mode': 'supervised', 'labels': 10, 'epochs': 75,
    'updates_per_epoch': 500, 'lr': 0.001, 'batch_size': 4, 'aux': 0.0,
    'crop_size': [64, 128, 128], 'val_patch_size': [64, 128, 128],
}
TRAIN_CODE_HASH = '0e27ac50f222'
EVAL_CODE_HASH = '7200c6954e2f'
NETWORK_HASH_BY_DEPTH = {1: '202ca682652d', 2: '202ca682652d', 3: '202ca682652d'}
NETWORK_HASH_DEEP = 'c5bfc5a4bb8b'
# Hashes recorded in docs/loop_unet_flare10_results.md as an immutability check.
KNOWN_HASHES = {
    'R0': {'config': 'd986036652fd', 'metrics': '0d9269648e33'},
    'R2': {'config': 'aa8be19f6c62', 'metrics': '0bfde0db13ac'},
    'R2U': {'config': '8e5c68eef79c', 'metrics': '18c87becc602'},
    'R3': {'config': 'e9fc82b1b6a3', 'metrics': '2314b8831aa3'},
    'R3U': {'config': '64b5383ac3ca', 'metrics': 'baab9dd9957a'},
    'R4': {'config': 'c10024128908', 'metrics': '015ff1ca5196'},
    'R4U': {'config': '4fb28fce2c06', 'metrics': '4c14e3151e8d'},
    'R5': {'config': '610f5d6f9971', 'metrics': '53e356403f9e'},
    'R5U': {'config': 'dfb5e362f905', 'metrics': 'cdf2f3773682'},
}

EXP_RE = re.compile(r'^flare10_full500_(R\d+U?)_(\d+)blk(?:_(tied|untied))?$')
EVAL_RE = re.compile(r'^(R\d+U?)_(\d+)blk(?:_(tied|untied))?_eval_T(\d+)\.json$')
BEST_EVAL_RE = re.compile(r'^(R\d+U?)_(\d+)blk(?:_(tied|untied))?_eval_T(\d+)_best\.json$')
PLAN_RE = re.compile(r'^(R\d+U?)_(\d+)blk_(tied|untied)\s+(\S+)\s+(\d+)\s+(\d+)\s*$')
PAIR_FILE_RE = re.compile(r'^pair_(R\d+U?)_vs_(R\d+U?)\.txt$')

PAIRED_CASES = [('R2', 'R0'), ('R5U', 'R0'), ('R5U', 'R2'), ('R5', 'R5U')]
# Eval JSONs written with the uncommitted CUDA evaluation path of the SemiGen working tree (see build_provenance).
CUDA_EVAL_ARMS = ('R5U', 'R5')
STATUS_ZH = {
    'completed': '已完成', 'running': '运行中', 'queued': '排队中',
    'awaiting_eval': '训练完成，等待评估', 'awaiting_metrics': '评估完成，指标不完整',
    'inconsistent': '状态异常', 'starting': '启动中', 'not_started': '未开始',
}


# ---------------------------------------------------------------- utilities
def now_beijing() -> datetime:
    return datetime.now(TZ)


def iso_beijing(dt: datetime) -> str:
    return dt.astimezone(TZ).strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(path: Path) -> tuple[str, str]:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    full = h.hexdigest()
    return full[:12], full


def read_metrics(path: Path) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    if not path.exists():
        return rows, bad
    for line in path.read_text(errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad.append(line[:100])
    return rows, bad


def fmt_pct(v: float, nd: int = 2) -> str:
    return f'{v:.{nd}f}'


def fmt_signed(v: float, nd: int = 3) -> str:
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    return f'{v:+.{nd}f}'


def fmt_ci(lo: float, hi: float, nd: int = 3) -> str:
    return f'[{fmt_signed(lo, nd)}, {fmt_signed(hi, nd)}]'


def fmt_int_list(values) -> str:
    return ', '.join(str(int(v)) for v in values)


def md_table(columns, rows, align) -> str:
    sep = []
    for a in align:
        sep.append('---:' if a == 'r' else ('---' if a == 'l' else ':---:'))
    lines = ['| ' + ' | '.join(str(c) for c in columns) + ' |', '| ' + ' | '.join(sep) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join(str(c) for c in row) + ' |')
    return '\n'.join(lines)


def png_size(path: Path) -> tuple[int, int]:
    with open(path, 'rb') as f:
        head = f.read(24)
    width, height = struct.unpack('>II', head[16:24])
    return int(width), int(height)


def arm_depth(arm: str) -> int:
    if arm == 'R0':
        return 1  # the one-block baseline is trained at a single step (T1)
    m = re.match(r'^R(\d+)U?$', arm)
    if not m:
        raise ValueError(f'bad arm name: {arm}')
    return int(m.group(1))


def arm_is_independent(arm: str) -> bool:
    return arm.endswith('U')


def arm_sort_key(arm: str):
    return (arm_depth(arm), 1 if arm_is_independent(arm) else 0, arm)


def arm_label(arm: str) -> str:
    d = arm_depth(arm)
    if arm == 'R0':
        return 'R0 one block (baseline)'
    kind = 'independent weights' if arm_is_independent(arm) else 'weight-tied blocks'
    return f'{arm} {d} blocks, {kind}'


def expected_eval_max_steps(arm: str) -> int:
    if arm == 'R0':
        return 1
    d = arm_depth(arm)
    return d if arm_is_independent(arm) else 2 * d


def expected_variant(arm: str) -> str:
    if arm == 'R0':
        return 'baseline'
    return 'stacked_unet' if arm_is_independent(arm) else 'recurrent_unet'


def parse_run_stamp(run_dir: Path, exp: str) -> dict:
    stamp_dir = run_dir / 'run_stamp_logs'
    files = sorted(stamp_dir.glob('*/*.log')) if stamp_dir.exists() else []
    chosen = None
    for f in files:
        if f.stem == exp:
            chosen = f
            break
    chosen = chosen or (files[0] if files else None)
    out = {'start_beijing': None, 'device': None, 'git_commit': None, 'stamp_file': None}
    if chosen is None:
        return out
    text = chosen.read_text(errors='replace')
    out['stamp_file'] = str(chosen)
    for key, pat in (('start_beijing', r'Run Time \(Beijing\):\s*(.+)'),
                     ('device', r'Device:\s*(.+)'),
                     ('git_commit', r'Git Commit:\s*(.+)')):
        m = re.search(pat, text)
        if m:
            out[key] = m.group(1).strip()
    return out


def parse_log_progress(log_path: Path | None) -> dict:
    if log_path is None or not log_path.exists():
        return {}
    text = log_path.read_text(errors='replace')
    matches = re.findall(r'epoch (\d+) iter (\d+)/(\d+)', text)
    if not matches:
        return {'log_file': str(log_path)}
    epoch, it, total = (int(x) for x in matches[-1])
    return {'log_file': str(log_path), 'log_current_epoch': epoch, 'log_current_iter': it,
            'log_iters_per_epoch': total, 'log_updates_done': epoch * total + it}


def find_log(arm: str, plan_entry: dict | None, pending_root: Path, eval_roots: list[Path]) -> Path | None:
    candidates = []
    if plan_entry:
        kind = 'untied' if arm_is_independent(arm) else 'tied'
        candidates.append(f"{arm}_{plan_entry['steps']}blk_{kind}.log")
    d = arm_depth(arm)
    if arm != 'R0':
        kind = 'untied' if arm_is_independent(arm) else 'tied'
        candidates.append(f'{arm}_{d}blk_{kind}.log')
    roots = [pending_root] + list(eval_roots)
    for root in roots:
        for name in candidates:
            p = root / name
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------- discovery
def discover(args, eval_roots: list[Path], pending_root: Path) -> dict:
    notes: list[str] = []
    runs: dict[str, dict] = {}
    if not args.runs_root.is_dir():
        raise RuntimeError(f'runs root does not exist: {args.runs_root}')
    for run_dir in sorted(args.runs_root.glob('*/*')):
        if not run_dir.is_dir() or not (run_dir / 'metrics.jsonl').exists():
            continue
        exp = run_dir.name
        m = EXP_RE.match(exp)
        if not m:
            notes.append(f'忽略无法解析的 run 目录: {run_dir}')
            continue
        arm, depth_s, kind = m.groups()
        rows, bad = read_metrics(run_dir / 'metrics.jsonl')
        info = {
            'arm': arm, 'run_dir': run_dir, 'exp': exp, 'depth': int(depth_s),
            'independent': kind == 'untied' if kind else False,
            'relative_dir': f'{run_dir.parent.name}/{run_dir.name}',
            'rows': rows, 'bad_metric_lines': bad,
            'stamp': parse_run_stamp(run_dir, exp),
        }
        if arm in runs:
            older = runs[arm]
            notes.append(f'发现同一模型 {arm} 的多个 run 目录，保留记录更多者: {info["relative_dir"]} '
                         f'({len(rows)} 行) 取代 {older["relative_dir"]} ({len(older["rows"])} 行)')
            if len(rows) < len(older['rows']):
                continue
        runs[arm] = info

    evals: dict[str, dict] = {}
    best_evals: dict[str, dict] = {}
    for root in eval_roots:
        if not root.is_dir():
            notes.append(f'评估目录不存在，已跳过: {root}')
            continue
        for f in sorted(root.glob('R*_eval_T*.json')):
            mb = BEST_EVAL_RE.match(f.name)
            if mb:  # best.pth evaluation of the same arm, same steps
                arm, depth_s, kind, t_s = mb.groups()
                best_evals[arm] = {'arm': arm, 'path': f, 'eval_max_steps': int(t_s), 'root': root,
                                   'depth': int(depth_s), 'independent': kind == 'untied' if kind else False}
                continue
            m = EVAL_RE.match(f.name)
            if not m:
                notes.append(f'忽略无法解析的评估文件: {f}')
                continue
            arm, depth_s, kind, t_s = m.groups()
            info = {'arm': arm, 'path': f, 'eval_max_steps': int(t_s), 'root': root,
                    'depth': int(depth_s), 'independent': kind == 'untied' if kind else False}
            if arm in evals:
                old = evals[arm]
                notes.append(f'发现同一模型 {arm} 的多个评估文件，保留 {f.name}，忽略 {old["path"].name}')
                if old['eval_max_steps'] == expected_eval_max_steps(arm):
                    continue
            evals[arm] = info

    saved_pairs: dict[tuple[str, str], dict] = {}
    for root in eval_roots:
        if not root.is_dir():
            continue
        for f in sorted(root.glob('pair_*_vs_*.txt')):
            m = PAIR_FILE_RE.match(f.name)
            if not m:
                continue
            try:
                data = json.loads(f.read_text())
            except Exception as exc:  # noqa: BLE001
                notes.append(f'无法读取已存 pair 文件 {f}: {exc}')
                continue
            saved_pairs[(m.group(1), m.group(2))] = {'path': f, 'data': data}

    plan: list[dict] = []
    plan_path = pending_root / 'plan.txt'
    if plan_path.exists():
        for raw in plan_path.read_text(errors='replace').splitlines():
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            m = PLAN_RE.match(line)
            if not m:
                notes.append(f'plan.txt 行无法解析: {line}')
                continue
            arm, d_s, kind, variant, steps, eval_steps = m.groups()
            plan.append({'arm': arm, 'depth': int(d_s), 'independent': kind == 'untied',
                         'variant': variant, 'steps': int(steps), 'eval_steps': int(eval_steps),
                         'line': line})
    else:
        notes.append(f'未找到 plan.txt: {plan_path}')

    return {'runs': runs, 'evals': evals, 'best_evals': best_evals, 'saved_pairs': saved_pairs, 'plan': plan,
            'notes': notes, 'eval_roots': eval_roots, 'pending_root': pending_root,
            'plan_path': plan_path}


def step_rows(rep: dict, depth: int, profile: dict) -> tuple[list[dict], dict]:
    """(per-step rows, cases by step) of one evaluation JSON, keyed like `inference_depth`.

    `profile` supplies the clean-patch latency / FLOPs / peak of every step; it depends on the
    architecture only, so the final evaluation's profile is reused for the best-round rows."""
    summary = {int(r['step']): r for r in rep['summary']}
    cases_by_step = {}
    for step in summary:
        cases_by_step[step] = sorted((c for c in rep['cases'] if int(c['step']) == step),
                                     key=lambda c: int(c['case_index']))
    rows = []
    for step in sorted(summary):
        s = summary[step]
        p = profile.get(step, {})
        relation = 'trained' if step == depth else ('early' if step < depth else 'beyond')
        rows.append({
            'step': step, 'relation': relation, 'trained': step == depth,
            'mdice_pct': 100 * s['mdice'], 'present_pct': 100 * s['present_mdice'],
            'missed': int(sum(s.get('missed', []))),
            'relative_update': s.get('relative_update'),
            'js_nats': s.get('js_nats'),
            'latency_ms': p.get('median_ms'),
            'gflops': p.get('conv3d_flops') / 1e9 if p.get('conv3d_flops') is not None else None,
            'infer_peak_GiB': p.get('peak_bytes') / 2 ** 30 if p.get('peak_bytes') is not None else None,
        })
    return rows, cases_by_step


def checkpoints_identical(first: Path, second: Path) -> bool:
    """True when two LoopUNet checkpoints hold the same architecture spec and student weights."""
    import torch  # the only place the analysis loads weights; everything else reads JSON and logs
    a = torch.load(first, map_location='cpu', weights_only=True)
    b = torch.load(second, map_location='cpu', weights_only=True)
    if a['spec'] != b['spec'] or a['model'].keys() != b['model'].keys():
        return False
    return all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])


def load_best(arm: str, run_dir: Path, best_ev: dict | None, best_round: int, depth: int, profile: dict,
              rep: dict):
    """Best-round evaluation of one arm, or None when there is none.

    (description, per-step rows, cases at the best round, cases by step, evaluation JSON).
    A dedicated best.pth evaluation is used when its JSON exists. When the best round is the
    final round, the final evaluation stands in, but only after checking that best.pth and
    latest.pth hold identical weights."""
    if best_ev is not None:
        rep_best = json.loads(best_ev['path'].read_text())
        short, full = sha256_file(best_ev['path'])
        st = best_ev['path'].stat()
        desc = {'source': 'best.pth evaluation', 'path': str(best_ev['path']), 'sha256_12': short, 'sha256': full,
                'bytes': st.st_size,
                'mtime_beijing': datetime.fromtimestamp(st.st_mtime, TZ).strftime('%Y-%m-%d %H:%M:%S'),
                'eval_max_steps': best_ev['eval_max_steps'], 'epoch': int(rep_best['meta']['epoch'])}
    elif best_round == 75:
        if not checkpoints_identical(run_dir / 'best.pth', run_dir / 'latest.pth'):
            return None
        rep_best = rep
        desc = {'source': 'final evaluation reused: the best round is the final round and best.pth and latest.pth '
                          'hold identical weights',
                'path': None, 'sha256_12': None, 'sha256': None, 'bytes': None, 'mtime_beijing': None,
                'eval_max_steps': int(rep['meta']['train_range'][1]) and max(int(r['step']) for r in rep['summary']),
                'epoch': int(rep['meta']['epoch'])}
    else:
        return None
    rows, cases_by_step = step_rows(rep_best, depth, profile)
    return desc, rows, cases_by_step[depth], cases_by_step, rep_best


# ---------------------------------------------------------------- validation
class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, passed: bool, detail: str = ''):
        self.items.append({'name': name, 'passed': bool(passed), 'detail': str(detail)})
        return bool(passed)

    @property
    def failed(self) -> list[dict]:
        return [c for c in self.items if not c['passed']]


def load_completed_arm(arm: str, run: dict, ev: dict, best_ev: dict | None = None) -> dict:
    rep = json.loads(ev['path'].read_text())
    meta = rep['meta']
    rows = run['rows']
    val_rows = [r for r in rows if 'student' in r]
    depth = int(meta['train_range'][1])
    summary = {int(r['step']): r for r in rep['summary']}
    profile = {int(p['step']): p for p in meta['clean_patch_profile']}
    inference, cases_by_step = step_rows(rep, depth, profile)
    trained = summary[depth]
    last_cases = cases_by_step[depth]
    gt = np.array([c['foreground_voxels'] for c in last_cases], dtype=float)
    pred = np.array([c['predicted_voxels'] for c in last_cases], dtype=float)
    pred_over_gt = np.where(gt.sum(0) > 0, 100 * pred.sum(0) / np.maximum(gt.sum(0), 1), 0.0)

    best_row = max(val_rows, key=lambda r: r['student']['mdice'])
    last_row = val_rows[-1]
    best_s, last_s = best_row['student'], last_row['student']
    late_rows = val_rows[-5:]
    best_round = int(best_row['epoch']) + 1
    last_loss = rows[-1]['loss_l']

    best_eval, inference_best, best_cases, best_cases_by_step, rep_best = [None] * 5
    loaded = load_best(arm, Path(run['run_dir']), best_ev, best_round, depth, profile, rep)
    if loaded is not None:
        best_eval, inference_best, best_cases, best_cases_by_step, rep_best = loaded

    hashes = {}
    hashes_full = {}
    for key, rel in (('config', 'config.yaml'), ('metrics', 'metrics.jsonl'),
                     ('train_code', 'code/LoopUNet.py'), ('network_code', 'code/recurrent_unet_3d.py'),
                     ('eval_code', 'code/loop_inference.py')):
        p = run['run_dir'] / rel
        if p.exists():
            short, full = sha256_file(p)
            hashes[key] = short
            hashes_full[key] = full
        else:
            hashes[key] = None
            hashes_full[key] = None

    files = {}
    for key, rel in (('best_pth', 'best.pth'), ('latest_pth', 'latest.pth'), ('config_yaml', 'config.yaml'),
                     ('metrics_jsonl', 'metrics.jsonl'), ('eval_json', None)):
        p = ev['path'] if rel is None else run['run_dir'] / rel
        files[key] = {'path': str(p), 'exists': p.exists(), 'bytes': p.stat().st_size if p.exists() else 0}

    return {
        'arm': arm, 'depth': depth, 'independent': arm_is_independent(arm),
        'label': arm_label(arm), 'variant': meta['spec'].get('variant'),
        'run_dir': str(run['run_dir']), 'relative_dir': run['relative_dir'],
        'eval_file': str(ev['path']), 'eval_max_steps': ev['eval_max_steps'],
        'start_beijing': run['stamp'].get('start_beijing'),
        'device': run['stamp'].get('device'),
        'git_commit': run['stamp'].get('git_commit'),
        'params': int(meta['parameters']),
        'train_hours': float(sum(r['train_seconds'] for r in rows) / 3600),
        'mean_seconds_per_epoch': float(np.mean([r['train_seconds'] for r in rows])),
        'peak_GiB': float(max(r['peak_bytes'] for r in rows) / 2 ** 30),
        'last_loss': float(last_loss),
        'last': {
            'mdice_pct': float(100 * trained['mdice']),
            'present_pct': float(100 * trained['present_mdice']),
            'missed': int(sum(trained['missed'])),
            'missed_per_organ': [int(v) for v in trained['missed']],
            'dice_pct': [float(100 * v) for v in trained['dice']],
            'high_conf_bg_pct': [float(100 * v) for v in trained['high_conf_bg_rate']],
            'pred_over_gt_pct': [float(v) for v in pred_over_gt],
        },
        'best': {
            'round': best_round,
            'mdice_pct': float(100 * best_s['mdice']),
            'present_pct': float(100 * best_s['present_mdice']),
            'missed': int(sum(best_s['missed'])),
            'missed_per_organ': [int(v) for v in best_s['missed']],
            'dice_pct': [float(100 * v) for v in best_s['dice']],
            'high_conf_bg_pct': [float(100 * v) for v in best_s['high_conf_bg_rate']],
        },
        'late': {
            'rounds': [int(r['epoch']) + 1 for r in late_rows],
            'mean_pct': float(100 * np.mean([r['student']['mdice'] for r in late_rows])),
            'sd_pct': float(100 * np.std([r['student']['mdice'] for r in late_rows])),
            'first_ge70_round': next((int(r['epoch']) + 1 for r in val_rows
                                      if r['student']['mdice'] >= 0.70), None),
            'best_minus_last_pp': float(100 * (best_s['mdice'] - last_s['mdice'])),
        },
        'loss': {
            'E1': float(rows[0]['loss_l']), 'E25': float(rows[24]['loss_l']),
            'E50': float(rows[49]['loss_l']), 'E75': float(rows[74]['loss_l']),
        },
        'validation': {
            'rounds': [int(r['epoch']) + 1 for r in val_rows],
            'mdice_pct': [float(100 * r['student']['mdice']) for r in val_rows],
            'present_pct': [float(100 * r['student']['present_mdice']) for r in val_rows],
        },
        'inference_depth': inference,
        'best_student_raw': best_s,
        'best_eval': best_eval, 'rep_best': rep_best, 'inference_depth_best': inference_best,
        'best_cases': [{
            'case_index': int(c['case_index']),
            'mdice_pct': float(100 * c['mdice']),
            'dice_pct': [float(100 * v) for v in c['dice']],
            'foreground_voxels': [int(v) for v in c['foreground_voxels']],
            'predicted_voxels': [int(v) for v in c['predicted_voxels']],
            'missed': [bool(v) for v in c['missed']],
            'high_conf_bg': [int(v) for v in c['high_conf_bg']],
        } for c in best_cases] if best_cases is not None else None,
        'best_cases_by_step': {str(step): [{
            'case_index': int(c['case_index']), 'mdice_pct': float(100 * c['mdice']),
            'dice_pct': [float(100 * v) for v in c['dice']],
            'foreground_voxels': [int(v) for v in c['foreground_voxels']],
            'predicted_voxels': [int(v) for v in c['predicted_voxels']],
            'missed': [bool(v) for v in c['missed']],
            'high_conf_bg': [int(v) for v in c['high_conf_bg']],
        } for c in best_cases_by_step[step]] for step in sorted(best_cases_by_step)} if best_cases_by_step is not None else None,
        'cases': [{
            'case_index': int(c['case_index']),
            'mdice_pct': float(100 * c['mdice']),
            'dice_pct': [float(100 * v) for v in c['dice']],
            'foreground_voxels': [int(v) for v in c['foreground_voxels']],
            'predicted_voxels': [int(v) for v in c['predicted_voxels']],
            'missed': [bool(v) for v in c['missed']],
            'high_conf_bg': [int(v) for v in c['high_conf_bg']],
        } for c in last_cases],
        'cases_by_step': {str(step): [{
            'case_index': int(c['case_index']), 'mdice_pct': float(100 * c['mdice']),
            'dice_pct': [float(100 * v) for v in c['dice']],
            'foreground_voxels': [int(v) for v in c['foreground_voxels']],
            'predicted_voxels': [int(v) for v in c['predicted_voxels']],
            'missed': [bool(v) for v in c['missed']],
            'high_conf_bg': [int(v) for v in c['high_conf_bg']],
        } for c in cases_by_step[step]] for step in sorted(summary)},
        'hashes': hashes, 'hashes_full': hashes_full, 'files': files,
        'rep': rep, 'rows': rows, 'val_rows': val_rows,
    }


def validate_arm(a: dict, run: dict, ev: dict, checks: Checks):
    arm = a['arm']
    depth = a['depth']
    rows = a['rows']
    val_rows = a['val_rows']
    rep = a['rep']
    meta = rep['meta']
    summary = {int(r['step']): r for r in rep['summary']}
    prefix = f'{arm}: '

    checks.add(prefix + 'metrics has 75 epochs 0..74',
               len(rows) == 75 and [int(r['epoch']) for r in rows] == list(range(75)),
               f'rows={len(rows)}, epochs={[int(r["epoch"]) for r in rows][:3]}..{[int(r["epoch"]) for r in rows][-3:]}')
    checks.add(prefix + '500 updates every epoch', all(int(r.get('updates', -1)) == 500 for r in rows),
               f'updates set={sorted(set(int(r.get("updates", -1)) for r in rows))}')
    checks.add(prefix + '15 validations at epochs 4..74 step 5',
               len(val_rows) == 15 and [int(r['epoch']) for r in val_rows] == list(range(4, 75, 5)),
               f'epochs={[int(r["epoch"]) for r in val_rows]}')
    checks.add(prefix + 'last epoch is 74', int(rows[-1]['epoch']) == 74, str(rows[-1]['epoch']))
    checks.add(prefix + 'last loss finite', bool(np.isfinite(a['last_loss'])), str(a['last_loss']))
    checks.add(prefix + 'best round in 1..75', 1 <= a['best']['round'] <= 75, str(a['best']['round']))

    # checkpoints and snapshots
    ok_ckpt = all(a['files'][k]['exists'] and a['files'][k]['bytes'] > 0 for k in ('best_pth', 'latest_pth'))
    checks.add(prefix + 'best.pth and latest.pth present and non-empty', ok_ckpt,
               ' '.join(f'{k}={a["files"][k]["bytes"]}B' for k in ('best_pth', 'latest_pth')))
    ok_snap = all(a['files'][k]['exists'] for k in ('config_yaml', 'metrics_jsonl'))
    checks.add(prefix + 'config.yaml and metrics.jsonl present', ok_snap, '')
    checks.add(prefix + 'run stamp parsed',
               bool(a['start_beijing'] and a['device'] and a['git_commit']),
               f"start={a['start_beijing']} device={a['device']} git={a['git_commit']}")

    # eval meta
    checks.add(prefix + 'eval meta epoch 74', int(meta.get('epoch', -1)) == 74, str(meta.get('epoch')))
    checks.add(prefix + 'eval train_range is trained depth',
               meta.get('train_range') == [depth, depth] and depth == arm_depth(arm),
               f"train_range={meta.get('train_range')} expected depth={arm_depth(arm)}")
    checks.add(prefix + 'eval checkpoint points to latest.pth',
               Path(meta.get('checkpoint', '')).resolve() == (Path(a['run_dir']) / 'latest.pth').resolve(),
               str(meta.get('checkpoint')))
    checks.add(prefix + 'eval max steps expected',
               ev['eval_max_steps'] == expected_eval_max_steps(arm)
               and max(summary) == expected_eval_max_steps(arm),
               f"file T={ev['eval_max_steps']} summary max={max(summary)} expected={expected_eval_max_steps(arm)}")
    checks.add(prefix + 'eval summary steps contiguous 1..T',
               sorted(summary) == list(range(1, expected_eval_max_steps(arm) + 1)), str(sorted(summary)))
    checks.add(prefix + 'eval protocol matches',
               meta.get('protocol') == EXPECTED_PROTOCOL, json.dumps(meta.get('protocol'), sort_keys=True))
    checks.add(prefix + 'eval split hashes match',
               meta.get('training_split') == {'labeled': {'count': 10, 'sha256': EXPECTED_LABELED_SHA},
                                              'val': {'count': 20, 'sha256': EXPECTED_VAL_SHA}}
               and meta.get('validation_split_sha256') == EXPECTED_VAL_SHA,
               str(meta.get('validation_split_sha256')))
    checks.add(prefix + 'eval seed/ema/intervention clean',
               meta.get('seed') == 2026 and meta.get('ema') is False and meta.get('intervention') == 'none',
               f"seed={meta.get('seed')} ema={meta.get('ema')} intervention={meta.get('intervention')}")
    spec = meta.get('spec', {})
    spec_ok = (spec.get('variant') == expected_variant(arm) and int(spec.get('steps', -1)) == depth
               and bool(spec.get('checkpointing')) == (depth >= 4)
               and bool(spec.get('inject_image')) == (arm == 'R0')
               and spec.get('norm') == 'group' and int(spec.get('class_num', -1)) == 14
               and spec.get('update') == ('residual' if arm == 'R0' else 'replace'))
    checks.add(prefix + 'eval spec matches arm', spec_ok, json.dumps(spec, sort_keys=True))

    # per-step consistency
    case_ok = True
    case_detail = []
    for step in sorted(summary):
        cs = a['cases_by_step'][str(step)]
        ids = [c['case_index'] for c in cs]
        if len(cs) != 20 or ids != list(range(20)):
            case_ok = False
            case_detail.append(f'T{step}: {len(cs)} cases')
    checks.add(prefix + '20 cases (indices 0..19) at every step', case_ok, '; '.join(case_detail))

    # summary vs cases consistency at every step
    mdice_dev, present_dev, missed_bad, hcbg_dev = 0.0, 0.0, [], 0.0
    for step in sorted(summary):
        s = summary[step]
        cs = a['cases_by_step'][str(step)]
        mdice_dev = max(mdice_dev, abs(float(np.mean([c['mdice_pct'] for c in cs])) - 100 * s['mdice']))
        mdice_dev = max(mdice_dev, abs(float(np.mean(s['dice'])) * 100 - 100 * s['mdice']))
        present_vals = [d for c in cs for d, fg in zip(c['dice_pct'], c['foreground_voxels']) if fg > 0]
        present_dev = max(present_dev, abs(float(np.mean(present_vals)) - 100 * s['present_mdice']))
        missed_re = [sum(1 for c in cs if c['missed'][i]) for i in range(N_ORGANS)]
        if missed_re != [int(v) for v in s['missed']]:
            missed_bad.append(step)
        for i in range(N_ORGANS):
            gt = sum(c['foreground_voxels'][i] for c in cs)
            if gt > 0:
                rate = sum(c['high_conf_bg'][i] for c in cs) / gt
                hcbg_dev = max(hcbg_dev, abs(rate - s['high_conf_bg_rate'][i]))
    checks.add(prefix + 'summary mdice == mean(13 organ Dice) == mean(20 case Dice) (all steps)',
               mdice_dev < 5e-5, f'max deviation={mdice_dev:.2e} pp')
    checks.add(prefix + 'summary present_mdice == recomputed from cases (all steps)',
               present_dev < 5e-5, f'max deviation={present_dev:.2e} pp')
    checks.add(prefix + 'summary missed == recomputed from cases (all steps)',
               not missed_bad, f'bad steps={missed_bad}')
    checks.add(prefix + 'summary high_conf_bg_rate == recomputed from cases (all steps)',
               hcbg_dev < 1e-8, f'max deviation={hcbg_dev:.2e}')

    # trained depth: eval == metrics last
    trained = summary[depth]
    last_student = val_rows[-1]['student']
    dev_mdice = abs(float(trained['mdice']) - float(last_student['mdice']))
    dev_dice = float(np.max(np.abs(np.array(trained['dice']) - np.array(last_student['dice']))))
    dev_missed = int(sum(trained['missed'])) - int(sum(last_student['missed']))
    dev_present = abs(float(trained['present_mdice']) - float(last_student['present_mdice']))
    dev_hcbg = float(np.max(np.abs(np.array(trained['high_conf_bg_rate']) - np.array(last_student['high_conf_bg_rate']))))
    checks.add(prefix + 'eval trained-depth == metrics last validation',
               dev_mdice < 1e-9 and dev_dice < 1e-9 and dev_missed == 0 and dev_present < 1e-9 and dev_hcbg < 1e-9,
               f'mdice={dev_mdice:.1e} dice={dev_dice:.1e} missed={dev_missed} present={dev_present:.1e} hcbg={dev_hcbg:.1e}')

    # GT stable across steps
    gt0 = None
    gt_ok = True
    for step in sorted(summary):
        gt = np.array([c['foreground_voxels'] for c in a['cases_by_step'][str(step)]])
        if gt0 is None:
            gt0 = gt
        elif not np.array_equal(gt, gt0):
            gt_ok = False
    checks.add(prefix + 'foreground_voxels identical across evaluated steps', gt_ok, '')

    # best-round evaluation against the best validation of the training log
    if a['rep_best'] is not None:
        rep_best = a['rep_best']
        bmeta = rep_best['meta']
        bsummary = {int(r['step']): r for r in rep_best['summary']}
        btrained = bsummary[depth]
        best_student = a['best_student_raw']
        desc = a['best_eval']
        dedicated = desc['source'] == 'best.pth evaluation'
        if dedicated:
            checks.add(prefix + 'best eval epoch is the best round - 1', bmeta.get('epoch') == a['best']['round'] - 1,
                       f"epoch={bmeta.get('epoch')} best round={a['best']['round']}")
            checks.add(prefix + 'best eval checkpoint points to best.pth',
                       Path(bmeta.get('checkpoint', '')).resolve() == (Path(a['run_dir']) / 'best.pth').resolve(),
                       str(bmeta.get('checkpoint')))
        else:
            checks.add(prefix + 'best round is the final round', a['best']['round'] == 75, str(a['best']['round']))
            checks.add(prefix + 'best.pth weights identical to latest.pth', True, 'checked by torch.equal per tensor')
        checks.add(prefix + 'best eval max steps expected',
                   desc['eval_max_steps'] == expected_eval_max_steps(arm)
                   and max(bsummary) == expected_eval_max_steps(arm),
                   f"T={desc['eval_max_steps']} summary max={max(bsummary)}")
        checks.add(prefix + 'best eval summary steps contiguous 1..T',
                   sorted(bsummary) == list(range(1, expected_eval_max_steps(arm) + 1)), str(sorted(bsummary)))
        checks.add(prefix + 'best eval protocol, split and spec equal the final eval',
                   bmeta.get('protocol') == meta.get('protocol') and bmeta.get('training_split') == meta.get('training_split')
                   and bmeta.get('validation_split_sha256') == meta.get('validation_split_sha256')
                   and bmeta.get('spec') == meta.get('spec'), json.dumps(bmeta.get('spec'), sort_keys=True))
        ids_ok = all([c['case_index'] for c in a['best_cases_by_step'][str(step)]] == list(range(20))
                     for step in sorted(bsummary))
        checks.add(prefix + 'best eval has 20 cases (indices 0..19) at every step', ids_ok, '')
        dev = (abs(float(btrained['mdice']) - float(best_student['mdice'])),
               float(np.max(np.abs(np.array(btrained['dice']) - np.array(best_student['dice'])))),
               int(sum(btrained['missed'])) - int(sum(best_student['missed'])),
               abs(float(btrained['present_mdice']) - float(best_student['present_mdice'])),
               float(np.max(np.abs(np.array(btrained['high_conf_bg_rate'])
                                   - np.array(best_student['high_conf_bg_rate'])))))
        checks.add(prefix + 'best eval trained-depth == metrics best validation',
                   dev[0] < 1e-9 and dev[1] < 1e-9 and dev[2] == 0 and dev[3] < 1e-9 and dev[4] < 1e-9,
                   f'mdice={dev[0]:.1e} dice={dev[1]:.1e} missed={dev[2]} present={dev[3]:.1e} hcbg={dev[4]:.1e}')
        gt_same = all(c1['foreground_voxels'] == c2['foreground_voxels']
                      for c1, c2 in zip(a['best_cases'], a['cases']))
        checks.add(prefix + 'best eval foreground voxels identical to the final eval', gt_same, '')

    # hashes
    known = KNOWN_HASHES.get(arm, {})
    hash_bad = []
    for key, expected in known.items():
        if a['hashes'].get(key) != expected:
            hash_bad.append(f'{key}: {a["hashes"].get(key)} != {expected}')
    checks.add(prefix + 'hashes match recorded snapshots', not hash_bad, '; '.join(hash_bad))
    net_expected = NETWORK_HASH_BY_DEPTH.get(depth, NETWORK_HASH_DEEP)
    checks.add(prefix + 'training code hash == ' + TRAIN_CODE_HASH, a['hashes']['train_code'] == TRAIN_CODE_HASH,
               str(a['hashes']['train_code']))
    checks.add(prefix + 'network code hash matches depth rule', a['hashes']['network_code'] == net_expected,
               f"{a['hashes']['network_code']} expected {net_expected}")
    checks.add(prefix + 'eval snapshot code hash == ' + EVAL_CODE_HASH, a['hashes']['eval_code'] == EVAL_CODE_HASH,
               str(a['hashes']['eval_code']))


# ---------------------------------------------------------------- pending status
def build_pending(ctx, all_arms: list[str], completed: list[str], args, eval_roots: list[Path],
                  snapshot: datetime) -> dict:
    runs, evals, plan = ctx['runs'], ctx['evals'], ctx['plan']
    plan_by_arm = {p['arm']: p for p in plan}
    pending = {}
    for arm in all_arms:
        if arm in completed:
            continue
        run = runs.get(arm)
        ev = evals.get(arm)
        plan_entry = plan_by_arm.get(arm)
        rows = run['rows'] if run else []
        metrics_complete = bool(rows) and len(rows) == 75 and [int(r['epoch']) for r in rows] == list(range(75))
        if run and metrics_complete and ev:
            status = 'inconsistent'  # would have been completed; validation stage decides
        elif run and metrics_complete and not ev:
            status = 'awaiting_eval'
        elif run and ev and not metrics_complete:
            status = 'awaiting_metrics'
        elif run and rows:
            status = 'running'
        elif run:
            status = 'starting'
        elif plan_entry:
            status = 'queued'
        else:
            status = 'not_started'
        info = {
            'arm': arm, 'status': status, 'status_zh': STATUS_ZH[status],
            'depth': arm_depth(arm), 'independent': arm_is_independent(arm),
            'in_plan': plan_entry is not None,
            'plan_eval_steps': plan_entry['eval_steps'] if plan_entry else expected_eval_max_steps(arm),
            'expected_train_depth': arm_depth(arm),
        }
        if run:
            info.update({
                'run_dir': str(run['run_dir']), 'relative_dir': run['relative_dir'],
                'metrics_rows': len(rows), 'completed_epochs': len(rows),
                'last_epoch': int(rows[-1]['epoch']) if rows else None,
                'last_loss': float(rows[-1]['loss_l']) if rows else None,
                'mean_seconds_per_epoch': float(np.mean([r['train_seconds'] for r in rows])) if rows else None,
                'params': int(rows[-1]['params']) if rows else None,
                'start_beijing': run['stamp'].get('start_beijing'),
                'device': run['stamp'].get('device'),
                'git_commit': run['stamp'].get('git_commit'),
                'latest_pth': (run['run_dir'] / 'latest.pth').exists(),
                'best_pth': (run['run_dir'] / 'best.pth').exists(),
            })
            for key, rel in (('config', 'config.yaml'), ('metrics', 'metrics.jsonl'),
                             ('network_code', 'code/recurrent_unet_3d.py')):
                p = run['run_dir'] / rel
                if p.exists():
                    info[f'{key}_sha256_12'] = sha256_file(p)[0]
            if rows:
                info['estimated_remaining_training_hours'] = (
                    (75 - len(rows)) * info['mean_seconds_per_epoch'] / 3600)
                info['estimated_training_completion_beijing'] = (
                    snapshot + timedelta(hours=info['estimated_remaining_training_hours'])
                ).strftime('%Y-%m-%d %H:%M')
            log_path = find_log(arm, plan_entry, ctx['pending_root'], eval_roots)
            info.update(parse_log_progress(log_path))
        elif plan_entry:
            info.update({'variant': plan_entry['variant'], 'steps': plan_entry['steps'],
                         'eval_steps': plan_entry['eval_steps']})
        pending[arm] = info
    plan_rows = []
    for idx, p in enumerate(plan, 1):
        arm = p['arm']
        if arm in completed:
            status = 'completed'
        elif arm in pending:
            status = pending[arm]['status']
        else:
            status = 'queued'
        plan_rows.append({'order': idx, **p, 'status': status, 'status_zh': STATUS_ZH.get(status, status)})
    return {'snapshot_beijing': iso_beijing(snapshot), 'arms': pending, 'plan': plan_rows,
            'plan_path': str(ctx['plan_path'])}


# ---------------------------------------------------------------- outstanding arms
def active_pending(pending: dict) -> list[tuple[str, dict]]:
    """Arms that have started but are not complete (running, awaiting evaluation, inconsistent)."""
    return [(arm, info) for arm, info in pending['arms'].items()
            if info['status'] not in ('queued', 'not_started', 'starting')]


def _state(info: dict | None, zh: bool = True) -> str:
    """State of an unfinished arm for running text: '运行中，44/75 轮' / 'running, 44/75 epochs'."""
    if not info:
        return '未开始' if zh else 'not started'
    if info['status'] == 'running':
        n = info.get('completed_epochs', 0)
        return f'运行中，{n}/75 轮' if zh else f'running, {n}/75 epochs'
    return STATUS_ZH.get(info['status'], info['status']) if zh else info['status'].replace('_', ' ')


def _pending_note(pending: dict, snapshot: datetime | None = None) -> tuple[bool, str]:
    """(anything outstanding, English note) for the arms of the plan that the figures do not show yet.

    The note names the arms and their state; with `snapshot` it also says how the arms are built
    and when the state was read (figure footers), otherwise it stays short enough for an annotation."""
    parts = []
    for arm, info in active_pending(pending):
        detail = (f" ({arm_depth(arm)} blocks, {'independent' if arm_is_independent(arm) else 'shared'})"
                  if snapshot is not None else '')
        if info['status'] == 'running':
            parts.append(f"{arm}{detail} running, {info.get('completed_epochs', 0)}/75 epochs")
        elif info['status'] == 'awaiting_eval':
            parts.append(f"{arm}{detail} trained, evaluation pending")
        else:
            parts.append(f"{arm}{detail} {info['status'].replace('_', ' ')}")
    waiting = [arm for arm, info in pending['arms'].items()
               if info['status'] in ('queued', 'not_started', 'starting')]
    if waiting:
        parts.append(', '.join(waiting) + ' queued')
    note = '; '.join(parts)
    if snapshot is not None:
        note += f". Snapshot {snapshot.strftime('%Y-%m-%d %H:%M')} Beijing"
    return bool(parts), note


def _pending_eval_text(pending: dict, panel: str = 'all') -> str:
    """Evaluation steps still to come, e.g. 'R6U: T7–T12 pending (running, 44/75 epochs)'."""
    parts = []
    for arm, info in active_pending(pending):
        depth, last = arm_depth(arm), info.get('plan_eval_steps')
        if not last:
            continue
        if panel == 'beyond':
            steps = f"T{depth + 1}–T{last}" if last > depth else ''
        elif panel == 'early':
            steps = f"T1–T{depth - 1}" if depth > 1 else ''
        else:
            steps = f"T1–T{last}"
        if steps:
            state = info['status'].replace('_', ' ')
            if info['status'] == 'running':
                state += f", {info.get('completed_epochs', 0)}/75 epochs"
            parts.append(f"{arm}: {steps} pending ({state})")
    return '; '.join(parts)


def _incomplete_pairs(arms: dict, pending: dict, zh: bool = True) -> list[str]:
    """Depths whose shared and independent arms are not both complete, with the missing arms' state."""
    gaps = []
    for d in range(2, 8):
        missing = [a for a in (f'R{d}', f'R{d}U') if a not in arms]
        if missing:
            gaps.append(f"{d} steps: " + ', '.join(f"{a} {_state(pending['arms'].get(a), zh)}" for a in missing))
    return gaps


def stamp_groups(arms: dict, pending: dict) -> list[tuple[str, list[str]]]:
    """(SemiGen HEAD, arms) of every run whose stamp is known, in arm order."""
    groups: dict[str, list[str]] = {}
    for arm in ARM_ORDER:
        info = arms.get(arm) or pending['arms'].get(arm) or {}
        commit = info.get('git_commit')
        if commit:
            groups.setdefault(commit, []).append(arm)
    return list(groups.items())


def inference_depth_summary(A: dict, completed: list[str], rows_key: str = 'inference_depth') -> str:
    """Chinese reading guide for an inference-depth table, with the step values taken from the data."""
    done = [a for a in completed if A[a][rows_key] is not None]

    def step_text(arm, steps):
        rows = {r['step']: r for r in A[arm][rows_key]}
        return '、'.join(f"T{s} {rows[s]['mdice_pct']:.2f}" for s in steps if s in rows)

    if rows_key == 'inference_depth':
        text = ('同一组权重在不同推理步数下的验证 mDice（`latest.pth`，正常状态）。'
                '“训练深度”为训练时的步数；“提前退出”指步数小于训练深度；“训练外推”指步数大于训练深度。'
                'R0 为单步基线。延迟与 GFLOPs 为单次 64×128×128 patch 的 `clean_patch_profile`（同 GPU，'
                '3 次取中位数，预热后）。共享模型仅在最后一步分类，因此多数非末步接近 0；')
    else:
        text = ('各模型取自己最佳轮的 `best.pth`，在同一组权重下评估不同推理步数的验证 mDice（正常状态）。'
                '“训练深度”为训练时的步数；“提前退出”指步数小于训练深度；“训练外推”指步数大于训练深度。'
                'R0 为单步基线。延迟、GFLOPs 与峰值显存只取决于结构，与 5.1 的末轮表相同，此处不再重复。'
                '共享模型仅在最后一步分类，因此多数非末步接近 0；')
    for arm in [a for a in ('R4', 'R5', 'R6', 'R7') if a in done]:
        depth = arm_depth(arm)
        rows = {r['step']: r for r in A[arm][rows_key]}
        beyond = sorted(s_ for s_ in rows if s_ > depth)
        early = sorted(s_ for s_ in rows if 0 < s_ < depth)
        same = [s_ for s_ in beyond if s_ % 2 == depth % 2]
        other = [s_ for s_ in beyond if s_ % 2 != depth % 2]
        if (same and other and all(rows[s_]['mdice_pct'] >= 10 for s_ in same)
                and all(rows[s_]['mdice_pct'] < 1 for s_ in other)):
            text += (f"{arm} 在与训练深度同奇偶的训练外推步上出现部分恢复（{step_text(arm, same)}），"
                     f"异奇偶步接近 0（{step_text(arm, other)}）；其提前退出为 {step_text(arm, early)}；")
        else:
            text += f"{arm} 的训练外推为 {step_text(arm, beyond)}，提前退出为 {step_text(arm, early)}；"
    indep_early = [a for a in done if arm_is_independent(a)]
    text += ('独立模型的提前退出步最高为 '
             + '、'.join(f"{a} {max(r['mdice_pct'] for r in A[a][rows_key] if r['relation'] == 'early'):.2f}"
                        for a in indep_early) + '。')
    return text


def load_analyze_module():
    path = REPO_ROOT / 'scripts' / 'analyze_loop_dynamics.py'
    spec = importlib.util.spec_from_file_location('analyze_loop_dynamics', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _same_epoch_copy(report: dict) -> dict:
    """Copy of an evaluation report whose epoch fields cannot differ from the other report's.

    `analyze_loop_dynamics.summarize_pairs` refuses reports from different epochs because it is
    written for complete-budget comparisons. A best-round contrast compares each model's own best
    round on purpose, so the epoch guard is neutralised on copies; split, seed, spec, protocol
    and per-case results stay as recorded."""
    meta = dict(report['meta'], protocol=dict(report['meta']['protocol'], epochs=1), epoch=0)
    return dict(report, meta=meta)


def build_pairs(arms: dict[str, dict], completed: list[str], saved_pairs: dict, reps: int,
                rep_key: str = 'rep') -> list[dict]:
    """Case-bootstrap of every planned contrast; `rep_key` selects the final ('rep') or the
    best-round ('rep_best') evaluation. Arms without that evaluation are left out."""
    ald = load_analyze_module()
    specs: list[tuple[str, str]] = []
    completed_set = {arm for arm in completed if arms[arm].get(rep_key) is not None}

    def add(left, right):
        if left in completed_set and right in completed_set and (left, right) not in specs:
            specs.append((left, right))

    for arm in completed:
        if arm != 'R0':
            add(arm, 'R0')
    for d in range(2, 8):
        add(f'R{d}', f'R{d}U')
    for left, right in [('R3', 'R2'), ('R4', 'R2'), ('R4', 'R3'), ('R5', 'R2'), ('R5', 'R3'), ('R5', 'R4')]:
        add(left, right)
    for left, right in [('R3U', 'R2U'), ('R4U', 'R2U'), ('R4U', 'R3U'),
                        ('R5U', 'R2U'), ('R5U', 'R3U'), ('R5U', 'R4U')]:
        add(left, right)
    for left, right in [('R3U', 'R2'), ('R3', 'R2U'), ('R4U', 'R2'), ('R4', 'R2U'),
                        ('R5U', 'R2'), ('R5U', 'R3'), ('R5U', 'R4'),
                        ('R5', 'R2U'), ('R5', 'R3U'), ('R5', 'R4U')]:
        add(left, right)

    pairs = []
    for left, right in specs:
        reports = (arms[left][rep_key], arms[right][rep_key])
        if rep_key != 'rep':
            reports = (_same_epoch_copy(reports[0]), _same_epoch_copy(reports[1]))
        res = ald.summarize_pairs([reports], repetitions=reps)
        saved = saved_pairs.get((left, right))
        row = {
            'left': left, 'right': right, 'depths': [int(v) for v in res['depths']],
            'rounds': [(arms[side]['best']['round'] if rep_key == 'rep_best' else 75) for side in (left, right)],
            'delta_pp': float(res['delta_pp']), 'ci95_pp': [float(v) for v in res['case_ci95_pp']],
            'improved': int(res['improved']), 'worse': int(res['worse']),
            'unchanged': int(res['unchanged']), 'cases': int(res['cases']),
            'excludes_zero': bool(res['case_ci95_pp'][0] > 0 or res['case_ci95_pp'][1] < 0),
            'saved_pair_file': None, 'saved_delta_pp': None, 'matches_saved_pair_file': None,
        }
        if saved is not None:
            row['saved_pair_file'] = str(saved['path'])
            row['saved_delta_pp'] = float(saved['data'].get('delta_pp'))
            row['matches_saved_pair_file'] = bool(abs(row['saved_delta_pp'] - row['delta_pp']) < 1e-9)
        pairs.append(row)
    return pairs


def case_values(arm_data: dict, step: int, key: str = 'cases_by_step') -> np.ndarray:
    cs = sorted(arm_data[key][str(step)], key=lambda c: c['case_index'])
    return np.array([c['mdice_pct'] for c in cs], dtype=float)


def build_paired_cases(arms: dict[str, dict], pairs: list[dict], key: str = 'cases_by_step') -> dict:
    """Per-case differences of the PAIRED_CASES contrasts from the evaluation named by `key`."""
    if 'R0' not in arms or arms['R0'].get(key) is None:
        return {}
    r0 = case_values(arms['R0'], 1, key)
    order = np.argsort(r0, kind='stable').tolist()
    pair_lookup = {(p['left'], p['right']): p for p in pairs}
    out = {}
    for left, right in PAIRED_CASES:
        if left not in arms or right not in arms or arms[left].get(key) is None or arms[right].get(key) is None:
            continue
        lv = case_values(arms[left], arms[left]['depth'], key)
        rv = case_values(arms[right], arms[right]['depth'], key)
        delta = lv - rv
        pair = pair_lookup.get((left, right))
        cases = []
        for idx in order:
            cases.append({
                'case_index': int(idx),
                'r0_mdice_pct': float(r0[idx]),
                'left_mdice_pct': float(lv[idx]),
                'right_mdice_pct': float(rv[idx]),
                'delta_pp': float(delta[idx]),
            })
        out[f'{left}-{right}'] = {
            'left': left, 'right': right,
            'depths': [arms[left]['depth'], arms[right]['depth']],
            'evaluation': key,
            'case_order': 'ordered by R0 T1 case mDice (%) ascending (hardest first)',
            'mean_delta_pp': float(delta.mean()),
            'ci95_pp': pair['ci95_pp'] if pair else None,
            'improved': int((delta > 0).sum()), 'worse': int((delta < 0).sum()),
            'unchanged': int((delta == 0).sum()),
            'cases': cases,
        }
    return out


# ---------------------------------------------------------------- tables
def build_tables(ctx, arms: dict[str, dict], completed: list[str], pairs: list[dict],
                 paired_cases: dict, pending: dict, validation: dict, anomalies: list[str],
                 snapshot: datetime, pairs_best: list[dict] | None = None) -> list[dict]:
    A = arms
    r0 = A['R0']
    tables: list[dict] = []
    pending_notes = ' '.join(
        f"{arm} {info['status_zh']}"
        + (f"（{info.get('completed_epochs', 0)}/75 轮）" if info['status'] == 'running' else '')
        for arm, info in pending['arms'].items())

    # 1. overall
    rows = []
    for arm in completed:
        a = A[arm]
        rows.append([
            arm, fmt_pct(a['last']['mdice_pct'], 3), fmt_signed(a['last']['mdice_pct'] - r0['last']['mdice_pct'], 3),
            fmt_pct(a['last']['present_pct'], 3), str(a['last']['missed']),
            str(a['best']['round']), fmt_pct(a['best']['mdice_pct'], 3),
            fmt_pct(a['best']['present_pct'], 3), str(a['best']['missed']),
        ])
    tables.append(dict(
        key='overall', title='末轮与最佳轮（总体）',
        columns=['模型', '末轮 mDice', '相对 R0', '末轮 Present', '末轮漏检', '最佳轮', '最佳 mDice',
                 '最佳轮 Present', '最佳轮漏检'],
        rows=rows, align=['l'] + ['r'] * 8,
    ))

    # 2. shared vs independent
    rows = []
    for d in range(2, 8):
        s, u = f'R{d}', f'R{d}U'
        if s not in A and u not in A:
            continue
        if s in A and u in A:
            last_d = A[s]['last']['mdice_pct'] - A[u]['last']['mdice_pct']
            best_d = A[s]['best']['mdice_pct'] - A[u]['best']['mdice_pct']
            saved = 100 * (1 - A[s]['params'] / A[u]['params'])
            rows.append([str(d), f'{s} / {u}', fmt_signed(last_d, 3), fmt_signed(best_d, 3),
                         f'{saved:.1f}%', '已完成'])
        else:
            # params saving can still be reported when both run dirs / eval metadata exist
            saved = None
            if s in ctx['runs'] and u in ctx['runs']:
                ps = ctx['runs'][s]['rows'][-1]['params'] if ctx['runs'][s]['rows'] else None
                pu = ctx['runs'][u]['rows'][-1]['params'] if ctx['runs'][u]['rows'] else None
                if ps and pu:
                    saved = 100 * (1 - ps / pu)
            state = []
            if s not in A:
                state.append(f'{s} {STATUS_ZH.get(pending["arms"].get(s, {}).get("status", "not_started"), "待完成")}')
            if u not in A:
                state.append(f'{u} {STATUS_ZH.get(pending["arms"].get(u, {}).get("status", "not_started"), "待完成")}')
            rows.append([str(d), f'{s} / {u}', '—', '—',
                         f'{saved:.1f}%' if saved is not None else '—', '；'.join(state)])
    tables.append(dict(
        key='shared_vs_independent', title='相同深度下共享权重的影响',
        columns=['深度', '共享 / 独立', '末轮差值', '最佳差值', '共享节省参数', '状态'],
        rows=rows, align=['r', 'l', 'r', 'r', 'r', 'l'],
    ))

    # 3. training cost
    rows = []
    for arm in completed:
        a = A[arm]
        rows.append([
            arm, str(a['depth']), a['device'] or '—',
            '开' if a['rep']['meta']['spec'].get('checkpointing') else '关',
            f"{a['params']:,}", f"{a['train_hours']:.3f}",
            f"{a['train_hours'] / r0['train_hours']:.2f}×", f"{a['peak_GiB']:.3f}",
            f"{a['last_loss']:.6f}", f"{a['mean_seconds_per_epoch']:.1f}",
        ])
    tables.append(dict(
        key='training_cost', title='训练设置与计算成本',
        columns=['模型', '步数', '设备', '激活检查点', '参数量', '训练小时', '相对 R0', '峰值 GiB',
                 '末轮平均损失', '平均秒/轮'],
        rows=rows, align=['l'] + ['r'] * 9,
    ))

    # 4/5. validation curves
    rounds = A[completed[0]]['validation']['rounds']
    for key, title, field in (('validation_mdice', '验证 mDice（%）', 'mdice_pct'),
                              ('validation_present', '验证 Present mDice（%）', 'present_pct')):
        rows = []
        for i, rnd in enumerate(rounds):
            row = [str(rnd)]
            for arm in completed:
                row.append(fmt_pct(A[arm]['validation'][field][i], 3))
            rows.append(row)
        tables.append(dict(key=key, title=title, columns=['轮次'] + completed, rows=rows,
                           align=['r'] + ['r'] * len(completed)))

    # 6. late stability
    rows = []
    for arm in completed:
        a = A[arm]
        rows.append([
            arm, str(a['late']['first_ge70_round']) if a['late']['first_ge70_round'] else '—',
            fmt_pct(a['late']['mean_pct'], 3), fmt_pct(a['late']['sd_pct'], 3),
            fmt_pct(a['late']['best_minus_last_pp'], 3),
            f"{a['loss']['E1']:.5f}", f"{a['loss']['E25']:.5f}",
            f"{a['loss']['E50']:.5f}", f"{a['loss']['E75']:.5f}",
        ])
    tables.append(dict(
        key='late_stability', title='后期稳定性与训练损失',
        columns=['模型', '首次 ≥70%', '后期均值', '后期标准差', '最佳减末轮', '损失 E1', 'E25', 'E50', 'E75'],
        rows=rows, align=['l'] + ['r'] * 8,
    ))

    # organ tables
    def organ_rows(getter, nd=2, bold=True):
        out = []
        for i, zh in enumerate(ORGANS_ZH):
            vals = [getter(A[arm], i) for arm in completed]
            if bold:
                rv = [round(v, nd) for v in vals]
                mx = max(rv)
                cells = [f'**{v:.{nd}f}**' if round(v, nd) == mx else f'{v:.{nd}f}' for v in vals]
            else:
                cells = [f'{v:.{nd}f}' for v in vals]
            out.append([f'{i + 1} {zh}'] + cells)
        return out

    tables.append(dict(key='organ_last', title='第 75 轮 Dice（%）',
                       columns=['器官'] + completed,
                       rows=organ_rows(lambda a, i: a['last']['dice_pct'][i]),
                       align=['l'] + ['r'] * len(completed)))
    tables.append(dict(key='organ_best', title='各模型最佳轮 Dice（%）',
                       columns=['器官'] + completed,
                       rows=organ_rows(lambda a, i: a['best']['dice_pct'][i]),
                       align=['l'] + ['r'] * len(completed)))
    tables.append(dict(key='missed', title='整器官漏检数（末轮 / 最佳轮）',
                       columns=['器官'] + completed,
                       rows=[[f'{i + 1} {zh}'] + [f"{A[arm]['last']['missed_per_organ'][i]} / "
                                                  f"{A[arm]['best']['missed_per_organ'][i]}"
                                                  for arm in completed]
                             for i, zh in enumerate(ORGANS_ZH)],
                       align=['l'] + ['r'] * len(completed)))
    tables.append(dict(key='high_conf_bg', title='高置信背景误判率（%，末轮 / 最佳轮）',
                       columns=['器官'] + completed,
                       rows=[[f'{i + 1} {zh}'] + [f"{A[arm]['last']['high_conf_bg_pct'][i]:.2f} / "
                                                  f"{A[arm]['best']['high_conf_bg_pct'][i]:.2f}"
                                                  for arm in completed]
                             for i, zh in enumerate(ORGANS_ZH)],
                       align=['l'] + ['r'] * len(completed)))

    # 7. inference depth
    rel_zh = {'trained': '训练深度', 'early': '提前退出', 'beyond': '训练外推'}
    rows = []
    for arm in completed:
        for r in A[arm]['inference_depth']:
            rows.append([
                arm, f"T{r['step']}", rel_zh[r['relation']],
                fmt_pct(r['mdice_pct'], 3), fmt_pct(r['present_pct'], 3), str(r['missed']),
                '—' if r['relative_update'] is None else f"{r['relative_update']:.3f}",
                '是' if r['trained'] else '否',
                '—' if r['latency_ms'] is None else f"{r['latency_ms']:.2f}",
                '—' if r['gflops'] is None else f"{r['gflops']:.1f}",
                '—' if r['infer_peak_GiB'] is None else f"{r['infer_peak_GiB']:.3f}",
            ])
    tables.append(dict(
        key='inference_depth', title='推理深度（同一组权重，不同推理步数）',
        columns=['模型', '步数', '相对训练深度', 'mDice', 'Present', '漏检', '相对状态更新', '训练深度',
                 '延迟 ms', 'GFLOPs', '峰值 GiB'],
        rows=rows, align=['l', 'r', 'l', 'r', 'r', 'r', 'r', 'c', 'r', 'r', 'r'],
    ))

    # 7b. the same table for best.pth (latency, GFLOPs and peak memory do not depend on the weights)
    rows = []
    for arm in completed:
        if A[arm]['inference_depth_best'] is None:
            continue
        for r in A[arm]['inference_depth_best']:
            rows.append([
                arm, str(A[arm]['best']['round']), f"T{r['step']}", rel_zh[r['relation']],
                fmt_pct(r['mdice_pct'], 3), fmt_pct(r['present_pct'], 3), str(r['missed']),
                '—' if r['relative_update'] is None else f"{r['relative_update']:.3f}",
                '是' if r['trained'] else '否',
            ])
    tables.append(dict(
        key='inference_depth_best', title='最佳轮推理深度（best.pth，同一组权重，不同推理步数）',
        columns=['模型', '最佳轮', '步数', '相对训练深度', 'mDice', 'Present', '漏检', '相对状态更新', '训练深度'],
        rows=rows, align=['l', 'r', 'r', 'l', 'r', 'r', 'r', 'r', 'c'],
    ))

    # 8. paired contrasts
    rows = []
    for p in pairs:
        l, rr = p['left'], p['right']
        rows.append([
            f'{l} − {rr}', f"T{p['depths'][0]} / T{p['depths'][1]}", fmt_signed(p['delta_pp'], 3),
            fmt_ci(*p['ci95_pp'], 3), f"{p['improved']} / {p['worse']} / {p['unchanged']}",
            '是' if p['excludes_zero'] else '否',
            '✓' if p['matches_saved_pair_file'] else ('—' if p['saved_pair_file'] is None else '不一致'),
        ])
    tables.append(dict(
        key='paired', title='配对对比（差值 = 左 − 右，单位百分点；病例自举 95% CI）',
        columns=['对比', '深度', '差值 pp', '95% CI', '提升 / 下降 / 持平', '区间排除 0', '已存 pair 文件'],
        rows=rows, align=['l', 'c', 'r', 'l', 'c', 'c', 'c'],
    ))

    # 8b. paired contrasts at the best round (best.pth; no saved pair files exist for them)
    rows = []
    for p in pairs_best or []:
        l, rr = p['left'], p['right']
        rows.append([
            f'{l} − {rr}', f"T{p['depths'][0]} / T{p['depths'][1]}", fmt_signed(p['delta_pp'], 3),
            fmt_ci(*p['ci95_pp'], 3), f"{p['improved']} / {p['worse']} / {p['unchanged']}",
            '是' if p['excludes_zero'] else '否',
        ])
    tables.append(dict(
        key='paired_best', title='最佳轮配对对比（best.pth；差值 = 左 − 右，单位百分点；病例自举 95% CI）',
        columns=['对比', '深度', '差值 pp', '95% CI', '提升 / 下降 / 持平', '区间排除 0'],
        rows=rows, align=['l', 'c', 'r', 'l', 'c', 'c'],
    ))

    # 9. data/hashes
    rows = []
    for arm in completed:
        a = A[arm]
        rows.append([
            arm, a['start_beijing'] or '—', a['git_commit'] or '—', f"`{a['relative_dir']}`",
            a['hashes']['config'] or '—', a['hashes']['metrics'] or '—',
            a['hashes']['train_code'] or '—', a['hashes']['network_code'] or '—',
            a['hashes']['eval_code'] or '—',
        ])
    tables.append(dict(
        key='data_hashes', title='数据来源与哈希',
        columns=['模型', '启动时间（北京）', 'SemiGen HEAD', '相对目录', '配置', '指标', '训练代码',
                 '网络代码', '评估代码'],
        rows=rows, align=['l', 'c', 'c', 'l', 'c', 'c', 'c', 'c', 'c'],
    ))

    # 10. pending plan
    rows = []
    for p in pending['plan']:
        rows.append([str(p['order']), p['arm'], p['variant'], str(p['steps']), str(p['eval_steps']),
                     p['status_zh']])
    tables.append(dict(
        key='pending_plan', title='待完成运行与排队计划（plan.txt）',
        columns=['顺序', '模型', '变体', '训练深度', '计划评估步数', '状态'],
        rows=rows, align=['r', 'l', 'l', 'r', 'r', 'l'],
    ))

    # 11. progress of every arm that has started but is not complete
    rows = []
    for arm, info in pending['arms'].items():
        if info['status'] not in ('running', 'awaiting_eval', 'inconsistent'):
            continue
        rows += [
            ['模型', arm],
            ['状态（快照）', info['status_zh']],
            ['快照时间（北京）', pending['snapshot_beijing']],
            ['已完成轮数（metrics 行数）', str(info.get('completed_epochs', '—'))],
            ['当前日志进度', f"epoch {info['log_current_epoch']} iter {info['log_current_iter']}/{info['log_iters_per_epoch']}"
             if 'log_current_epoch' in info else '—'],
            ['每轮平均耗时（秒）', f"{info['mean_seconds_per_epoch']:.1f}" if info.get('mean_seconds_per_epoch') else '—'],
            ['预计剩余训练（小时）', f"{info['estimated_remaining_training_hours']:.2f}"
             if info.get('estimated_remaining_training_hours') is not None else '—'],
            ['预计训练完成（北京，未计 eval）', info.get('estimated_training_completion_beijing', '—')],
            ['最近已完成轮损失', f"{info['last_loss']:.6f}" if info.get('last_loss') is not None else '—'],
            ['参数量', f"{info['params']:,}" if info.get('params') else '—'],
            ['设备', info.get('device') or '—'],
            ['启动时间（北京）', info.get('start_beijing') or '—'],
            ['SemiGen HEAD', info.get('git_commit') or '—'],
            ['配置哈希', info.get('config_sha256_12') or '—'],
            ['指标哈希（快照，仍在增长）', info.get('metrics_sha256_12') or '—'],
            ['网络代码哈希', info.get('network_code_sha256_12') or '—'],
            ['run 目录', f"`{info.get('relative_dir', '—')}`"],
            ['最佳/最新检查点', f"best.pth={'有' if info.get('best_pth') else '尚无'}；"
                              f"latest.pth={'有' if info.get('latest_pth') else '尚无'}"],
            ['计划评估', f"T1–T{info['plan_eval_steps']}（训练深度 T{info['expected_train_depth']}）"],
        ]
    tables.append(dict(
        key='pending_progress', title='运行中模型进度（快照）',
        columns=['项目', '值'], rows=rows, align=['l', 'l'],
    ))

    return tables


# ---------------------------------------------------------------- report / markdown
def build_report(args, snapshot, ctx, arms, completed, pending, final_arms, pairs, paired_cases,
                 tables, validation, anomalies, figures, eval_roots, pairs_best=None,
                 paired_cases_best=None) -> dict:
    # keep the report self-contained but drop the large raw training logs / full per-step case dumps
    report_arms = {arm: {k: v for k, v in a.items()
                         if k not in ('rep', 'rep_best', 'rows', 'val_rows', 'cases_by_step', 'best_cases_by_step',
                                      'best_student_raw')}
                   for arm, a in arms.items()}
    return {
        'schema_version': 1,
        'generated_at_beijing': iso_beijing(snapshot),
        'command': ' '.join([str(Path(sys.argv[0]))] + sys.argv[1:]),
        'script': str(Path(__file__).resolve()),
        'scope': {
            'dataset': 'FLARE10', 'seed': 2026,
            'protocol': EXPECTED_PROTOCOL,
            'comparison': 'single seed; case-bootstrap 95% CIs from analyze_loop_dynamics.summarize_pairs '
                          '(5,000 resamples, seed 2026) cover case sampling only, not seed variability',
            'bootstrap_reps': args.bootstrap_reps,
            'organ_order_en': ORGANS_EN, 'organ_order_zh': ORGANS_ZH,
            'best_selection': 'best epoch = highest student.mdice over the 15 in-training validations; '
                              'last = epoch 74 (round 75), latest.pth; eval JSONs score latest.pth; '
                              '*_best.json eval JSONs score best.pth (rep_best, pairs_best, *_best figures)',
        },
        'inputs': {
            'runs_root': str(args.runs_root),
            'eval_roots': [str(p) for p in eval_roots],
            'pending_root': str(ctx['pending_root']),
            'plan_path': str(ctx['plan_path']),
            'semigen_root': str(args.semigen_root),
            'out': str(args.out),
            'figures_dir': str(args.figures_dir),
        },
        'completed_arms': completed,
        'pending_arms': list(pending['arms']),
        'arm_order': final_arms,
        'organs': {'en': ORGANS_EN, 'zh': ORGANS_ZH},
        'arms': report_arms,
        'pairs': pairs,
        'paired_cases': paired_cases,
        'pairs_best': pairs_best,
        'paired_cases_best': paired_cases_best,
        'arms_with_best_eval': [arm for arm in completed if arms[arm]['rep_best'] is not None],
        'pending': pending,
        'provenance': build_provenance(args, arms, completed, pending),
        'validation': validation,
        'tables': {t['key']: {'title': t['title'], 'columns': t['columns'], 'rows': t['rows']}
                   for t in tables},
        'anomalies': anomalies,
        'figures': figures,
        'outputs': {
            'report_json': str(Path(args.out) / 'report.json'),
            'tables_md': str(Path(args.out) / 'tables.md'),
            'figures_dir': str(args.figures_dir),
        },
    }


def build_provenance(args, arms, completed, pending) -> dict:
    sg = args.semigen_root
    info = {'semigen_root': str(sg), 'working_tree': {}, 'notes': []}
    for rel in ('scripts/eval_recurrent_unet_steps.py', 'utils/loop_cuda_eval.py',
                'scripts/analyze_loop_dynamics.py'):
        p = sg / rel
        if p.exists():
            short, full = sha256_file(p)
            st = p.stat()
            info['working_tree'][rel] = {
                'sha256_12': short, 'sha256': full, 'bytes': st.st_size,
                'mtime_beijing': datetime.fromtimestamp(st.st_mtime, TZ).strftime('%Y-%m-%d %H:%M:%S'),
            }
    wt = info['working_tree']
    ev_hash = wt.get('scripts/eval_recurrent_unet_steps.py', {}).get('sha256_12', '—')
    helper_hash = wt.get('utils/loop_cuda_eval.py', {}).get('sha256_12', '—')
    cuda_arms = [a for a in completed if a in CUDA_EVAL_ARMS]
    reference = [a for a in completed if a not in CUDA_EVAL_ARMS]
    info['notes'].append(
        f"{', '.join(cuda_arms) or 'no arm'} eval JSONs were produced with the uncommitted SemiGen CUDA eval "
        f"path (modified scripts/eval_recurrent_unet_steps.py {ev_hash} + untracked utils/loop_cuda_eval.py "
        f"{helper_hash}); {', '.join(reference) or 'no arm'} used the reference implementation from the committed "
        'snapshot. Trained-depth eval values equal metrics.jsonl exactly for every completed arm. '
        'The eval-code hash column is the training snapshot code/loop_inference.py (7200c6954e2f), '
        'identical for every arm.')
    info['notes'].append('Run stamps (SemiGen HEAD): '
                         + '; '.join(f"{', '.join(group)} -> {commit}" for commit, group in
                                     stamp_groups(arms, pending)) + '.')
    info['best_evals'] = {}
    for arm in completed:
        desc = arms[arm]['best_eval']
        if desc is not None:
            info['best_evals'][arm] = {k: desc[k] for k in ('source', 'path', 'sha256_12', 'sha256', 'bytes',
                                                            'mtime_beijing', 'eval_max_steps', 'epoch')}
    if info['best_evals']:
        info['notes'].append(
            'Best-round eval JSONs (*_eval_T*_best.json) were produced on 2026-12-17 with the same uncommitted '
            'CUDA eval path on GPU 7 (process capped at 40% of the card) while R6U was training; '
            'arms whose best round is the final round reuse the final evaluation after a tensor-wise '
            'weight comparison of best.pth and latest.pth.')
    return info


def render_tables_md(report, tables, completed, pending, validation, anomalies, ctx, args,
                     snapshot, pairs, paired_cases, pairs_best=None) -> str:
    A = report['arms']
    r0 = A['R0']
    T = {t['key']: t for t in tables}
    parts: list[str] = []
    parts.append(f'# LoopUNet FLARE10 结果表（{len(completed)} 个完成模型）\n')
    parts.append(f"生成时间：{snapshot.strftime('%Y-%m-%d %H:%M:%S')}（北京时间） · "
                 f"由 `scripts/analyze_loop_unet_flare10.py` 生成 · "
                 f"数据快照：`{ctx['pending_root']}`\n")
    parts.append('本文件所有表格均为可粘贴的 Markdown。完成模型：'
                 + '、'.join(completed) + '。未完成/排队：'
                 + ('、'.join(f"{k}（{v['status_zh']}）" for k, v in pending['arms'].items()) or '无')
                 + '。未完成运行不进入第 1–6 节的任何表或图；其进度见第 8 节。\n')
    parts.append('**口径**：单种子（seed 2026），20 例验证集；所有配对区间均为病例自举 95% CI'
                 '（5,000 次重采样，seed 2026，`analyze_loop_dynamics.summarize_pairs`），'
                 '只覆盖病例抽样不确定性，不覆盖种子间方差，不能据此判断统计显著性。'
                 'mDice 为 20 例 × 13 个前景器官 Dice 的等权平均（真值与预测均为空的组合记 0）；'
                 'Present 只平均真值存在的病例×器官组合。最佳轮取 15 次训练内验证中 `student.mdice` 最高者；'
                 '末轮为第 75 轮 `latest.pth`。末轮评估 JSON 评估 `latest.pth`，带 `_best` 后缀的评估 JSON '
                 '评估各模型最佳轮的 `best.pth`。\n')

    # key numbers: the 5-block arms, each against the arms it is most often compared with
    by_last = sorted(completed, key=lambda k: A[k]['last']['mdice_pct'], reverse=True)
    by_best = sorted(completed, key=lambda k: A[k]['best']['mdice_pct'], reverse=True)
    for arm, refs in (('R5', ('R0', 'R2', 'R4', 'R5U')), ('R5U', ('R0', 'R2'))):
        if arm not in A:
            continue
        a = A[arm]
        s = (f"- **{arm}**（{arm_depth(arm)}-block {'untied' if arm_is_independent(arm) else 'tied'}）："
             f"末轮 {a['last']['mdice_pct']:.3f}%（{len(completed)} 个模型中第 {by_last.index(arm) + 1}），"
             f"最佳轮 {a['best']['round']} 的 {a['best']['mdice_pct']:.3f}%（第 {by_best.index(arm) + 1}）；"
             f"末轮 Present {a['last']['present_pct']:.3f}%，末轮/最佳轮漏检 {a['last']['missed']}/{a['best']['missed']}；"
             f"参数量 {a['params']:,}，训练 {a['train_hours']:.3f} h（R0 的 {a['train_hours'] / r0['train_hours']:.2f}×），"
             f"峰值显存 {a['peak_GiB']:.3f} GiB，末轮损失 {a['last_loss']:.6f}。")
        for ref in refs:
            p = next((p for p in pairs if p['left'] == arm and p['right'] == ref), None)
            if p:
                s += (f" 相对 {ref}：{fmt_signed(p['delta_pp'])} pp，95% CI {fmt_ci(*p['ci95_pp'])}"
                      f"（{p['improved']} 例提升 / {p['worse']} 例下降）。")
        parts.append(s + '\n')

    # 1
    parts.append('## 1. 总体结果\n')
    parts.append(T['overall']['title'] + '\n')
    parts.append(md_table(T['overall']['columns'], T['overall']['rows'], T['overall']['align']) + '\n')
    parts.append('主比较统一使用第 75 轮 `latest.pth`；最佳轮按 15 次验证的最高 `student.mdice` 选取，对应 `best.pth`。'
                 '轮次从 1 开始，等于日志的 `epoch + 1`。Dice/Present 为百分数；差值以未舍入分数计算，单位为百分点。'
                 '漏检按病例×器官计数。最佳轮分数来自训练日志，本次未重新加载 `best.pth` 推理。\n')
    parts.append('### 1.1 相同深度下共享权重的影响\n')
    parts.append(md_table(T['shared_vs_independent']['columns'], T['shared_vs_independent']['rows'],
                          T['shared_vs_independent']['align']) + '\n')
    # dynamic statement for shared vs independent
    sv = {r[0]: r for r in T['shared_vs_independent']['rows']}
    bits = []
    for d in ('2', '3', '4', '5', '6', '7'):
        if d in sv:
            r = sv[d]
            if r[2] != '—':
                bits.append(f'{d} 步 {r[1]} 末轮 {r[2]}、最佳 {r[3]}、节省参数 {r[4]}')
            else:
                bits.append(f'{d} 步 {r[1]}：{r[5]}，节省参数 {r[4]}')
    higher, waiting = [], []
    for d in range(2, 8):
        s, u = f'R{d}', f'R{d}U'
        if s in A and u in A:
            better = s if A[s]['last']['mdice_pct'] > A[u]['last']['mdice_pct'] else u
            higher.append(f"{d} 步 {better}（{'共享' if better == s else '独立'}）")
        else:
            missing = [a for a in (s, u) if a not in A]
            waiting.append(f"{d} 步（{'、'.join(a + ' ' + _state(pending['arms'].get(a)) for a in missing)}）")
    shared_done = [a for a in ('R2', 'R3', 'R4', 'R5', 'R6', 'R7') if a in A]
    shared_vals = [A[a]['last']['mdice_pct'] for a in shared_done]
    trend = ''
    if len(shared_vals) >= 3:
        monotone = all(x > y for x, y in zip(shared_vals, shared_vals[1:]))
        trend = (f"共享组已完成 {len(shared_done)} 个深度（2–{arm_depth(shared_done[-1])} 步），末轮 mDice 为 "
                 + '、'.join(f'{a} {v:.3f}' for a, v in zip(shared_done, shared_vals))
                 + ('，随深度加深单调下降' if monotone else '')
                 + f"；最浅与最深相差 {shared_vals[0] - shared_vals[-1]:.3f} pp。")
    parts.append('同深度对照（差值 = 共享 − 独立，单位 pp）：' + '；'.join(bits) + '。'
                 '末轮 mDice 较高的一方：' + '、'.join(higher) + '。' + trend
                 + ('待完成：' + '、'.join(waiting) + '。' if waiting else '')
                 + '各组分别训练，无法用这些差值推断固定权重下增加推理步数的效果。\n')

    # 2
    parts.append('## 2. 实验设置与计算成本\n')
    parts.append(md_table(T['training_cost']['columns'], T['training_cost']['rows'], T['training_cost']['align']) + '\n')
    # report['arms'] carries no raw spec: take the flag from the cost table (column 3 is 开 / 关)
    ckpt_on = [r[0] for r in T['training_cost']['rows'] if r[3] == '开']
    ckpt_off = [r[0] for r in T['training_cost']['rows'] if r[3] != '开']
    parts.append('时间为各轮 `train_seconds` 之和，排除验证和保存；显存取各轮 `peak_bytes` 最大值，为训练阶段 PyTorch 峰值分配量。'
                 '设备来自 run stamp。' + f"**{'、'.join(ckpt_on)} 启用激活检查点**，{'、'.join(ckpt_off)} 未启用，"
                 '重计算会影响耗时，因此四步及以上模型的训练小时数不能与前几组线性外推。'
                 + (f"启用检查点的模型峰值显存为 "
                    + '、'.join(f"{a} {A[a]['peak_GiB']:.3f}" for a in ckpt_on)
                    + ' GiB，低于三步的 '
                    + '、'.join(f"{a} {A[a]['peak_GiB']:.3f}" for a in ('R3', 'R3U') if a in A)
                    + ' GiB。' if ckpt_on and 'R3' in A else '')
                 + '训练损失为交叉熵与 Dice Loss 等权平均；所有模型均使用相同 75 轮 × 500 次更新、batch 4、AdamW lr 0.001（poly 0.9）。\n')

    # 3
    parts.append('## 3. 验证曲线与收敛过程\n')
    parts.append('每 5 轮验证全部 20 例（第 5、10、…、75 轮，共 15 次），只读取每个网络最后一步的输出。'
                 '各轴用能覆盖体积的滑窗，边界补齐，重叠区取 softmax 概率均值后选最大类，排除标签 255。'
                 '每个病例、每个前景器官计算 `2TP / (GT + Pred + 1e-7)`。\n')
    parts.append('### 3.1 验证 mDice（%）\n')
    parts.append(md_table(T['validation_mdice']['columns'], T['validation_mdice']['rows'],
                          T['validation_mdice']['align']) + '\n')
    parts.append('### 3.2 验证 Present mDice（%）\n')
    parts.append(md_table(T['validation_present']['columns'], T['validation_present']['rows'],
                          T['validation_present']['align']) + '\n')
    parts.append('### 3.3 后期稳定性与训练损失\n')
    parts.append(md_table(T['late_stability']['columns'], T['late_stability']['rows'],
                          T['late_stability']['align']) + '\n')
    parts.append('最后 5 个验证点覆盖第 55、60、65、70、75 轮；标准差为这 5 个时间点的总体标准差；'
                 '“首次 ≥70%”以实际验证点计；损失取第 1、25、50、75 轮的训练平均损失。\n')

    # 4
    parts.append('## 4. 分器官表现\n')
    parts.append('器官编号取自 SemiGen 的 `utils/classes.py` 中 `flare22`。器官表使用中文名；图为英文标签。'
                 '每列使用同一检查点，未为不同器官分别挑选轮次。粗体为该行最高分。'
                 + (f"未完成、未列入：{'、'.join(arm + ' ' + _state(info) for arm, info in pending['arms'].items())}。\n"
                    if pending['arms'] else '计划内的模型已全部列入。\n'))
    for key in ('organ_last', 'organ_best'):
        parts.append('### ' + T[key]['title'] + '\n')
        parts.append(md_table(T[key]['columns'], T[key]['rows'], T[key]['align']) + '\n')
    parts.append('### 整器官漏检数\n')
    parts.append('真值存在且该类预测体素数为零的病例数；预测位置完全错误但预测非空时不计入。'
                 '单元格顺序为 **末轮 / 最佳轮**，越低越好。\n')
    parts.append(md_table(T['missed']['columns'], T['missed']['rows'], T['missed']['align']) + '\n')
    parts.append('### 高置信背景误判率（%）\n')
    parts.append('将该器官被赋予背景概率 ≥ 0.95 的真值体素数除以该器官全部真值体素数，先跨病例累加体素数再计算比例。'
                 '单元格顺序为 **末轮 / 最佳轮**，越低越好。\n')
    parts.append(md_table(T['high_conf_bg']['columns'], T['high_conf_bg']['rows'], T['high_conf_bg']['align']) + '\n')

    # 5
    parts.append('## 5. 推理深度\n')
    parts.append('### 5.1 末轮（`latest.pth`，第 75 轮）\n')
    parts.append(inference_depth_summary(A, completed) + '\n')
    parts.append(md_table(T['inference_depth']['columns'], T['inference_depth']['rows'],
                          T['inference_depth']['align']) + '\n')
    if T.get('inference_depth_best') and T['inference_depth_best']['rows']:
        parts.append('### 5.2 最佳轮（`best.pth`，各模型自己的最佳轮）\n')
        parts.append(inference_depth_summary(A, completed, 'inference_depth_best') + '\n')
        parts.append(md_table(T['inference_depth_best']['columns'], T['inference_depth_best']['rows'],
                              T['inference_depth_best']['align']) + '\n')

    # 6
    parts.append('## 6. 配对对比（病例自举 95% CI）\n')
    parts.append('差值 = 左 − 右（均在各自训练深度，单位百分点）；95% CI 为病例配对自举（5,000 次重采样，seed 2026，'
                 '`scripts/analyze_loop_dynamics.py::summarize_pairs`）。“提升/下降/持平”为左模型相对右模型在 20 例中'
                 '的病例数；“区间排除 0”仅描述病例抽样不确定性；单种子，不覆盖种子间方差。'
                 '“已存 pair 文件”表示与 SemiGen 评估目录中 `pair_*.txt` 的 `delta_pp` 完全一致（1e-9）。\n')
    key_contrasts = [('R2', 'R0'), ('R5U', 'R0'), ('R5U', 'R2'), ('R5', 'R0'), ('R5', 'R2'), ('R5', 'R4'),
                     ('R5', 'R5U'), ('R5U', 'R2U'), ('R5U', 'R4'), ('R5U', 'R4U'), ('R4', 'R2'), ('R4U', 'R2'),
                     ('R4', 'R2U'), ('R4U', 'R2U'), ('R3', 'R2'), ('R3U', 'R2U'), ('R2U', 'R0'), ('R2', 'R2U'),
                     ('R3', 'R3U'), ('R4', 'R4U')]

    def key_text(rows):
        return '关键对照：' + '；'.join(
            f"{p['left']}−{p['right']} {fmt_signed(p['delta_pp'])} pp {fmt_ci(*p['ci95_pp'])}"
            f"（{p['improved']} 升 / {p['worse']} 降，区间{'排除' if p['excludes_zero'] else '包含'} 0）"
            for p in rows if (p['left'], p['right']) in key_contrasts) + '。\n'

    parts.append('### 6.1 末轮（`latest.pth`，第 75 轮）\n')
    parts.append(md_table(T['paired']['columns'], T['paired']['rows'], T['paired']['align']) + '\n')
    parts.append(key_text(pairs))
    if T.get('paired_best') and T['paired_best']['rows']:
        parts.append('### 6.2 最佳轮（`best.pth`，各模型自己的最佳轮）\n')
        parts.append('对比组合与 6.1 相同，逐病例差值来自 `best.pth` 的专项评估；没有对应的已存 `pair_*.txt`。'
                     '各模型的最佳轮不同，差值同时包含“轮次”和“病例”两方面的变化。\n')
        parts.append(md_table(T['paired_best']['columns'], T['paired_best']['rows'], T['paired_best']['align']) + '\n')
        parts.append(key_text(pairs_best or []))

    # 7
    parts.append('## 7. 数据来源、哈希与复核\n')
    parts.append('服务器 `10.20.49.124`，以下路径相对于 `/data/lhy_data/SemiGen/checkpoints/LoopUNet/FLARE10/`。'
                 '启动时间来自各组 `run_stamp_logs/LoopUNet/*.log`（北京时间）。'
                 + '；'.join(f"{'、'.join(group)} 的 run stamp 记录 SemiGen HEAD `{commit}`"
                            for commit, group in stamp_groups(A, pending)) + '。\n')
    parts.append(md_table(T['data_hashes']['columns'], T['data_hashes']['rows'], T['data_hashes']['align']) + '\n')
    parts.append(f'- labeled 划分 SHA-256：`{EXPECTED_LABELED_SHA}`。\n'
                 f'- val 划分 SHA-256：`{EXPECTED_VAL_SHA}`。\n')
    parts.append('### 复核结果\n')
    total = validation['n_checks']
    per_arm = len(completed)
    n_epochs = 75 * per_arm
    n_vals = 15 * per_arm
    parts.append(f'共 **{total}** 项检查，**全部通过**（{per_arm} 个完成模型 + 全局一致性）。核对范围包括：'
                 f'{n_epochs} 条连续训练记录（每模型 75 轮、每轮 500 次更新、epoch 0–74）、'
                 f'{n_vals} 次完整验证（每模型 15 次，第 5–75 轮每 5 轮一次）、'
                 f'每次 13 项 Dice 均值与日志 mDice 的一致性、Present/missed/high_conf_bg 与逐病例重算的一致性、'
                 f'eval 训练深度 mDice 与 metrics 末轮 `student.mdice` 完全一致（偏差 <1e-9）、'
                 f'最佳轮评估的训练深度 mDice、13 个器官 Dice、漏检、Present 与高置信背景率与日志最佳轮完全一致、'
                 f'最佳轮就是末轮的模型 `best.pth` 与 `latest.pth` 权重逐张量相同、'
                 f'前景体素数跨模型/跨步一致、划分 SHA 一致、'
                 f'{2 * per_arm} 份检查点（每模型 `best.pth` + `latest.pth`）存在且非空、'
                 f'配置/指标/代码哈希与记录快照一致。\n')
    wt = report['provenance']['working_tree']
    ev_hash = wt.get('scripts/eval_recurrent_unet_steps.py', {}).get('sha256_12', '—')
    helper_hash = wt.get('utils/loop_cuda_eval.py', {}).get('sha256_12', '—')
    cuda_arms = [a for a in completed if a in CUDA_EVAL_ARMS]
    parts.append('哈希列为 SHA-256 前 12 位；训练代码、网络代码、评估代码取各 run 的 `code/` 快照。'
                 '训练代码全部为 `0e27ac50f222`；网络代码深度 ≤3 为 `202ca682652d`、深度 ≥4 为 `c5bfc5a4bb8b`；'
                 '评估代码快照全部为 `7200c6954e2f`。'
                 + (f"**注意**：{'、'.join(cuda_arms)} 的评估 JSON 由 SemiGen 工作区中未提交的 CUDA 评估辅助代码产出"
                    f"（修改版 `scripts/eval_recurrent_unet_steps.py`，SHA-256 前 12 位 `{ev_hash}`；"
                    f"未跟踪的 `utils/loop_cuda_eval.py`，`{helper_hash}`）；其余模型使用已提交快照中的参考实现。"
                    if cuda_arms else '')
                 + '评估代码列仍使用训练快照 `code/loop_inference.py`；各模型训练深度 mDice 与 metrics 末轮完全一致。'
                   '末轮数字未重新加载权重推理。\n')
    best_info = report['provenance'].get('best_evals', {})
    best_arms = [a for a in completed if a in best_info]
    if best_arms:
        parts.append('### 最佳轮评估文件\n')
        parts.append('2026-12-17 用同一个 `scripts/eval_recurrent_unet_steps.py`（同一未提交 CUDA 路径）在 GPU 7 上'
                     '对 `best.pth` 重新推理，单进程显存上限 9.6 GiB，评估步数与末轮表相同，未重测时延；'
                     '文件在 `/home/hongyu/SemiGen/results/loop_unet_flare10_best/`。'
                     '最佳轮就是末轮的模型（`best.pth` 与 `latest.pth` 权重逐张量相同）直接沿用末轮评估。\n')
        rows = []
        for arm in best_arms:
            info = best_info[arm]
            rows.append([arm, str(A[arm]['best']['round']),
                         '专项 `best.pth` 评估' if info['path'] else '沿用末轮评估（权重相同）',
                         f"`{Path(info['path']).name}`" if info['path'] else '—',
                         info['sha256_12'] or '—', info['mtime_beijing'] or '—'])
        parts.append(md_table(['模型', '最佳轮', '来源', '文件', 'SHA-256 前 12 位', '写入时间（北京）'], rows,
                              ['l', 'r', 'l', 'l', 'c', 'c']) + '\n')

    # 8
    parts.append('## 8. 待完成运行与计划\n')
    active = active_pending(pending)
    parts.append(f"快照时间：**{pending['snapshot_beijing']}**（北京时间）。"
                 + (f"{'、'.join(arm + ' ' + _state(info) for arm, info in active)}，进度随时间变化；" if active else '')
                 + '下表记录该快照时刻。未完成模型不进入第 1–6 节的任何表或图。\n')
    if T.get('pending_progress') and T['pending_progress']['rows']:
        parts.append('### 8.1 运行中模型进度\n')
        parts.append(md_table(T['pending_progress']['columns'], T['pending_progress']['rows'],
                              T['pending_progress']['align']) + '\n')
    parts.append('### 8.2 排队计划（`plan.txt`）\n')
    parts.append(md_table(T['pending_plan']['columns'], T['pending_plan']['rows'],
                          T['pending_plan']['align']) + '\n')

    # 9
    parts.append('## 9. 异常与说明\n')
    for note in anomalies:
        parts.append(f'- {note}')
    parts.append('')
    parts.append('## 10. 复现命令\n')
    parts.append('```bash\n'
                 'cd /home/hongyu/OpenSSSS4MI\n'
                 '/home/hongyu/miniconda3/envs/ecai/bin/python scripts/analyze_loop_unet_flare10.py \\\n'
                 '  --runs-root /data/lhy_data/SemiGen/checkpoints/LoopUNet/FLARE10 \\\n'
                 '  --eval-root /home/hongyu/SemiGen/results/loop_unet_flare10_2blk \\\n'
                 '             /home/hongyu/SemiGen/results/loop_unet_flare10_3blk \\\n'
                 '             /home/hongyu/SemiGen/results/loop_unet_flare10_4to7 \\\n'
                 '  --out results/loop_unet_flare10_analysis \\\n'
                 '  --figures-dir docs/figures/loop_unet_flare10\n'
                 '```\n')
    parts.append(f"本次生成使用的命令：`{report['command']}`。\n")
    return '\n'.join(parts)


def _organ_delta_note(A, left, right) -> str:
    """How many organs `left` improves over `right` at the final epoch, with the three largest moves each way."""
    d = np.array(A[left]['last']['dice_pct']) - np.array(A[right]['last']['dice_pct'])
    order = np.argsort(d)
    return (f"{left} 相对 {right} 在 {int((d > 0).sum())}/{N_ORGANS} 个器官上提高；增幅前三："
            + '、'.join(f'{ORGANS_ZH[i]} {fmt_signed(d[i], 2)}' for i in order[::-1][:3])
            + '；降幅前三：' + '、'.join(f'{ORGANS_ZH[i]} {fmt_signed(d[i], 2)}' for i in order[:3]) + '。')


def build_anomalies(arms, completed, pending, pairs, paired_cases, validation, ctx, snapshot,
                   pairs_best=None) -> list[str]:
    A = arms
    notes: list[str] = []
    notes.append('所有比较均为同一划分（labeled 10 例、val 20 例）下的单次运行（seed 2026）；'
                 '病例自举 95% 区间只覆盖病例抽样，不覆盖种子间方差，不能据此判断统计显著性。')
    active = active_pending(pending)
    if active:
        notes.append(f"快照时间 {pending['snapshot_beijing']}，以下模型尚未完成："
                     + '；'.join(f"{arm} {_state(info)}"
                                + (f"，日志当前 epoch {info['log_current_epoch']} iter {info['log_current_iter']}/"
                                   f"{info['log_iters_per_epoch']}" if 'log_current_epoch' in info else '')
                                for arm, info in active)
                     + "。它们未进入第 1–6 节的任何表或图（仅在第 8 节列出进度），涉及它们的配对对比待完成后由同一脚本生成。")
    gaps = _incomplete_pairs(A, pending)
    if gaps:
        notes.append('尚未配齐的同深度对比：' + '；'.join(gaps) + '。')
    waiting = [arm for arm, info in pending['arms'].items()
               if info['status'] in ('queued', 'not_started', 'starting')]
    if waiting:
        notes.append('plan.txt 中排队、尚未开始：' + '、'.join(waiting) + '。')
    cuda_arms = [a for a in completed if a in CUDA_EVAL_ARMS]
    if cuda_arms:
        notes.append(f"{'、'.join(cuda_arms)} 的评估 JSON 由 SemiGen 工作区中未提交的 CUDA 评估辅助代码产出"
                     '（修改版 `scripts/eval_recurrent_unet_steps.py` 与未跟踪的 `utils/loop_cuda_eval.py`，'
                     '哈希见第 7 节与 `report.json` 的 `provenance.working_tree`）；其余模型使用已提交快照中的参考实现。'
                     '评估代码列仍使用训练快照 `code/loop_inference.py`（7200c6954e2f）。'
                     '所有完成模型训练深度 mDice 与 metrics 末轮 `student.mdice` 完全一致。')
    ckpt_on = [a for a in completed if A[a]['rep']['meta']['spec'].get('checkpointing')]
    ckpt_off = [a for a in completed if not A[a]['rep']['meta']['spec'].get('checkpointing')]
    if ckpt_on:
        three = {a: A[a]['peak_GiB'] for a in ('R3', 'R3U') if a in A}
        lower = ('，明显低于 ' + '、'.join(f'{a} {v:.3f}' for a, v in three.items())
                 if three and all(A[a]['peak_GiB'] < min(three.values()) for a in ckpt_on) else '')
        notes.append(f"{'、'.join(ckpt_on)} 启用激活检查点；{'、'.join(ckpt_off)} 未启用。"
                     '因此训练小时数受重计算影响，不能与前几组线性外推；启用检查点的模型峰值显存为 '
                     + '、'.join(f'{a} {A[a]["peak_GiB"]:.3f}' for a in ckpt_on) + ' GiB' + lower + ' GiB。')
    notes.append('最佳轮的总体、Present、漏检与分器官表来自训练日志的 15 次验证；末轮的图、配对与推理深度表只评估 '
                 '`latest.pth`（第 75 轮，训练深度）；最佳轮的推理深度与逐病例配对来自 `best.pth` 的专项评估。'
                 '`best.pth`/`latest.pth` 均存在且非空。')
    notes.append('推理深度：' + inference_depth_summary(A, completed))
    key_pairs = [('R2', 'R0'), ('R5U', 'R0'), ('R5U', 'R2'), ('R5', 'R0'), ('R5', 'R2'), ('R5', 'R4'),
                 ('R5', 'R5U'), ('R5U', 'R2U'), ('R5U', 'R4'), ('R5U', 'R4U'), ('R5', 'R2U'), ('R5', 'R4U'),
                 ('R4', 'R2'), ('R4U', 'R2'), ('R4', 'R2U'), ('R4U', 'R2U'), ('R3', 'R2'), ('R3U', 'R2U')]
    pieces = []
    for left, right in key_pairs:
        p = next((x for x in pairs if x['left'] == left and x['right'] == right), None)
        if p:
            pieces.append(f"{left}−{right} {fmt_signed(p['delta_pp'])} pp {fmt_ci(*p['ci95_pp'])}"
                          f"（{p['improved']} 升 / {p['worse']} 降，区间{'排除' if p['excludes_zero'] else '包含'} 0）")
    notes.append('关键配对对比：' + '；'.join(pieces) + '。')
    for arm, refs in (('R5U', ('R0', 'R2')), ('R5', ('R5U', 'R0'))):
        if arm not in A or any(r not in A for r in refs):
            continue
        a = A[arm]
        notes.append(' '.join(_organ_delta_note(A, arm, ref) for ref in refs))
        others = sorted({A[k]['best']['round'] for k in completed if k != arm})
        earliest = (f"，早于其他模型的最佳轮（第 {'/'.join(map(str, others))} 轮）"
                    if others and a['best']['round'] < min(others) else '')
        notes.append(f"{arm} 最佳轮为第 {a['best']['round']} 轮（{a['best']['mdice_pct']:.3f}%）{earliest}；"
                     f"最佳减末轮 {a['late']['best_minus_last_pp']:.3f} pp；"
                     f"最后 5 个验证点均值 {a['late']['mean_pct']:.3f}%、标准差 {a['late']['sd_pct']:.3f}%；"
                     f"首次 ≥70% 在第 {a['late']['first_ge70_round']} 轮；"
                     f"末轮/最佳轮漏检为 {a['last']['missed']}/{a['best']['missed']}。")
    bg_arms = [a for a in ('R5U', 'R5', 'R0', 'R2', 'R4U') if a in A]
    if bg_arms:
        notes.append('高置信背景误判率均值（13 个器官的末轮均值）：'
                     + '，'.join(f"{a} {float(np.mean(A[a]['last']['high_conf_bg_pct'])):.2f}%" for a in bg_arms)
                     + '。该指标跨病例累加体素数后计算，低值表示更少的真值器官体素被高置信判为背景。')
    best_done = [a for a in completed if A[a]['best_eval'] is not None]
    if len(best_done) < len(completed):
        notes.append('没有最佳轮评估、未进入最佳轮图表的模型：'
                     + '、'.join(a for a in completed if a not in best_done) + '。')
    if best_done:
        dedicated = [a for a in best_done if A[a]['best_eval']['source'] == 'best.pth evaluation']
        reused = [a for a in best_done if a not in dedicated]
        notes.append(f"最佳轮评估：{'、'.join(dedicated)} 的 `best.pth` 已于 2026-12-17 用同一评估脚本重新推理"
                     "（SemiGen 工作区未提交的 CUDA 路径，GPU 7，单进程显存上限 9.6 GiB），"
                     f"文件在 `results/loop_unet_flare10_best/`；{'、'.join(reused)} 的最佳轮就是末轮，"
                     "`best.pth` 与 `latest.pth` 权重逐张量相同，直接沿用末轮评估。"
                     "每份最佳轮评估在训练深度上的 mDice、13 个器官 Dice、漏检、Present 与高置信背景率"
                     "都与训练日志最佳轮的记录完全一致（偏差 <1e-9）。")
    if pairs_best:
        pieces = []
        for left, right in (('R2', 'R0'), ('R5U', 'R0'), ('R5U', 'R2'), ('R5', 'R0'), ('R5', 'R2'), ('R5', 'R4'),
                            ('R5', 'R5U'), ('R4', 'R4U'), ('R3', 'R3U'), ('R2', 'R2U')):
            q = next((x for x in pairs_best if x['left'] == left and x['right'] == right), None)
            if q:
                pieces.append(f"{left}−{right} {fmt_signed(q['delta_pp'])} pp {fmt_ci(*q['ci95_pp'])}"
                              f"（{q['improved']} 升 / {q['worse']} 降，区间{'排除' if q['excludes_zero'] else '包含'} 0）")
        notes.append('最佳轮（`best.pth`）的关键配对对比：' + '；'.join(pieces) + '。'
                     '最佳轮的逐病例结果来自新的 `best.pth` 评估，没有对应的已存 `pair_*.txt`。')
    best_depth = [a for a in completed if A[a]['inference_depth_best'] is not None]
    if best_depth:
        notes.append('最佳轮推理深度：' + inference_depth_summary(A, completed, 'inference_depth_best'))
    notes.append(f"复核检查共 {validation['n_checks']} 项，全部通过（{len(completed)} 个完成模型）。"
                 f"注意：`best.pth` 的推理深度与逐病例结果来自 2026-12-17 的专项评估，"
                 f"其余对比仍只针对 `latest.pth`；未计算 HD95、独立测试集或多种子方差。")
    return notes


# ---------------------------------------------------------------- figures
def _apply_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11.5, 'axes.titlesize': 13.5,
        'axes.labelsize': 12.0, 'xtick.labelsize': 11.0, 'ytick.labelsize': 11.0,
        'legend.fontsize': 10.5, 'figure.titlesize': 15.5, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': SPINE, 'axes.linewidth': 0.8,
    })


def _panel_title(ax, text: str) -> None:
    ax.set_title(text, fontsize=13.5, fontweight='bold', color='#111111', loc='left', pad=8)


def _style_axes(ax, grid_axis: str = 'y') -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.95)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=11.0, length=3, width=0.8)


def _fig_footer(fig, text: str, bottom: float = 0.032, y: float = 0.010, size: float = 9.6) -> None:
    try:
        fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom - 0.002))
    except Exception:  # noqa: BLE001
        pass
    fig.text(0.008, y, text, fontsize=size, color=MUTED, ha='left', va='bottom')


def _scope_note(pending: dict, snapshot: datetime) -> str:
    base = 'One seed (2026); case-bootstrap 95% CIs cover case sampling only, not seed variability.'
    flag, note = _pending_note(pending, snapshot)
    return base + (' Not included: ' + note + '.' if flag else ' Every arm of the plan is complete and included.')


def fig_validation(arms, completed, pending, snapshot, path: Path) -> None:
    shared = ['R0'] + [a for a in completed if a != 'R0' and not arm_is_independent(a)]
    indep = ['R0'] + [a for a in completed if arm_is_independent(a)]
    fig, axes = plt.subplots(2, 2, figsize=(16.3, 10.2), dpi=SAVE_DPI, layout='constrained')
    panels = [(axes[0, 0], shared, 'Shared weights  /  full run', False),
              (axes[0, 1], indep, 'Independent weights  /  full run', False),
              (axes[1, 0], shared, 'Shared weights  /  epochs 45-75', True),
              (axes[1, 1], indep, 'Independent weights  /  epochs 45-75', True)]
    for ax, arm_list, title, zoom in panels:
        low, high = 1e9, -1e9
        for arm in arm_list:
            a = arms[arm]
            xs = list(a['validation']['rounds'])
            ys = list(a['validation']['mdice_pct'])
            if zoom:
                keep = [i for i, r in enumerate(xs) if r >= 45]
                xs = [xs[i] for i in keep]
                ys = [ys[i] for i in keep]
            low, high = min(low, min(ys)), max(high, max(ys))
            ax.plot(xs, ys, color=COLORS[arm], lw=2.1, marker='o', ms=5.2,
                    ls=(0, (5, 2)) if arm_is_independent(arm) else '-',
                    label=arm, zorder=2 if arm == 'R0' else 3)
        if zoom:
            ax.set_xlim(44, 76.5)
            ax.set_xticks([45, 50, 55, 60, 65, 70, 75])
            span = max(high - low, 0.4)
            ax.set_ylim(low - 0.28 * span, high + 0.24 * span)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        else:
            ax.set_xlim(2, 77)
            ax.set_xticks(list(range(10, 71, 10)))
            ax.set_ylim(-2, 82)
            ax.set_yticks(list(range(0, 81, 10)))
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation mDice (%)')
        _style_axes(ax, 'y')
        _panel_title(ax, title)
        leg = ax.legend(loc='lower right', ncol=3, framealpha=0.95, fontsize=9.8,
                        handlelength=2.2, columnspacing=1.2, labelspacing=0.35)
        leg.get_frame().set_edgecolor('#dfe5ea')
    flag, note = _pending_note(pending)
    if flag:
        axes[0, 0].text(0.985, 0.965, 'Not included: ' + note, transform=axes[0, 0].transAxes,
                        ha='right', va='top', fontsize=9.2, color=MUTED, style='italic')
    _fig_footer(fig, _scope_note(pending, snapshot))
    fig.savefig(path)
    plt.close(fig)


def _cost_vs_score(ax, arms, completed, pending, which: str = 'last') -> None:
    """Training hours against the final ('last') or the best-round ('best') validation mDice."""
    offsets = {
        'R0': (9, 3, 'left', 'center'), 'R2': (0, 12, 'center', 'bottom'),
        'R2U': (0, -15, 'center', 'top'), 'R3': (0, -15, 'center', 'top'),
        'R3U': (0, 11, 'center', 'bottom'), 'R4': (8, 0, 'left', 'center'),
        'R4U': (-4, 11, 'center', 'bottom'), 'R5': (8, 2, 'left', 'center'),
        'R5U': (8, 2, 'left', 'center'), 'R6': (8, 2, 'left', 'center'),
        'R6U': (8, 2, 'left', 'center'), 'R7': (8, 2, 'left', 'center'),
        'R7U': (8, 2, 'left', 'center'),
    }
    shown = [arms[arm] for arm in completed]
    for arm in completed:
        a = arms[arm]
        independent = arm_is_independent(arm)
        ax.scatter(a['train_hours'], a[which]['mdice_pct'], s=165, color=COLORS[arm],
                   marker='s' if independent else 'o', edgecolor='white', linewidth=1.1, zorder=4)
        dx, dy, ha, va = offsets.get(arm, (8, 3, 'left', 'center'))
        ax.annotate(arm, (a['train_hours'], a[which]['mdice_pct']), xytext=(dx, dy),
                    textcoords='offset points', ha=ha, va=va, fontsize=11.0,
                    color=COLORS[arm], fontweight='bold')
    max_h = max(a['train_hours'] for a in shown)
    ax.set_xlim(0.8, max(9.9, max_h + 0.95))
    # keep the lowest score inside the axis (R5 ends below the default 72.3)
    y_min = min(72.3, np.floor((min(a[which]['mdice_pct'] for a in shown) - 0.45) * 2) / 2)
    ax.set_ylim(y_min, 77.0)
    ax.set_yticks([float(v) for v in np.arange(np.ceil(y_min), 77.0 + 1e-9, 1.0)])
    ax.set_xlabel('Training hours')
    ax.set_ylabel('Final mDice (%)' if which == 'last' else 'Best-round mDice (%)')
    _style_axes(ax, 'both')
    _panel_title(ax, 'Training cost vs. final score' if which == 'last' else 'Training cost vs. best-round score')
    flag, note = _pending_note(pending)
    if flag:
        ax.text(0.02, 0.04, 'Not included: ' + note, transform=ax.transAxes,
                ha='left', va='bottom', fontsize=9.2, color=MUTED, style='italic',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))


def fig_training(arms, completed, pending, snapshot, path: Path) -> None:
    shared = ['R0'] + [a for a in completed if a != 'R0' and not arm_is_independent(a)]
    indep = ['R0'] + [a for a in completed if arm_is_independent(a)]
    fig, axes = plt.subplots(2, 2, figsize=(16.3, 10.2), dpi=SAVE_DPI, layout='constrained')

    for ax, arm_list, title in ((axes[0, 0], shared, 'Shared weights  /  full run'),
                                (axes[0, 1], indep, 'Independent weights  /  full run')):
        for arm in arm_list:
            rows = arms[arm]['rows']
            ax.plot([r['epoch'] for r in rows], [r['loss_l'] for r in rows], color=COLORS[arm], lw=2.0,
                    ls=(0, (5, 2)) if arm_is_independent(arm) else '-', label=arm,
                    zorder=2 if arm == 'R0' else 3)
        ax.set_xlim(-1, 75)
        ax.set_xticks(list(range(0, 71, 10)))
        ax.set_ylim(0.02, 0.96)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Supervised loss')
        _style_axes(ax, 'y')
        _panel_title(ax, title)
        leg = ax.legend(loc='upper right', ncol=3, framealpha=0.95, fontsize=9.8,
                        handlelength=2.2, columnspacing=1.2, labelspacing=0.35)
        leg.get_frame().set_edgecolor('#dfe5ea')

    # (c) shared minus independent at the same depth
    ax = axes[1, 0]
    for d in range(2, 8):
        s, u = f'R{d}', f'R{d}U'
        if s in arms and u in arms:
            xs = list(arms[s]['validation']['rounds'])
            ys = [a - b for a, b in zip(arms[s]['validation']['mdice_pct'], arms[u]['validation']['mdice_pct'])]
            ax.plot(xs, ys, color=COLORS[s], lw=2.0, marker='o', ms=4.6, label=f'{d} steps')
    ax.axhline(0, color=INK, lw=1.0)
    ax.set_xlim(4, 76)
    ax.set_xticks(list(range(10, 71, 10)))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('mDice difference (pp)')
    _style_axes(ax, 'y')
    _panel_title(ax, 'Shared minus independent')
    leg = ax.legend(loc='upper right', ncol=4, framealpha=0.95, fontsize=9.8,
                    handlelength=1.8, columnspacing=1.0, labelspacing=0.3)
    leg.get_frame().set_edgecolor('#dfe5ea')
    gaps = _incomplete_pairs(arms, pending, zh=False)
    if gaps:
        ax.text(0.98, 0.05, 'Incomplete pairs: ' + '; '.join(gaps), transform=ax.transAxes,
                ha='right', va='bottom', fontsize=9.4, color=MUTED,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))

    # (d) accuracy against training cost
    _cost_vs_score(axes[1, 1], arms, completed, pending, which='last')
    _fig_footer(fig, _scope_note(pending, snapshot))
    fig.savefig(path)
    plt.close(fig)


def fig_training_cost_best(arms, completed, pending, snapshot, path: Path) -> None:
    """The best-round counterpart of training.png panel (d)."""
    fig, ax = plt.subplots(1, 1, figsize=(8.15, 5.6), dpi=SAVE_DPI, layout='constrained')
    _cost_vs_score(ax, arms, completed, pending, which='best')
    rounds = ', '.join(f'{arm} {arms[arm]["best"]["round"]}' for arm in completed)
    flag, note = _pending_note(pending)
    foot = (f'Best validation round of each model (best.pth): {rounds}.\n'
            + (f'Not included: {note}.\n' if flag else '')
            + 'One seed (2026); training hours are the same as in training.png.')
    _fig_footer(fig, foot, bottom=0.16 if flag else 0.105, y=0.012, size=9.2)  # three footer lines / two
    fig.savefig(path)
    plt.close(fig)


def fig_organs(arms, completed, pending, snapshot, path: Path, which: str = 'last') -> None:
    """Organ Dice of the final epoch ('last') or of each model's best validation round ('best')."""
    r0 = arms['R0']
    change_arms = [a for a in completed if a != 'R0']
    fig = plt.figure(figsize=(17.7, 9.08), dpi=SAVE_DPI, layout='constrained')
    gs = fig.add_gridspec(1, 2, width_ratios=[len(completed), max(len(change_arms), 1)], wspace=0.045)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    labels = completed if which == 'last' else [f'{a}\n(round {arms[a]["best"]["round"]})' for a in completed]

    mat = np.array([[arms[arm][which]['dice_pct'][i] for arm in completed] for i in range(N_ORGANS)])
    ax1.imshow(mat, cmap='Blues', vmin=35, vmax=100, aspect='auto', interpolation='nearest')
    for r in range(N_ORGANS):
        for c in range(len(completed)):
            ax1.text(c, r, f'{mat[r, c]:.2f}', ha='center', va='center', fontsize=12.0, color='white')
    ax1.set_yticks(range(N_ORGANS), ORGANS_EN, fontsize=11.5)
    ax1.set_xticks(range(len(completed)), labels, fontsize=11.5)
    ax1.xaxis.tick_top()
    ax1.tick_params(axis='x', length=3, width=0.8, colors=INK, top=True, bottom=False)
    ax1.tick_params(axis='y', length=3, width=0.8, colors=INK)
    for s_ in ax1.spines.values():
        s_.set_visible(False)
    _panel_title(ax1, 'Final Dice (%)' if which == 'last' else 'Best-round Dice (%)')

    chg = np.array([[arms[arm][which]['dice_pct'][i] - r0[which]['dice_pct'][i] for arm in change_arms]
                    for i in range(N_ORGANS)])
    vmax = float(max(abs(chg).max(), 0.1))
    cmap = plt.get_cmap('RdBu')
    ax2.imshow(chg, cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
    for r in range(N_ORGANS):
        for c in range(len(change_arms)):
            v = float(chg[r, c])
            ax2.text(c, r, fmt_signed(v, 2), ha='center', va='center', fontsize=12.0,
                     color='white' if abs(v) >= 0.6 * vmax else INK)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(change_arms)), change_arms, fontsize=11.5)
    ax2.xaxis.tick_top()
    ax2.tick_params(axis='x', length=3, width=0.8, colors=INK, top=True, bottom=False)
    for s_ in ax2.spines.values():
        s_.set_visible(False)
    _panel_title(ax2, 'Change from R0 (pp)')

    flag, note = _pending_note(pending)
    if which == 'last':
        head = 'Final epoch (round 75, latest.pth). '
    else:
        head = 'Best validation round of each model (best.pth; round in brackets under the label). '
    foot = (head + (f'Not included: {note}. ' if flag else '')
            + 'One seed (2026); case-bootstrap 95% CIs cover case sampling only, not seed variability.')
    _fig_footer(fig, foot)
    fig.savefig(path)
    plt.close(fig)


def fig_trajectories(arms, completed, pending, snapshot, path: Path) -> None:
    fig, axes = plt.subplots(5, 3, figsize=(18.85, 17.7), dpi=SAVE_DPI, layout='constrained')
    flat = axes.ravel()
    for i, organ in enumerate(ORGANS_EN):
        ax = flat[i]
        ymin, ymax = 1e9, -1e9
        for arm in completed:
            rows = arms[arm]['val_rows']
            xs = [int(r['epoch']) + 1 for r in rows]
            ys = [100 * r['student']['dice'][i] for r in rows]
            ymin, ymax = min(ymin, min(ys)), max(ymax, max(ys))
            ax.plot(xs, ys, color=COLORS[arm], lw=1.7,
                    ls=(0, (5, 2)) if arm_is_independent(arm) else '-',
                    zorder=2 if arm == 'R0' else 3)
        if ymin < 15:
            bottom = 0.0
        else:
            bottom = ymin - 0.08 * max(ymax - ymin, 1.0)
        top = ymax + 0.08 * max(ymax - ymin, 1.0)
        ax.set_ylim(bottom, top)
        ax.set_xlim(2, 78)
        ax.set_xticks([5, 20, 35, 50, 65, 75])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel('Epoch', fontsize=10.5, labelpad=2)
        if i % 3 == 0:
            ax.set_ylabel('Dice (%)', fontsize=10.5, labelpad=2)
        _style_axes(ax, 'y')
        ax.tick_params(labelsize=10.0)
        ax.set_title(organ, fontsize=12.5, fontweight='bold', color='#111111', loc='left', pad=5)

    # legend cell (row 5, middle) and one empty cell
    lax = flat[13]
    lax.axis('off')
    handles_arm = [a for a in ARM_ORDER if a in completed and (a == 'R0' or not arm_is_independent(a))]
    handles_arm += [a for a in ARM_ORDER if a in completed and arm_is_independent(a)]
    handles = [Line2D([0], [0], color=COLORS[a], lw=2.0,
                      ls=(0, (5, 2)) if arm_is_independent(a) else '-') for a in handles_arm]
    leg = lax.legend(handles, handles_arm, title='Model  /  dashed = independent',
                     loc='center', bbox_to_anchor=(0.5, 0.60), ncol=2, frameon=False,
                     fontsize=11.5, handlelength=2.8, columnspacing=1.8, labelspacing=0.6,
                     title_fontsize=11.8)
    flag, note = _pending_note(pending)
    if flag:
        lax.text(0.5, 0.08, ('Not included: ' + note).replace('; ', ';\n'),
                 transform=lax.transAxes, ha='center', va='bottom', fontsize=9.6, color=MUTED)
    flat[14].axis('off')
    _fig_footer(fig, _scope_note(pending, snapshot), bottom=0.022, y=0.006)
    fig.savefig(path)
    plt.close(fig)


def _depth_curve(ax, arm_list, arms, title: str, pending, note_y: float = 0.965,
                 rows_key: str = 'inference_depth') -> None:
    max_step = max(r['step'] for arm in arm_list for r in arms[arm][rows_key])
    for arm in arm_list:
        rows = arms[arm][rows_key]
        color = COLORS[arm]
        ax.plot([r['step'] for r in rows], [r['mdice_pct'] for r in rows], color=color, lw=2.0,
                ls=(0, (5, 2)) if arm_is_independent(arm) else '-', zorder=2)
        for r in rows:
            v = r['mdice_pct']
            ax.plot(r['step'], v, 'o', ms=9.5 if r['trained'] else 8.0,
                    color=color if r['trained'] else 'white', markeredgecolor=color, mew=2.0, zorder=5)
            if r['trained']:
                at_edge = r['step'] == max_step
                ax.annotate(f"{arm} T{r['step']} {v:.2f}", (r['step'], v),
                            xytext=(-4, 10) if at_edge else (0, 10),
                            textcoords='offset points', ha='right' if at_edge else 'center', va='bottom',
                            fontsize=9.4, color=color, fontweight='bold')
            elif r['relation'] == 'beyond' and v >= 5:
                # high beyond-training values sit below the point (one step apart is wide enough for the labels)
                dx, dy = 0, -12 if v >= 40 else 9
                ax.annotate(f"T{r['step']} {v:.2f}", (r['step'], v), xytext=(dx, dy),
                            textcoords='offset points', ha='center', va='top' if dy < 0 else 'bottom',
                            fontsize=9.2, color=color)
    baseline = arms['R0']['last' if rows_key == 'inference_depth' else 'best']['mdice_pct']
    ax.axhline(baseline, color=COLORS['R0'], lw=1.5, ls='--', zorder=1)
    ax.annotate(f'R0 T1 {baseline:.2f}', xy=(0.72, baseline), xytext=(2, 6), textcoords='offset points',
                ha='left', va='bottom', fontsize=9.4, color=COLORS['R0'])
    ax.set_xlim(0.6, max_step + 0.55)
    ax.set_xticks(list(range(1, max_step + 1)))
    ax.set_ylim(-2, 84)
    ax.set_yticks(list(range(0, 81, 20)))
    ax.set_xlabel('Inference steps')
    ax.set_ylabel('Validation mDice (%)')
    _style_axes(ax, 'y')
    _panel_title(ax, title)
    note = _pending_eval_text(pending)
    if note:
        ax.text(0.985, note_y, note, transform=ax.transAxes,
                ha='right', va='top', fontsize=9.2, color=MUTED, style='italic')


def _depth_bar_panel(ax, groups, arms, title: str, pending_text: str, ylim=(0.007, 320.0),
                     rows_key: str = 'inference_depth') -> None:
    x = 0.0
    positions, labels, trained_flags = [], [], []
    group_starts = []
    for arm, steps in groups:
        rows = {r['step']: r for r in arms[arm][rows_key]}
        first = None
        for s_ in steps:
            r = rows.get(s_)
            if r is None:
                continue
            if first is None:
                first = x
            positions.append(x)
            labels.append(f"{arm} T{s_}" + ('*' if r['trained'] else ''))
            trained_flags.append(r['trained'])
            ax.bar(x, max(r['mdice_pct'], ylim[0]), width=0.78, color=COLORS[arm],
                   alpha=1.0 if r['trained'] else 0.58, edgecolor=INK if r['trained'] else 'white',
                   linewidth=1.1 if r['trained'] else 0.0, zorder=3)
            ax.annotate(f"{r['mdice_pct']:.2f}", (x, max(r['mdice_pct'], ylim[0])), xytext=(0, 3),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8.6,
                        color=COLORS[arm], rotation=90)
            x += 1.0
        if first is not None:
            group_starts.append(first)
        x += 0.6
    ax.set_yscale('log')
    ax.set_ylim(*ylim)
    ax.set_yticks([0.01, 0.1, 1, 10, 100])
    ax.set_yticklabels(['0.01', '0.1', '1', '10', '100'])
    ax.set_xticks(positions, labels, fontsize=8.2, rotation=45, ha='right', rotation_mode='anchor')
    for tick, trained in zip(ax.get_xticklabels(), trained_flags):
        if trained:
            tick.set_fontweight('bold')
    for first in group_starts:
        if first > 0:
            ax.axvline(first - 0.8, color=GRID, lw=1.0, zorder=1)
    ax.set_xlim(-0.75, (positions[-1] if positions else 0) + 0.75)
    ax.set_ylabel('Validation mDice (%, log scale)')
    _style_axes(ax, 'y')
    _panel_title(ax, title)
    if pending_text:
        # inside the axes: above it the text would run into the panel title
        ax.text(0.985, 0.975, pending_text, transform=ax.transAxes,
                ha='right', va='top', fontsize=9.2, color=MUTED, style='italic')


def fig_inference_depth(arms, completed, pending, snapshot, path: Path, which: str = 'last') -> None:
    """Inference-depth figure of the final epoch (latest.pth) or of the best round (best.pth)."""
    rows_key = 'inference_depth' if which == 'last' else 'inference_depth_best'
    done = [a for a in completed if arms[a][rows_key] is not None]
    fig, axes = plt.subplots(2, 2, figsize=(17.7, 11.6), dpi=SAVE_DPI, layout='constrained')
    shared = [a for a in done if a != 'R0' and not arm_is_independent(a)]
    indep = [a for a in done if arm_is_independent(a)]
    _depth_curve(axes[0, 0], shared, arms, '(a) Shared weights: mDice by step (filled = trained depth)',
                 pending, rows_key=rows_key)
    _depth_curve(axes[0, 1], indep, arms, '(b) Independent weights: mDice by step (filled = trained depth)',
                 pending, note_y=0.60, rows_key=rows_key)
    beyond = [(a, list(range(arm_depth(a), max(r['step'] for r in arms[a][rows_key]) + 1)))
              for a in shared if max(r['step'] for r in arms[a][rows_key]) > arm_depth(a)]
    _depth_bar_panel(axes[1, 0], beyond, arms,
                     '(c) Beyond training: collapse (log scale; * = trained depth)',
                     _pending_eval_text(pending, 'beyond'), rows_key=rows_key)
    early = [(a, list(range(1, arm_depth(a) + 1))) for a in shared] + \
            [(a, list(range(1, arm_depth(a) + 1))) for a in indep]
    _depth_bar_panel(axes[1, 1], early, arms,
                     '(d) Early exits: collapse (log scale; * = trained depth)',
                     _pending_eval_text(pending, 'early'), rows_key=rows_key)
    checkpoint = '(latest.pth, final epoch)' if which == 'last' else '(best.pth, best validation round of each model)'
    fig.suptitle('Inference depth: trained, early-exit and beyond-training steps ' + checkpoint,
                 fontweight='bold', fontsize=15.5)
    _fig_footer(fig, _scope_note(pending, snapshot))
    fig.savefig(path)
    plt.close(fig)


def fig_paired_cases(arms, completed, pending, pairs, paired_cases, snapshot, path: Path,
                     which: str = 'last') -> None:
    """Per-case paired differences from the final ('last') or the best-round ('best') evaluation."""
    contrasts = [c for c in PAIRED_CASES if f'{c[0]}-{c[1]}' in paired_cases]
    r0 = arms['R0']
    case_dice = {c['case_index']: c['mdice_pct'] for c in (r0['cases'] if which == 'last' else r0['best_cases'])}
    all_deltas = [c['delta_pp'] for key in paired_cases for c in paired_cases[key]['cases']]
    maxabs = max(abs(v) for v in all_deltas) if all_deltas else 5.0
    lim = maxabs * 1.18
    fig, axes = plt.subplots(2, 2, figsize=(17.7, 11.2), dpi=SAVE_DPI, layout='constrained')
    for idx, ax in enumerate(axes.flat):
        if idx >= len(contrasts):
            ax.axis('off')
            continue
        left, right = contrasts[idx]
        pc = paired_cases[f'{left}-{right}']
        cases = pc['cases']
        xs = np.arange(len(cases))
        deltas = np.array([c['delta_pp'] for c in cases])
        ax.bar(xs, deltas, width=0.74, color=[BLUE if d >= 0 else RED for d in deltas], zorder=3)
        ax.axhline(0, color=INK, lw=1.0, zorder=4)
        ax.axhline(pc['mean_delta_pp'], color=INK, lw=1.3, ls='--', zorder=5)
        lo, hi = pc['ci95_pp']
        ax.axhspan(lo, hi, color=INK, alpha=0.09, zorder=1)
        ax.set_ylim(-lim, lim)
        ax.set_xlim(-0.7, len(cases) - 0.3)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{c['case_index']}\n{case_dice.get(c['case_index'], c['r0_mdice_pct']):.1f}"
                            for c in cases], fontsize=8.6, linespacing=0.95)
        ax.set_yticks([v for v in range(-12, 13, 4) if abs(v) <= lim] or None)
        ax.tick_params(axis='x', labelsize=8.6, length=2)
        if idx % 2 == 0:
            ax.set_ylabel('Paired difference of case mDice (pp)')
        if idx >= 2:
            ax.set_xlabel('validation case (index; second line = R0 T1 mDice %)')
        else:
            ax.tick_params(labelbottom=False)
        _style_axes(ax, 'y')
        letter = 'abcd'[idx]
        dl, dr = pc['depths']
        _panel_title(ax, f'({letter}) {left} − {right}  (T{dl} vs T{dr})')
        ax.text(0.02, 0.96,
                f"mean {fmt_signed(pc['mean_delta_pp'], 2)} pp; 95% CI {fmt_ci(lo, hi, 2)}\n"
                f"{pc['improved']} cases up / {pc['worse']} cases down",
                transform=ax.transAxes, ha='left', va='top', fontsize=9.6, color=INK,
                linespacing=1.25,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.86, pad=2.0))
    when = 'final round, latest.pth' if which == 'last' else 'best validation round of each model, best.pth'
    fig.suptitle(f'Per-case paired differences at the trained depth ({when}; blue = left better, red = left worse)',
                 fontweight='bold', fontsize=15.5)
    gaps = _incomplete_pairs(arms, pending, zh=False)
    foot = ('Bars = left − right per validation case; dashed = mean; band = 95% case-bootstrap CI '
            '(5,000 resamples, seed 2026). Cases ordered by R0 T1 case mDice (hardest first); common y-axis.\n'
            'One seed (2026): intervals cover case sampling only, not seed variability.')
    if gaps:
        foot += ' Same-depth pairs still missing: ' + '; '.join(gaps) + '.'
    _fig_footer(fig, foot, bottom=0.050, y=0.008, size=8.8)
    fig.savefig(path)
    plt.close(fig)


def render_figures(arms, completed, pending, pairs, paired_cases, figures_dir: Path,
                   snapshot: datetime, ctx, args, pairs_best=None, paired_cases_best=None) -> dict:
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('validation.png', lambda p: fig_validation(arms, completed, pending, snapshot, p)),
        ('training.png', lambda p: fig_training(arms, completed, pending, snapshot, p)),
        ('organs.png', lambda p: fig_organs(arms, completed, pending, snapshot, p)),
        ('trajectories.png', lambda p: fig_trajectories(arms, completed, pending, snapshot, p)),
        ('inference_depth.png', lambda p: fig_inference_depth(arms, completed, pending, snapshot, p)),
        ('paired_cases.png', lambda p: fig_paired_cases(arms, completed, pending, pairs, paired_cases,
                                                        snapshot, p)),
    ]
    # best-round counterparts of the exhibits that otherwise show the final epoch only
    best_done = [a for a in completed if arms[a]['rep_best'] is not None]
    if best_done:
        jobs += [
            ('organs_best.png', lambda p: fig_organs(arms, best_done, pending, snapshot, p, which='best')),
            ('training_cost_best.png',
             lambda p: fig_training_cost_best(arms, best_done, pending, snapshot, p)),
            ('inference_depth_best.png',
             lambda p: fig_inference_depth(arms, best_done, pending, snapshot, p, which='best')),
            ('paired_cases_best.png',
             lambda p: fig_paired_cases(arms, best_done, pending, pairs_best or [], paired_cases_best or {},
                                        snapshot, p, which='best')),
        ]
    out = {}
    for name, fn in jobs:
        path = figures_dir / name
        fn(path)
        width, height = png_size(path)
        out[name] = {'path': str(path), 'width': width, 'height': height, 'bytes': path.stat().st_size}
    return out


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs-root', type=Path, default=DEFAULT_RUNS_ROOT,
                   help='directory holding <tag>/<flare10_full500_R...> run directories')
    p.add_argument('--eval-root', action='append', nargs='+', default=None,
                   help='evaluation result directory (repeatable; one or more paths per flag). '
                        'Default: every <semigen-root>/results/loop_unet_flare10_* directory')
    p.add_argument('--out', type=Path, default=REPO_ROOT / 'results' / 'loop_unet_flare10_analysis',
                   help='output directory for report.json, tables.md and pairs.json')
    p.add_argument('--figures-dir', type=Path, default=REPO_ROOT / 'docs' / 'figures' / 'loop_unet_flare10',
                   help='output directory for the PNG figures (six on the final epoch, four *_best.png on the '
                        'best round when best.pth evaluations are available)')
    p.add_argument('--pending-root', type=Path, default=None,
                   help='directory with plan.txt / queue.log / pending run logs; '
                        'default: the loop_unet_flare10_4to7 eval dir when present')
    p.add_argument('--semigen-root', type=Path, default=DEFAULT_SEMIGEN_ROOT,
                   help='SemiGen checkout used for provenance hashes (read-only)')
    p.add_argument('--bootstrap-reps', type=int, default=5000,
                   help='case-bootstrap repetitions for paired CIs (default 5000)')
    p.add_argument('--no-figures', action='store_true', help='skip figure rendering')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    snapshot = now_beijing()
    if args.eval_root:
        eval_roots = []
        for group in args.eval_root:
            for item in group:
                root = Path(item)
                if root not in eval_roots:
                    eval_roots.append(root)
        # allow a semicolon/comma-separated single argument too
        if len(eval_roots) == 1 and (',' in str(eval_roots[0]) or ';' in str(eval_roots[0])):
            raw = re.split(r'[,;]', str(eval_roots[0]))
            eval_roots = [Path(x.strip()) for x in raw if x.strip()]
    else:
        eval_roots = sorted(p for p in (args.semigen_root / 'results').glob(DEFAULT_EVAL_GLOB) if p.is_dir())
        if not eval_roots:
            raise SystemExit(f'no evaluation directories matching {args.semigen_root}/results/{DEFAULT_EVAL_GLOB}')
    if args.pending_root is None:
        preferred = args.semigen_root / 'results' / DEFAULT_PENDING_SUBDIR
        args.pending_root = preferred if preferred.is_dir() else eval_roots[-1]
    args.out = Path(args.out)
    args.figures_dir = Path(args.figures_dir)

    ctx = discover(args, eval_roots, args.pending_root)
    runs, evals = ctx['runs'], ctx['evals']
    plan_arms = {p['arm'] for p in ctx['plan']}
    all_set = set(runs) | set(evals) | plan_arms | {'R0'}
    all_arms = sorted(all_set, key=arm_sort_key)
    all_arms = sorted(all_arms, key=lambda a: ARM_ORDER.index(a) if a in ARM_ORDER else 99)

    completed, pending_arms = [], []
    for arm in all_arms:
        run, ev = runs.get(arm), evals.get(arm)
        rows = run['rows'] if run else []
        metrics_complete = bool(rows) and len(rows) == 75 and [int(r['epoch']) for r in rows] == list(range(75))
        if run and metrics_complete and ev:
            completed.append(arm)
        elif run or ev or arm in plan_arms:
            pending_arms.append(arm)

    checks = Checks()
    checks.add('R0 baseline completed', 'R0' in completed, f'completed={completed}')
    checks.add('runs_root exists', args.runs_root.is_dir(), str(args.runs_root))
    checks.add('eval roots exist', bool(eval_roots) and all(p.is_dir() for p in eval_roots),
               '; '.join(str(p) for p in eval_roots))
    for arm in completed:
        if arm in all_arms and evals[arm]['eval_max_steps'] != expected_eval_max_steps(arm):
            checks.add(f'{arm}: eval filename max steps matches arm',
                       False, f"file={evals[arm]['eval_max_steps']} expected={expected_eval_max_steps(arm)}")
    arms: dict[str, dict] = {}
    for arm in completed:
        run, ev = runs[arm], evals[arm]
        a = load_completed_arm(arm, run, ev, ctx['best_evals'].get(arm))
        arms[arm] = a
        validate_arm(a, run, ev, checks)

    # cross-arm checks
    if arms:
        ref = arms[completed[0]]
        gt_ok = all(
            all(c1['foreground_voxels'] == c2['foreground_voxels'] for c1, c2 in zip(a['cases'], ref['cases']))
            for a in arms.values())
        checks.add('foreground_voxels identical across completed arms', gt_ok, '')
        checks.add('training code hash identical across completed arms',
                   len({a['hashes']['train_code'] for a in arms.values()}) == 1,
                   str({a['hashes']['train_code'] for a in arms.values()}))
        checks.add('eval snapshot code hash identical across completed arms',
                   len({a['hashes']['eval_code'] for a in arms.values()}) == 1,
                   str({a['hashes']['eval_code'] for a in arms.values()}))
        checks.add('protocol identical across completed arms',
                   len({json.dumps(a['rep']['meta']['protocol'], sort_keys=True) for a in arms.values()}) == 1, '')
        checks.add('validation split SHA identical across completed arms',
                   len({a['rep']['meta']['validation_split_sha256'] for a in arms.values()}) == 1, '')

    failed = checks.failed
    if failed:
        print(f'VALIDATION FAILED: {len(failed)} check(s):', file=sys.stderr)
        for c in failed:
            print(f'  - {c["name"]}: {c["detail"]}', file=sys.stderr)
        raise SystemExit(1)
    print(f'Validation passed: {len(checks.items)} checks across {len(completed)} completed arms.')

    pairs = build_pairs(arms, completed, ctx['saved_pairs'], args.bootstrap_reps)
    paired_cases = build_paired_cases(arms, pairs)
    # the same contrasts at each model's best validation round (best.pth)
    best_arms = [arm for arm in completed if arms[arm]['rep_best'] is not None]
    pairs_best = build_pairs(arms, best_arms, {}, args.bootstrap_reps, rep_key='rep_best')
    paired_cases_best = build_paired_cases(arms, pairs_best, key='best_cases_by_step')
    pending = build_pending(ctx, all_arms, completed, args, eval_roots, snapshot)
    validation = {
        'passed': True, 'n_checks': len(checks.items),
        'checks': checks.items,
        'summary': {
            'completed_arms': completed,
            'n_completed': len(completed),
            'metrics_rows': sum(len(a['rows']) for a in arms.values()),
            'validations': sum(len(a['val_rows']) for a in arms.values()),
            'checkpoint_files': sum(1 for a in arms.values() for k in ('best_pth', 'latest_pth')
                                    if a['files'][k]['exists'] and a['files'][k]['bytes'] > 0),
            'pairs_verified_against_saved': sum(1 for p in pairs if p['matches_saved_pair_file']),
            'pairs_with_saved_file': sum(1 for p in pairs if p['saved_pair_file'] is not None),
            'n_pairs_best': len(pairs_best),
            'arms_with_best_eval': best_arms,
        },
    }
    notes = ctx['notes'] + []
    figures: dict = {}
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_figures:
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        figures = render_figures(arms, completed, pending, pairs, paired_cases, args.figures_dir, snapshot,
                                 ctx, args, pairs_best, paired_cases_best)
    anomalies = build_anomalies(arms, completed, pending, pairs, paired_cases, validation, ctx, snapshot,
                                pairs_best)
    anomalies = anomalies + [n for n in notes if n not in anomalies]

    tables = build_tables(ctx, arms, completed, pairs, paired_cases, pending, validation, anomalies, snapshot,
                          pairs_best)
    report = build_report(args, snapshot, ctx, arms, completed, pending, all_arms, pairs, paired_cases,
                          tables, validation, anomalies, figures, eval_roots, pairs_best, paired_cases_best)
    report['anomalies'] = anomalies
    report['pairs'] = pairs
    report['paired_cases'] = paired_cases
    report['pairs_best'] = pairs_best
    report['paired_cases_best'] = paired_cases_best
    report['provenance'] = build_provenance(args, arms, completed, pending)

    report_path = args.out / 'report.json'
    tables_path = args.out / 'tables.md'
    pairs_path = args.out / 'pairs.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pairs_path.write_text(json.dumps({'pairs': pairs, 'paired_cases': paired_cases,
                                      'pairs_best': pairs_best, 'paired_cases_best': paired_cases_best},
                                     ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    md = render_tables_md(report, tables, completed, pending, validation, anomalies, ctx, args,
                          snapshot, pairs, paired_cases, pairs_best)
    tables_path.write_text(md + '\n', encoding='utf-8')
    print(f'Wrote {report_path}')
    print(f'Wrote {tables_path}')
    print(f'Wrote {pairs_path}')
    if figures:
        for name, meta in figures.items():
            print(f"figure {name}: {meta['width']}x{meta['height']} px, {meta['bytes']} bytes")
    print(f"Completed arms: {', '.join(completed)}")
    print('Pending: ' + ', '.join(f"{k} ({v['status']})" for k, v in pending['arms'].items()))
    print(f"Pairs: {len(pairs)}; paired cases: {len(paired_cases)}; best-round pairs: {len(pairs_best)} "
          f"({len(best_arms)} arms); snapshot: {pending['snapshot_beijing']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
