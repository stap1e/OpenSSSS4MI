# Research Task SGDyna: the Excel workbook STRUCTURED_GRADIENT_DYNAMICS_RESULTS.xlsx.
#
# One worksheet per table; numeric cells stay numeric; missing values are the
# text NA (never 0); the main comparisons are Excel formulas that refer to the
# cells of their inputs, so they can be followed in the workbook itself.
import math
import os

import numpy as np
import pandas as pd

from semi.experiments.sgdyna import config as C

MAX_LEN = 32000


def _cell(ws, r, c, v):
    """Writes one value and returns its address; None when the cell is the text NA, so
    that no formula refers to a missing value (such a cell would show #VALUE!)."""
    from openpyxl.utils import get_column_letter
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) or v is pd.NA:
        ws.cell(row=r, column=c, value='NA')
        return None
    elif isinstance(v, (np.bool_, bool)):
        ws.cell(row=r, column=c, value=bool(v))
    elif isinstance(v, (np.integer,)):
        ws.cell(row=r, column=c, value=int(v))
    elif isinstance(v, (np.floating, float)):
        ws.cell(row=r, column=c, value=float(v))
    elif isinstance(v, (int,)):
        ws.cell(row=r, column=c, value=v)
    else:
        s = str(v)
        ws.cell(row=r, column=c, value=s[:MAX_LEN])
        return f'{get_column_letter(c)}{r}' if s in ('True', 'False') else None     # text: never an operand
    return f'{get_column_letter(c)}{r}'


def _col_index(df):
    return {c: i + 1 for i, c in enumerate(df.columns)}


def write_sheet(wb, name, df, formulas=None):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    ws = wb.create_sheet(title=name[:31])
    df = df.copy()
    if formulas:
        for col, fn in formulas.items():
            df[col] = None
    head = Font(bold=True)
    fill = PatternFill('solid', fgColor='DDEBF7')
    for c, col in enumerate(df.columns, start=1):
        ws.cell(row=1, column=c, value=str(col)[:200]).font = head
        ws.cell(row=1, column=c).fill = fill
        ws.cell(row=1, column=c).alignment = Alignment(wrap_text=True, vertical='top')
    ws.freeze_panes = 'A2'
    idx = _col_index(df)
    refs = {}
    for i, row in enumerate(df.itertuples(index=False), start=2):
        refs[i] = {}
        for c, v in enumerate(row, start=1):
            if df.columns[c - 1] in (formulas or {}):
                continue
            refs[i][df.columns[c - 1]] = _cell(ws, i, c, v)
    if formulas:
        for col, fn in formulas.items():
            c = idx[col]
            ws.cell(row=1, column=c, value=str(col)[:200]).font = head
            for i in range(2, len(df) + 2):
                f = fn(i, df, refs)
                if f is not None:
                    ws.cell(row=i, column=c, value=f)
    widths = {}
    for c, col in enumerate(df.columns, start=1):
        sample = [str(col)] + [str(v) for v in df[col].head(60).tolist()]
        w = min(max(len(x) for x in sample) + 2, 48)
        ws.column_dimensions[get_column_letter(c)].width = max(10, w)
    ws.row_dimensions[1].height = 45
    return ws


def _ref(refs, i, col):
    return refs[i].get(col)


def build(path, tables):
    """tables: {sheet_name: DataFrame} plus 'formulas': {sheet: {new_col: fn}}."""
    from openpyxl import Workbook
    formulas = tables.pop('formulas', {})
    wb = Workbook()
    wb.remove(wb.active)
    order = [s for s in pd.Series(list(tables.keys())) if not s.startswith('_')]
    order = sorted(order, key=lambda s: (not s[:2].isdigit(), s))
    for name in order:
        df = tables[name]
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame([{'value': df}])
        write_sheet(wb, name, df, formulas.get(name))
    wb.save(path)
    return path


# ---------------------------------------------------------------------------
# formulas of the main comparisons
# ---------------------------------------------------------------------------

def f_delta_vs_ref(i, df, refs):
    """06: EMA Dice of the row minus its reference as a cell reference. A short arm (20 / 44
    epochs) is compared with REF at the same epoch, never with the final REF; an arm that is
    not completed gets no formula (an interim value is never compared with a final one)."""
    if 'family' not in df or 'final_ema_dice' not in df or 'run_status' not in df:
        return None
    r = df.iloc[i - 2]
    if str(r['run_status']).upper() != 'COMPLETED' or r['end_epoch'] != r['end_epoch']:
        return None
    e = int(r['end_epoch'])
    fam = r['family']
    if fam == 'umech_v2' and r['experiment_id'] != 'V2:REF':
        j = int(df.index[df['experiment_id'] == 'V2:REF'][0]) + 2
        b = refs[j].get('final_ema_dice' if e == 74 else f'ema_ep{e}')
    elif fam == 'u_gain' and e == 74:
        hit = df.index[df['experiment_id'] == 'U-gain:thresh0.95_ug_FLARE10_s1026_lu1.0']
        if not len(hit) or df['experiment_id'].iloc[i - 2] == 'U-gain:thresh0.95_ug_FLARE10_s1026_lu1.0':
            return None
        j = int(hit[0]) + 2
        b = refs[j].get('final_ema_dice')
    else:
        return None
    a = refs[i].get('final_ema_dice')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_best_minus_final(i, df, refs):
    if not {'best_ema_dice', 'final_ema_dice'} <= set(df.columns):
        return None
    a, b = refs[i].get('best_ema_dice'), refs[i].get('final_ema_dice')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_marginal_utility(i, df, refs):
    """16: d_ce of the supervised step (C0, same checkpoint, group and variant) minus d_ce of the row."""
    if not {'variant', 'candidate', 'ckpt', 'group', 'd_ce'} <= set(df.columns):
        return None
    if df['variant'].iloc[i - 2] != 'adamw' or df['candidate'].iloc[i - 2] == 'C0':
        return None
    key = (df['ckpt'].iloc[i - 2], df['group'].iloc[i - 2], df['variant'].iloc[i - 2])
    hit = df.index[(df['candidate'] == 'C0') & (df['ckpt'] == key[0]) & (df['group'] == key[1]) & (df['variant'] == key[2])]
    if not len(hit):
        return None
    j = int(hit[0]) + 2
    a, b = refs[j].get('d_ce'), refs[i].get('d_ce')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_d_vs_ref(i, df, refs):
    if not {'level', 'final_ema_dice', 'ref_ema_dice_same_epoch'} <= set(df.columns):
        return None
    """18: endpoint EMA Dice of the row minus REF at the same epoch."""
    if df['level'].iloc[i - 2] != 'endpoint':
        return None
    a, b = refs[i].get('final_ema_dice'), refs[i].get('ref_ema_dice_same_epoch')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_d_vs_d0(i, df, refs):
    if not {'level', 'arm', 'final_ema_dice'} <= set(df.columns):
        return None
    if df['level'].iloc[i - 2] != 'endpoint' or df['arm'].iloc[i - 2] == 'D0':
        return None
    hit = df.index[(df['arm'] == 'D0') & (df['level'] == 'endpoint')]
    if not len(hit):
        return None
    if 'endpoint_reached' in df and df['endpoint_reached'].iloc[int(hit[0])] != 1:
        return None                  # D0 is still running: an endpoint value is never compared with an interim one
    j = int(hit[0]) + 2
    a, b = refs[i].get('final_ema_dice'), refs[j].get('final_ema_dice')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_novelty_ratio(i, df, refs):
    """13: D_new of the row's set divided by D_new of the held-out supervised set
    (same checkpoint and source table)."""
    if not {'source_table', 'set', 'ckpt', 'd_new'} <= set(df.columns):
        return None
    row = df.iloc[i - 2]
    if not (isinstance(row['set'], str) and row['set'] in ('U', 'U2', 'Joint', 'Joint2', 'R_block')):
        return None
    held = 'S_held' if row['set'] in ('U', 'Joint', 'R_block') else 'S2'
    hit = df.index[(df['set'] == held) & (df['ckpt'] == row['ckpt']) & (df['source_table'] == row['source_table'])]
    if not len(hit):
        return None
    j = int(hit[0]) + 2
    a, b = refs[i].get('d_new'), refs[j].get('d_new')
    return f'={a}/{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_removed_share(i, df, refs):
    if not {'removed_energy_ratio', 'u_to_s_norm_ratio'} <= set(df.columns):
        return None
    """17: removed energy ratio divided by the U-to-S norm ratio (how much of the joint gradient the removal touches)."""
    a, b = refs[i].get('removed_energy_ratio'), refs[i].get('u_to_s_norm_ratio')
    return f'={a}*{b}^2/(1+{b}^2)' if a and b and a != 'NA' and b != 'NA' else None


def f_d_val_loss(i, df, refs):
    """18: validation loss of the row (pass V, epoch-44 state) minus REF's own at epoch 44."""
    if not {'level', 'validation_loss', 'ref_validation_loss_ep44'} <= set(df.columns):
        return None
    if df['level'].iloc[i - 2] != 'endpoint':
        return None
    a, b = refs[i].get('validation_loss'), refs[i].get('ref_validation_loss_ep44')
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_minus_arm(i, df, refs, col, other, only=None):
    """18: a value of an endpoint row minus the same value of another arm's endpoint row (both at epoch 44).
    `only` restricts the formula to one arm's row (D3 minus D2); an interim value is never used."""
    if not {'level', 'arm', col, 'endpoint_reached'} <= set(df.columns):
        return None
    if df['level'].iloc[i - 2] != 'endpoint' or df['arm'].iloc[i - 2] == other or (only and df['arm'].iloc[i - 2] != only):
        return None
    hit = df.index[(df['arm'] == other) & (df['level'] == 'endpoint')]
    if not len(hit) or df['endpoint_reached'].iloc[int(hit[0])] != 1:
        return None
    a, b = refs[i].get(col), refs[int(hit[0]) + 2].get(col)
    return f'={a}-{b}' if a and b and a != 'NA' and b != 'NA' else None


def f_d_val_loss_vs_d0(i, df, refs):
    """18: validation loss of the epoch-44 state (pass V) minus the natural anchor D0's."""
    return f_minus_arm(i, df, refs, 'validation_loss', 'D0')


def f_d_val_loss_d3_d2(i, df, refs):
    """18: validation loss of the epoch-44 state of D3 minus D2's."""
    return f_minus_arm(i, df, refs, 'validation_loss', 'D2', only='D3')


def f_dice_d3_d2(i, df, refs):
    """18: endpoint EMA Dice of D3 minus D2 (the comparison of the interpretation table 10.13)."""
    return f_minus_arm(i, df, refs, 'final_ema_dice', 'D2', only='D3')


def formula_map():
    return {
        '06_Training_Results': {'delta_dice_formula_vs_reference': f_delta_vs_ref,
                                'best_minus_final_formula': f_best_minus_final},
        '16_AdamW_Virtual_Update': {'marginal_utility_formula': f_marginal_utility},
        '18_Drift_Diffusion': {'delta_vs_ref_formula': f_d_vs_ref, 'delta_vs_D0_formula': f_d_vs_d0,
                               'validation_loss_minus_ref_formula': f_d_val_loss,
                               'validation_loss_minus_d0_formula': f_d_val_loss_vs_d0,
                               'validation_loss_d3_minus_d2_formula': f_d_val_loss_d3_d2,
                               'ema_dice_d3_minus_d2_formula': f_dice_d3_d2},
        '13_Gradient_Subspace': {'novelty_over_heldout_supervised_formula': f_novelty_ratio},
        '17_G5_Conflict_Analysis': {'removed_share_of_joint_formula': f_removed_share},
    }


def cache_formula_values(path):
    """openpyxl stores a formula without its result; a reader that does not recalculate
    (pandas, openpyxl with data_only) would see an empty cell. The result of every formula
    is computed here from the stored cell values and written as the cached value, so the
    cell keeps its formula AND shows its number in every reader."""
    import re
    import zipfile
    import openpyxl
    wb = openpyxl.load_workbook(path)
    val = openpyxl.load_workbook(path, data_only=True)
    computed, pend, n_all = {}, [], 0
    for i, ws in enumerate(wb.worksheets):
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and c.value.startswith('='):
                    pend.append((i, c.coordinate, c.value[1:]))
                    n_all += 1
    for _ in range(4):                                    # a formula may refer to another formula cell
        rest = []
        for i, coord, f in pend:
            def num(m, i=i):
                v = val.worksheets[i][m.group(0)].value
                if v is None:
                    v = computed.get((i, m.group(0)))
                return repr(float(v)) if isinstance(v, (int, float)) and not isinstance(v, bool) else 'nan'
            expr = re.sub(r'[A-Z]+[0-9]+', num, f.replace('^', '**'))
            try:
                v = eval(expr, {'__builtins__': {}}, {'nan': float('nan')})   # noqa: S307: cell refs and + - * / only
            except Exception:                              # noqa: BLE001
                v = float('nan')
            if isinstance(v, (int, float)) and v == v and abs(v) != float('inf'):
                computed[(i, coord)] = float(v)
            else:
                rest.append((i, coord, f))
        pend = rest
        if not pend:
            break
    if not computed:
        return 0
    tmp = path + '.tmp'
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            m = re.fullmatch(r'xl/worksheets/sheet([0-9]+)\.xml', item.filename)
            if m:
                idx = int(m.group(1)) - 1
                x = data.decode('utf-8')

                def sub(mm, idx=idx):
                    key = (idx, mm.group(1))
                    if key in computed:
                        return f'<c r="{mm.group(1)}"{mm.group(2)}><f>{mm.group(3)}</f><v>{computed[key]!r}</v></c>'
                    # an operand is NA (not a number): a formula would show #VALUE!; the cell becomes the text NA
                    return f'<c r="{mm.group(1)}"{mm.group(2)} t="inlineStr"><is><t>NA</t></is></c>'
                x = re.sub(r'<c r="([A-Z]+[0-9]+)"([^>]*)><f>(.*?)</f>(?:<v></v>|<v/>)?</c>', sub, x)
                data = x.encode('utf-8')
            zout.writestr(item, data)
    os.replace(tmp, path)
    return f'{len(computed)} formula cells carry their result; {n_all - len(computed)} formulas with an NA operand are the text NA'


def main(path=None, tables=None):
    path = path or os.path.join(C.OUT_DIR, 'STRUCTURED_GRADIENT_DYNAMICS_RESULTS.xlsx')
    if tables is None:
        from semi.experiments.sgdyna import tables as T
        tables = T.build()
    tables = dict(tables)
    tables['formulas'] = formula_map()
    build(path, tables)
    print(f'[sgdyna_report] workbook: {cache_formula_values(path)}')
    return path
