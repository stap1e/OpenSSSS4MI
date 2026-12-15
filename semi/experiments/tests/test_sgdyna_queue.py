# Tests of the Research Task SGDyna queue: the experiment registry and the
# scheduler (sgdyna/registry.py, sgdyna_queue.py), the chain gate and the two
# trainer guards. No GPU, no dataset needed (a temporary registry file).
#
#   Test 5  a paused job is never claimed: not by the scheduler, not by a
#           launcher that cached an older task list, not by the trainer
#   Test 6  a running job is not claimed twice and is never signalled; the
#           scheduler re-reads the effective task list before every claim
import os
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import yaml

sys.path.insert(0, __file__.rsplit('/semi/', 1)[0])

from semi.experiments import sgdyna_queue as Q  # noqa: E402
from semi.experiments.sgdyna import registry as R  # noqa: E402

PROJ = R.C.PROJECT_ROOT


def _entry(eid, status, exp, run_dir, **kw):
    e = dict(id=eid, family='u_gain', kind='train', exp=exp, run_dir=run_dir,
             status=status, base_status=status, research_priority='P1', order=1,
             command=['python', 'train_u_gain.py', '--exp', exp], state={})
    e.update(kw)
    return e


def _registry(path, entries):
    with open(path, 'w') as fh:
        yaml.safe_dump(dict(experiments=entries), fh, sort_keys=False)


def test_paused_jobs_are_never_claimed():
    with tempfile.TemporaryDirectory() as tmp:
        run_a, run_b, run_c = (os.path.join(tmp, d) for d in ('a', 'b', 'c'))
        for d in (run_a, run_b, run_c):
            os.makedirs(d)
        reg = os.path.join(tmp, 'reg.yaml')
        ents = [_entry('keep', R.ACTIVE, 'ug_T_s1_keep', run_a),
                _entry('halt', R.PAUSED, 'ug_T_s1_halt', run_b,
                       pause_reason='scope', resume_condition='later'),
                _entry('cond', R.CONDITIONAL, 'ug_T_s1_cond', run_c, condition_met=False)]
        _registry(reg, ents)
        by = {e['id']: e for e in R.refresh(R.load(reg))['experiments']}
        assert R.is_runnable(by['keep'], R.load(reg)) is True
        assert R.is_runnable(by['halt'], R.load(reg)) is False       # paused
        assert R.is_runnable(by['cond'], R.load(reg)) is False       # condition not met
        # a launcher that cached the list BEFORE the pause decision
        cached = [e['id'] for e in R.runnable(R.load(reg))]
        assert cached == ['keep']
        ents[0].update(status=R.PAUSED, base_status=R.PAUSED, pause_reason='scope')
        ents[2]['condition_met'] = True
        _registry(reg, ents)                                           # the pause arrives
        again = [e['id'] for e in R.runnable(R.refresh(R.load(reg)))]   # re-read: no restart
        assert again == ['cond'], again
        # a completed result is never re-run, an active lock holds the job
        ents[0].update(status=R.ACTIVE, base_status=R.ACTIVE, pause_reason=None)
        _registry(reg, ents)
        holder = str(os.getpid())
        with open(os.path.join(run_a, '.chain_running'), 'w') as fh:
            fh.write(holder)
        assert [e['id'] for e in R.runnable(R.refresh(R.load(reg)))] == ['cond']
        with open(os.path.join(run_a, '.chain_running'), 'w') as fh:
            fh.write('999999999')                                      # stale holder
        assert {e['id'] for e in R.runnable(R.refresh(R.load(reg)))} == {'keep', 'cond'}
        with open(os.path.join(run_a, 'experiment_summary.json'), 'w') as fh:
            fh.write('{"status": "completed", "final_epoch": 74}')
        assert [e['id'] for e in R.runnable(R.refresh(R.load(reg)))] == ['cond']
        # the trainer gate on a temporary registry
        raised = False
        try:
            R.guard(['train_u_gain.py', '--exp', 'ug_T_s1_halt'], path=reg)
        except SystemExit as exc:
            raised = 'REFUSED' in str(exc)
        assert raised
        R.guard(['train_u_gain.py', '--exp', 'ug_T_s1_cond'], path=reg)  # allowed: returns
        R.guard(['train_u_gain.py', '--exp', 'smoke_anything'], path=reg)  # not registered
        os.environ['SGDYNA_ALLOW_PAUSED'] = '1'
        try:
            R.guard(['train_u_gain.py', '--exp', 'ug_T_s1_halt'], path=reg)  # dry / smoke
        finally:
            del os.environ['SGDYNA_ALLOW_PAUSED']
        with open(reg, 'w') as fh:                                     # unreadable: never blocks
            fh.write('experiments: [unclosed')
        R.guard(['train_u_gain.py', '--exp', 'ug_T_s1_keep'], path=reg)
    # the REAL registry: the paused scope of the task sheet (62) minus the eight arms the research
    # lead restored on 2026-12-10 (routing 5 + data pool 3, queued last) = 53 paused + route_small,
    # which was running at the reorganization and is left to complete (RUNNING, later COMPLETED)
    real = R.C.REGISTRY
    if os.path.exists(real):
        reg = R.load(real)
        ids = {e['id']: e for e in reg['experiments']}
        live_reg = R.refresh(R.load(real))
        scope = [e for e in live_reg['experiments'] if e.get('base_status') == R.PAUSED]
        assert len(scope) == 54, len(scope)       # 53 paused + route_small
        assert sum(e['status'] == R.PAUSED for e in scope) >= 53
        # the only member of that scope that is not paused is route_small, while it runs or once it completed
        others = [e['id'] for e in scope if e['status'] != R.PAUSED]
        assert len(others) <= 1 and others in ([], ['ug:FLARE10:s1026:route_small']), others
        for e in scope:
            assert e.get('pause_reason') and e.get('resume_condition'), e['id']
        for name in ('ug_FLARE10_s1024_normsel_0.1', 'ug_FLARE10_s2026_soft_lin',
                     'ug_FLARE10_s2026_soft_gauss', 'ug_SYP2_s1026_lu1.0', 'ug_FLARE5_s1024_lu0.1'):
            ok, why = R.may_run(name)
            assert ok is False, (name, why)
        live = {e['exp'] for e in live_reg['experiments']
                if e['family'] == 'u_gain' and e['status'] == R.RUNNING}
        def assert_active_or_finished(name):
            ok, why = R.may_run(name)
            # A retained arm can start or finish while this live check runs.
            if not ok:
                assert any(f'status={status} ' in why for status in (R.RUNNING, R.DONE)), (name, why)

        kept = ('pool200', 'uonL_teacher', 'gt_teacher', 'gt_oracle')
        for name in ('ug_FLARE10_s1026_pool200', 'ug_FLARE10_s1026_uonL_teacher',
                     'ug_FLARE10_s1026_gt_teacher', 'ug_FLARE10_s1026_gt_oracle'):
            assert_active_or_finished(name)
        # the eight restored arms: PENDING_ACTIVE, P1, strictly AFTER the four retained arms, in this order
        restored = R.REACTIVATED
        assert len(restored) == 8 and 'route_small' not in restored
        last_kept = max(ids[f'ug:FLARE10:s1026:{v}']['order'] for v in kept)
        for i, v in enumerate(restored):
            e = ids[f'ug:FLARE10:s1026:{v}']
            assert e['base_status'] == R.ACTIVE and e['research_priority'] == 'P1', (v, e['status'])
            assert e['order'] == last_kept + 10 + i, (v, e['order'])
            assert e.get('pause_reason') is None and 'Restored' in e.get('notes', ''), v
        for v in restored:
            name = f'ug_FLARE10_s1026_{v}'
            assert_active_or_finished(name)
        # the three pool-size arms share one sampling protocol: a case-level random sample, seed 1026
        for v in ('pool200', 'pool10', 'pool50'):
            cmd = ids[f'ug:FLARE10:s1026:{v}']['command']
            assert cmd[cmd.index('--u_pool_sample') + 1] == 'random', v
            assert cmd[cmd.index('--u_pool_seed') + 1] == '1026', v
        # the oracle keeps the teacher-confidence mask: a masked oracle
        assert ids['ug:FLARE10:s1026:gt_oracle'].get('display_name', '').startswith('masked oracle')
        # a still-paused arm is refused by the trainers themselves (never a restored one: that would train)
        assert 'ug_FLARE10_s2026_soft_lin' not in live
        out = subprocess.run([R.PY, 'semi/experiments/train_u_gain.py', '--exp',
                              'ug_FLARE10_s2026_soft_lin', '--cli_dataset', 'FLARE10'],
                             cwd=PROJ, capture_output=True, text=True)
        assert out.returncode != 0 and 'REFUSED (SGDyna registry)' in (out.stderr + out.stdout)
    return ('paused arms are skipped by the scheduler, by a launcher with an older list and by the '
            'trainer; 53 paused + route_small = 54 of the 62 of the sheet; the 8 restored arms (routing 5 + '
            'data pool 3) are P1 after the 4 retained arms; pool200 / pool10 / pool50 random, '
            'gt_oracle = masked oracle')


def test_running_jobs_are_untouched():
    # a live training is found by its --exp and never claimed again
    dummy = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)',
                              'semi/experiments/train_u_gain.py', '--exp', 'ug_TEST_s1_live'])
    try:
        time.sleep(1.0)
        assert 'ug_TEST_s1_live' in R.live_exps()
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, 'live')
            os.makedirs(run)
            reg = os.path.join(tmp, 'reg.yaml')
            _registry(reg, [_entry('live', R.ACTIVE, 'ug_TEST_s1_live', run),
                            _entry('other', R.ACTIVE, 'ug_TEST_s1_other', tmp)])
            assert [e['id'] for e in R.runnable(R.refresh(R.load(reg)))] == ['other']
            assert R.may_run('ug_TEST_s1_live', path=reg)[0] is False
    finally:
        dummy.kill()
        dummy.wait()
    # the real live arms: D1 / D2 / D3, route_small, U4-D are RUNNING, not runnable
    # 新仓库尚未生成登记表时，从同一套调度规则在内存构建，不写入生产状态。
    reg = R.refresh(R.load(R.C.REGISTRY) if os.path.exists(R.C.REGISTRY) else R.build(with_state=False))
    by = {e['id']: e for e in reg['experiments']}
    for eid in ('D:D1', 'D:D2', 'D:D3'):
        if by[eid]['state'].get('live') or by[eid]['status'] == 'RUNNING':
            assert R.is_runnable(by[eid], reg) is False, eid
    # claims are atomic: a second scheduler cannot take a held job
    with tempfile.TemporaryDirectory() as tmp:
        st = Q.State(tmp)
        assert st.claim('j1', dict(pid=os.getpid(), gpu=1)) is True
        assert st.claim('j1', dict(pid=os.getpid(), gpu=2)) is False   # holder alive
        st.update('claims.json', 'j1', dict(pid=99999999, gpu=1))      # dead holder
        assert st.claim('j1', dict(pid=os.getpid(), gpu=2)) is True
    # GPU rules: a training needs a free GPU, an offline job spare memory
    assert Q.free_for_training(0) and Q.free_for_training(2000) and not Q.free_for_training(2001)
    assert Q.free_for_offline(16000, False) and not Q.free_for_offline(16000, True)
    assert not Q.free_for_offline(20000, False)
    assert set(C_G()) == {0, 1, 2, 5, 6}
    # launch commands: python entry, --resume and the GPU, numactl in front
    # 复用前面已加载或构造的登记表，避免要求本地存在历史输出。
    p200 = next(e for e in reg['experiments'] if e['id'] == 'ug:FLARE10:s1026:pool200')
    d0 = next(e for e in reg['experiments'] if e['id'] == 'D:D0')
    cmd = Q.train_command(p200, 5)
    assert cmd[0] == 'numactl' and cmd[1] == '--cpunodebind=1' and cmd[2] == R.PY
    assert cmd[cmd.index('--device') + 1] == 'cuda:5' and '--resume' in cmd
    assert cmd[cmd.index('--u_pool_sample') + 1] == 'random'
    cmd = Q.train_command(d0, 1)
    assert cmd[1] == '--cpunodebind=0' and cmd[cmd.index('--sgdyna_mode') + 1] == 'D0'
    assert cmd[cmd.index('--device') + 1] == 'cuda:1'
    # nothing in the scheduler / harness / registry ever signals a process:
    # the only os.kill is the existence probe with signal 0
    for name in ('semi/experiments/sgdyna_queue.py', 'semi/experiments/sgdyna/registry.py',
                 'semi/experiments/sgdyna_harness.py', 'semi/experiments/sgdyna/stochastic_interventions.py',
                 'scripts/run_sgdyna_queue.sh', 'scripts/run_sgdyna_dynamics.sh'):
        with open(os.path.join(PROJ, name)) as fh:
            src = fh.read()
        hits = re.findall(r'os\.kill\(int\(pid\), 0\)|kill -0|os\.kill\(|\.kill\(|\.terminate\(|'
                          r'\bpkill\b|\bkillall\b|\bkill\s+-\w+', src)
        bad = [h for h in hits if h not in ('os.kill(int(pid), 0)', 'kill -0')]
        assert not bad, (name, bad)           # existence probes only (signal 0)
    return ('a live training is claimed by nobody, claims are atomic, only free GPUs carry training, '
            'and no code path of the queue ever signals a process')


def C_G():
    return R.C.AUTHORISED_GPUS


def run_tests():
    return [test_paused_jobs_are_never_claimed(), test_running_jobs_are_untouched()]


if __name__ == '__main__':
    for msg in run_tests():
        print('PASS:', msg)
    print('test_sgdyna_queue: ALL PASS')
