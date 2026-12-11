import json
import os
import socket
import subprocess
from datetime import datetime, timedelta, timezone


BEIJING_TZ = timezone(timedelta(hours=8), name='Asia/Shanghai')


def beijing_now():
    return datetime.now(BEIJING_TZ)


def format_beijing_time(dt=None, fmt='%Y-%m-%d %H:%M:%S'):
    if dt is None:
        dt = beijing_now()
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING_TZ)
    else:
        dt = dt.astimezone(BEIJING_TZ)
    return dt.strftime(fmt)


def beijing_timestamp_from_epoch(epoch_seconds, fmt='%Y-%m-%d %H:%M:%S'):
    return datetime.fromtimestamp(epoch_seconds, BEIJING_TZ).strftime(fmt)


def beijing_isoformat(timespec='seconds'):
    return beijing_now().isoformat(timespec=timespec)


def get_cpu_info():
    cpu_name = 'unknown'
    try:
        with open('/proc/cpuinfo', 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    cpu_name = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass

    return {
        'name': cpu_name,
        'logical_cores': os.cpu_count() or 0,
    }


def get_gpu_info(torch_module):
    if not torch_module.cuda.is_available():
        return {'count': 0, 'names': []}

    return {
        'count': torch_module.cuda.device_count(),
        'names': [
            torch_module.cuda.get_device_name(i)
            for i in range(torch_module.cuda.device_count())
        ],
    }


def build_crf_summary(
    task,
    dataset,
    experiment,
    epochs,
    labeled_batch_size,
    unlabeled_batch_size,
    total_batch_size,
    train_iterations_per_epoch,
    total_iterations,
    input_crop_size,
    confidence_threshold,
    params_million,
    torch_module,
):
    return {
        'task': task,
        'dataset': dataset,
        'experiment': experiment,
        'reporting': {
            'purpose': 'Transparency around computational resources for the main result.',
            'report_scope': 'Main-result reproduction compute, not total development compute.',
            'hardware_policy': 'Report the primary hardware configuration if the environment is mixed.',
            'estimation_policy': 'Approximate values are acceptable when exact accounting is unavailable.',
            'wandb_logs_included': False,
        },
        'hardware': {
            'gpu': get_gpu_info(torch_module),
            'cpu': get_cpu_info(),
        },
        'setup': {
            'epochs': epochs,
            'batch_size_labeled': labeled_batch_size,
            'batch_size_unlabeled': unlabeled_batch_size,
            'total_batch_size': total_batch_size,
            'train_iterations_per_epoch': train_iterations_per_epoch,
            'total_iterations': total_iterations,
            'input_crop_size': input_crop_size,
            'confidence_threshold': confidence_threshold,
            'params_million': params_million,
        },
        'runtime': {
            'resume_from_checkpoint': False,
            'completed_epochs': 0,
            'total_train_time_sec': 0.0,
            'avg_epoch_time_sec': 0.0,
            'last_epoch_time_sec': 0.0,
            'throughput_samples_per_sec': 0.0,
            'peak_gpu_mem_gb': 0.0,
            'gpu_hours_estimate': 0.0,
            'samples_processed_estimate': 0,
        },
        'best_metrics': {
            'mDice': 0.0,
            'mDice_ema': 0.0,
            'best_epoch': 0,
            'best_epoch_ema': 0,
        },
    }


def _sanitize_run_stamp_name(name):
    if not name:
        return 'default'
    return str(name).replace('/', '_').replace('\\', '_')


def _get_git_commit(project_root):
    if not project_root:
        return 'unavailable'
    try:
        return subprocess.check_output(
            ['git', '-C', project_root, 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or 'unavailable'
    except (OSError, subprocess.SubprocessError):
        return 'unavailable'


def _get_file_timestamp(file_path):
    if not file_path:
        return 'unknown'
    try:
        return beijing_timestamp_from_epoch(os.path.getmtime(file_path))
    except OSError:
        return 'unknown'


def format_run_stamp(
    method_name,
    experiment,
    checkpoint_root,
    dataset=None,
    seed=None,
    device=None,
    cuda_visible_devices=None,
    config_path=None,
    cp_path=None,
    method_file=None,
    project_root=None,
):
    run_time = format_beijing_time()
    hostname = socket.gethostname()
    pid = os.getpid()
    git_commit = _get_git_commit(project_root)
    code_stamp = _get_file_timestamp(method_file)

    lines = [
        '========================================',
        f'Run Time (Beijing): {run_time}',
        f'Hostname: {hostname}',
        f'PID: {pid}',
        f'Method: {method_name}',
        f'Exp: {experiment or "default"}',
        f'Checkpoint Root: {checkpoint_root}',
    ]
    if dataset is not None:
        lines.append(f'Dataset: {dataset}')
    if seed is not None:
        lines.append(f'Seed: {seed}')
    if device is not None:
        lines.append(f'Device: {device}')
    if cuda_visible_devices is not None:
        lines.append(f'CUDA_VISIBLE_DEVICES: {cuda_visible_devices}')
    if config_path is not None:
        lines.append(f'Config Path: {config_path}')
    if cp_path is not None:
        lines.append(f'Checkpoint Exp Path: {cp_path}')
    lines.extend(
        [
            f'Git Commit: {git_commit}',
            f'Code Stamp (Beijing): {code_stamp}',
            f'Method File: {method_file or "unknown"}',
            '========================================',
        ]
    )
    return '\n'.join(lines)


def write_run_stamp(
    checkpoint_root,
    method_name,
    experiment,
    dataset=None,
    seed=None,
    device=None,
    cuda_visible_devices=None,
    config_path=None,
    cp_path=None,
    method_file=None,
    project_root=None,
):
    run_stamp_dir = os.path.join(checkpoint_root, 'run_stamp_logs', method_name)
    os.makedirs(run_stamp_dir, exist_ok=True)
    run_stamp_path = os.path.join(
        run_stamp_dir, f'{_sanitize_run_stamp_name(experiment)}.log'
    )
    run_stamp_text = format_run_stamp(
        method_name=method_name,
        experiment=experiment,
        checkpoint_root=checkpoint_root,
        dataset=dataset,
        seed=seed,
        device=device,
        cuda_visible_devices=cuda_visible_devices,
        config_path=config_path,
        cp_path=cp_path,
        method_file=method_file,
        project_root=project_root,
    )
    with open(run_stamp_path, 'a', encoding='utf-8') as f:
        f.write(run_stamp_text)
        f.write('\n')

    return run_stamp_path, run_stamp_text


def mark_crf_resume(summary, confidence_threshold=None):
    if confidence_threshold is not None:
        summary['setup']['confidence_threshold'] = float(confidence_threshold)
    summary['runtime']['resume_from_checkpoint'] = True


def update_crf_epoch_metrics(
    summary,
    completed_epochs,
    total_train_time_sec,
    epoch_time_sec,
    throughput_samples_per_sec,
    peak_gpu_mem_gb,
    best_mdice,
    best_mdice_ema,
    best_epoch,
    best_epoch_ema,
):
    summary['runtime']['completed_epochs'] = completed_epochs
    summary['runtime']['total_train_time_sec'] = round(total_train_time_sec, 2)
    summary['runtime']['avg_epoch_time_sec'] = round(
        total_train_time_sec / max(completed_epochs, 1), 2
    )
    summary['runtime']['last_epoch_time_sec'] = round(epoch_time_sec, 2)
    summary['runtime']['throughput_samples_per_sec'] = round(
        throughput_samples_per_sec, 2
    )
    summary['runtime']['peak_gpu_mem_gb'] = round(
        max(summary['runtime']['peak_gpu_mem_gb'], peak_gpu_mem_gb), 3
    )
    gpu_count = summary.get('hardware', {}).get('gpu', {}).get('count', 0)
    summary['runtime']['gpu_hours_estimate'] = round(
        (total_train_time_sec / 3600.0) * gpu_count, 3
    )
    summary['runtime']['samples_processed_estimate'] = int(
        completed_epochs
        * summary.get('setup', {}).get('train_iterations_per_epoch', 0)
        * summary.get('setup', {}).get('total_batch_size', 0)
    )
    summary['best_metrics']['mDice'] = round(best_mdice, 4)
    summary['best_metrics']['mDice_ema'] = round(best_mdice_ema, 4)
    summary['best_metrics']['best_epoch'] = best_epoch
    summary['best_metrics']['best_epoch_ema'] = best_epoch_ema


def write_crf_summary(file_path, summary):
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)


def _format_gpu_names(gpu_info):
    names = gpu_info.get('names', [])
    if not names:
        return 'N/A'
    return ', '.join(names)


def _format_bool(value):
    return 'Yes' if value else 'No'


def _format_crop_size(crop_size):
    if isinstance(crop_size, (list, tuple)):
        return ' x '.join(str(v) for v in crop_size)
    return str(crop_size)


def format_crf_form_prefill(summary):
    reporting = summary.get('reporting', {})
    metric_labels = summary.get('metric_labels', {})
    hardware = summary.get('hardware', {})
    gpu_info = hardware.get('gpu', {})
    cpu_info = hardware.get('cpu', {})
    setup = summary.get('setup', {})
    runtime = summary.get('runtime', {})
    best_metrics = summary.get('best_metrics', {})
    gpu_names = _format_gpu_names(gpu_info)
    primary_metric_label = metric_labels.get('primary', 'mDice')
    secondary_metric_label = metric_labels.get('secondary', 'EMA mDice')

    lines = [
        '# CVPR CRF Prefill Template',
        '',
        'This file is an auto-generated prefill template for CVPR CRF completion.',
        'It focuses on the primary hardware profile and the compute used for reproducing the main result.',
        '',
        '## Auto-Collected Summary',
        '',
        '| Item | Value |',
        '| --- | --- |',
        f"| Task | {summary.get('task', 'N/A')} |",
        f"| Dataset | {summary.get('dataset', 'N/A')} |",
        f"| Experiment | {summary.get('experiment', 'N/A')} |",
        f"| Report Scope | {reporting.get('report_scope', 'N/A')} |",
        f"| Resume From Checkpoint | {_format_bool(runtime.get('resume_from_checkpoint', False))} |",
        f"| GPU Count | {gpu_info.get('count', 0)} |",
        f"| GPU Model | {gpu_names} |",
        f"| CPU Model | {cpu_info.get('name', 'N/A')} |",
        f"| CPU Logical Cores | {cpu_info.get('logical_cores', 0)} |",
        f"| Parameters (M) | {setup.get('params_million', 0.0)} |",
        f"| Epochs | {setup.get('epochs', 0)} |",
        f"| Batch Size (Labeled / Unlabeled / Total) | {setup.get('batch_size_labeled', 0)} / {setup.get('batch_size_unlabeled', 0)} / {setup.get('total_batch_size', 0)} |",
        f"| Input Crop Size | {_format_crop_size(setup.get('input_crop_size', 'N/A'))} |",
        f"| Confidence Threshold | {setup.get('confidence_threshold', 0.0)} |",
        f"| Train Iterations per Epoch | {setup.get('train_iterations_per_epoch', 0)} |",
        f"| Total Iterations | {setup.get('total_iterations', 0)} |",
        f"| Completed Epochs | {runtime.get('completed_epochs', 0)} |",
        f"| Total Train Time (s) | {runtime.get('total_train_time_sec', 0.0)} |",
        f"| Avg Epoch Time (s) | {runtime.get('avg_epoch_time_sec', 0.0)} |",
        f"| Last Epoch Time (s) | {runtime.get('last_epoch_time_sec', 0.0)} |",
        f"| Throughput (samples/s) | {runtime.get('throughput_samples_per_sec', 0.0)} |",
        f"| Peak GPU Memory (GB) | {runtime.get('peak_gpu_mem_gb', 0.0)} |",
        f"| Estimated GPU Hours | {runtime.get('gpu_hours_estimate', 0.0)} |",
        f"| Estimated Samples Processed | {runtime.get('samples_processed_estimate', 0)} |",
        f"| Best {primary_metric_label} | {best_metrics.get('mDice', 0.0)} |",
        f"| Best {secondary_metric_label} | {best_metrics.get('mDice_ema', 0.0)} |",
        f"| Best Epoch ({primary_metric_label} / {secondary_metric_label}) | {best_metrics.get('best_epoch', 0)} / {best_metrics.get('best_epoch_ema', 0)} |",
        '',
        '## CRF Filling Notes',
        '',
        '- Section 1 and Section 5 are mandatory in CVPR CRF; the remaining sections are optional.',
        '- This template mainly supports Section 1 and the main-result part of Section 2.',
        '- If your environment is heterogeneous, report the primary hardware configuration and describe the mixed setup in comments.',
        '- If exact values are unavailable, the reported runtime-derived values can be used as reasonable estimates.',
        '- W&B logs are not included by default in this project and should be reported separately only if you decide to submit them.',
        '- The CRF concerns transparency only and does not affect peer review or paper acceptance.',
        '',
        '## Section 1 Prefill',
        '',
        '| CRF Field | Suggested Content |',
        '| --- | --- |',
        f"| Primary GPU configuration | {gpu_info.get('count', 0)} x {gpu_names} |",
        f"| Primary CPU configuration | {cpu_info.get('name', 'N/A')} |",
        f"| CPU logical cores | {cpu_info.get('logical_cores', 0)} |",
        f"| Mixed environment note | {reporting.get('hardware_policy', 'N/A')} |",
        '',
        '## Section 2 Prefill',
        '',
        '| CRF Field | Suggested Content |',
        '| --- | --- |',
        f"| Task category / main result | {summary.get('task', 'N/A')} on {summary.get('dataset', 'N/A')} |",
        f"| Compute scope | {reporting.get('report_scope', 'N/A')} |",
        f"| Total training time | {runtime.get('total_train_time_sec', 0.0)} seconds |",
        f"| Estimated GPU hours | {runtime.get('gpu_hours_estimate', 0.0)} GPU-hours |",
        f"| Peak memory | {runtime.get('peak_gpu_mem_gb', 0.0)} GB |",
        f"| Throughput | {runtime.get('throughput_samples_per_sec', 0.0)} samples/s |",
        f"| Parameter count | {setup.get('params_million', 0.0)}M |",
        f"| Reproducibility note | Training ran for {setup.get('epochs', 0)} epochs and {setup.get('total_iterations', 0)} total iterations. |",
        '',
        '## Section 3 Optional Placeholders',
        '',
        '- Total development compute: not tracked automatically in the current training script.',
        '- Failed runs / ablations / tuning cost: add manually if you want to report full development compute.',
        '- Additional machines or cloud credits: add manually if relevant.',
        '',
        '## Section 5 Suggested Comments',
        '',
        f"- Hardware reporting policy: {reporting.get('hardware_policy', 'N/A')}",
        f"- Estimation policy: {reporting.get('estimation_policy', 'N/A')}",
        f"- W&B logs included: {_format_bool(reporting.get('wandb_logs_included', False))}",
        '- Save the original PDF directly after filling the CRF; do not flatten or print-to-PDF before submission.',
        '',
    ]
    return '\n'.join(lines)


def format_paper_compute_appendix(summary):
    metric_labels = summary.get('metric_labels', {})
    hardware = summary.get('hardware', {})
    gpu_info = hardware.get('gpu', {})
    cpu_info = hardware.get('cpu', {})
    setup = summary.get('setup', {})
    runtime = summary.get('runtime', {})
    best_metrics = summary.get('best_metrics', {})
    gpu_names = _format_gpu_names(gpu_info)
    primary_metric_label = metric_labels.get('primary', 'mDice')
    secondary_metric_label = metric_labels.get('secondary', 'EMA mDice')

    lines = [
        '# Paper Compute Appendix',
        '',
        'This file is an auto-generated compute appendix draft for supplementary material or appendix sections.',
        '',
        '## Compute Table',
        '',
        '| Item | Value |',
        '| --- | --- |',
        f"| Hardware | {gpu_info.get('count', 0)} x {gpu_names}; CPU: {cpu_info.get('name', 'N/A')} |",
        f"| CPU logical cores | {cpu_info.get('logical_cores', 0)} |",
        f"| Parameters | {setup.get('params_million', 0.0)}M |",
        f"| Training schedule | {setup.get('epochs', 0)} epochs, {setup.get('total_iterations', 0)} iterations |",
        f"| Batch size | labeled {setup.get('batch_size_labeled', 0)}, unlabeled {setup.get('batch_size_unlabeled', 0)}, total {setup.get('total_batch_size', 0)} |",
        f"| Input crop size | {_format_crop_size(setup.get('input_crop_size', 'N/A'))} |",
        f"| Runtime | {runtime.get('total_train_time_sec', 0.0)} s total, {runtime.get('avg_epoch_time_sec', 0.0)} s/epoch |",
        f"| Efficiency | {runtime.get('throughput_samples_per_sec', 0.0)} samples/s, {runtime.get('gpu_hours_estimate', 0.0)} GPU-hours |",
        f"| Memory | {runtime.get('peak_gpu_mem_gb', 0.0)} GB peak |",
        f"| Samples processed | {runtime.get('samples_processed_estimate', 0)} |",
        f"| Final performance | {primary_metric_label} {best_metrics.get('mDice', 0.0)}, {secondary_metric_label} {best_metrics.get('mDice_ema', 0.0)} |",
        '',
        '## Suggested Appendix Text',
        '',
        (
            f"We report compute information for transparency and reproducibility. "
            f"The main-result training run used {gpu_names} "
            f"({gpu_info.get('count', 0)} GPU(s)) with CPU {cpu_info.get('name', 'N/A')} "
            f"({cpu_info.get('logical_cores', 0)} logical cores). "
            f"The training configuration used {setup.get('epochs', 0)} epochs, total batch size "
            f"{setup.get('total_batch_size', 0)}, and {setup.get('total_iterations', 0)} total iterations. "
            f"The total training time was {runtime.get('total_train_time_sec', 0.0)} seconds, "
            f"the average epoch time was {runtime.get('avg_epoch_time_sec', 0.0)} seconds, "
            f"the measured throughput was {runtime.get('throughput_samples_per_sec', 0.0)} samples/s, "
            f"the estimated GPU usage was {runtime.get('gpu_hours_estimate', 0.0)} GPU-hours, "
            f"and the peak GPU memory usage was {runtime.get('peak_gpu_mem_gb', 0.0)} GB. "
            f"The model contains {setup.get('params_million', 0.0)}M parameters. "
            f"This report summarizes the primary hardware configuration and the compute used for reproducing the main result rather than the full development budget."
        ),
        '',
    ]
    return '\n'.join(lines)


def write_crf_form_prefill(file_path, summary):
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(format_crf_form_prefill(summary))


def write_paper_compute_appendix(file_path, summary):
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(format_paper_compute_appendix(summary))
