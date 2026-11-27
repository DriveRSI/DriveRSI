import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
AGENT = Path(__file__).resolve().parent / 'navsim_v2_agent'
DATA = Path(os.environ.get('DRIVERSI_DATA', str(CODE / 'data')))
RUNS = Path(os.environ.get('DRIVERSI_RUNS', str(CODE / 'runs')))
OFFICIAL = Path(os.environ['NAVSIM_V2_ROOT'])
MODEL = Path(os.environ['EPDMS_MODEL'])
RUN = os.environ.get('EPDMS_RUN', 'epdms')
GPUS = os.environ.get('EPDMS_GPUS', '0,1,2,3,4,5,6,7')
RAW = Path(os.environ['OPENSCENE_DATA_ROOT'])
SYNTH = Path(os.environ.get('NAVHARD_SYNTHETIC', str(RAW / 'navhard_two_stage')))

def trajectories(path, expected):
    import numpy as np
    rows, ids = {}, set()
    before = path.stat()
    with path.open(encoding='utf-8') as f:
        for no, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            token, i = r['scene_token'], r['index']
            if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', token) or token in rows:
                raise ValueError(f'{path}:{no}: invalid/duplicate token')
            if type(i) is not int or i in ids or not 0 <= i < expected:
                raise ValueError(f'{path}:{no}: invalid/duplicate index')
            a = np.asarray(r['trajectory'], dtype=np.float32)
            if a.shape != (8, 3) or not np.isfinite(a).all():
                raise ValueError(f'{path}:{no}: invalid trajectory')
            rows[token] = a
            ids.add(i)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'{path}: file changed while reading')
    if len(rows) != expected:
        raise ValueError(f'{path}: {len(rows)}/{expected}, incomplete; not rescored')
    return rows

def convert(rows, out):
    import numpy as np
    out.mkdir(exist_ok=True)
    extra = {p.stem for p in out.glob('*.npy')} - set(rows)
    if extra:
        raise ValueError(f'{out}: unexpected NPY files, stopping')
    for token, a in rows.items():
        p = out / (token + '.npy')
        if p.exists():
            if not np.array_equal(np.load(p, allow_pickle=False), a):
                raise ValueError(f'{p}: existing contents differ, not overwritten')
        else:
            tmp = p.with_suffix('.npy.partial')
            with tmp.open('wb') as f:
                np.save(f, a, allow_pickle=False)
            os.replace(tmp, p)
        if not np.array_equal(np.load(p, allow_pickle=False), a):
            raise ValueError(f'{p}: readback mismatch')

def execute(cmd, cwd, env, log):
    print('\nRUN:', ' '.join(map(str, cmd)), flush=True)
    with log.open('a', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            print(line, end='', flush=True)
            f.write(line)
            f.flush()
        rc = p.wait()
    if rc:
        raise RuntimeError(f'exit={rc}; see {log}')

def result(csv_path, tokens, two_stage):
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    summaries = {'average_all_frames', 'extended_pdm_score_stage_one',
                 'extended_pdm_score_stage_two', 'extended_pdm_score_combined'}
    scenes = [r for r in rows if r.get('token') not in summaries]
    valid = lambda r: str(r.get('valid', '')).strip().lower() in ('true', '1', '1.0')
    if len(scenes) != len(tokens) or {r.get('token') for r in scenes} != set(tokens):
        raise ValueError('official CSV scene set differs from predictions')
    failures = sum(not valid(r) for r in scenes)
    if failures or any(not math.isfinite(float(r['score'])) for r in scenes):
        raise ValueError(f'official scoring has failures/nonfinite scores: invalid={failures}')
    key = 'extended_pdm_score_combined' if two_stage else 'average_all_frames'
    selected = [r for r in rows if r.get('token') == key]
    if len(selected) != 1 or not valid(selected[0]) or not math.isfinite(float(selected[0]['score'])):
        raise ValueError(f'missing/invalid official aggregate: {key}')
    s = float(selected[0]['score'])
    print(f'\nCOMPLETE: {len(scenes)} valid scenes, 0 failed; EPDMS={s:.6f} ({s*100:.4f})')
    print('Official CSV:', csv_path)

def install_agent():
    targets = {AGENT / 'npy_trajectory_agent.py': OFFICIAL / 'navsim/agents/npy_trajectory_agent.py',
               AGENT / 'npy_trajectory_agent.yaml': OFFICIAL / 'navsim/planning/script/config/common/agent/npy_trajectory_agent.yaml'}
    for source, target in targets.items():
        if not target.exists():
            target.write_bytes(source.read_bytes())
            print(f'installed {target}', flush=True)
        elif target.read_bytes() != source.read_bytes():
            raise SystemExit(f'{target} differs from {source}; remove it so that this script installs its own copy')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['navtest', 'navhard'])
    p.add_argument('n', type=int, choices=[1, 8])
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    if args.workers < 1:
        raise ValueError('workers must be positive')
    hard = args.split == 'navhard'
    expected = 5912 if hard else 12146
    dataset = DATA / ('navsim_navhard_two_stage' if hard else 'navsim_navtest')
    cache = Path(os.environ.get('EPDMS_METRIC_CACHE', str(DATA / f'metric_cache_{args.split}_v2')))
    entry = OFFICIAL / 'navsim/planning/script' / ('run_pdm_score.py' if hard else 'run_pdm_score_one_stage.py')
    tag = f'{args.split}_n{args.n}' + ('_sde_eta0.5' if args.n == 8 else '')
    job_root = RUNS / 'epdms' / RUN / tag
    needed = [MODEL, dataset, cache / 'metadata', entry, RAW / 'maps', RAW / 'navsim_logs/test']
    if hard:
        needed += [SYNTH / 'synthetic_scene_pickles', SYNTH / 'sensor_blobs']
    for x in needed:
        if not x.exists():
            raise FileNotFoundError(f'missing prerequisite: {x}')
    install_agent()
    count = sum(1 for x in dataset.glob('sample_*.pkl') if x.is_file())
    if count != expected:
        raise ValueError(f'{dataset}: {count} samples, expected {expected}')
    job_root.mkdir(parents=True, exist_ok=True)
    with (job_root / '.job.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('same job already running; not starting twice')
        out = job_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir()
        name = 'n8_sde_seed0.jsonl' if args.n == 8 else 'n1_seed0.jsonl'
        source = out / name
        print('FRESH inference; no old trajectories reused. Output:', out, flush=True)
        env = dict(os.environ)
        env.update(OPENSCENE_DATA_ROOT=str(RAW), NUPLAN_MAPS_ROOT=str(RAW / 'maps'),
                   NUPLAN_MAP_VERSION='nuplan-maps-v1.0', TOKENIZERS_PARALLELISM='false',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        inference_env = dict(env, PYTHONPATH=f'{CODE}:{CODE}/src', CUDA_VISIBLE_DEVICES=GPUS)
        cmd = [sys.executable, '-u', '-m', 'src.navsim.eval', '--mode', 'wam' if args.n == 1 else 'vm',
               '--dataset-path', str(dataset), '--checkpoint', str(MODEL), '--output', str(source),
               '--num-gpus', str(len(GPUS.split(','))), '--seed', '0']
        if args.n == 8:
            cmd += ['--num-candidates', '8', '--candidate-sampler', 'sde', '--candidate-eta', '0.5',
                    '--candidate-sde-steps', '7']
        execute(cmd, CODE, inference_env, out / 'inference.log')
        rows = trajectories(source, expected)
        pred = out / 'pred_actions'
        convert(rows, pred)
        print(f'Validated {len(rows)} selected trajectories; source={source}', flush=True)
        (out / 'source.txt').write_text(f'checkpoint={MODEL}\nsource={source}\nN={args.n}\nseed=0\nsampler={"sde_eta0.5_last7" if args.n==8 else "ode"}\n', encoding='utf-8')
        score_env = dict(env, PYTHONPATH=str(OFFICIAL), CUDA_VISIBLE_DEVICES='',
                         NAVSIM_EXP_ROOT=str(out / 'official'), NAVSIM_DEVKIT_ROOT=str(OFFICIAL),
                         NAVSIM_PRED_ACTIONS_PATH=str(pred), RAY_ADDRESS='local',
                         RAY_TMPDIR=tempfile.mkdtemp(prefix='epdms_', dir='/tmp'))
        cmd = [sys.executable, '-u', str(entry),
               'train_test_split=navhard_two_stage' if hard else 'train_test_split=navtest',
               'agent=npy_trajectory_agent', f'agent.pred_actions_path={pred}', f'metric_cache_path={cache}',
               'worker=ray_distributed_no_torch', f'worker.threads_per_node={args.workers}',
               f'experiment_name={tag}']
        if hard:
            cmd += [f'synthetic_sensor_path={SYNTH}/sensor_blobs', f'synthetic_scenes_path={SYNTH}/synthetic_scene_pickles']
        else:
            cmd += ['traffic_agents=non_reactive']
        previous = {p: (p.stat().st_size, p.stat().st_mtime_ns)
                    for p in (out / 'official' / tag).glob('*/*.csv')}
        execute(cmd, OFFICIAL, score_env, out / 'score.log')
        files = sorted(p for p in (out / 'official' / tag).glob('*/*.csv')
                       if previous.get(p) != (p.stat().st_size, p.stat().st_mtime_ns))
        if not files:
            raise RuntimeError('official script returned without a new/updated CSV')
        result(files[-1], rows, hard)

if __name__ == '__main__':
    main()
