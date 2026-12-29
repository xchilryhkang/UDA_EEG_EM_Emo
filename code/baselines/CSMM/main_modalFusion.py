"""Train and test CSMM on SEED-IV under code/protocols/protocol_v1.md.

One run = align EEG, align EM, train the fusion network, predict the test clips of the target.
Finished runs are skipped, so the same command resumes an interrupted experiment.

  python main_modalFusion.py --arms U --modes inductive
  python main_modalFusion.py --smoke --targets 1 --folds A --sessions 1 --seeds 0
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import seed4_data as sd
from main_SANN_IV import aligned_features, train_alignment
from modalFusionModels.contrastiveModel_IV import EFCL_seed_final
from subjectAlignedModels.SANN import SANN, weight_init
from subjectAlignedModels.SANN_eye import SANN_eye

HERE = Path(__file__).resolve().parent
NETS = {'eeg': SANN, 'eye': SANN_eye}


def train_fusion(model, eeg, eye, idx, labels, config):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{'params': [p for p in params if p.ndim > 1], 'weight_decay': config['weight_decay']},
         {'params': [p for p in params if p.ndim <= 1], 'weight_decay': 0.}], lr=config['lr'], fused=True)
    batch_size = config['batch_size']
    n_used = len(labels) // batch_size * batch_size  # drop the last partial batch, the queue needs full ones
    model.train()
    for epoch in range(config['epochs']):
        for b in torch.randperm(len(labels), device=labels.device)[:n_used].split(batch_size):
            loss_contrast, loss_match, loss_class, _ = model(eeg[b], eye[b], idx=idx[b], labels=labels[b])
            loss = config['contrast_weight'] * loss_contrast + loss_match + loss_class
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def run_once(data, key, config, device):
    """Returns (probabilities on the test windows, their row numbers, models to save)."""
    src, _, tgt_unl, tgt_test, test_rows = sd.build_splits(data, key)  # fixed epochs: src_val is not needed
    torch.manual_seed(key.seed)
    np.random.seed(key.seed)
    tensor = lambda x: torch.as_tensor(x, device=device)
    x_src = {'eeg': src.X_eeg, 'eye': src.X_eye}
    x_unl = {'eeg': tgt_unl.X_eeg, 'eye': tgt_unl.X_eye}
    x_test = {'eeg': tgt_test.X_eeg, 'eye': tgt_test.X_eye}
    subjects = np.unique(src.subject)

    nets, src_latent, test_latent, tgt_stats = {}, {}, {}, {}
    for m in ('eeg', 'eye'):
        net = NETS[m]()
        net.apply(weight_init)
        nets[m] = train_alignment(net.to(device), [tensor(x_src[m][src.subject == p]) for p in subjects],
                                  [tensor(src.y[src.subject == p]) for p in subjects], tensor(x_unl[m]),
                                  config['align'])
        latent = lambda x: aligned_features(nets[m], tensor(x)).cpu().numpy()
        # per-person z-score of the aligned features; the target statistics come from TGT_UNL only
        z = latent(x_src[m])
        seen = src.eye_mask if m == 'eye' else np.ones(len(z), bool)
        for p in subjects:
            own = src.subject == p
            z[own] = sd.zscore_apply(z[own], sd.zscore_stats(z[own & seen]))
        z_unl = latent(x_unl[m])
        tgt_stats[m] = sd.zscore_stats(z_unl[tgt_unl.eye_mask] if m == 'eye' else z_unl)
        src_latent[m] = tensor(z)
        test_latent[m] = tensor(sd.zscore_apply(latent(x_test[m]), tgt_stats[m]))

    pair_id = np.arange(len(src)) if config['pairing'] == 'window' else src.trial
    fusion = EFCL_seed_final(config={**config['fusion'], 'eeg_dim': 128, 'eye_dim': 256}).to(device)
    train_fusion(fusion, src_latent['eeg'], src_latent['eye'], tensor(pair_id.astype(np.int64)), tensor(src.y),
                 config['fusion'])

    with torch.no_grad():
        # each head already sums to 1, so this is the L1-normalised sum of the three heads
        log_probs = [fusion.model_testforward(test_latent['eeg'], test_latent['eye'])]
        log_probs += [nets[m](input_data=tensor(x_test[m]), alpha=0)[0] for m in nets]
        proba = (sum(lp.exp() for lp in log_probs) / 3).cpu().numpy()
    state = {'fusion': {k: v.cpu() for k, v in fusion.state_dict().items() if not k.endswith('_queue')},
             'target_stats': {m: [torch.as_tensor(a) for a in s] for m, s in tgt_stats.items()},
             **{m: {k: v.cpu() for k, v in net.state_dict().items()} for m, net in nets.items()}}
    return proba, test_rows, state


def code_hash():
    h = hashlib.sha256()
    for f in sorted(HERE.rglob('*.py')):
        h.update(f.relative_to(HERE).as_posix().encode() + f.read_bytes())
    return h.hexdigest()[:16]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(HERE / 'configs' / 'eeg_eye.yaml'))
    ap.add_argument('--data-dir', default=str(sd.DATA_DIR))
    ap.add_argument('--exp', default='csmm_seed4')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--pairing', choices=['window', 'clip'], help='overrides the config')
    ap.add_argument('--arms', nargs='+', default=['U'], choices=sd.ARMS)
    ap.add_argument('--modes', nargs='+', default=['inductive'], choices=sd.MODES)
    ap.add_argument('--sessions', nargs='+', type=int, default=sd.SESSIONS)
    ap.add_argument('--targets', nargs='+', type=int, default=sd.TARGETS)
    ap.add_argument('--folds', nargs='+', default=sd.FOLDS, choices=sd.FOLDS)
    ap.add_argument('--seeds', nargs='+', type=int, default=sd.SEEDS)
    ap.add_argument('--shard', default='1/1', help='i/n: do every n-th run, to split work over machines')
    ap.add_argument('--jobs', type=int, default=1, help='number of parallel processes on this machine')
    ap.add_argument('--smoke', action='store_true', help='2 epochs per stage, saved under <exp>_smoke')
    ap.add_argument('--no-save-model', action='store_true')
    args = ap.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.pairing:
        config['pairing'] = args.pairing
    if args.smoke:
        args.exp += '_smoke'
        config['align']['epochs'] = config['fusion']['epochs'] = 2
    method = 'csmm' if config['pairing'] == 'window' else 'csmm_clip'

    out_dir, res_dir = sd.CODE_DIR / 'outputs' / args.exp, sd.CODE_DIR / 'results' / args.exp
    for d in (out_dir / 'parts', out_dir / 'models', res_dir):
        d.mkdir(parents=True, exist_ok=True)
    # one experiment folder holds one configuration per method
    cfg_file = res_dir / f'config_{method}.json'
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != config:
        raise SystemExit(f'{cfg_file} holds a different configuration: use another --exp')
    if not cfg_file.exists():
        cfg_file.write_text(json.dumps(config, indent=1))

    if args.jobs > 1:  # each child takes one shard; seeds are set per run, so results do not depend on --jobs
        if args.shard != '1/1':
            raise SystemExit('use either --jobs or --shard')
        children = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], '--jobs', '1',
                                      '--shard', f'{i}/{args.jobs}']) for i in range(1, args.jobs + 1)]
        failed = sum(c.wait() != 0 for c in children)
        raise SystemExit(f'{failed} of {args.jobs} processes failed; run the same command to resume' if failed else 0)

    data = sd.Seed4(args.data_dir)
    shard, n_shards = map(int, args.shard.split('/'))
    keys = list(sd.iter_keys(method, args.arms, args.modes, args.sessions, args.targets, args.folds, args.seeds))
    keys = keys[shard - 1::n_shards]
    todo = [k for k in keys if not (out_dir / 'parts' / f'{k.stem}.parquet').exists()]
    print(f'{len(keys)} runs, {len(keys) - len(todo)} already done, device {args.device}', flush=True)
    version = dict(code_sha256=code_hash(), torch=torch.__version__, numpy=np.__version__,
                   python=platform.python_version(),
                   device=torch.cuda.get_device_name() if args.device.startswith('cuda') else args.device)
    for n, key in enumerate(todo, 1):
        start = time.time()
        proba, rows, state = run_once(data, key, config, args.device)
        seconds = time.time() - start
        part = pd.DataFrame({**asdict(key), 'row': rows, 'trial': data.trial[rows], 'label': data.y[rows]})
        part[['p0', 'p1', 'p2', 'p3']] = proba
        if not args.no_save_model:
            torch.save(state, out_dir / 'models' / f'{key.stem}.pt')
        with open(res_dir / f'runs_{shard}of{n_shards}.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({**asdict(key), 'config': config, 'seconds': round(seconds, 1), **version}) + '\n')
        tmp = out_dir / 'parts' / f'{key.stem}.tmp'
        part.to_parquet(tmp, index=False)
        tmp.replace(tmp.with_suffix('.parquet'))  # a part file exists only for a finished run
        print(f'[{n}/{len(todo)}] {key.stem}  {seconds:.0f}s', flush=True)
