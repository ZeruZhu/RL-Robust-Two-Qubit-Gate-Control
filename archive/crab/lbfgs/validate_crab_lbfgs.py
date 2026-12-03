#!/usr/bin/env python
"""Replay the two published diagnostic cases and check the CNOT path."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import yaml
from crab_lbfgs import run_sample,load_reference,save_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--su4-config',type=Path,required=True)
    p.add_argument('--cnot-config',type=Path,required=True)
    p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    tasks=[];expected={}
    with (args.diagnostic/'results.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['basis_size'])==2:
                expected[int(row['seed'])]=row
    for setting,path in [('su4',args.su4_config),('cnot',args.cnot_config)]:
        config=yaml.safe_load(path.read_text());crab=load_reference(config['reference_root'])
        contexts=crab.read_contexts(config['context_file'],2)
        config['crab']['iterations']=30 if setting=='su4' else 5
        config['crab']['eval_episodes']=2
        config['output_dir']=str(args.output/setting)
        fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        tasks.extend((setting,(i,c,config,fingerprint)) for i,c in enumerate(contexts))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(run_sample,task):setting for setting,task in tasks}
        for future in as_completed(futures):
            result=future.result();setting=futures[future]
            if setting=='su4':
                reference=expected[result['seed']]
                for ours,old in [('objective_average_gate_fidelity','lbfgs_robust_fidelity'),('average_gate_fidelity','lbfgs_heldout_fidelity')]:
                    np.testing.assert_allclose(result[ours],float(reference[old]),atol=2e-7,rtol=0)
                assert result['completed_updates']==30
            assert result['objective_average_gate_fidelity']>result['initial_objective_average_gate_fidelity']
            rows.append(dict(setting=setting,**result))
            print(setting,result['seed'],result['objective_average_gate_fidelity'],flush=True)
    save_json(args.output/'validation.json',dict(passed=True,cases=rows,
        note='SU(4): both 30-update diagnostic objectives and held-out fidelities reproduced within 2e-7; CNOT: five-update smoke test with per-task gradient and strict replay checks.'))


if __name__=='__main__':
    main()
