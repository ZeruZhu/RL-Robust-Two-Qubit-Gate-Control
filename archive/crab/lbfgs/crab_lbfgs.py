#!/usr/bin/env python
"""Robust fixed-Fourier CRAB with continuous adjoints and L-BFGS-B."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.optimize import minimize
import yaml
from continuous_adjoint import fidelity_gradient, projection_pullback


def load_reference(reference):
    source=Path(reference)/'source/scripts/crab'
    sys.path.insert(0,str(source))
    import crab
    if Path(crab.__file__).resolve().parent != source.resolve():
        raise RuntimeError('Must import the original frozen Fourier/dynamics implementation')
    return crab


def save_json(path, data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def validate_gradient(pulse, dynamics, settings, generators, nodes, weights, seed):
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),8831,pulse.k]))
    theta=rng.normal(0,.0005,pulse.shape)
    theta[11:,0] -= .02*pulse.base[11:]/pulse.scales[11:]
    theta=theta.ravel()
    value,grad=fidelity_gradient(dynamics,pulse.project(theta),nodes,weights,generators)
    grad=projection_pullback(pulse,theta,grad,settings['projection_fd_step'])
    checks=[]
    for _ in range(3):
        direction=rng.normal(size=pulse.dimension);direction/=np.linalg.norm(direction)
        eps=2e-5
        plus=dynamics.objective(pulse.project(theta+eps*direction),nodes,weights)[0]
        minus=dynamics.objective(pulse.project(theta-eps*direction),nodes,weights)[0]
        fd=(plus-minus)/(2*eps);adj=float(grad@direction)
        checks.append(dict(finite_difference=fd,adjoint=adj,absolute_error=abs(fd-adj)))
    direct=dynamics.objective(pulse.project(theta),nodes,weights)[0]
    report=dict(directional_checks=checks,forward_difference=abs(value-direct))
    if max(x['absolute_error'] for x in checks)>2e-5 or report['forward_difference']>2e-7:
        raise AssertionError(f'Gradient validation failed: {report}')
    return report


def optimize(pulse, dynamics, settings, generators, nodes, weights, trace_path):
    """Held-out noise is deliberately absent from the optimizer interface."""
    best=dict(value=-np.inf,theta=None)
    trace=[];calls=0
    started=time.perf_counter();cpu_started=time.process_time()
    def record(_):
        trace.append(dict(iteration=len(trace),objective_average_gate_fidelity=best['value'],
                          objective_gradient_calls=calls,optimizer_cpu_seconds=time.process_time()-cpu_started,
                          optimizer_seconds=time.perf_counter()-started))
        write_csv(trace_path,trace)
    def objective(theta):
        nonlocal calls
        value,grad=fidelity_gradient(dynamics,pulse.project(theta),nodes,weights,generators)
        grad=projection_pullback(pulse,theta,grad,settings['projection_fd_step'])
        if not np.isfinite(value) or not np.all(np.isfinite(grad)) or not .2-1e-7 <= value <= 1+1e-7:
            raise FloatingPointError('Invalid robust objective or gradient')
        calls+=1
        if value>best['value']:
            best.update(value=value,theta=np.array(theta).copy())
        if calls==1:
            record(None)
        return 1-value,-grad
    result=minimize(objective,np.zeros(pulse.dimension),jac=True,method='L-BFGS-B',callback=record,
                    options=dict(maxiter=settings['iterations'],maxls=settings['maxls'],maxcor=settings['maxcor'],
                                 ftol=settings['ftol'],gtol=settings['gtol'],maxfun=settings['maxfun']))
    if best['theta'] is None:
        raise RuntimeError('No valid pulse evaluated')
    assert np.all(np.diff([r['objective_average_gate_fidelity'] for r in trace])>=0)
    info=dict(scipy_status=int(result.status),scipy_message=str(result.message),converged=bool(result.success),
              completed_updates=int(result.nit),objective_gradient_calls=calls,
              optimizer_cpu_seconds=time.process_time()-cpu_started,optimizer_seconds=time.perf_counter()-started,
              initial_objective_average_gate_fidelity=trace[0]['objective_average_gate_fidelity'])
    return best,info


def run_sample(task):
    index,context,config,fingerprint=task
    started=time.perf_counter()
    crab=load_reference(config['reference_root'])
    settings,env=config['crab'],config['env_config']
    destination=Path(config['output_dir'])/'samples'/f'seed{context["seed"]}'
    destination.mkdir(parents=True,exist_ok=True)
    result_path=destination/'eval_result.json'
    if result_path.exists():
        old=json.loads(result_path.read_text())
        if old['config_fingerprint'] != fingerprint:
            raise ValueError('Existing task config fingerprint differs')
        return old
    rates=np.array([*env['noise']['relaxation_rates'],*env['noise']['dephasing_rates']],dtype=float)
    np.testing.assert_array_equal(context['noise'][2:],rates)
    pulse=crab.FourierPulse(context['analytic_coefficients'],env,settings['basis_size'],settings['basis_seed'],context['seed'])
    dynamics=crab.ContinuousDynamics(env,context['target'],pulse,settings)
    nodes,weights=crab.gaussian_ensemble(settings['detuning_std'],settings['robust_quadrature_order'])
    validation=validate_gradient(pulse,dynamics,settings,crab.PTM_CONTROLS,nodes,weights,context['seed'])
    save_json(destination/'gradient_validation.json',validation)
    best,info=optimize(pulse,dynamics,settings,crab.PTM_CONTROLS,nodes,weights,destination/'iteration_fidelity.csv')
    strict=crab.ContinuousDynamics(env,context['target'],pulse,dict(settings,rtol=1e-11,atol=1e-13,points_per_period=16))
    coefficients=pulse.project(best['theta'])
    objective,std=strict.objective(coefficients,nodes,weights)
    heldout,_=strict.objective(coefficients,context['noise'][None,:2],np.ones(1))
    initial,_=strict.objective(pulse.project(np.zeros(pulse.dimension)),context['noise'][None,:2],np.ones(1))
    regular_heldout,_=dynamics.objective(coefficients,context['noise'][None,:2],np.ones(1))
    replay_error=abs(objective-best['value']);kak_error=abs(initial-context['analytic_agf'])
    heldout_error=abs(heldout-regular_heldout)
    if max(replay_error,kak_error,heldout_error)>2e-7:
        raise AssertionError(f'Strict replay mismatch: objective={replay_error}, KAK={kak_error}, heldout={heldout_error}')
    np.savez_compressed(destination/'final_pulse.npz',raw_optimizer_coefficients=best['theta'],
                        fourier_coefficients=coefficients,angular_frequencies_per_segment=pulse.omega,
                        analytic_coefficients=context['analytic_coefficients'],target=context['target'],noise=context['noise'],
                        physical_scales=pulse.scales,waveform_kind='continuous_fourier')
    row=dict(episode=index,seed=context['seed'],method='robust_crab',optimizer=settings['optimizer'],
             basis_size=pulse.k,basis_seed=settings['basis_seed'],dimension=pulse.dimension,iterations=settings['iterations'],
             detuning_1=float(context['noise'][0]),detuning_2=float(context['noise'][1]),
             analytic_average_gate_fidelity=context['analytic_agf'],rl_cycle10_average_gate_fidelity=context['rl_agf'],
             average_gate_fidelity=float(heldout),infidelity=float(1-heldout),process_trace_fidelity=float((5*heldout-1)/4),
             objective_average_gate_fidelity=float(objective),objective_noise_std=float(std),
             strict_replay_difference=replay_error,kak_replay_difference=kak_error,heldout_replay_difference=heldout_error,
             max_gradient_absolute_error=max(x['absolute_error'] for x in validation['directional_checks']),
             status='validated',config_fingerprint=fingerprint,**info,wall_seconds=time.perf_counter()-started)
    save_json(result_path,row)
    return row


def aggregate(config, results, failures, expected_seeds, output):
    settings=config['crab']
    rows=sorted(results,key=lambda r:r['seed'])
    seeds=[r['seed'] for r in rows]
    if len(seeds)!=len(set(seeds)) or not set(seeds).issubset(set(expected_seeds)):
        raise AssertionError('Invalid or duplicate result seeds')
    summary=dict(method='robust_crab',optimizer=settings['optimizer'],basis_size=settings['basis_size'],
                 basis_seed=settings['basis_seed'],waveform='continuous_fourier',iteration_count=settings['iterations'],
                 iteration_budget_kind='maximum L-BFGS-B updates; termination reasons and realized updates recorded per task',
                 requested_episodes=len(expected_seeds),eval_episodes=len(rows),failed_episodes=len(failures),
                 complete=len(rows)+len(failures)==len(expected_seeds),all_successful=set(seeds)==set(expected_seeds) and not failures,
                 evaluation_scope='Held-out detunings never enter optimization; pulse selected only by robust quadrature objective',
                 all_successful_definition='All tasks passed finite-result, gradient and strict replay checks; solver convergence is reported separately',
                 total_time_seconds=7*config['env_config']['segment_time'],failures=failures,
                 std_definition='population standard deviation across tasks, ddof=0')
    if rows:
        fields=['average_gate_fidelity','objective_average_gate_fidelity','objective_noise_std','analytic_average_gate_fidelity',
                'rl_cycle10_average_gate_fidelity','optimizer_cpu_seconds','optimizer_seconds','completed_updates']
        for key in fields:
            values=np.array([r[key] for r in rows],dtype=float)
            summary[key]=float(values.mean());summary[key+'_std']=float(values.std())
        summary['converged_episodes']=sum(r['converged'] for r in rows)
        summary['line_search_stopped_episodes']=sum(r['scipy_status']==2 for r in rows)
        summary['optimizer_status_counts']={str(k):sum(r['scipy_status']==k for r in rows) for k in sorted({r['scipy_status'] for r in rows})}
        for key in ['strict_replay_difference','kak_replay_difference','heldout_replay_difference','max_gradient_absolute_error']:
            summary['max_'+key]=max(r[key] for r in rows)
    write_csv(output/'eval_results.csv',rows)
    save_json(output/'eval_summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--shard-index',type=int)
    parser.add_argument('--aggregate-shards',action='store_true')
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text());root=Path(config['output_dir'])
    root.mkdir(parents=True,exist_ok=True)
    crab=load_reference(config['reference_root'])
    contexts=crab.read_contexts(config['context_file'],config['crab']['eval_episodes'])
    all_seeds=[c['seed'] for c in contexts]
    assert len(set(all_seeds))==len(all_seeds)
    fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    if args.aggregate_shards:
        results=[];failures=[]
        chunks=int(np.ceil(len(contexts)/config['chunk_size']))
        for index in range(chunks):
            shard=root/'shards'/f'shard_{index:03d}'
            request=json.loads((shard/'request.json').read_text())
            assert request['config_fingerprint']==fingerprint
            summary=json.loads((shard/'eval_summary.json').read_text())
            if not summary['complete'] or not summary['all_successful']:
                raise RuntimeError(f'Incomplete or failed shard: {shard}')
            for seed in request['seeds']:
                row=json.loads((shard/'samples'/f'seed{seed}'/'eval_result.json').read_text())
                assert row['config_fingerprint']==fingerprint
                results.append(row)
        summary=aggregate(config,results,failures,all_seeds,root)
        if not summary['all_successful']:
            raise RuntimeError('Incomplete merged CRAB benchmark')
        print(json.dumps(summary,indent=2),flush=True)
        return
    offset=0
    if args.shard_index is not None:
        offset=args.shard_index*config['chunk_size']
        contexts=contexts[offset:offset+config['chunk_size']]
        if not contexts:
            raise ValueError('Empty shard')
        root=root/'shards'/f'shard_{args.shard_index:03d}'
        root.mkdir(parents=True,exist_ok=True)
    request=dict(config_fingerprint=fingerprint,seeds=[c['seed'] for c in contexts],shard_index=args.shard_index)
    request_path=root/'request.json'
    if request_path.exists() and json.loads(request_path.read_text())!=request:
        raise ValueError('Run request mismatch')
    save_json(request_path,request)
    config=dict(config,output_dir=str(root))
    workers=min(config['workers'],int(os.environ.get('SLURM_CPUS_PER_TASK',config['workers'])))
    print(json.dumps(dict(workers=workers,tasks=len(contexts),optimizer=config['crab']['optimizer'],iterations=config['crab']['iterations'])),flush=True)
    results=[];failures=[]
    expected=request['seeds']
    aggregate(config,results,failures,expected,root)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),max_tasks_per_child=1) as pool:
        futures={pool.submit(run_sample,(offset+i,c,config,fingerprint)):c['seed'] for i,c in enumerate(contexts)}
        for future in as_completed(futures):
            seed=futures[future]
            try:
                result=future.result();results.append(result)
                print(f'completed {len(results)}/{len(contexts)} seed={seed} F={result["average_gate_fidelity"]:.9f} objective={result["objective_average_gate_fidelity"]:.9f} updates={result["completed_updates"]} status={result["scipy_status"]}',flush=True)
            except Exception as error:
                failures.append(dict(seed=seed,error=repr(error),traceback=traceback.format_exc()))
                print(f'FAILED seed={seed}: {error!r}',flush=True)
            aggregate(config,results,failures,expected,root)
    if failures:
        raise SystemExit(f'{len(failures)} task failures; see eval_summary.json')


if __name__=='__main__':
    main()
