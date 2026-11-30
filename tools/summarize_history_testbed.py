#!/usr/bin/env python3
"""Compare completed fixed-budget test runs without mixing kinds or seeds."""
import argparse
import csv
import json
from pathlib import Path
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from helper.history_testbed import write_json


def summarize(root):
    rows=[]
    for path in sorted(Path(root).glob('*/completion.json')):
        run=path.parent
        completed=json.loads(path.read_text())
        cfg=yaml.safe_load((run/'config.yaml').read_text())
        spec=cfg['history_testbed']
        metrics=json.loads((run/'evaluation/final.json').read_text())
        training=json.loads((run/'training.json').read_text())[-1]
        initial=json.loads((run/'initialization.json').read_text())
        row=dict(run=str(run),kind=spec['kind'],variant=spec['variant'],seed=spec['seed'],smoke=spec['smoke'],
            loss_protocol=spec.get('loss_protocol','baseline'),
            initialization_group=initial.get('initialization_group','salsanext'),
            updates=completed['updates'],effective_batch=spec['effective_batch'],
            manifest_sha256=spec['manifest_sha256'],common_weights_sha256=initial['common_weights_sha256'],
            normal_iou=metrics['full']['moving_iou'],normal_precision=metrics['full']['moving_precision'],
            normal_recall=metrics['full']['moving_recall'],
            history_utility_pp=100*metrics['history_utility_iou_difference'],
            wall_seconds=completed['wall_seconds'],
            history_to_current_gradient_ratio=training.get('usage_history_to_current_bottleneck_grad_rms_ratio'),
            fusion_update_relative_l2=training.get('usage_fusion_update_relative_l2'))
        for mode in ('mask_history','copy_current','bypass_temporal','shuffle_history'):
            row[mode+'_iou']=metrics[mode]['moving_iou']
        if 'object_metrics' in metrics['full']:
            row['object_iou']=metrics['full']['object_metrics']['moving_iou']
            row['object_accuracy']=metrics['full']['object_metrics']['pixel_accuracy']
            row['object_static_recall']=metrics['full']['object_metrics'].get('static_recall')
            row['object_moving_recall']=metrics['full']['object_metrics']['moving_recall']
            row['masked_object_accuracy']=metrics['mask_history']['object_metrics']['pixel_accuracy']
            row['object_history_utility_pp']=100*(row['object_accuracy']-row['masked_object_accuracy'])
            if 'pair_metrics' in metrics['full']:
                row['pair_both_correct_fraction']=metrics['full']['pair_metrics']['both_cases_correct_fraction']
                row['pair_probability_gap']=metrics['full']['pair_metrics']['mean_motion_probability_gap']
        rows.append(row)
    if not rows:
        raise ValueError('No completed runs in this directory')
    root=Path(root)
    write_json(root/'comparison.json',rows)
    with (root/'comparison.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader(); writer.writerows(rows)
    print('kind       protocol         variant       seed updates    IoU     object acc   pairs correct   object History benefit (pp)')
    for r in rows:
        obj=f'{100*r["object_accuracy"]:.2f}%' if 'object_accuracy' in r else '-'
        pairs=f'{100*r["pair_both_correct_fraction"]:.2f}%' if 'pair_both_correct_fraction' in r else '-'
        utility=f'{r["object_history_utility_pp"]:+.3f}' if 'object_history_utility_pp' in r else '-'
        print(f'{r["kind"]:10} {r["loss_protocol"]:16} {r["variant"]:13} {r["seed"]:4} {r["updates"]:7} '
              f'{100*r["normal_iou"]:7.3f}% {obj:>11} {pairs:>15} {utility:>15}')
    print('Compare matched kind, smoke flag, update budget, batch, manifest and seed. '
          'Shared initialization hashes must agree within model family and seed. '
          'For balanced_object, use object and paired-scene metrics; background is unsupervised.')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    summarize(p.parse_args().root)
