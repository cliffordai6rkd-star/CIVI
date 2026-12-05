"""Print the live Weight Sort matrix using completion records, never file guesses."""
import argparse
import json
from pathlib import Path


def read(path):
    if not path.exists():return None
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('/home/djhpc/civi_forcebench_weight_sort_20261202'))
    a=p.parse_args();root=a.run/'experiments_8'
    plan=read(root/'plan.json');rows=[]
    for method,entry in plan['methods'].items():
        directory=(a.run/entry['complete']).parent
        complete=read(directory/'complete.json') if method!='teacher' else {'best_step':198000}
        train=read(directory/'status.json')
        log=directory/'training.jsonl'
        if complete:training='已完成'
        elif log.exists():
            last=json.loads(log.read_text().splitlines()[-1]);training=f"训练 {last['optimizer_step']} 步"
        elif train:training=train.get('state','排队')
        else:training='等待前置任务'
        evaluation_root=root/plan.get('results_directory','evaluations')/method
        evaluation=read(evaluation_root/'results.json') or read(evaluation_root/'partial_results.json')
        if evaluation:
            n=evaluation['completed_episodes'];wins=evaluation['success_count']
            testing=f'{wins}/{n}（{wins/n:.1%}）；已测 {n}/{plan["rollouts_per_method"]}'
        else:testing='待测'
        rows.append(dict(method=entry['label'],training_gpu=entry.get('training_gpu',entry['gpu']),
                         evaluation_gpu=entry['gpu'],training=training,evaluation=testing))
    snapshot=dict(rows=rows,queues={str(i):(root/'queues'/f'gpu{i}.stage').read_text().strip()
        if (root/'queues'/f'gpu{i}.stage').exists() else 'not started' for i in range(4)})
    (root/'progress.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    print('| 方法 | 训练显卡 | 训练 | 测评显卡 | 成功率 |')
    print('| --- | --- | --- | --- | --- |')
    for r in rows:print('| '+' | '.join(str(r[k]) for k in ('method','training_gpu','training','evaluation_gpu','evaluation'))+' |')
    print(json.dumps(snapshot['queues'],ensure_ascii=False))


if __name__=='__main__':main()
