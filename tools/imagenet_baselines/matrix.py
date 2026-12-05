"""Live four-task training schedule and unified 5090 rollout results."""
from pathlib import Path
import json
import yaml
from experiment import CONTROL, METHODS, TASKS, read, current_evaluation, EVALUATION_PROTOCOL
from priority import LOCAL, policy_out, root

BASE_CARDS=('4090-A','4090-B','4090-C','4090-D')
CHAIN_CARDS=('5090','4090-C','4090-D','4090-A')

def trials(path):
    files=sorted((path/'evaluation').rglob('rollouts.jsonl'),key=lambda p:p.stat().st_mtime)
    files=[p for p in files if p.with_name('config.yaml').is_file()
           and yaml.safe_load(p.with_name('config.yaml').read_text()).get('simulation_reset_protocol')==EVALUATION_PROTOCOL]
    return sum(line.endswith('}') for line in files[-1].read_text().splitlines()) if files else 0

def final_result(out):
    record=current_evaluation(out)
    if record is None:
        return None
    wins=record['success_count']
    return f'**{100*wins/150:.2f}%**（{wins}/150）'

def student_progress(task,chain):
    run=root(LOCAL,task,'civi-dp')
    if (run/'status.json').is_file() and (task==TASKS[0] or (run/'local_owner.json').is_file() or not (run/'renderer_sent_to_4090.json').is_file()):
        stage=read(run/'status.json')['stage']
        head=(run/'response_head.pt').is_file()
        selected=(run/'renderer/selection.json').is_file()
        history=run/'renderer/training.json'
        epoch=read(history)[-1]['epoch'] if history.is_file() else 0
        log=run/'dp/training.jsonl'
        from snapshot import latest_step
        step=latest_step(log)
    else:
        stage=chain['student_stage']
        head=chain['head_ready']
        selected=chain['renderer_ready']
        epoch=chain.get('renderer_epoch',0)
        step=chain['student_step']
    if stage=='failed':
        return '训练异常'
    if (run/'dp/complete.json').is_file() or stage=='training_complete':
        return '训练完成，待统一测评'
    if step or stage=='student_dp_training':
        return f'策略训练 {step:,} 步' if step else '策略准备特征'
    if selected or stage=='render_dataset':
        return '蒸馏完成，生成渲染数据'
    if epoch or stage=='renderer_training':
        return f'RenderNet 蒸馏 {epoch} 轮'
    if head or stage=='response_head_training':
        return '准备蒸馏' if head else '拟合教师响应与独立响应头'
    return '已排队，等待本任务教师'

def write_matrix(jobs,timestamp,phase,pending,active,errors,*,remote_sync=None,evaluate_ready=False):
    data={(r['task'],r['method']):r for r in jobs}
    def state(task,method):
        out=policy_out(task,method)
        score=final_result(out)
        if score:
            return score
        if '__'.join((task,method)) in errors:
            return '测评重试'
        if (task,method) in active:
            return f'测评 {trials(out)}/150'
        if (out/'evaluation_complete.json').exists():
            return '旧协议结果已保留，待复测'
        chain=data[task,'dp-t'].get('chain',{})
        if method in METHODS:
            row=data[task,method]
            return {'training':f"训练 {row['optimizer_step']:,} 步",'trained':'训练完成，待统一测评',
                    'failed':'训练异常','encoding_rgb':'提取视觉特征'}[row['state']]
        if method=='teacher':
            if (out/'complete.json').is_file() or chain['teacher_complete']:
                return '训练完成，待统一测评'
            if (out/'handoff_5090.json').is_file():
                from snapshot import latest_step
                return f"5090 续训 {latest_step(out/'training.jsonl'):,} 步"
            return f"训练 {chain['teacher_step']:,} 步"
        return student_progress(task,chain)
    lines=['# 四任务训练与成功率', '', f'更新时间 {timestamp}。当前阶段为{phase}。已训练并就绪 {16-len(pending)}/16 组策略。','',
           '| 方法 | '+' | '.join(TASKS)+' |','|---|---|---|---|---|']
    if remote_sync and remote_sync['state']=='unreachable':
        lines[3:3]=[f"远端当前不可达；远端训练阶段沿用最后同步 {remote_sync['last_success_at']} 的记录。本机测评进度仍实时更新。",'']
    for method,name in [('teacher','Contact-aware DP（教师）'),('dp-t','ImageNet ViT-B/16 DP-T（patch）'),
                        ('dp-force','ImageNet ViT-B/16 DP-Force（CLS + 力）'),('civi-dp','civi-DP（ImageNet，独立响应掩码）')]:
        lines.append('| '+' | '.join([name,*[state(t,method) for t in TASKS]])+' |')
    lines+=['','## 各权重的训练显卡与顺序','',
            '| 权重 | K4 | K1 | K10 | S3 |','|---|---|---|---|---|']
    assignments=[
        ('Contact-aware DP 教师',['5090-1','4090-C-1 → 5090-5（若未训完）','4090-D-1','4090-A-1（可交接 5090-10）']),
        ('ImageNet DP-T 动作策略',[c+'-1' for c in BASE_CARDS]),
        ('ImageNet DP-Force 动作策略',[c+'-1' for c in BASE_CARDS]),
        ('civi-DP 独立响应头',['5090-2','5090-6','5090-8','4090-A-2 / 5090-11']),
        ('civi-DP RenderNet',['5090-3','5090-7','5090-9','4090-A-3 / 5090-12']),
        ('civi-DP 动作策略',['5090-4','4090-C-2','4090-D-2','4090-A-4 / 5090-13'])]
    for name,cells in assignments:
        lines.append('| '+' | '.join([name,*cells])+' |')
    lines.extend(['','4090-A、B、C、D 依次为服务器 GPU 0、1、2、3。同卡同阶段可并行。每个学生依次训练独立响应头、RenderNet 和动作策略。',
          '', '5090 完成 K4 后接 K1 教师的最新优化器、EMA 和随机状态。若此时 K10 教师已归档，K10 蒸馏提前执行。K1/K10 的渲染权重传回对应 4090，动作策略与下一项蒸馏并行。S3 在教师先完成时留在 A 卡；若 5090 先空出，5090 接续 S3 教师并完成学生。每条 S3 链只运行一次。',
          '', ('本地已归档模型在 5090 测评；每批最多并行 4 组，实际任务由队列的 --methods 参数选择。每组 50 个初始状态 × 3 个策略种子，仅复用当前协议的完成结果。'
               if evaluate_ready else '训练完成后统一测评，每批最多并行 4 组，每组 50 个初始状态 × 3 个策略种子，仅复用当前协议的完成结果。'),
          '', '当前评测协议为 v2：环境种子 = 130000 + 初始状态编号；三个策略种子复用同一组 50 个场景。旧版固定环境种子的成绩不混入本表。',
          '', '冻结的 ImageNet ViT-B/16 和 DINOv3 视觉编码器直接加载预训练权重。'])
    path=CONTROL/'success_rates.md'
    temporary=path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n')
    temporary.replace(path)
