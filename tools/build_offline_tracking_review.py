#!/usr/bin/env python3
"""Build a local evidence review; incomplete requirements remain explicit."""
import argparse,hashlib,html,json,re,shutil
from pathlib import Path
from datetime import datetime


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dir',type=Path,required=True)
    a=ap.parse_args();p=a.analysis_dir
    load=lambda name:json.loads((p/name).read_text())
    original=load('report.json');legacy=load('legacy_after_integral_recovery/replay_report.json')
    migration=load('integral_recovery_validation/profile_migration.json');feedback=load('feedback_kinematics_audit.json')
    sdk=load('sdk_feedback_order_audit/source_review.json')
    batch=load('sdk_feedback_batch_v1/validation_summary.json')
    feasibility=load('target_feasibility_audit.json')
    static_resistance=load('static_resistance_audit.json')
    latest_profiles=load('latest_offline_profile_check.json')
    slow_tracking=load('slow_joint_tracking_audit.json')
    assert '23 passed; 0 failed' in (p/'sdk_feedback_order_audit/patched_core_tests.log').read_text()
    log=p/'integral_recovery_validation/project_offline_checks.log'
    assert 'Offline checks: 35/35 passed' in log.read_text()
    assert re.search(r'Ran 11 tests.*?\nOK',log.read_text().split('Running check_replay_contract.py')[-1],re.S)
    assert latest_profiles['profiles_checked']==16 and latest_profiles['source_fingerprints_match']
    assert migration['profiles_checked']==16 and migration['source_fingerprints_match']
    assert all(r['parameters_unchanged'] and r['launch_args_unchanged'] for r in migration['profiles'])
    cases=[]
    directories=['converged_reserve_slew_full_current','converged_reserve_slew_full_previous',
                 'converged_slew_factorial_full_current','converged_slew_factorial_full_previous',
                 'converged_pose_progress_full_current','converged_pose_progress_full_previous',
                 'converged_pose_progress_stress_current','converged_pose_progress_stress_previous']
    for name in directories:
        d=load(name+'/closed_loop_report.json')
        assert d['recorded_ik_settings_used'] and d['recorded_control_settings_used']
        assert d['implicit_solver']['kind'].endswith('KKT_verified')
        for result in d['results']:
            cases.append(dict(report=name+'/closed_loop_report.json',episode=d.get('episode'),**result))
    latest_directories=['continuation_relative_tcp_current','continuation_recorded_joint_targets_current',
                        'continuation_relative_tcp_previous','continuation_recorded_joint_targets_previous',
                        'coupled_guard_relative_previous_stress','coupled_guard_relative_previous_zero_load_stress']
    latest_cases=[]
    for name in latest_directories:
        d=load(name+'/closed_loop_report.json')
        for result in d['results']:
            latest_cases.append(dict(report=name+'/closed_loop_report.json',
                input_contract=d.get('input_contract','relative_tcp'),
                unknown_load=d['initialization']['constant_unknown_load'],**result))
    integral_cases=[];gravity_cases=[]
    for session in ('current','previous'):
        for setting in ('ki0','j2_ki20','j23_ki20','j2_ki60'):
            name=f'integral_recovery_{setting}_{session}'
            d=load(name+'/closed_loop_report.json')
            assert d['input_contract']=='recorded_joint_targets'
            integral_cases.extend(dict(report=name+'/closed_loop_report.json',setting=setting,session=session,**r) for r in d['results'])
        for plant in ('nominal','fitted'):
            name=f'gravity_support_{plant}_plant_{session}'
            d=load(name+'/closed_loop_report.json')
            assert d['input_contract']=='recorded_joint_targets' and d['initialization']['constant_unknown_load']=='zero'
            gravity_cases.extend(dict(report=name+'/closed_loop_report.json',plant_gravity=plant,session=session,**r) for r in d['results'])
    labels={'load_friction_v5':'负载摩擦＋速度包络',
            'load_boundary_reserve_trial':'速度包络＋边界承重候选',
            'load_friction_slew_trial':'力矩建立速率候选',
            'load_slew_boundary_trial':'力矩建立速率＋边界承重',
            'load_slew_task_trial':'上述组合＋取消关节距离否决',
            'load_slew_pose_trial':'上述组合＋位姿逐项不退化检查',
            'load_slew_coupled_guard_trial':'力矩速率＋耦合加速度边界试验',
            'load_slew_continuation_trial':'力矩速率＋完整续接代价试验',
            'load_slew_gravity_trial':'力矩速率＋拟合重力试验'}
    requirements=[
        dict(requirement='原始完整性、跳变、接合/释放和跟踪质量分析',state='已分析，存在观测限制',
             evidence=['report.json','reference_geometry_summary.json','feedback_kinematics_audit.json','sdk_feedback_order_audit/source_review.json','target_feasibility_audit.json'],
             remaining='原录制缺逐电机接收时刻，不能事后补出。SDK缓存乱序及整组新鲜度候选已离线实现，但不能把230组异常唯一判为同一原因或实际电机振动。'),
        dict(requirement='SDK整组反馈、读取故障承重恢复和原始来源记录',state='离线候选已实现并验证',
             evidence=['sdk_feedback_batch_v1/validation_summary.json','sdk_feedback_batch_v1/python_feedback_checks.log','sdk_feedback_batch_v1/native_checks.log','integral_recovery_validation/isolated_sdk_preflight.json'],
             remaining='57项原生测试、22项Python测试通过；未安装到当前SDK，未连接真机。主机解码时刻不证明电机硬件同步或USB缓冲延迟。'),
        dict(requirement='实际J2/J3协调迟滞及末端逆向运动根治',state='未完成',
             evidence=['load_dependent_fit/support_fit_report.json','low_speed_friction_audit.json','static_resistance_audit.json','target_feasibility_audit.json',*latest_directories],
             remaining='负载相关阻力有两段交叉支持；部分已录制IK路径在原速度上限下不可能精确跟踪，但不能据此解释全部逆向运动。完整续接候选仍有退化，未选用；物理模型不足以预测真实下沉。'),
        dict(requirement='MIT发送失败、逐轴提交记录与退出承重修复',state='离线实现与故障注入通过',
             evidence=['offline_transport_validation.json','offline_reserve_pose_checks.log'],
             remaining='SDK接受不是电机回执；真实设备异常恢复和退出尚未验收。'),
        dict(requirement='积分饱和后反向卸载',state='明确缺陷已修复并离线验证',
             evidence=['integral_recovery_validation/integral_recovery_checks.log','legacy_after_integral_recovery/replay_report.json'],
             remaining='6项专项检查通过；Ki0原命令仍精确复现。非零Ki整段有退化，不作为下沉根治方案。'),
        dict(requirement='严格物理边界问题',state='未完成',
             evidence=['coupled_guard_relative_previous_stress/closed_loop_report.json','coupled_guard_relative_previous_zero_load_stress/closed_loop_report.json','static_resistance_audit.json'],
             remaining='耦合约束消除0.7倍惯量的原反例，却在1.3倍惯量引入0.01079度超越。取消未辨识的常外载假设后两方案均无超越，说明边界数值依赖物理假设；不能当成真机界限保证。'),
        dict(requirement='6次控制长周期的根因与修复',state='未完成，分段耗时遥测已补齐',
             evidence=['ik_scheduling_stress.json','offline_transport_validation.json'],
             remaining='现有数据没有足够的分段耗时，离线调度压力未复现，不能归因于GIL或相机。'),
        dict(requirement='全量回归、入口同数值迁移、可复核报告',state='当前代码检查点已完成',
             evidence=['integral_recovery_validation/project_offline_checks.log','latest_offline_profile_check.json','offline_review_v8.html'],
             remaining='后续源码变化需要重新检查；该检查点不等于硬件根治。'),
        dict(requirement='不操作真机、不插值实测状态、不改仿真/URDF/夹爪标定和基准参数',state='本轮保持',
             evidence=['profile_feedback_migration_audit.json','legacy_after_integral_recovery/replay_report.json'],
             remaining='Kp33、scale0.8、速度0.6、加速度1.5/1.25、jerk100/50保持；普通入口未自动选择任何新增候选。')]
    summary=dict(objective_complete=False,hardware_actions=False,offline_only=True,
        generated_local=datetime.now().isoformat(),source_episode=original['episode'],requirements=requirements,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_integrity=original['integrity'],legacy_reproduction=legacy,conditional_cases=cases,
        repeated_comparison_cases_are_not_independent_trials=True,runtime_candidate_selected=False,
        ordinary_profile_migration=migration,latest_profile_check=latest_profiles,
        full_regression_suites_passed=35,replay_contract_tests_passed=11,
        latest_conditional_cases=latest_cases,target_feasibility=feasibility,
        static_resistance=static_resistance,
        slow_tracking=slow_tracking,integral_comparison_cases=integral_cases,
        gravity_support_comparison_cases=gravity_cases,
        continuation_cost_benchmark=load('continuation_cost_benchmark.json'))
    summary['native_sdk_ordering']=sdk
    summary['native_feedback_batch']=batch
    (p/'offline_review_summary_v8.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (p/'completion_audit_checkpoint.json').write_text(json.dumps(dict(objective_complete=False,hardware_actions=False,requirements=requirements),ensure_ascii=False,indent=2)+'\n')
    esc=html.escape
    def link(name,label=None):return f'<a href="{esc(name)}">{esc(label or name)}</a>'
    issues=''.join(f'<tr><td>{esc(r["requirement"])}</td><td>{esc(r["state"])}</td><td>{esc(r["remaining"])}<br>'+', '.join(link(e) for e in r['evidence'])+'</td></tr>' for r in requirements)
    table=[]
    for r in cases:
        group='本次' if 'current' in r['report'] else '上一段'
        columns=[group,labels[r['mode']],str(r['inertia_scale']),str(r['static_ratio']),str(r['delay_ticks']),
                 f"{r['reference_error_active_mm_p50_p95_max'][1]:.2f}",
                 f"{r['requested_error_active_mm_p50_p95_max'][1]:.2f}",
                 f"{r['orientation_error_active_deg_p50_p95_max'][1][0]:.2f}",
                 str(r['overlapping_target_up_actual_down_windows']),f"{max(r['actual_bound_excess_deg_max']):.6f}"]
        table.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in columns)+'<td>'+link(r['report'],'原始报告')+'</td></tr>')
    raw=[]
    for name in ('reference_geometry_summary.json','mit_actuation_law_audit.json','gravity_opposite_direction_pairs.json',
                 'joint2_breakaway_audit.json','low_speed_friction_audit.json','feedback_kinematics_audit.json',
                 'conditional_validation_fidelity_audit.json','implicit_integrator_accuracy_audit.json',
                 'sdk_feedback_order_audit/source_review.json','sdk_feedback_order_audit/cache_phase_counterexample.json',
                 'static_resistance_audit.json','target_feasibility_audit.json','slow_joint_tracking_audit.json'):
        raw.append('<details><summary>'+esc(name)+'</summary><pre>'+esc((p/name).read_text())+'</pre></details>')
    newest=[]
    for r in latest_cases:
        columns=['本次' if 'current' in r['report'] else '上一段',labels[r['mode']],r['input_contract'],
                 r.get('unknown_load_policy',r['unknown_load']),str(r['inertia_scale']),
                 f"{r['reference_error_active_mm_p50_p95_max'][1]:.2f}",
                 f"{r['action_error_active_mm_p50_p95_max'][1]:.2f}",
                 str(r['overlapping_target_up_actual_down_windows']),f"{max(r['actual_bound_excess_deg_max']):.6f}"]
        newest.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in columns)+'<td>'+link(r['report'],'原始报告')+'</td></tr>')
    integral_table=[];gravity_table=[]
    for data,table_data in ((integral_cases,integral_table),(gravity_cases,gravity_table)):
        for r in data:
            setting=r.get('setting',r.get('plant_gravity',''))
            if 'plant_gravity' in r:setting+=' / '+labels[r['mode']]
            columns=['本次' if r['session']=='current' else '上一段',setting,
                     f"{r['reference_error_active_mm_p50_p95_max'][1]:.2f}",
                     f"{r['action_error_active_mm_p50_p95_max'][1]:.2f}",
                     f"{r['orientation_error_active_deg_p50_p95_max'][1][0]:.2f}",
                     str(r['overlapping_target_up_actual_down_windows']),f"{max(r['actual_bound_excess_deg_max']):.6f}"]
            table_data.append('<tr>'+''.join('<td>'+esc(c)+'</td>' for c in columns)+'<td>'+link(r['report'],'依据')+'</td></tr>')
    doc=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>173736/ep0001 离线诊断与修复进度</title><style>
body{{font:16px/1.65 system-ui,sans-serif;max-width:1300px;margin:32px auto;padding:0 20px;color:#1b2834;background:#fafbfc}}
h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}td,th{{border:1px solid #d5dce4;padding:8px;text-align:left;vertical-align:top}}
th{{background:#edf3f8}}.notice{{padding:18px;border-left:5px solid #bd6b12;background:#fff3df}}img{{max-width:100%;background:white}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}a{{color:#165eac}}.scroll{{overflow:auto}}details{{margin:14px 0}}
</style><h1>173736/ep0001：离线诊断与修复进度</h1>
<p class="notice"><b>目标尚未完成，真机保持失能。</b>已修复可明确复现的软件缺陷，但J2/J3真实协调、严格边界与长周期根因尚未全部解决。下表数字是条件数学对象回放，不是真机预测；没有自动启用新补偿、边界或轨迹方案。</p>
<h2>原始录制质量</h2><p>207.3秒，10364拍原始状态、6214张底座图像、6212行派生配对。无主机反馈序号缺口、图像帧号缺口、JPEG解码失败或主要数组非有限值。派生视图与原始流的行数不同是采样率和边界选择的结果。只有底座相机，不能作为双相机验收。6次控制间隔超过30ms，最大53.788ms；无模型故障、支撑饱和、保护停止或写盘错误。</p>
<p>137次接合、137次释放。释放第一拍期望速度均为0；根据实际记录的运动补偿项核算，额外无法解释的支撑跳变最大约9.81×10⁻⁵Nm。但释放后半秒内仍有最大15.29mm下移，期望速度清零不代表实际立即停止。毫米由关节FK推导，并非独立末端测量。</p>
<h2>最严重的方向冲突来自哪里</h2><p>54.6177～54.8377秒，要求高度上升11.11mm，原IK末端上升11.01mm、滤后IK上升11.41mm，但生成参考下降1.73mm、实测FK下降48.00mm。参考层和关节执行层都存在问题。54.4～55.0秒有29拍笛卡尔修正被“关节距离不得增加”条件否决；J2尚未克服负载相关阻力，J3已经明显运动。不能把全部问题归为Pico坐标反号、Kp不足或按键卸掉重力。</p>
<img src="reference_geometry_diagnosis.png" alt="任务、IK、参考及实际运动分解">
<h2>已明确的补偿问题与候选修复</h2><p>两段数据交叉验证支持J2有效动摩擦随负载增加，约为0.364＋0.180×|名义重力矩| Nm；J3约1.74Nm。原速度包络按参考速度持续压低补偿，慢速情况下可能永远达不到已辨识阻力。新增显式候选按每拍rate×dt限制力矩建立速度，在当前参考更新后计算，交接使用同一预算；零期望速度立即取消运动项，不依赖跟随键。原默认控制律保留。</p>
<p>低速附加阻力拟合对J2残差有改善，但最优速度宽度持续落在搜索上边界，参数相互混合；不足以安装一个已辨识的静摩擦/Stribeck模型。重力候选得到相反方向近姿态样本的部分支持，仍未选用。直接惯性前馈、简单取消关节距离条件、全位姿修正及逐项位姿不退化检查均有退化证据，未推广。</p>
<h2>反馈时序与“微振”复核</h2><p>J3在稳定同向速度筛选中有230组近似“双倍角度推进＋下一拍近乎不推进”候选。155.4976秒一拍位移约0.024414rad，下一拍仅0.001144rad，而相邻速度约−0.64rad/s，主机间隔仍约20ms。SDK状态只有缓存数值，缺少逐电机接收时间或序号。缓存时序、速度滤波及真实短时运动尚不能唯一分离；不能据短窗频谱认定持续高频振荡，也没有平滑或删改观测来掩盖它。</p>
<img src="J3_microvibration_raw_review.png" alt="J3原始角度、速度、力矩与残差复核">
<h2>新增SDK原生并发缺陷：已复现、补丁未安装</h2><p>读取与本机ABI版本相同的上游v0.5.6源码发现：后台线程取帧后释放接收锁，再更新电机缓存，而手动轮询持锁到更新完成。两条接收路径可把状态按“新帧2→旧帧1”提交。原生MockBus并发回归在原代码上明确失败；候选补丁将接收和提交串行化，修复后motor_core内核23项测试全部通过。补丁可干净应用到归档源码，当前已安装SDK的二进制指纹保持不变。</p>
<p>旧SDK路径还有一个独立机制：应用请求全部电机反馈后立即读缓存，没有逐电机完成屏障，也没有接收时间/序号。旧命令回包与新查询回包可落在不同读侧；一个真实恒速的合成包时序反例就能产生1.9倍/0.1倍位置步进。此反例证明机制足以产生表观异常，不证明230组记录都是同一原因。该机制的原子序号/年龄及有界整组新鲜度候选现已离线实现，见下一节；当前安装库未替换，不能用插值掩盖。</p>
<p>{link('sdk_feedback_order_audit/source_review.json','SDK源码与补丁审计')} · {link('sdk_feedback_order_audit/original_regression.log','原代码失败证据')} · {link('sdk_feedback_order_audit/patched_core_tests.log','修复后23项检查')} · <a href="https://github.com/motorbridge/motorbridge/blob/c652ce420e7da1008fa1864cc7f47d7d7c57fdb6/motor_core/src/controller.rs">上游固定提交源码</a>。没有逐位证明此标签与安装二进制的编译对应关系，也没有替换SDK或连接硬件。</p>
<h2>整组反馈候选已接入离线控制与记录链路</h2><p>新隔离库把缓存值、递增序号与解码时刻原子发布；一组读取请求每轴一次，在同一逻辑截止期内等待全部更新，并检查解码时刻跨度。锁等待、发包及等待共用预算，操作系统或串口阻塞超时不能报告成功。Python保留调用开销形成的时间范围，没有猜一个精确时间点，也没有改写或插值关节值。</p>
<p>读取不完整时，控制器使用最后已提交的MIT载荷请求零期望速度承重保持；不推进手臂或夹爪整形器，不采用部分新姿态，完整反馈恢复后仍保持冻结，需显式恢复。夹爪重发其最后已提交载荷。SDK不兼容、结构布局不符或库指纹变化会在设备构造前拒绝。</p>
<p>真机HDF5为1.8，原始流和派生行均保存每轴序号、时间范围、有效/新鲜/请求状态及部分原始反馈。普通观测在读取故障时保留上一完整快照的原时间和序号，fault=1；缺失原始轴保持NaN，旧SDK来源标记unknown。仿真仍为1.6。原生57项、Python22项及整项目35套检查通过，原指令回放仍精确复现，16份入口参数不变。</p>
<p>仅选择新SDK反馈候选、沿用录制V4力矩模型的dry-run通过；未选新摩擦方案、未连接设备、未改变已安装SDK。该接口只证明主机缓存来源，不能证明USB之前的电机采样同步或实际下沉消失。{link('sdk_feedback_batch_v1/validation_summary.json','完整验证汇总')} · {link('integral_recovery_validation/isolated_sdk_preflight.json','最新仅SDK变化预检')} · {link('sdk_feedback_batch_v1/python_feedback_checks.log','22项Python检查')} · {link('sdk_feedback_batch_v1/native_checks.log','57项原生检查')}。</p>
<h2>完整条件回放</h2><p>以下只采用录制的IK参数、滤波和控制数值，并逐个约2ms子步验证隐式摩擦求解KKT收敛。初速度假定为零、未知常载按初始支撑构造；每次接合按各自反馈重新锚定，因此长段目标也可能不同。重复对照行不算独立试验，重叠0.2秒方向窗口也不算独立故障。初始补偿/边界组合改善了若干跟踪指标，但仍有实际反向片段，压力条件有0.0168°超越，不能标为根治。</p>
<div class="scroll"><table><tr><th>录制</th><th>方案</th><th>惯量倍数</th><th>静摩擦倍数</th><th>延迟拍数</th><th>实际/参考P95 mm</th><th>实际/要求P95 mm</th><th>姿态P95 °</th><th>向上要求/向下实际重叠窗</th><th>最大严格超界 °</th><th>依据</th></tr>{''.join(table)}</table></div>
<h2>本轮补充：输入可达性、假定外载与整条续接代价</h2>
<p>已加入统一已录制关节目标的对照，所有控制器接收同一条IK目标，不重新求解或按各自反馈改变任务。仍保留原来的各自相对TCP/IK试验，两种契约互补。<code>action_error</code>明确表示实际FK到当前完成IK目标FK的距离，另列实际到参考误差，避免把参考滤波/限速滞后混为关节执行误差。</p>
<p>解析的速度约束最小一致误差下界已用60组独立线性规划核对。它允许任意初态、预知未来且忽略加速度/jerk，属于乐观下界。本段J3在159.3777～160.6777秒的IK目标变化2.10068rad，原0.6rad/s只能覆盖0.78001rad；因此任何受此速度限制的参考，在这对端点中至少一处与该关节目标相差37.83°。同期辅助TCP目标移动约412mm、转动约39.7°。这说明原IK路径存在不可精确跟踪段，不意味着所有其他IK路径不可行，更不能据此解释全部逆向运动或实际/参考偏差。没有调整scale、速度或运动幅度。{link('target_feasibility_audit.json','可达性与逐段证据')} · {link('target_feasibility_checks.log','独立LP核对')}。</p>
<p>原条件对象按初始支撑误差构造了上一段J4约0.4194Nm的常外载，它主要含初始PD弹簧误差，并非测得外力。现有脚本明确区分<code>support_equilibrium</code>和<code>zero</code>假设，并记录每轴常外载、初始力矩不平衡及静摩擦半宽。无额外外载的上一段压力对照中，旧/新边界方案均无超越；保留该假定外载时，耦合方案虽消除轻惯量反例，却在重惯量引入0.01079°超越。因此不能根据这些模型小角度反例直接增大真机回拉力矩。</p>
<p>原始静止样本的阻力残差也不支持把腕部静摩擦当成已知精确值：上一段J4条件残差P95约0.611Nm，高于数学对象假定0.35Nm。该残差只能在无接触和模型成立条件下作为可用静摩擦的下界，手扶/接触、模型偏差仍未排除。原V4前向对象在54.6177～54.8377秒仅预测约18.92mm下降，采用拟合重力后约25.75mm，实测为48.00mm；足以说明当前模型不能承担毫米级根治承诺。{link('static_resistance_audit.json','静止阻力审计')}。</p>
<p>新增完整参考续接代价试验，在固定当前目标假设下积分整条轨迹的位置与姿态误差，保留全部解析运动约束，7项专门检查通过。但全段结果仍有退化：本段相对TCP条件的实际/参考P95从17.56变为18.26mm，上一段引入约0.00342°边界超越；统一关节输入在上一段有改善、本段部分指标变差。因此该方案不采用。合成输入下单步CPU耗时P95约3.17ms，比旧方案约1.48ms更高；不是完整真机控制时序结果。</p>
<p>J2/J3的Ki20/60/120仅作短段离线对照，部分跟踪误差改善但首段偏移仍有取舍，未选择；运行Ki仍为0。当前没有新方案满足完整根治条件。</p>
<div class="scroll"><table><tr><th>录制</th><th>方案</th><th>输入契约</th><th>未知外载假设</th><th>惯量倍数</th><th>实际/参考P95 mm</th><th>实际/IK目标P95 mm</th><th>逆向重叠窗</th><th>最大严格超界 °</th><th>依据</th></tr>{''.join(newest)}</table></div>
<h2>慢速迟动并非只发生在J2：原始力矩分解</h2>
<p>筛选执行参考速度0.03～0.15rad/s、实测速度小于0.03rad/s、沿运动方向参考误差大于1°、离物理边界至少0.105rad且名义动态项小于0.5Nm的原始样本。本段J2有278拍、J3有384拍符合；其中离接合/释放超过0.15秒的分别172/289拍。因此不能把全部迟动解释为输入路径超速或按键瞬态。</p>
<p>102.2177～102.6177秒，J3参考移动−1.288°，编码器首尾相同，J2已移动+5.355°；实际TCP关节FK下降12.209mm、参考下降2.727mm。J3仍保留约+0.812Nm支撑偏置，对新负向运动构成反向力矩；静态与运动补偿合计中位数约−0.635Nm，弹簧项逐渐增大才提供额外力矩。保留偏置中真实负载与摩擦/制动转移成分尚未唯一分离，不能把它直接全部删除。主机缓存时刻、接触和力矩估计误差仍是限制。</p>
<img src="slow_tracking_J3_102s.png" alt="J2移动而J3慢速迟动的原始编码器、速度及条件力矩分解">
<p>{link('slow_joint_tracking_audit.json','两段慢速迟动审计')}。所有样本原值保留，筛选仅用于诊断。</p>
<h2>明确修复：积分达到上限后不能反向卸载</h2>
<p>原抗饱和逻辑同时用“积分尚有空间”限制两个方向，导致积分一旦精确达到上限，即使误差反向也无法减小。现在仅禁止继续同向增长，反向卸载仍受原静止减速和物理边界保护。6项专项检查通过。原录制Ki=0，故此缺陷不是这次下沉的原因；修复后原V4全段参考逐值一致、前馈最大差3.7533×10⁻⁶Nm。</p>
<p>修复后对相同已录制关节目标做8组全段对照。J2 Ki20在本段实际/参考P95为18.36→18.43mm，上一段21.13→19.80mm，但上一段实际/IK目标P95为104.75→106.19mm；J2 Ki60和J2/J3 Ki20同样有取舍。各组未越界，不能据此宣称积分根治迟动。运行Ki保持0，没有把这些实验参数写入启动配置。</p>
<div class="scroll"><table><tr><th>录制</th><th>积分实验</th><th>实际/参考P95 mm</th><th>实际/IK目标P95 mm</th><th>实际/要求姿态P95 °</th><th>逆向重叠窗</th><th>严格超越 °</th><th>依据</th></tr>{''.join(integral_table)}</table></div>
<h2>重力与摩擦组合：选型仍依赖未辨识的物理假设</h2>
<p>新增保持Ki0、统一关节输入、无额外常外载的8组完整对照，仅切换名义/拟合重力与控制重力。假定对象使用名义重力时，本段换拟合重力后的实际/参考P95为18.19→26.50mm；假定对象使用拟合重力时则为27.28→18.31mm。上一段也呈相同选择反转。真实物理对象不能由这两组数学假设替代，因此没有选用新的重力模型。</p>
<div class="scroll"><table><tr><th>录制</th><th>对象重力/控制方案</th><th>实际/参考P95 mm</th><th>实际/IK目标P95 mm</th><th>实际/要求姿态P95 °</th><th>逆向重叠窗</th><th>严格超越 °</th><th>依据</th></tr>{''.join(gravity_table)}</table></div>
<p>已准备“只换隔离SDK反馈读取、保留录制V4控制律”的最新dry-run，未启动设备。原录制缺少逐电机接收来源，无法事后补齐；后续需要在获准的监督采样中先核查反馈时序，再判断实际阻力及支撑偏置。未获授权前保持卸力。{link('integral_recovery_validation/isolated_sdk_preflight.json','最新SDK单因素预检')} · {link('integral_recovery_validation/integral_recovery_checks.log','积分恢复6项检查')}。</p>
<h2>软件修复与验证范围</h2><p>发送异常逐轴上报、已提交指令缓存与零速度带支撑重试、原子目标发布、真实录制提交不确定性、退出承重及资源收尾等改动通过35/35套离线回归，其中包含11项回放/启动元数据检查。另有22项反馈专用Python检查全部通过。现代码重放原V4参考逐值一致，前馈最大差约{legacy['ff_vs_recorded_nm_max']:.8g}Nm。16份普通入口仅迁移已审查源码指纹，全部启动参数和参数字典保持一致，16次dry-run预检通过；没有启动设备。</p>
<p>旧条件比较曾错误使用IK探索默认值和未收敛的8次摩擦迭代，原数值已保留并标注局限。原实测统计、精确命令重放和直接实测力矩回归不依赖该旧积分器。</p>
<h2>逐项完成审计</h2><table><tr><th>要求</th><th>当前状态</th><th>限制与证据</th></tr>{issues}</table>
<h2>原始依据</h2><p>{link('offline_review_summary_v8.json','汇总JSON')} · {link('integral_recovery_validation/project_offline_checks.log','35套检查日志')} · {link('integral_recovery_validation/profile_migration.json','最新16份配置迁移')}</p>{''.join(raw)}
</html>'''
    (p/'offline_review_v8.html').write_text(doc)
    print('Wrote evidence review;',len(cases),'conditional comparison rows; objective remains incomplete.')


if __name__=='__main__':main()
