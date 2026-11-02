# Claude 研究交接：Aspirin 的 SCF 初猜、在线学习与高阶外推

整理日期：2026-10-31。本文来自已核实的实验记录与对话；未重新登录集群刷新作业状态。历史结果与当前状态分开描述。

## 1. 研究在做什么

研究目标：利用分子动力学相邻帧的连续性，为下一帧构造更好的电子结构初猜，减少 DFT 自洽场（SCF）迭代和实际计算时间，同时保持能量、力及动力学精度。

研究路线包括：

1. 使用上一帧 Hamiltonian 或密度作为初猜；
2. 用历史 Hamiltonian 做时间外推；
3. 在外推基础上用小型神经网络预测残差，并逐帧在线训练；
4. 比较 H-space 与 D-space 训练目标；
5. 评估训练频率、收敛阈值、独立 MD 与 GPU 后端的影响。

核心评价不止是 SCF cycles：还要看初猜 H/D 误差、占据错误、最终能量与力误差，以及包含在线训练成本的计算时间。不能把减少 cycles 直接称为端到端加速。

主要体系：aspirin，B3LYP/6-31G*，1 fs。PySCF 2.8.0，球谐 AO，charge=0、spin=0，XC grid level=3，直接 SCF（不使用密度拟合）。代码中 H 指 AO 基下用于 SCF 初猜的有效 Hamiltonian/Fock 矩阵，不是多体 Hamiltonian。

## 2. 最重要的协议区别

### 同轨迹回放（teacher-forced replay）

原万步主实验、A–E 消融和高阶外推使用同一条参考 DFT-MD 轨迹。各帧几何及历史参考 H/D 来自 baseline，方法只改变当前帧的初猜。

这适合公平比较初猜质量，但不是各方法独立运行 MD。即使计算了力，也不代表该力用于推进自己的轨迹。后续帧继续使用参考历史，不递归使用预测 H。

### 独立 MD

后来另外建立了 D/E 独立 MD：相同初始构象和速度、1 fs，各自用自己计算的力推进。它与 replay 是独立实验，代码在 experiments/17_independent_md。

独立 MD 已跑过 300 步，但本交接没有重新取得完整报告。请读取实际结果再总结稳定性、能量漂移和耗时，不从 replay 推断。用户曾观察 independent-D 的 SCF seconds 和训练耗时异常；确切运行环境原因尚未证实。

## 3. 有发现性的实验

### 3.1 原万步实验：在线 NN 并非天然优于简单历史初猜

四方法：Online NN、Frozen NN、previous density、previous H。后加入 SAD（PySCF atom）和 linear H 诊断。

最后已交付且可引用的 7000 帧快照：

| 方法 | 1–7000 平均 cycles |
|---|---:|
| Online | 18.0000 |
| Frozen | 16.4044 |
| Previous D | 15.4824 |
| Previous H | 16.4051 |

四方法在该快照均收敛并通过当时一致性检查。最近 6501–7000：Online 14.978、Previous D 15.268、Previous H 15.996 cycles；相应 accounted 秒/帧为 77.281、75.417、76.334。Online 后期 cycles 有改善，但未显示总时间优势。

六方法诊断第 2–6500 帧：Online 18.23265、Frozen 16.43576、Previous D 15.49885、Previous H 16.43653、SAD 19.01169、Linear H 14.7555 cycles。线性外推是强基线。新增 SAD/linear 的 force 一致性当时只检查了两帧，不能扩展为全轨迹 force 已验证。

以上是历史快照，不是最终 10000 帧结果。主实验是否最终完成需重新查询。早期部分数据使用过 GPU，cpu_transition.json 标记转换；CPU/GPU 耗时必须分开。

### 3.2 H 误差并不能充分解释初始密度错误

在第 100、500、1000 帧做过参考轨道基下的 oracle 分块消融：VV 块错误与分别 1、1、3 个错误双占据相关；去掉 OV 后仍有错误，修正/去除 VV 错误后改善。

这是针对三个选定帧、初始密度构造的因果诊断。不能声称已证明全轨迹规律，也不能声称已证明 SCF cycles 的因果机制。它推动了从 H-loss 转向 D-loss 的消融。

### 3.3 关键 2×2 消融：A/B/C/D + E

| 组 | NN 残差所加的 baseline | 训练目标 | 用途 |
|---|---|---|---|
| A | Previous H | H-loss | 原方案 |
| B | Linear H | H-loss | 单独更换 baseline |
| C | Previous H | D-loss | 单独更换 loss |
| D | Linear H | D-loss | 新方案 |
| E | Linear H，无 NN | 无 | 关键对照 |

Linear H = 2H(t−1)−H(t−2)。NN 的输入仍是上一帧坐标、当前坐标和上一帧参考 H；更换 baseline 不等于更换 NN 输入。

A–D 相同 synthetic-pair 预训练 checkpoint 初始化，CPU double，Adam(lr=1e-3)，每帧训练 5 步，gradient clipping=10。流程 test-then-train：先预测/SCF/评估，再用当前帧结果训练，禁止训练后反过来评估同一帧初猜。pilot 与正式实验分别从相同初值重新开始。

H-loss 实际是归一化残差 MSE，并非未经缩放的 H-MSE。D-loss 是正交基密度 MSE，除以常数 4*nocc/nao²；使用 occupied-projector 的自定义 backward，无 smearing。具体实现以 density_loss.py 为准。

50 帧 pilot、300 帧正式 A–E 已完成。之后 B–E 从 checkpoint300 续到累计1000，A 保持300；再授权 D/E 从1000续到10000。完整长程汇总未保存在本地交接中，必须从远端读取，不能用短窗口代替。

已确认第 2–300 帧：D 13.6321 cycles，E 14.7492；accounted 为 59.8407 vs 60.0567 秒/帧。D 的 cycles 更少，但当时总时间差很小，不足以证明稳定加速。

后续另做了同节点 D/E 公平计时（experiments/15_de_fair），以及 D 后期约2500–2800帧尖刺分析请求。它们是重要未闭环材料：读取实际报告/日志后再下结论。本交接不提供未经复核的长程优劣或尖刺原因。

### 3.4 在线训练预算消融

D-5 为每帧 5 步，另做四组 1–300 帧：

| 名称 | 每隔几帧更新 | 每次更新步数 |
|---|---:|---:|
| D-2 | 1 | 2 |
| D-1 | 1 | 1 |
| D-0.5 | 2 | 1 |
| D-0.2 | 5 | 1 |

四组用户已报告完成，代码 experiments/16_update_frequency，结果 ablation/update_frequency。应与原 full-D、full-E 的相同1–300帧比较，不能误当成1000–1300续跑。本交接未持有完整数值，优先读取后补齐“减少训练是否改善总时间”的结论。

### 3.5 收敛阈值：为何 cycles 达到13–15

审计确认 scf_cycles = PySCF 主循环 callback 次数，不是 Fock build 次数。初猜 H 通过当前 S 解广义本征问题，构造 D0，传入 kernel(dm0=D0)；kernel 自己构建物理 F[D0]。没有用预测 H 强行覆盖所有物理 Fock。

旧 replay 阈值为 conv_tol=1e-10、conv_tol_grad=1e-7。第1000帧原始D/E初猜重跑结果：

| conv_tol / 有效梯度阈值 | D cycles | E cycles | D 相对严格最终能量差/Ha | E 相对严格最终能量差/Ha |
|---|---:|---:|---:|---:|
| 1e-10 / 1e-7 | 13 | 14 | 0 | 0 |
| 1e-7 / 1e-7 | 13 | 14 | +4.55e-13 | −2.27e-12 |
| 1e-7 / sqrt(1e-7) | 5 | 7 | +4.02e-8 | +1.22e-8 |
| 1e-9 / sqrt(1e-9) | 7 | 9 | +4.46e-10 | +1.67e-10 |

最后一行是 PySCF 默认阈值，属性 conv_tol_grad=None。callback 的 norm_gorb 轨迹显示：严格条件下 D/E 分别在第9/10次满足能量条件，第13/14次才满足梯度条件。只放宽能量条件不减少迭代。

结论：该帧后期迭代受严格梯度条件限制。默认阈值下 D 比 E 少两次。不能凭此单帧解释所有其他 QH9 benchmark 差异，或证明力与长期 MD 能量守恒无影响。

用户已决定：以后新实验使用 conv_tol=1e-9、conv_tol_grad=None；既有实验不回改。

### 3.6 一至四阶 H 外推：已完整汇总的重要结果

无 NN。历史参考 H 从近到远的系数：一阶[2,−1]；二阶[3,−3,1]；三阶[4,−6,4,−1]；四阶[5,−10,10,−5,1]。等间隔1fs，使用当前S构造D0。跑1–300帧，历史不足时降阶，统一比较5–300共296帧。

| 阶数 | 平均 cycles | 平均 SCF秒 | 平均求力秒 | 平均 accounted秒 | 初猜H RMSE/Ha | 初猜D误差 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 8.9358 | 25.184 | 29.392 | 54.642 | 9.6273e-4 | 2.0741e-3 |
| 2 | 8.0777 | 23.841 | 35.184 | 59.077 | 5.2381e-4 | 9.8335e-4 |
| 3 | 7.9966 | 22.224 | 32.313 | 54.604 | 3.4824e-4 | 5.9623e-4 |
| 4 | 7.8919 | 21.770 | 32.311 | 54.149 | 2.8669e-4 | 4.5246e-4 |

D误差 = ||S^(1/2)(D0−Dref)S^(1/2)||F / Ne。H误差是矩阵元素RMSE。

四阶相对一阶：cycles −11.68%，初猜H误差 −70.22%，D误差 −78.19%。逐帧cycles胜/平/负：二阶256/38/2，三阶277/19/0，四阶278/18/0。二阶已获得大部分迭代收益，进一步升阶有较小增益。

所有方法296帧全部按默认条件收敛，两种占据诊断均未检出错误占据。平均绝对最终能量误差分别为1.721e-10、2.318e-10、1.090e-10、1.096e-10 Ha；最大力分量误差分别为1.288e-5、1.168e-5、1.042e-5、1.357e-5 Ha/Bohr。

必须报告的限制：旧严格联合参考判据（能量<1e-8、力<1e-6、最终D误差<1e-7、commutator_max<1e-6）通过帧数仅0/0/1/0。不是SCF未收敛，但不能称为达到旧严格精度。四阶平均初猜最好，不代表最坏力误差也最好。

一阶cs605、二阶cs633、三四阶cs653；并发计时。四阶accounted仅低0.90%，不能称显著端到端加速。三四阶求力时间几乎完全相同；其他组差异可能来自环境，但未做受控归因。

## 5. Claude 接手所需目录

Torch登录用户：wz2999。项目根：/home/wz2999/projects/QHFlow2-hres。

| 实验 | 代码目录（根目录下） | 主要结果目录 |
|---|---|---|
| 原万步主实验 | experiments/11_md10ps_cpu | /scratch/wz2999/experiments/hres_md10ps_h200 |
| SAD/linear与六方法诊断 | experiments/12_baselines_diagnostics | /scratch/wz2999/experiments/hres_diagnostics |
| A–E消融、D/E长程 | experiments/13_ablation | /scratch/wz2999/experiments/ablation；full/A…E |
| 主实验W&B同步 | experiments/14_wandb_md10ps | 主结果下wandb_sync |
| 同节点D/E公平计时 | experiments/15_de_fair | 读取该目录脚本/config确认输出位置 |
| 更新频率消融 | experiments/16_update_frequency | /scratch/wz2999/experiments/ablation/update_frequency |
| 独立D/E MD | experiments/17_independent_md | 读取该目录脚本/config确认输出位置 |
| 一至四阶外推 | experiments/18_extrapolation_order | /scratch/wz2999/experiments/extrapolation_order |
| CPU/GPU对照 | experiments/19_gpu_validation | /scratch/wz2999/experiments/extrapolation_gpu_validation |

关键文件：

- 外推 summary_00005_00300.json；order_1…order_4/result_00005.json…result_00300.json。
- ablation/full/results_00300.md、summary_00300.json保留旧300帧结果。旧备份里“Total accounted”曾实际为均值，解释时核对，不照标题当总和。
- ablation/frame1000_gradient_trace/trace.json。
- ablation/frame1000_convergence_comparison/trace.json。
- ablation/frame1000_default_threshold/trace.json。
- 主实验 progress_report_07000.md、report_snapshot_07000.json、cpu_transition.json。
- 分块消融 analysis_00002_01000/interpretation_report.md 位于诊断结果体系，必要时精确搜索定位。
- 各实验 jobs.json 是任务清单；ablation还有 extension_1000_jobs.json。先读清单再判断状态，别重复提交。

## 6. W&B

Entity：jl16678-new-york-university。

- ablation：https://forge.coreweave.com/wandb/jl16678-new-york-university/ablation
- 主万步：https://forge.coreweave.com/wandb/jl16678-new-york-university/hres-md10ps
- 高阶外推：https://forge.coreweave.com/wandb/jl16678-new-york-university/aspirin-extrapolation-order

外推run ID：poly-default-300-order1…order4。已核实每组300条history、finished。其余run状态必须重新查。

原W&B SDK连接api.wandb.ai，凭据已在远端环境配置；不要打印密钥。不要让两个writer同时续写同一个run。新GPU结果应显式标注backend/GPU型号并与CPU区分，不能混成一条无标识的耗时曲线。

## 本地已交付材料

工作区：C:/Users/zhouw/.codex/.chatgpt-projects/g-p-6aac9b5433d48191929f91cfae9abfc6

- outputs/report_2026-10-26/实验报告_2026-10-19至26.md：外推完整表、误差判据通过数、阈值消融。
- outputs/report_2026-10-26/extrapolation_metrics.json：外推提取指标。
- outputs/frame1000_gradient_trace/norm_gorb_frame1000.png、.pdf、trace.json：第1000帧梯度轨迹。
- EXPERIMENT_PREFERENCES.md：最新阈值、GPU和用户自行提交规则。
