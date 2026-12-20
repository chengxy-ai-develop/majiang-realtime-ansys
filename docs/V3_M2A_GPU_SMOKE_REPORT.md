# V3 M2-A GPU Smoke 报告（T4 16GB，第一阶段）

> 时间：2026-12-20 16:51–17:05（Asia/Shanghai）  
> 代码：`feat/decision-v3` @ `5854f50`；Colab 新建 runtime，Tesla T4 High-RAM，15360 MiB，初始空闲14913 MiB。  
> 范围：在**真实旧15k天凤分片**上验证 M2-A 的 CUDA/AMP 训练、Teacher热启、KL蒸馏、分源eval CLI 与 ONNX 导出。新雀魂15k仍在本地提取（17:04约7008场/30分片），所以这份是核心 GPU 路径的首段 smoke；**双源都非空的最终 smoke 要在雀魂数据上传后再补一次小规模 eval**。

## 1. Colab 环境与数据就绪

- 重新 clone 仓库到 `/content/majiang-realtime-ansys`，HEAD=`5854f50`。
- 安装 `requirements-v3.txt`：torch **2.14.1+cu130**、onnx **1.24.0**、onnxruntime **1.32.0**、numpy **2.4.6**，CUDA True。
- 从临时 GitHub prerelease 下载旧天凤8个分卷，合并后 `/content/v3_tenhou15k.zip` 的 SHA-256 为 `1b30d00e09dbdbc39e6da9df2eb09fe48554b59e9c4a100fc1053c7b516c2537`，与旧归档一致。
- 解压75个 npz 到 `/content/v3_m2_combined`：train59 / val8 / test8，共约844MB。
- 15k Static best 权重下载到 `/content/best_v3_stage1_model_only.pt`：43,154,427 bytes，SHA-256 `80aa546139a05ba6567f4deef85a9971aef3129dae187a80c5bf6a5c81193b28`。

## 2. 1A Oracle Teacher smoke（20步）

严格按 Runbook §4.1：`--mode teacher --init-from 15k静态best --epochs1 --freeze-opp-epochs1 --batch-size512 --grad-accum2 --lr5e-4 --scheduler cosine --warmup-ratio.1 --min-lr-ratio.05 --w-policy1.0 --w-tenpai1.5 --w-wait3.0 --w-score.3 --max-steps20 --val-max-samples4096 --skip-test`。

- Device **cuda / AMP=True**；Teacher参数量10.80M；`--init-from`记录8个oracle_encoder参数张量随机初始化、加载285项匹配权重、新optimizer/global_step0/best_val_loss=inf。
- `opp_frozen=True`，trainable=5.65M；cosine调度20 total steps/warmup2，末步lr=2.5e-5。
- 第20步训练：loss=1.6712（policy0.7619、tenpai0.1490、wait0.2222、score0.0637），无NaN/Inf。
- val4096：val_loss=1.6597、top1=.720703、top3=.954346、**illegal_rate=0**、tenpai_auc=.955701。
- 结束正常生成 `best_v3_stage1.pt`（43,313,186 bytes）与 `teacher_v3_stage1.pt`（43,313,186 bytes），shell退出码 **0**。
- `nvidia-smi`每秒采样：**teacher_mem峰值1217MiB**。

## 3. 1B Student Distill smoke（20步，解冻读河编码器）

按 Runbook §4.1：`--mode distill --init-from 15k静态best --teacher-ckpt smoke_teacher --freeze-opp-epochs0 --batch-size512 --grad-accum2 --lr5e-4 --opp-lr-scale.005 --kl-temp2 --w-policy.6 --w-kl.4 --w-tenpai1.5 --w-wait3.0 --w-score.3 --max-steps20 --val-max-samples4096`。

- Device cuda / AMP=True；Student参数量10.76M；Teacher成功加载并**冻结**；`opp_frozen=False`，trainable=10.76M。
- 修正后的KL尺度下第20步：loss=1.3762、policy0.7602、tenpai0.1490、wait0.2222、score0.0637、**kl=0.0269**（有限且为正），lr末值2.5e-5（opp lr=1.25e-7）。
- val4096：val_loss=1.3549、top1=.715820、top3=.956055、**illegal_rate=0**、tenpai_auc=.955700。
- 生成静态Student `best_v3_stage1.pt`（43,155,770 bytes）与 `last_v3_stage1.pt`（129,223,621 bytes），shell退出码 **0**。
- `nvidia-smi`每秒采样：**student解冻峰值4939MiB**（约4.82GiB），远低于Runbook的12GB红线，16GB卡余量充足。
- 上述1A/1B结果仅证明工程路径能跑、梯度与KL有限，是20步 smoke **不是模型质量结论**，不能替代正式2 Epoch训练。

## 4. ONNX 导出与 CPU parity

对1B smoke的 `student/best_v3_stage1.pt` 执行 `export_v3_onnx.py`：

- 正常导出，shell退出码 **0**，JSON报告 `size_mb=41.452`。
- B1/B3各输出最大绝对误差中最大值为 **2.0981e-5**（B3 aux_tenpai），全部 `<1e-4`；目标策略logits误差3.81e-6(B1)/4.77e-6(B3)。
- **CPU Batch1延迟15.08ms**，达到<20ms红线。
- 导出对静态Student成功，checkpoint无oracle支路；正式训练后仍须对最终Student重跑一次并归档权重/哈希。

## 5. eval CLI与分源冒烟

`eval_v3.py --ckpt .../student/best_v3_stage1.pt --data-dir /content/v3_m2_combined --split test --max-samples4096 --report-by-source`：

- shell退出码 **0**，device=cuda，自动识别静态Student。
- 前4096条旧天凤test：loss1.01538、top1=.726074、top3=.955078、**illegal=0**、tenpai_auc=.968520、wait_top5=.597569。
- `by_source.tenhou.samples=4096`；`by_source.majsoul.samples=0`且不会报错。**由于雀魂数据尚未上传，此处尚不能算完整双源smoke验收**；新数据汇合后须重跑一条含非零天凤和雀魂的 `--report-by-source`。
- 本地仅保留日志/JSON/截图；43MB级smoke权重在Colab runtime，正式训练不会使用它们，也不得替代线上15k模型。

## 5.1 额外验证：CUDA AMP下Teacher/Distill断点续训（round10）

为降低1A/1B长跑断连风险，在T4上把两套smoke checkpoint目录复制后各验证了一次 `--resume`：

- **Teacher**：日志打印 `已恢复断点: epoch=0, next_shard=0, step=20, best_val=1.65974`，随后在`--epochs2 --total-train-steps22 --max-steps22`下继续到step22；loss1.5807、lr2.5e-5、val_loss1.6594、illegal0、AUC.955701，退出码0。
- **Distill**：重新传入并冻结原smoke Teacher，日志打印恢复step20/best_val1.35487，继续到step22；loss1.3242、**kl=0.0168**（有限正）、val_loss1.3547、top1.7156、illegal0、AUC.955699，退出码0。
- 两条路径均成功恢复了模型、optimizer、GradScaler、global_step/best_val_loss并用cosine继续；日志与摘要已加入`_artifacts/v3_m2_gpu_smoke/m2a_gpu_smoke_evidence.tar.gz`（`teacher_resume.log`/`student_resume.log`及对应summary）。
- 这两个smoke用`--max-steps`在分片中途停止，续训从该分片起点重放（RNG未持久化，不能声称bit-exact）。正式长训的`save_every_shards10`按完整分片边界落盘，断连应使用最后完整分片的last ckpt `--resume`；本次结果证明CUDA/AMP状态恢复与两种mode可继续优化，并非正式训练结果。

## 6. 结论与下一步

核心 GPU smoke **通过**：1A/1B CUDA AMP正常、Teacher热启/冻结/蒸馏有效、KL有限正值、1B解冻峰值4.82GiB、ONNX parity/CPU延迟达标、eval CLI可用。当前唯一未完成的smoke项是“双源都非空的by_source评估”，受雀魂提取未完成所限；待15k提取完→总验收→Colab下载新分片后立即补做，然后启动正式1A（Session1）。

本地证据目录 `_artifacts/v3_m2_gpu_smoke/`：`m2a_gpu_smoke_evidence.tar.gz`（round10最终版3648 bytes，从Colab Files下载）、解压后的 `m2a_gpu_smoke/`日志/六份train_summary json与 `mem_used.txt`/`teacher_mem_used.txt`、四张终端截图 `screenshot_1a_success.webp` / `screenshot_1b_mempeak.webp` / `screenshot_teacher_mempeak.webp` / `screenshot_onnx_export.webp`。Colab实时日志仍在 `/content/m2a_gpu_smoke/` 与 `/content/m2a_smoke_logs.tar.gz`。
