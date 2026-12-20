# V3 M2-Wave1 工程报告：多源去重、init-from/Cosine 与 Oracle Guiding 管线

- 日期：2026-12-20（Asia/Shanghai）
- 依据：`docs/V3_NEXT_STAGE_PLAN.md`、`docs/V3_M1_M2_REVIEW.md`（Gemini 直接评审）
- 范围：纯本地 CPU 代码与 smoke；不开新的 Colab runtime、不改已发布 ONNX
- 当前结果：**代码管线与本地 smoke 已跑通；全量测试 60 passed / 0 skipped；Gemini 复核的3处修正已合入（见第2.3节、`V3_M2A_RUNBOOK.md`）；正在本地后台提取 M2-A 的15k雀魂王座分片（未完成，不能当训练数据已就绪）。**

## 1. 多源提取与去重（`training/dedup_index.py` + `extract_v3_shards.py`）

### 1.1 数据来源与 CLI

- `--sources tenhou,majsoul --rooms houou,throne --years 2026,2025,2024`：仅匹配 HF 仓库中 `tenhou-houou-YYYY.tar` 与 `majsoul-throne-YYYY.tar`；明确排除 Jade 玉之间、原始 SQLite 与 Tonpuu/Tenhou 东风。
- 仍保留旧 fixture/input-dir 模式兼容；默认 `--sources tenhou`，旧命令和测试不受影响。
- `--shard-prefix ms_` 输出 `train_ms_0000.npz` 等，可与旧15k天凤 `train_0000.npz` 共存同一目录，无需覆盖旧数据。
- 新增 `--default-source` 仅用于无来源标识的本地 fixture/input-dir。

### 1.2 合法性与来源元数据

- `inspect_mjai_game` 只接受：首事件 `start_game`、末事件 `end_game`、`len(names)==4`、`kyoku_first==0`、首局 `tehais` 四家齐全、至少5次 `dahai`。三麻、东风、缺尾事件、坏JSON全部计数拒绝，不进入分片。
- `parse_single_game_v3(..., source_id=...)` 每条样本写入 `source_id: uint8`（`0=tenhou, 1=majsoul`）；`SHARD_FIELDS`、writer/meta 已含该字段。旧15k分片没有该字段时，eval 按天凤0处理，旧数据不重写、不破坏。
- `--input-dir` 的 `.json/.zst/.gz` 等沿用旧压缩格式；`.part` 不会被扫入。

### 1.3 去重与防泄漏

- `canonical_id = tenhou:<log-id> | majsoul:<uuid>`（去掉归档路径与压缩后缀）。
- `content_sha256` 是语义内容指纹：首局 `start_kyoku` 关键字段（场风/局数/本场/庄家/四家配牌/宝牌指示）+ 首局前5次 `dahai` 的 `(actor,pai,tsumogiri)`；不含玩家名/文件名，可识别改名重打包的重复牌谱。
- SQLite `dedup_index.sqlite` 主键 `canonical_id`、唯一 `content_sha256`，并记 `source/year/split/num_samples/shard_prefix`。同ID或同指纹均跳过并计数；每 tar 完成且分片 flush 后提交。
- 切分沿用 `crc32(game_name)%10` 8:1:1；新 Majsoul 的 split 只看其源内路径/文件名，避免跨源互相污染。旧15k天凤 test 保持不动，作为固定纵向基准。

### 1.4 真实格式核验与提取 smoke

- 用 HTTP Range 取到公开 HF `majsoul-throne-2026.tar` 头8MB，解出两局真实四麻半庄做本地核验（未把牌谱提交到git）：

| 样本 | 事件/局数 | inspect合法 | 解析样本数 | source_id | illegal动作 | final_scores和 |
|---|---:|---|---:|---:|---:|---:|
| 260101_009f… | 1255 / 11局 | yes | 537 | 全1 | 0 | 100000.0 |
| 260101_0170… | 1069 / 10局 | yes | 472 | 全1 | 0 | 100000.0 |

- 两局实测 `start_game/kyoku_first=0/names4`、`5mr` 等赤牌写法、`hora.deltas`、暗杠 `consumed`、结束 `end_game` 均被现有解析器正确处理；记录 `_artifacts/v3_m2_probe/majsoul_compat_check.json`（本地证据）。
- 真实 HF `--games-limit 3 --sources majsoul --rooms throne --years2026 --workers2 --shard-prefix ms_` smoke：3场/1,480样本，train/test分片、SQLite索引、source_id与meta均正确；日志 `_artifacts/v3_m2_probe/hf_smoke.log`。
- **仅抽查2局真实格式，不代表整个tar/全部年份转换无坏例；运行期仍有 fail-closed 校验与拒绝统计。**

## 2. 训练管线升级（`training/train_v3_stage1.py` / `eval_v3.py`）

### 2.1 新参数与行为

| 参数 | 行为 |
|---|---|
| `--init-from <ckpt>` | 只加载匹配模型权重，新建优化器；`epoch=0, global_step=0, best_val_loss=inf`；与 `--resume` 互斥。支持 Teacher ckpt→Student 时忽略 `oracle_encoder.*`，缺任何学生键即报错。 |
| `--scheduler cosine --warmup-ratio 0.05 --min-lr-ratio 0.05 [--total-train-steps N]` | 线性warmup + cosine退火；两组lr（主/opp）按原始比例缩放；默认按epochs×估算优化步自动定总步数。`constant`默认保持旧行为。 |
| `--mode student` | 旧纯静态训练，默认不变。 |
| `--mode teacher` | `RiichiDecisionTeacherV3`，每批输入 `oracle_feats (B,3,37)`；1A全信息教师，结束另存 `teacher_v3_stage1.pt`。 |
| `--mode distill --teacher-ckpt ... --kl-temp2.0 --w-kl0.4 [--init-from teacher]` | 纯静态 Student + 冻结 Teacher；在每个样本合法动作掩码内对 Teacher 温度软目标做交叉熵蒸馏，并保留Stage1策略/听牌/待牌/分差损失；导出仍是8输入纯Student。 |

### 2.2 损失实现细节

- `masked_policy_kl` 对 `student_logits/T` 与 `teacher_logits/T` 分别 log-softmax；每个样本只保留合法动作、在动作维求和，再对batch逐样本平均，乘 `T^2`（标准KL尺度，`w_policy0.6/w_kl0.4`才是真实60/40平衡）。非法位 logits 改动不影响损失；测试覆盖same-logits→0、非法位大干扰仍无关、梯度有限，以及逐样本参考公式数值一致。
- distill 总损失：Stage1 监督项（配置权重）`+ w_kl * masked_policy_kl`。教师 `eval()+requires_grad=False+no_grad`，Student 仍受原Stage1损失与蒸馏联合更新。
- `eval_v3.py` 自动识别 Teacher 并加载 `oracle_feats`；Student/旧模型调用签名不变。新增 `--source tenhou|majsoul|all` 与 `--report-by-source`，旧分片缺 `source_id` 视为天凤0。
- 所有 checkpoint 附 `mode`；resume要求mode一致，避免把Student误恢复到Teacher。

## 3. 本地测试证据

- 新增 `tests/test_m2_oracle_pipeline.py` 9项：
  1. 三麻/东风/缺尾/坏JSON fail-closed；语义指纹与玩家名无关、随切牌变化。
  2. 真实天凤fixture `inspect`通过、695样本、source_id0；Majsoul来源标记source_id1。
  3. HF文件过滤仅保留最新3年tenhou-houou+majsoul-throne，排除Jade和SQLite归档。
  4. SQLite同ID/同内容去重与计数。
  5. `run_extraction`多源标记/前缀/去重：两个不同UUID同内容只收1场695样本，输出 `train_ms_*.npz`、source_id全1、DB记录正确。
  6. masked KL数值/梯度/非法位。
  7. warmup→cosine→min-lr比率的调度。
  8. `--init-from`重置global_step/best_val_loss并应用cosine。
  9. 真实fixture上Teacher 1步→冻结→Student蒸馏1步；best ckpt无 `oracle_encoder.*`；ONNX导出成功且仅8输入/7输出、无 `oracle_feats`。
- 新增 `training/validate_m2_dataset.py`：逐分片校验meta总数、split/source计数、source_id、全部专家动作合法、必需shape、game_hash跨split交集、SQLite去重计数，可输出JSON并作为数据验收门槛。已并入多源提取测试：1场695样本audit.valid=True、bad_expert_actions=0、train/test哈希交集0。
- 修正本地input-dir/fixture模式split不稳定：现在与旧行为一致使用basename参与`crc32%10`，不再受绝对临时路径影响；HF tar路径保持原逻辑且当前后台提取不受此修正影响。
- 全量（含旧51）：**60 passed, 15 warnings in 32.83s，0 skipped**；日志 `_artifacts/v3_m2_probe/pytest_wave1_full.log`。
- Gemini复核后3处修正（见2.3）及validator/path稳定性修正合入后全套复跑仍 **60 passed, 15 warnings in 43.44s, 0 skipped**；后台提取占用6核时耗时较高属预期。日志 `_artifacts/v3_m2_probe/pytest_round4_final.log`。
- 运行依赖：本地`.venv`没有`huggingface_hub`，已安装2.8.0；它只用于Colab/本地HF路径，不改变训练测试依赖。

### 2.3 Gemini 复核后的三处精确修正

Gemini 写 `docs/V3_M2A_RUNBOOK.md` 时发现并已在本轮修正：
1. `--init-from`：`mode=teacher` 时若仅缺 `oracle_encoder.*`（Student→Teacher热启）现予放行并打印随机初始化张量数；其它任何缺键仍报错。测试已改为从随机Student ckpt热启Teacher并再蒸馏。
2. `masked_policy_kl`：从“按全部合法动作总数平均”改为“逐样本合法动作求和→batch平均→乘T²”，避免KL被缩小约10×；与-runbook的`--w-policy0.6 --w-kl0.4`匹配。
3. `eval_v3.py main()`：从state_dict键自动检测`oracle_encoder.*`并实例化Teacher，因此CLI可直接全量分源评估`teacher_v3_stage1.pt`。

## 4. 正在进行的下一步与边界

- 已启动本地后台提取（非Colab）：`majsoul-throne` 2026→2025→2024，`--games-limit 15000 --sources majsoul --rooms throne --shard-prefix ms_ --workers6`，输出 `_artifacts/v3_m2_majsoul15k/shards`，日志 `_artifacts/v3_m2_majsoul15k/extract.log`。截至16:25已接受1504场、写出5个`train_ms`分片共500,000样本；进程仍在运行，完成前不要拿它当可训练完成数据。完成后先运行`validate_m2_dataset.py`再做合并/上传。
- 已在本地`_artifacts/v3_m2_combined`铺好旧15k天凤75个分片（从旧归档解出，meta另存`meta_tenhou15k.json`），等待新雀魂train_ms/val_ms/test_ms完成后同目录汇合。旧天凤单独运行新validator：**valid=true**，train5,773,560 / val706,832 / test712,371，全部7,192,763条专家动作合法、bad_expert=0、三对split的game_hash交集均0，唯一game_hash 12035/1472/1493恰合计15000。结果 `_artifacts/v3_m2_combined/validation_tenhou_only.json`。此时没有combined的meta_v3.json warning属预期，待新提取完成后再做总校验。
- 15k天凤旧分片可继续复用（缺source_id视为0）；训练目录需让旧 `train_*.npz` 与新 `train_ms_*.npz` 同目录（Colab上可用hardlink/复制）。旧test仍只评天凤；新Majsoul test独立报告；M2-A通过门槛与止损见 `V3_M1_M2_REVIEW.md`。
- 所有新训练只在CPU fixture做过1步smoke；GPU AMP/长步数/完整30k训练尚未验证，下一步须在T4先做短GPU smoke、观察显存与lr，再启动正式M2-A。没有更改15k发布版权重或ONNX；HUD仍用旧条件发布，直到新候选全量验收通过。
