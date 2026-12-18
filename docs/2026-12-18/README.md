# 实验执行说明

先读 START_HERE.md。代码基线为 [PrismQuant-reasoning-W4A4KV4 的 2ce2ad2](https://github.com/ForeverBlue816/PrismQuant-reasoning-W4A4KV4/tree/2ce2ad22ecda3341c96c389ab3dd60a722bbb103)。开发集数值来自研究者 12 月 18 日的更新。已有数据与新分支分开归档。记录 git SHA、题号、种子、校准策略和核验命令。

## 原 INT4 结果

- 沿用 configs/v_rounding/freeze.json 和现有驱动。先查已完成的开发检查与自动依赖，不重复提交。自动检查通过仅表示数据与运行一致性过关。
- 结果就绪后在仓库根目录执行 `python scripts/analysis/vr_report.py heldout --tf-sets heldout answer_set`。22 条长轨迹仅 2 条以正确的 boxed 答案结束。32 题答案集按 BF16 答对筛选，条件 NLL 不能替代自由生成准确率。
- 仅当真实 A4 投影误差或答案 NLL 至少一项上 B 同时优于 A、C，按题配对的 95% 区间均排除零且差异大于 A_repeat 与 A 的噪声时，才动用 48 题确认。沿用预注册的聚合、重复和随机种子。原 held-out 和原 48 题均不用于 MX 选策略。
- 4 条开发样本上的能量和敏感度分开解释。第 0 层 head 0 常数方向能量约为 51.3%，该层加权 ρ 约为 0.0057。四层加权 ρ 低于 2/129。单组线性预测不能直接预测所有头相加后经动态 A4 的误差。高 ρ 样本过少，尚未验证阈值上侧。R2 共享本身也无法证明最多一个头能量高。

## A4 诊断

复用 scripts/vr_local.py 的 Sink.chunk，在独立诊断入口中采集。保持原始计算精度和求和顺序。令 x*=star，x_j=star+delta，W=module.o_proj.weight。Q 为原 dynamic_asym_int4 的量化再反量化。Q* 固定使用 x* 的 A4 网格，照原实现保留分组、截断、退化组、舍入与元数据精度。先验 Q*(x*) 与 Q(x*) 对齐。固定网格仅用于诊断。

```python
from a4_split import terms, check, excess, reference_grid, fixed_qdq
base = self.base
grid_star = reference_grid(base, self.vr, star, group)
L = delta @ weight.T
F = (fixed_qdq(star + delta, grid_star) - fixed_qdq(star, grid_star)) @ weight.T
D = (base.dynamic_asym_int4(star + delta, group)[0] - star_a4) @ weight.T
rows = terms(L, F, D)
check(rows)
# 对齐 prompt / layer / query 后运行
ba = excess(rows_A, rows_B)
ca = excess(rows_A, rows_C)
```

以上为 Sink.chunk 接入示意。参考网格从 pq_vround.v_qdq 的 nearest 分支提取，先对照集群端真实 A4 验证。PyTorch 接口仍需在集群验证。三种误差均对齐各自的 V* 参考。先加总平方误差，再求 B/A、C/A，给出每题分母和原始量。单独按运行时的 quantized V + recent correction 计算完整输出核验，尤其核验接近 A4 边界的位置。若真实路径不能复现反转，先报告路径差异，再讨论机理。

对 j 的投影误差向量有 F=L+h，D=F+r。代码逐查询保存线性项、固定网格增量 ‖h‖²+2⟨L,h⟩、动态网格增量 ‖r‖²+2⟨F,r⟩。对 B 和 A 的各项作差后加总等于动态误差的 B−A。所有头先联合投影再平方。真实 A4 与线性 B/A 的分母不同，不能把两个比值相减当作贡献。按 B−A 的正向差额降序取前 1% 查询，报告其占全部正向差额的比例及全体有符号净额。若动态增量主导，再固定其中一个参数，分别只释放 scale、只释放 offset，保留二者交互。不要把极值通道变化的相关性写成独立因果证据。

## MXFP4 首轮回放

1. 新配置仅在 scripts/pq_vround.py 的 value_qdq 等价位置替换 R2 后的 V，沿用原始时间掩码与高精度补偿。窗口边界测 age 为 31、32、33 的行。检查一次性和分块结果、未替换层、K 路径、整头形状和最近舍入。第 0、9、18、27 层局部回放每次只换当前层。另在同一批前缀与 W4A4K4 上，比较所有层 INT4 V 和所有层 V 保留浮点，作为 V 路径的干预参照。它没有理论最优保证。
2. [OCP MX 1.0 表 1](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) 定义块格式。MX 每块 17 字节，每头 68 字节，净载荷 4.25 bit/值。按现有 INT4 的每 128 个码另存 FP16 scale 和 FP16 offset，逻辑载荷也为 68 字节。核实实际 dtype 后再确认。另计高精度尾部、对齐、方向表、临时空间和时间。NumPy 模拟与逻辑载荷不能证明硬件加速。
3. 使用 mx_ref/PrismQuant_MXFP4_V.py。对非零块的参考尺度取覆盖最大绝对值的最小二次幂，即 2^ceil(log2(amax/6))，指数截断到合法范围。零块按代码处理。该选择是本次实验固定的尺度规则。所有 MX 策略复用相同输入的尺度。方向保护仅在相邻可表示值中搜索，逐块以最近偶数舍入为可退回的基线。校验真实输入的码字、尺度、SSE 上限、改码率、整头误差和 A4 后误差。
4. 用最小切片先校验 NumPy。正式回放按源 token 缓存编码结果，避免反复对整个历史做 CPU 动态规划。设备端实现需对照参考编码器。拟合时可以重复算分，实际推理每层只用一张固定表，不能读取未来的答案或梯度。

## 第 9 层的推理适配

为控制计算，先跑一次预先固定的低成本实验。第 0 层是机制诊断，第 9 层是独立的方向选择试验。选择第 9 层是本轮设计决定。保持目标层外全部 C0 不动。局部 V* 表示只将目标层的 V 恢复到未量化值。先用 4 条样本核对实现，再在打开新测试集前冻结以下约定。

- 用原 development 的 32 个题号校准。另从 MATH 训练池按题号顺序选 32 道从未参与本轮选择、与原分组、P1(a/b)、48 题和基准测试题均无交集的新题。用全局题号和规范化题干双重排除。先保存题号，不按对错挑题。若覆盖不足则报告不足。按题取 BF16 原始输出前 1,024 个 token，要求仍在思考并且尚未提交最终答案，记录不符合数。避免重编码字符串。各策略用相同 token IDs、同一作答模板、各自重建 KV。按已出现与未出现正确答案分层。
- 候选错答优先取已有独立采样中首个同格式、评分器确认不等价的有效答案。缺失时仅用冻结的基线生成至多两次短答案，固定种子 901 和 902。无可信错答时保留该题用于 NLL 和生成评测，另报配对候选覆盖率，不根据被测策略重选。正确答案和错答的模板相同，仅对答案内容 token 计分。
- 对一个前缀计算 m=正确候选的平均 log p 减错误候选的平均 log p。另在同一思考前缀、未插入答题模板时计算 lm=下一个 BF16 轨迹 token 的 log p。所有数值均由真实动态 A4 经后续层计算。m_ref 和 lm_ref 使用目标层 V*。每题等权，按题内事件平均。Task 选择使 (m−m_ref)² 最小的一张表，LM 用同一批题和相同候选表最小化 (lm−lm_ref)²。保留参考误判的题，另报其结果。这一轮无需 STE 或梯度。
- 共 10 张固定表。表 0 是 RNE，表 1 保护常数方向，表 2 至 9 为种子 901 产生的 8 张 Walsh 方向表。表 2 是事先指定的随机对照。每表有 2 个 KV 头 × 4 个块。表内编号 0 表示 RNE，1 至 32 为 32 阶 Hadamard 的行号。Task 和 LM 都允许退回 RNE。若二者选择相同，直接报告无法区分，不能宣称推理特异性。
- 在新题上首先比较 Task、RNE、固定随机、LM 和常数方向，去重后运行。主指标为相对 V* 的分差失真。另列原 INT4、正确答案 NLL、正误排序翻转的两个方向、参考偏错的比例以及真实 A4 投影误差。按题配对 bootstrap 20,000 次。保存每题数据。Task 持续优于 RNE 和固定随机、两组分差失真差值的 95% 上限均低于零，且正确答案 NLL 点估计不比 RNE 差时，才跑独立题续写。相对 LM 也有可靠优势，才支持推理信号的额外价值。区间宽时结论为证据不足。此规则只用于筛选下一轮。
- 续写用再独立的 32 道训练池题和两组配对种子。每题从同一前缀分为立即提交、再思考最多 512 token 后提交两支。若自然结束就使用其答案。模板、停止条件和回答预算相同。每个方法内部统计错转对与对转错，按题聚合种子。总生成 token 除以正确数，零正确时写未定义。给出最终准确率差及区间。只在新题重现任务收益后再规划端到端自由生成。

### 脚本接口

在 mx_ref 目录运行。NumPy 参考实现需要 agent 在模型侧生成评分数组。先根据 catalog 中相应头的四个编号编码，不能把表索引当作单块编号。

```python
from fit_direction import encode, mx
from fit_replay import catalog
ids = catalog()[policy_index, kv_head]
packed, scale = encode(v_eligible, ids, eps=0.01)
vhat = mx.dequantize(packed, scale)
```

每份 npz 含 qid、m_ref、lm_ref 三个 [N] 数组，m、lm 两个 [N,10] 数组，按表索引排列。每行对应一个有效事件。qid 使用稳定整数或字符串，禁用对象数组。测试可只提供已冻结的去重表，按列给出一维整数 policy_ids。工具不检查题干重复，需先在数据侧完成。fit_direction.py 中的梯度近似只供后续比较，首轮仅复用其中的 encode。

```bash
python ../a4_split.py
python PrismQuant_MXFP4_V.py
python fit_replay.py --selftest
python fit_replay.py --catalog > catalog.json
python fit_replay.py --fit train.npz > policy.json
python fit_replay.py --score test.npz --frozen policy.json > score.json
```

## 附加材料仅供回顾

optional 中收录已有 1,740 个模型与题目配对的题号和长度审计。运行 `python optional/audit_pairs.py --repo /path/to/repo --out /tmp/pq_audit` 可在 2ce2ad2 上核对 12 个数据文件。gt 表示输出 token 总数严格大于阈值，包括作答部分。1.5B AIME 在 12,288 处只有 PQ 超长的 20 题中 BF16 答对 12 题，PQ 为 0。反向 20 题为 1 对 3。7B 在 8,192 与 12,288 的分组结论会变。此处只有一个种子，分组依据事后生成长度。不要据此设早停点或挑 MX 校准题。若后续需查轨迹差异，先独立冻结种子，在全部配对题上交叉比较前缀来源与续写模型，复用相同前缀 ID，按各模型重建 KV。
