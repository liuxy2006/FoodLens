# FoodLens 成员 C · C2 数值失控与独立边界实验

## 已核对的实机失败

已将用户提供的 Kaggle 文本导出拆分到 [原始输出目录](../outputs/member_c_c2_pilot/real_kaggle_c2_text_export)。附件 SHA256 为 `7d07bcf15c06cfe2aedf9f54fb9a6c4abeaf5f9e5216ddd05bc986aa307f5485`。[逐条数值词素审计](../outputs/member_c_c2_bounds/20261203_090212_43046b2e/saved_c2_numeric_audit.json)核对了四条记录的图片、split 和实际 [Prompt C2](../configs/member_c_prompt_c2.txt) 指纹，同时保留原文和新增 token。

- 西瓜图 `dish_1561567053` 的 `total_weight_g` 原样写成 `100000000000000000.0`。这是普通十进制，整数部分为 1 后接 17 个 0。新增 token 的 0 基位置 68–84 连续 17 个 ID 32，随后是 ID 30、32，对应字符串中的小数点和尾部 0。该行 130 个新增 token，EOS 为 49279，掩码调用 130 次，没有触及 1024 上限。证据支持这一次是数字 token 反复续写；不足以归因到某个模型参数或训练样本。
- 原始 [正式 Schema](../task2_diet_record/schema.py#L5)对六个数值字段规定 `type: number`、`minimum: 0`，无 `maximum`。原 [生成 EBNF](../task2_diet_record/constrained_json.py#L10)允许至多 18 位整数和 12 位小数，排除科学计数法。整数部分恰好 18 位，因此这次数字合法。C2 的求和要求是自然语言提示，生成状态只约束各字段词法，没有将 `items` 的数值加入整盘重量状态。
- XGrammar 0.2.9 的 JSON Schema 转换器解析整数与实数的 `minimum`、`maximum`，上游实数测试覆盖分数边界和最多 6 位小数的范围匹配。项目原运行采用自定义 EBNF，未调用 JSON Schema 数值范围转换器。本实验沿用对象语言和原 12 位小数精度，为六个字段各接入精确的十进制区间文法，避免一并改变字段顺序、空格或数值精度。[0.2.9 转换器](https://github.com/mlc-ai/xgrammar/blob/v0.2.9/cpp/json_schema_converter.cc#L1036) · [0.2.9 实数边界测试](https://github.com/mlc-ai/xgrammar/blob/v0.2.9/tests/python/test_json_schema_converter.py#L3006)

## 原版 v1 train 分布

使用固定 SHA256 的 v1 train JSONL。2,338 盘，8,368 个原料项，仅用 train。分位数取最近秩 `ceil(p × n)`，无插值。[机器可读分布和边界](../outputs/member_c_c2_bounds/20261203_090213_89eeb882/numeric_bounds.json)

| 字段 | P50 | P95 | P99 | P99.9 | 最大值 | 生成上限 |
|---|---:|---:|---:|---:|---:|---:|
| item weight_g | 42.0 | 148.0 | 217.0 | 383.0 | 2991.0 | 4000 |
| total_weight_g | 172.0 | 497.0 | 697.0 | 901.0 | 3051.0 | 4000 |
| total_calories_kcal | 195.4 | 637.8 | 919.1 | 1268.2 | 3943.3 | 5000 |
| protein_g | 10.3 | 53.0 | 92.6 | 142.6 | 147.5 | 200 |
| fat_g | 8.4 | 38.4 | 62.4 | 89.8 | 106.3 | 150 |
| carbohydrate_g | 15.4 | 51.2 | 67.6 | 85.9 | 844.6 | 1100 |

上限取 train 最大值 × 1.25，再向上取 500 g/kcal 或 50 g 的边界。全部原始训练值都在区间内，较大的合法份量保留余量。P99 仍用于语义诊断。实验边界不是食品物理极限，罕见的超大份量仍可能超出。2000 g 仍在本次生成范围内，因而这项改进针对数值失控，并保留原先的份量偏差供诊断。

## 两图真实对照

五项 MSE 顺序为盘重、热量、蛋白质、脂肪、碳水。按 split 分开，每格分母为该 split 的一张图。语义问题数由扩展校验器离线复算。无上限的 C 和 C2 不产生边界拦截计数。四条记录均通过 Schema、正常 EOS，无 Prompt Echo。

| split · dish_id | arm | Schema | Micro-F1 | TP/FP/FN | 五项 MSE | 绝对重量差 g | 语义问题 |
|---|---|---|---:|---|---|---:|---:|
| train · dish_1559149688 | C | 1/1 | 0.2857 | 1/5/0 | 3308761, 516242.25, 5990.76, 6561, 9564.84 | 4000 | 13 |
| train · dish_1559149688 | C2 | 1/1 | 0.6667 | 1/1/0 | 6561, 32942.25, 5990.76, 6561, 9564.84 | 100 | 3 |
| val · dish_1561567053 | C | 1/1 | 0.6667 | 1/1/0 | 6561, 259.21, 0.25, 96.04, 11.56 | 30 | 4 |
| val · dish_1561567053 | C2 | 1/1 | 0.6667 | 1/1/0 | ≈1e34, 681.21, 0.25, 0.04, 43.56 | 99999999999999700 | 5 |
| train / val 各一张 | C2-Bounded | 待实机 | 待实机 | 待实机 | 待实机 | 待实机 | 待实机 |

鸡蛋图的 C2 输出 `eggs` 和 `scrambled eggs` 各 100 g，盘重 100 g，三大营养素合计 300 g。新增语义检查标记该近似重复而保留两条。西瓜图的 C2 输出两条 cuttlefish，三项 item 合计 300 g，盘重却是 `100000000000000000.0`。C2 的 F1 改善来自 train 图，唯一 val 图的 F1 未变化。

## Kaggle 只运行新组

使用现有 CLI。将 [已拆分的原始 JSON/JSONL](../outputs/member_c_c2_pilot/real_kaggle_c2_text_export) 放到 Kaggle 可读取的目录。下方路径按实际挂载调整。省略 `--run` 只预检。

```bash
cd /kaggle/working/FoodLens-C
python -m scripts.run_member_c_semantic \
  --model /kaggle/input/models/itsraininnnn \
  --data /kaggle/input/datasets/yimei1/foodlens-dataset \
  --output-root /kaggle/working/member_c_c2_bounds \
  --bounded --reuse-c2-run /kaggle/working/real_kaggle_c2_text_export \
  --run
```

`--reuse-c2-run` 核对旧运行的 Prompt、样本、图像、依赖版本、基础模型及 Processor 文件哈希、原始文法、EOS 和解码设置，只生成两条 C2-Bounded。新输出的 `samples.jsonl` 标记原始记录来源、新生成和尝试序号，保留原值。本方案使用解码时掩码，没有裁剪和重试。 `summary.json` 的 `by_split` 分开报告 train 和 val 的正式及语义指标。边界触发次数指：在同一条有界输出前缀上，旧文法允许的 greedy 首选 token 被新文法拒绝的次数。原 C/C2 记录没有做这种探测，次数为 null。

启动两张图前，XGrammar 会在完整 JSON 上逐字段验证等于上限、越界一个最小小数、超界整数、长度异常及指数写法。CPU 测试穷举了生成的整数规则以及关键小数端点。**数值层判断：有界文法排除了原始异常词素，Kaggle 上的 C2-Bounded 质量和实际触发次数仍待实测。** 本机没有实际 XGrammar/Torch、基础模型和 Processor。**C2 可以保留作候选，当前不替换 C。** 单张 val 没有食材 F1 增益，仍有重复和失控数值。两图结果不用于宣称正式验证集改善。
