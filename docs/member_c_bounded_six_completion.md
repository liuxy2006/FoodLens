# 成员 C · C2-Bounded 六图补充验收

## 固定任务和归档

依据 [v1 固定六图配置](../configs/member_c_prompt_abc_v1.json)，新生成只包含以下四张。现有两张 Bounded 记录留作原样复用。

| 划分 | 补跑 C2-Bounded | 原样复用 C2-Bounded |
|---|---|---|
| train | `dish_1559149615`、`dish_1559149650`、`dish_1559149719` | `dish_1559149688` |
| val | `dish_1561567086` | `dish_1561567053` |

- 必需的 Bounded 归档为 `/kaggle/working/member_c_c2_bounds/20261203_093039_b0b7716f`。读取 `samples.jsonl`、`runtime.json`、`summary.json` 和 `numeric_bounds.json`。要求原两图有生成及 EOS 证据，图像与 Prompt 哈希相符，原运行比较通过，训练标签哈希、字段上限和有界文法均相同。
- 必需的 C/C2 归档为 `/kaggle/working/member_c_c2_pilot/20261203_084338_6200455a`，读取 `samples.jsonl`、`runtime.json`、`summary.json`。两组只各有两条记录。
- 可选旧六图 C 归档为 `/kaggle/working/member_c_constrained_json_v1/20261203_064458_a346944d`，同样读取三个文件，选取旧 `C_constrained` 臂。已用本地原始导出核对，这次旧六图 C 与 C/C2 两图归档中的重叠 C 输出文本及 token 相同。若两处冲突，停止。

源码预检先核对 v1 标注和六图文件、归档行覆盖、Prompt、数值边界与已保存文法，输出明确的四条生成计划。显式运行后，重新核对基础权重与 Processor 文件哈希、Torch/Transformers/XGrammar 版本、解码参数和 EOS，使用真实 matcher 重放已归档 token。任一已保存记录不符合时停止，不能交由模型补做。C2-Bounded 两张历史图保留原始文本、token、掩码日志，四张新图使用同一模型和文法。

## Kaggle 命令

待代码提交并同步到 Kaggle 后，在 `feat/member-c-diet-record` 的新增 commit 执行。原已推送的 `900d9aaecfe5baa85256d5961c29f30b6a5c24dd` 尚不支持续跑选项。

```bash
cd /kaggle/working/FoodLens-C
python -m scripts.run_member_c_semantic +  --model /kaggle/input/models/itsraininnnn +  --data /kaggle/input/datasets/yimei1/foodlens-dataset +  --output-root /kaggle/working/member_c_c2_bounds_six +  --complete-bounded-six /kaggle/working/member_c_c2_bounds/20261203_093039_b0b7716f +  --reuse-c2-run /kaggle/working/member_c_c2_pilot/20261203_084338_6200455a +  --reuse-c-six-run /kaggle/working/member_c_constrained_json_v1/20261203_064458_a346944d
```

默认只预检，确认 `completion_plan` 恰好包含表中的四图后，在相同命令末尾追加 `--run`。如果旧六图 C 的目录已不在当前会话，可用原版归档的实际挂载路径，或者省略 `--reuse-c-six-run`。必需的两套归档缺失时预检失败。套用之前同一个本地 SmolVLM、Processor、CUDA、PyTorch、Transformers 和 XGrammar 环境即可。

## 验收产物

每次运行创建新的时间戳目录，历史结果只读。 `samples.jsonl` 保存原始 JSON、token、Schema、EOS、token mask 及数值词素边界状态，`generation_origin` 区分复用和新生成。 `semantic.json` 保留质量差、精确重复、近似重复及其他告警。 `summary.json` 包括 `overall`、`by_split`、`per_image`、`planned_generation`、实际 `new_generation_count` 和可配对情况，原始指标继续使用既有评分实现。

- C2-Bounded 应有六图完整结果，其中两条复用、四条新生成。检查原始解析、正式 Schema、真实 EOS、全部数值是否处于边界内及是否等于边界，并分开读食材 F1 与五项 MSE。
- C2 的完整六图和完整 split 指标为 unavailable，`official` 为 null。 `available_subset_official` 附上可读的两图诊断分母及缺失 ID。C 在传入独立六图归档时有完整结果，否则同样按可用范围报告。
- 单图 TP/FP/FN 和五项 MSE 在 `per_image` 中。每图 MSE 即平方误差。语义警告不修改原始预测或正式评分。两张 val 图是小样本诊断，不能用六图总体池化分数宣称验证集提升。
