# 成员 C：Kaggle Schema LoRA 实验

## 根因结论

旧 Notebook `member_c_prompt_diagnostics_kaggle.ipynb` 的设计目标是零样本提示词诊断：
- 固定 2 张 train + 2 张 val 图片；
- A/B/C 三种 prompt 共 12 次生成；
- 只审计 16 张 train 样本的监督 token；
- 不注入 LoRA、不创建优化器、不执行 backward；
- 最终输出 `training_performed: false`。

因此此前看到的 `schema_valid_rate = 0` 是**未微调基础模型的零样本结果**，不是训练后的模型准确率，也不能据此认定 GPU 或梯度更新有问题。

## 数据与 Schema 检查

已对上传的 `annotations.zip` 实际检查：
- train：2338/2338 条 Schema 合法，`target_text` 与 `target` 完全一致；
- val：414/414 条 Schema 合法，完全一致；
- test：506/506 条 Schema 合法，完全一致。

Schema 与课程 PPT《图像描述生成2026》第 58 页一致：
`items: [{name, weight_g}]`，以及 `total_weight_g`、`total_calories_kcal`、`protein_g`、`fat_g`、`carbohydrate_g` 五个非负数值字段。

## 运行顺序

1. 将本 ZIP 中 `task2_diet_record/schema_experiment.py` 和 `task2_diet_record/overfit_config.json` 覆盖到 GitHub 成员 C 分支。
2. 将 `kaggle/member_c_schema_overfit_kaggle.ipynb` 放到仓库 `kaggle/`。
3. 提交代码，复制最新完整 40 位 commit SHA。
4. 在新 Notebook 的设置单元填写 `EXPECTED_CODE_COMMIT`。
5. Kaggle 选择 GPU T4、打开 Internet、Add Input 挂载数据集，按顺序运行。
6. 先运行 25 steps。确认监督审计、有限 loss、LoRA 更新正常后，将 `CONTINUE_TO_100 = False` 改成 `True`，运行下一单元继续到总计 100 steps。
7. 检查 `schema_step100/monitor/step-000100.json`。重点先看 `schema_valid_rate`，再看原料 F1 和营养 MSE。

## 修改点

- `schema_experiment.py`：移除 step 0 的额外生成基线。当前任务已有零样本诊断报告，训练前再生成 16 张 train + 4 张 val 没有必要，会额外耗时。
- `overfit_config.json`：`max_new_tokens` 从 1024 降到 512。上传标注中最长 `target_text` 为 686 个字符，512 token 对该结构化目标留有余量，同时降低无效长生成耗时。
- 新增 Kaggle 训练 Notebook：实际调用现有 LoRA schema-overfit 入口；保留 25-step 检查点与 100-step 恢复流程。

## 编码器冻结

沿用 `vlm.configure_lora()` 和 `training_safety.py`：
- 冻结原始模型所有参数；
- 仅允许 `text_model` 下 q_proj/v_proj 的 LoRA A/B 参数训练；
- 视觉编码器和视觉连接器训练参数量必须为 0；
- `--verify-update` 验证 LoRA 参数更新与梯度范围。

没有解冻视觉编码器。
