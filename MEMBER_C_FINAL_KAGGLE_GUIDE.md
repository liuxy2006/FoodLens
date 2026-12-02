# FoodLens 成员 C · Kaggle 最终实验

入口是 [member_c_final_kaggle.ipynb](kaggle/member_c_final_kaggle.ipynb)。选用 Kaggle 的 **GPU T4 ×2** 配置，Notebook 记录每块卡的型号和显存，当前实现把模型和训练放到 `cuda:0`。A 单元记录实际包版本和源码信息，不自动安装或升级依赖。

## 挂载与运行

1. 用 **Add Input** 挂载原始 `foodlens-dataset`。默认从 `/kaggle/input/datasets/yimei1/foodlens-dataset/foodlens-dataset` 识别标注和图片目录。若挂载名不同，改 A 的 `DATASET`。多个候选时，填写 `ANNOTATIONS_DIR` 和 `IMAGES_DIR`。B 对三个 JSONL 校验固定 v1 SHA256，确认 2338 train、414 val、506 test，逐图解码，检查严格 Schema、ID 和跨划分精确重复。Test 仅做静态审计。会话重启后可从挂载数据重建 `DATA_ROOT`。
2. 让 `C_SOURCE` 指向包含本次修改的 FoodLens 源码目录。有现成 checkout 或源码 Dataset 时直接复用。指定目录不存在时，A 会从 FoodLens 仓库克隆 `feat/member-c-diet-record`。远端须已经包含本次提交，否则请挂载本地改后的源码。A 打印 Git commit 和工作区状态，挂载源码没有 `.git` 时记录源码文件 SHA256。
3. 使用已有 `/kaggle/working/foodlens_v1/models/SmolVLM-256M-Instruct`，或把 `MODEL_DIR` 指向已挂载的完整快照。C 检查模型权重大小、SHA256、Tokenizer、模板和图像预处理配置。仅缺失或不完整时才尝试固定 revision `7e3e67edbbed1bf9888184d9df282b700a323964` 下载，日志显示下载进度。若本次会话关闭 Internet，把 `ALLOW_MODEL_DOWNLOAD_IF_INCOMPLETE` 设为 `False` 并使用已挂载快照。加载模型和 Processor 走共享离线加载器。[SmolVLM 官方模型配置](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json)
4. 需要 A+C 时，在 A 设置 `A_SOURCE`、`A_CHECKPOINT`、`A_CHECKSUM`。`A_SOURCE` 指向独立的 `feature/member-a-resnet50-gru` 源码目录，须包含 `configs/model_a.yaml`、对应词表及词表 SHA256、`task1_caption` 和 `data` 下的模型和预处理代码。通过 **Add Input** 挂载 `best.pt` 及成员 A 提供的 `best.pt.sha256`。校验文件和权重同目录时可留空 `A_CHECKSUM`。A 的资产缺失、哈希不符或模型加载失败写入 `member_a_status.json`，C-only 可以继续。
5. 依序运行 **A–J**。默认只执行环境、数据、模型、第一张 A Caption 和两张 val 的 C-only/A+C 对照、单图营养演示及小规模结果包。三个开关集中在 A。

| 开关 | 默认为 False 时 | 改为 True 后 |
| --- | --- | --- |
| `RUN_MICRO_TRAIN` | 跳过训练和 checkpoint 重载 | G 先审计四张 train 图，再由现有训练入口运行 Fresh LoRA，使用两张 val 图。`MAX_STEPS` 默认 40，范围 1–100。H 审计重载 |
| `RUN_FULL_EVAL` | 评价两张 val | I 评价完整 **414 张 val**。两种方法使用同一模型和同一批图。有训练请求时，须先通过 H 才开始全量评价 |
| `RUN_BATCH_EXPORT` | 保存小规模原始结果和指标，J 生成当前实验 ZIP | 与全量评价一起开启时保存完整 val Caption、预测、原始 token 轨迹及逐条成功和失败明细 |

切换任何开关后从 A 建立本轮新目录并按顺序运行。G 不加载旧 Adapter。只允许 `text_model` 中 q/v 投影的 LoRA 参数进入优化器，视觉编码器和视觉连接器保持冻结。H 分别判断重载一致性和训练图记忆是否成功。

## 阶段输出与故障定位

| 阶段 | 输出与检查 |
| --- | --- |
| A 环境与源码 | `environment.json` 记录版本、CUDA、显存、源码。检查 GPU accelerator、包导入错误或 `C_SOURCE` 是否为新源码 |
| B 数据 | `data_audit.json` 显示样本数、Schema、解码、缺失与重复。先核对报错的 JSONL 哈希或实际图片路径 |
| C 模型 | `model_load.json` 显示真实类、Processor、设备、dtype、参数量、显存、哈希与复用状态。需要补齐时查看 `download_manifest.json` 和输出中的缺失文件 |
| D A Caption | `member_a_status.json` 和 `a_captions.jsonl`。通过条件是发布校验值匹配、权重严格加载、输出非空，以及 sample_id 同原图路径匹配 |
| E C-only | `c_only_predictions.jsonl` 与 `c_only_metrics.json`。生成原文、token 与错误都保留。Schema 失败单独计数 |
| F A+C | `a_plus_c_predictions.jsonl`、`comparison.json` 和展示表。两种模式都输入同一批原图，A+C 额外提供 A 的描述。`single_image_demo.json` 展示原图对应的结构化营养结果或失败原因 |
| G 小样本 | `supervision_audit.json`、`teacher_loss_before.json`、`train_command.json`、`fresh_lora/run.json`、`steps.jsonl` 和 checkpoint。检查 assistant 前缀、图片掩码、答案 token、EOS、有限且非零的 LoRA 梯度和实际参数更新 |
| H 重载 | `checkpoint_reload.json` 比对落盘和加载后的 Adapter 张量、两张 val 的生成 token 以及固定四张训练图的 teacher-forced loss。完整性清单、张量或 token 不一致均不能算重载成功 |
| I 评价 | `metrics.csv`、`metrics.json` 和 `metrics_details.json`。解析率和 Schema 合法率是格式指标，Precision/Recall/Micro-F1 衡量食材识别，五项 MSE 只在合法预测上计算。无合法预测时，MSE 为 null，CSV 留空 |
| J 导出 | `success_cases.jsonl`、`schema_failure_cases.jsonl`。训练开启并产生数据时附 `training_loss.csv`、Adapter 和 checkpoint。ZIP 在 `/kaggle/working/foodlens_member_c_final/<运行ID>.zip`，可从 Kaggle **Output** 下载 |

阶段均打印开始和结束。A/B/C 等硬错误会保留对应阶段的 `*_error.json`，修复报告所指项再运行。如果已经积累结果且后续失败，可在 Output 中直接下载已有运行目录内容。A 缺资产和 G/H 的训练诊断失败会单独记录，仍可导出已完成的 C-only 结果。格式失败不会改写模型原文。

## 本轮文件和验收

- 新建最终 Notebook 与本指南。三份旧 Kaggle Notebook 保留。
- `vlm.py` 按 `AutoConfig.model_type` 确认 Idefics3，再使用 `Idefics3ForConditionalGeneration`。训练、单图、预测和 checkpoint 重载共享这条加载路径。
- `v1_data.py` 增加挂载版 v1 原始 JSONL 指纹与审计入口。`audit.py` 增加逐批进度并支持报告链接图片目录中的未引用文件。
- `train.py` 在参数更新检查模式下逐步打印 Loss 和更新的 LoRA 张量数。`tests/test_member_c_colab.py` 更新共享加载器接口回归。
- 本地相关 CPU 测试 90 项通过。模型接口测试仅覆盖代码路径。真实 CUDA 加载、A 权重严格恢复、实际 caption、C-only/A+C 生成、LoRA 更新及 checkpoint token 重载需要在 Kaggle 运行验证。本地缺少模型运行依赖，本轮只读审计真实数据，未模拟 Kaggle GPU 或生成模型成绩。
