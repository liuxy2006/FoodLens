# FoodLens 成员 C · v1 GPU 运行说明

当前实验使用最初的 `data/raw/annotations.zip`。预检固定校验其 SHA256 `d877e9da81fe0a589220bbf93a218331c678d501611bced476e8cc2a6a743cdf`，将标签和图片准备到独立运行目录。训练只读 train，监控和重载评价只使用指定的 train/val 图片，test 只进入 B 的静态检查。

| 静态检查 | train | val | test |
| --- | ---: | ---: | ---: |
| 原始记录 | 2338 | 414 | 506 |
| 正常解码图片 | 2338 | 414 | 506 |
| 严格标注 Schema 通过 | 2338 | 414 | 506 |
| 缺失或损坏图片 | 0 | 0 | 0 |
| 重复 ID 或路径 | 0 | 0 | 0 |

跨划分的 ID、路径、图片文件 SHA256 和 RGB 像素 SHA256 均无交集。这项检查覆盖精确重复。详细证据在 `outputs/member_c_v1_20261202/v1/v1_audit.json`。39 项直接相关的 CPU 测试通过，覆盖 v1 读取、图片、Schema、监督掩码、推理截取、fresh 初始化与 checkpoint 清单验证。fresh CPU 预检的数据错误列表为空，实际模型加载仍待验证。

## Kaggle 环境预检结果

2026-12-02 实际查看的 [foodlenc 编辑器](https://www.kaggle.com/code/yimei1/foodlenc/edit) 显示 Draft Session off。草稿历史运行显示两块 Tesla T4，使用 `cuda:0`，单卡总显存为 15,636,037,632 B（约 14.56 GiB）。历史 torch `2.11.0+cu130`，Transformers `4.51.3`，PEFT `0.15.2`。历史模型与 Processor 共用 `/kaggle/temp/foodlens_prompt_diagnostics/models/SmolVLM-256M-Instruct-7e3e67ed`，当前路径存在性未验证。

当前 GPU 型号、空闲显存、软件版本、现存模型/Processor 路径及离线加载结果均需在活跃会话中实测。A 记录当前每块卡的空闲/总显存和依赖版本，C 对实际目录调用 `local_files_only=True`。本地检查也缺基础权重、Processor 和 `torch/transformers/peft`。目前未具备可确认的 GPU 训练条件，现有基础模型快照及配套 Processor 是主要资产阻塞。

## A–H 执行顺序

使用 [当前 Notebook](member_c_repair_kaggle.ipynb)。A 中填写源码目录 `REPO`、原始 `ANNOTATIONS`、原图 `IMAGES`、现存模型和 Processor 的 `MODEL_DIR`。默认执行 A/B。已有资产就绪后将 `RUN_GPU_DIAGNOSTICS` 设为 `True`，从 A 依序运行。默认 `MAX_STEPS=40`，可设为 1–100。A/B 的失败说明会明确指出缺失资产。

| 单元 | 通过条件与失败判断 |
| --- | --- |
| A 环境 | 实际报告 GPU、空闲显存和版本，且 CUDA 矩阵乘法成功、模型文件存在。条件不足输出 `A BLOCKED` |
| B 数据 | 校验原始 v1 ZIP，所有 split 通过 Schema、路径、解码、重复检查。失败停止并给出原因 |
| C 本地加载 | 基础模型与 Processor 在 CUDA 上离线加载成功。查看 `C_load.json` 或 `C_assets.json` |
| D 零样本 | 两张 train 图均生成新增 token，单独记录严格 Schema 合法率。生成异常或空输出失败 |
| E 监督 | 两张 train 图均通过模板前缀、图像 token 掩码、答案监督、EOS、未截断检查 |
| F 新 LoRA | `configure_lora(..., None)` 可执行，优化器只含文本 LoRA 参数 |
| G 小样本 | 4 train + 2 val，步数精确且 ≤100，有限 loss、非零梯度、LoRA 有更新，最终 checkpoint 哈希通过 |
| H 重载与记忆 | 两张 val 重载后的新增 token 与保存前一致。四张 train 的固定样本 loss 下降、Schema 4/4 合法、食材及数值通过记忆检查时才报告过拟合通过 |

G 复用 `task2_diet_record.train` 和 `micro_overfit_config.json`，命令记录在 `G_command.json`。fresh 命令不带 `--init-adapter` 或 `--resume`。F 只检查初始化，G 在独立进程创建并训练自己的新 LoRA。所有运行记录写入 `/kaggle/working/foodlens_v1/<运行ID>/`。
