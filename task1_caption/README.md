# 任务一模型A：ResNet-50整体表示 + GRU

## 已实现功能

- Food-500 Cap JSON/JSONL读取、共享词表和动态Padding；
- ImageNet预训练ResNet-50提取2048维整体特征；
- 2048维特征投影为512维GRU初始隐藏状态；
- 256维词嵌入、单层GRU、Dropout和词表输出层；
- Teacher Forcing及忽略`<pad>`的交叉熵损失；
- 编码器完全冻结、解冻`layer4`两阶段训练；
- 训练日志、损失曲线、最佳及最终检查点；
- 单图和批量贪心推理、统一JSONL预测文件；
- `decode_step()`逐步解码接口，供成员B的Beam Search复用。

## 环境准备

```powershell
python -m pip install -r requirements.txt
$env:FOOD500CAP_ROOT = "D:\datasets\Food-500-Cap"
```

下载的数据由9个Parquet分片组成，先执行一次预处理：

```powershell
python -m data.prepare_food500cap `
  --source "$env:FOOD500CAP_ROOT" `
  --output "$env:FOOD500CAP_ROOT\prepared" `
  --validation-fraction 0.1 `
  --seed 2026
```

预处理程序从官方训练集固定划分验证集，并默认排除与官方测试集完全重复的训练图像。
如只想检查数据统计而不写出图片，可增加`--dry-run`。

当前数据检查结果为19,877条原始训练记录和4,938条测试记录。按随机种子2026划分
并去除126条与测试图像完全重复的训练记录后，得到17,775条训练记录、1,976条
验证记录和4,938条测试记录。配置中的最大序列长度48（含`<bos>`和`<eos>`）可覆盖
约99.5%的实际描述。

## 数据审计

```powershell
python -m data.audit `
  --annotations "$env:FOOD500CAP_ROOT\prepared\annotations\train.jsonl" `
  --image-root "$env:FOOD500CAP_ROOT\prepared\images" `
  --split train
```

## 训练与恢复

```powershell
python -m task1_caption.train_model_a --config configs/model_a.yaml
```

```powershell
python -m task1_caption.train_model_a `
  --config configs/model_a.yaml `
  --resume outputs/model_a/last.pt
```

## 单图与批量推理

```powershell
python -m task1_caption.infer_model_a `
  --config configs/model_a.yaml `
  --checkpoint outputs/model_a/best.pt `
  --image "D:\images\example.jpg"
```

```powershell
python -m task1_caption.infer_model_a `
  --config configs/model_a.yaml `
  --checkpoint outputs/model_a/best.pt `
  --annotations "$env:FOOD500CAP_ROOT\prepared\annotations\test.jsonl" `
  --split test `
  --output outputs/model_a/test_predictions.jsonl
```

## 测试

```powershell
python -m pytest -q
```
