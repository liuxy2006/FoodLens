# Data

本目录不直接提交数据集。

请在这里记录：

1. 数据集名称；
2. 下载地址；
3. 解压后的目录结构；
4. 数据预处理方法；
5. 训练集、验证集和测试集的划分方式。

## 成员A数据接口

本目录同时保存共享数据代码；原始数据集仍放在仓库外。实际下载内容是9个
Hugging Face风格Parquet分片，字段为`image`、`cat`、`caption`，没有独立验证集。
建议通过环境变量`FOOD500CAP_ROOT`指向这些Parquet文件所在目录。

```text
Food-500-Cap/
├─ train-*.parquet
├─ test-*.parquet
└─ prepared/
   ├─ images/{train,val,test}/
   ├─ annotations/{train,val,test}.jsonl
   └─ preparation_report.json
```

先运行：

```powershell
python -m data.prepare_food500cap `
  --source "$env:FOOD500CAP_ROOT" `
  --output "$env:FOOD500CAP_ROOT\prepared" `
  --validation-fraction 0.1 `
  --seed 2026
```

该程序固定划分验证集，并默认排除与官方测试集完全重复的训练图片，避免测试集泄漏。
随后训练程序读取`prepared`中的JSONL和图片。
