from datasets import load_dataset
from pathlib import Path
import json

# 下载 Hugging Face 数据集
dataset = load_dataset("FreedomIntelligence/Huatuo26M-Lite")

print(dataset)

# 创建保存目录
output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

# 保存 train split 为 json
train_data = dataset["train"]
output_path = output_dir / "huatuo26m_lite_train.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump([train_data[i] for i in range(len(train_data))], f, ensure_ascii=False, indent=2)

print(f"数据已保存到: {output_path}")
print(f"总样本数: {len(train_data)}")
print("第一条样本:")
print(train_data[0])
