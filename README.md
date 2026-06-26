# medical-agent-posttrain

中文医疗 LLM Agent Post-Training 实验项目。

## 项目目标
基于 QLoRA 对中文医疗大语言模型进行 agent-oriented post-training，
研究模型在工具调用、格式遵循和错误恢复方面的能力提升。

## 目录说明
- data/
  - raw/: 原始数据
  - processed/: 处理后的中间数据
  - train/: 训练集
  - dev/: 验证集
  - test/: 测试集
- tools/: 本地工具与 agent 调度逻辑
- scripts/: 数据处理、知识库构建、训练和评估脚本
- notebooks/: 数据检查与实验记录 notebook
- outputs/: 模型输出结果
- logs/: 实验日志
- report/: 报告相关材料

## 当前阶段
- [x] 项目目录初始化
- [x] conda 环境搭建
- [x] 本地依赖安装
- [ ] 原始数据下载
- [ ] 数据读取测试
- [ ] 小样本抽样
