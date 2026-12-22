# 基于 TelecomTS 的无线通信异常可解释诊断系统设计与实现

本科毕业设计个人项目，面向 5G 网络已知异常窗口的类型诊断与判别解释。

- 项目主页：[TelecomTS Diagnosis](https://rinkki0412-byte.github.io/telecomts-diagnosis/)
- 数据集：[TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS)
- 拟采用主模型：[MindTS](https://github.com/decisionintelligence/MindTS)（ICLR 2026）

## 研究问题

1. 分析具有足够样本的典型异常类别及易混淆类别对。
2. 研究 MindTS 在 128 点通信测量窗口及可用文本上的迁移适配。
3. 验证逐 KPI 重构误差能否提升浅层决策树的异常类型识别能力，展示分类路径与指标证据。

## 初步算法

**原始 KPI 统计特征（基线）+ MindTS 时序文本多模态重建（主模型）+ 逐 KPI 重构误差特征 + 浅层决策树分类与规则解释。**

设输入窗口为 X（T×K），以训练集拟合尺度变换获得 Z，通过 MindTS 获得同尺度重建 Zhat。计算 E[t,k]=(Z[t,k]-Zhat[t,k])²。分别对 E 的整体及每列求均值与 P95，构造三种分类输入：

| 方案 | 输入特征 |
| --- | --- |
| A | 原始 KPI 的均值、标准差、最小值、最大值、平均绝对变化 |
| B | A + 对各 KPI 平均的逐时误差的均值和 P95 |
| C | A + 每个 KPI 各自的误差均值和 P95 |

在同一训练/验证/测试划分下使用相同浅层决策树设置比较 Macro-F1、逐类 recall、混淆矩阵与双向误判率。验证集选择易混淆类别对和参数，测试集负责最终报告。从树的决策路径读出具体特征、阈值和值，结合曲线进行通信语义解释。

数据划分按原始会话或可追溯来源分组，重叠窗口及同源合成样本归入同组。只从输入 KPI 生成统计描述，诊断前可知工况作为可选文本；标签、故障工单、问答与异常时间标注不进入重建输入。尺度参数仅从训练集获得。

## 初步实现

`algorithm.py` 实现三种特征构造及决策树对照、预测路径提取、分组划分示例。MindTS 尚待复现与适配，代码将同尺度的真实重建值作为后续对接接口。演示使用人工生成窗口与训练集正常样本的中位数重建，输出仅用于检查程序能否运行。

```bash
pip install -r requirements.txt
python algorithm.py
```

实际研究需冻结 TelecomTS 数据版本、核对字段和异常类别，接入 MindTS 重建值，开展正式对照实验。后续记录真实的实验结果和运行资源。

## 参考资料

- [TelecomTS dataset paper](https://arxiv.org/abs/2510.06063)
- [MindTS paper](https://arxiv.org/abs/2603.21612)
- [TelecomTS dataset](https://huggingface.co/datasets/AliMaatouk/TelecomTS)
- [MindTS source code](https://github.com/decisionintelligence/MindTS)

