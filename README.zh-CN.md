# 基于应变数据的强引力透镜引力波事件配对识别

本仓库提供论文 "A Physically Characterized Time-Domain Ranking Statistic for Pairwise Identification of Strongly Lensed Gravitational-Wave Candidates" 的代码、结果文件和分析记录。代码及正式技术文档以英文版本为准（见 [README.md](README.md)）。

**PI-ResNet** 是一个神经网络：输入两个已探测到的双黑洞事件在全部探测器中的白化应变数据，输出这两个事件是否为同一强透镜源的两个像的评分。每个事件单独编码，配对评分由两个编码计算，因此 N 个事件的星表只需 N 次编码和 N(N-1)/2 次小网络计算。本仓库在高斯噪声中的模拟族群上测量这种统计量的表现；它不是完整的搜寻流水线，也未在真实探测器数据上运行。

## 当前分析

论文报告的全部内容位于 [experiments/apjs_revision/v3/](experiments/apjs_revision/v3/)：

- `PROTOCOL_V3.md`：按时间记录的分析方案，说明哪些决定在看到分数之前作出、哪些在之后作出，并记录了对模拟的两处更正（第一个像的到达时刻，Addendum 10；II 型像的符号，Addendum 16）。
- `results_uu/`：结果文件；`results_uu/README.md` 是由这些文件生成的结果表。
- `make_paper_figures.py`、`make_paper_numbers.py`：由结果文件生成论文的全部图和全部数值。
- `cost_model/`：三种分级搜索的计算成本模型。
- `checks/`：数值检验（像的相位符号约定、信号持续期间的探测器响应、用独立代码重算工作点）。

**模拟。** 双黑洞与星系透镜由 `ler` 1.0.2 按其默认模型抽样（主质量：GWTC-4.0 族群分析的“双峰加折断幂律”模型；并合率密度取 Ng 等 2021，至 z = 10；带外部剪切的椭圆幂律透镜）。事件的探测判据为 20 Hz 以上的观测网络信噪比大于 8，透镜系统需有两个像被探测到。信号采用 IMRPhenomXPHM，噪声为高斯噪声，灵敏度分别对应 O4（LIGO Hanford、LIGO Livingston、Virgo，数据自 20 Hz 起）和爱因斯坦望远镜（三台 ET-D 干涉仪，数据自 5 Hz 起）。

**结果。** 在每对非透镜事件的假阳性概率为 1e-3 时的效率（百分比；四次不同随机种子训练的平均值与范围）：

| | ET | O4 |
|---|---|---|
| PI-ResNet | 38.6（32.8 至 42.0） | 19.0（17.5 至 19.9） |
| PI-ResNet 加时间延迟 | 49.2（43.7 至 51.7） | 61.0（60.7 至 61.1） |
| 四次训练的 logit 取平均后作为一个统计量 | 52.6 [51.6, 53.9] | 20.8 [20.0, 21.7] |
| PI-ResNet，背景仅取啁啾质量相差 10% 以内的非透镜事件对 | 15.1（11.9 至 19.9） | 8.1（6.9 至 9.2） |

把同一网络各次训练的 logit 取平均作为一个统计量时（同一批事件对），PI-ResNet 为 53.6%（ET）和 21.0%（O4），早期融合网络为 56.1% 和 8.6%：在 O4 灵敏度下 PI-ResNet 的效率是早期融合的两倍以上；在 ET 灵敏度下两者效率相当，PI-ResNet 的优势在于计算成本（早期融合必须对每一对事件完整计算）。

使用这些数值时请注意：在 ET 灵敏度下，不同随机种子训练的网络之间的差异大于单次评估的统计不确定度；假阳性主要是啁啾质量几乎相等的非透镜事件对，若搜寻本身只比较啁啾质量相近的事件，应以上表最后一行而非第一行的效率为准；ET 星表只包含由 20 Hz 以上信号即可探测到的事件，按全频带选择重新加权后，种子 42 网络在 ET 的效率为 31.4%（而非 42.0%）；在星表搜寻所需的假阳性概率下，基于后验的统计量 PO2.0 效率更高，而 PI-ResNet 不需要后验，1e5 个事件的全部配对可在 1.8 个 CPU 日内完成评分。

**存档。** 本分析对应两个 Zenodo 记录的 4.0.0 版本。代码、训练权重与分数：concept DOI [10.5281/zenodo.21311077](https://doi.org/10.5281/zenodo.21311077)（MIT 许可）；模拟应变星表：concept DOI [10.5281/zenodo.24049602](https://doi.org/10.5281/zenodo.24049602)（CC BY 4.0）。在 3.0.0 及更早版本的星表中，II 型透镜像的整体符号相反（见 PROTOCOL_V3.md，Addendum 16），请勿使用。

## 早期版本（v2.2.2）

仓库其余部分（`src/`、`experiments/reproducibility/`、`results/`、`docs/`）记录第一个版本：单探测器输入、均匀先验的 SIS 与点质量透镜。其统计分析可由 `results/` 中保存的预测结果重跑；其应变数据由分析服务器上的生成脚本产生，这些脚本不在本仓库中（见 [docs/ARTIFACTS.md](docs/ARTIFACTS.md)）。主要结果见 [docs/RESULTS.md](docs/RESULTS.md)，基线模型配置见 [docs/BASELINE_CONFIG.md](docs/BASELINE_CONFIG.md)，执行顺序见 [experiments/reproducibility/README.md](experiments/reproducibility/README.md)。
