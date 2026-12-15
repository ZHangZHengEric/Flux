# Flux Omni 视觉头的学习效率

2026-12-15。四层 4096 维 Micro 使用配置初始化，未加载语言模型权重。五组共用随机种子 1981 和相同的 codec 结构初始化。启动日志打印引入 D 组标量前的公共权重 SHA-256。所有评估只针对训练样本，包含当前块的条件，采用两步采样。

| 组别 | 视觉目标 | 训练曲线 |
| --- | --- | --- |
| A | 基础网格加 0.05 倍修正 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/ugmf4lot) |
| B | 基础网格加 0.2 倍修正 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/82wc8x67) |
| C | 基础网格加 1 倍修正 | 排队 |
| D | 以 0.05 初始化可学习的全局系数 | 排队 |
| E | 去掉基础网格，直接预测流速 | [SwanLab](https://swanlab.cn/@qiaoba/shiyan-video/runs/noxysp6x) |

A–D 采用从噪声一步到 t 的停止梯度轨迹和加权终点损失。E 改用噪声与真值直线插值，目标为真值减噪声，记录在原脚本的 train/grid_mse。E 同时改变了训练状态与输出参数化。五组均保留 MS-STTD、0.05 LPIPS、抽样直解和音频损失。

固定序列按 4 张图片、4 块音乐、4 块有声视频、4 块无声视频拼接。每步更新全部 16 个位置，独立抽取时间和噪声，直解按 1/8 抽样。每 64 步固定条件和噪声做两步评估。基础画面通过同一权重的基础网格单独解码。独立的连续数据短测保留前 64 个不同的真实训练包，每包 128 个位置，图像沿用原采样倍率 8，固定评估前 4 包。两个实验都用 4096 步日程，预热 128 步。短测只覆盖预热期。

## 复现

在训练环境中把 model、model/shiyan-video 及其 experiments 目录加入 PYTHONPATH，指定 EXP 为 experiments 的绝对路径。按顺序传入感知模型缓存和四份训练清单。每次只在独立目录运行。

```bash
python "$EXP/prepare_dit_gain.py" fixed "$CACHE" "$IMAGE" "$MUSIC" "$AV" "$SILENT"
python "$EXP/prepare_dit_gain.py" fresh64 "$CACHE" "$IMAGE" "$MUSIC" "$AV" "$SILENT" --stream
for arm in A B C D E; do
  (cd fixed && python "$EXP/compare_dit_gain.py" "$arm" --out "$arm" --offline)
  (cd fresh64 && python "$EXP/compare_dit_gain.py" "$arm" --stream --stop-after 64 --out "$arm" --offline)
done
(cd fixed && python "$EXP/audit_dit_gain.py" A/checkpoint.pt B/checkpoint.pt C/checkpoint.pt D/checkpoint.pt)
```

固定组每 512 步原子替换 checkpoint.pt。如需复核第 1024 步梯度，在覆盖前保留该步文件。诊断在同一批数据的 8 组噪声与时刻上，把流和画面联合损失回传到每个位置的 4096 维条件，按基础网格和 DiT 两路分解。此处的范数不代表优化器实际参数更新量。

第 1024 步 A/B 图片为 31.88/31.89 dB，视频为 36.02/36.54 dB。两路梯度余弦在 −0.045 到 0.020 之间。单批数据的结果不足以判断新样本学习效率。
