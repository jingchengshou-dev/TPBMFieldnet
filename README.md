# TPBMFieldnet

从个体头模和单个均匀准直圆盘光源预测整幅三维归一化组织光场。输入和输出保留原 XYZ 体素顺序与空间仿射。推理只需组织、物性和光源，固定脑区 ROI 用于监督与评价。

**当前状态**　已实现数据转换、三维 CNN、混合精度训练、多卡 DDP 接口、断点恢复、内部开发评估和推理导出。完成真实全头训练步测速与代码测试。尚未完成跨头模训练、泛化验证或多卡实测。仓库不包含研究数据、凭据或预训练权重。

[逐层网络设计](docs/architecture_zh.md) · [数据格式与 MCX 转换](docs/data_zh.md) · [训练策略与实测预算](docs/training_zh.md)

## 网络概览

```text
材料及几何特征 11 × X × Y × Z
   ↓
 E0  8 ────────────────────────────────────────→ D0  8 → 全分辨率输出
   ↓                                              ↑
 E1 16 ────────────────────────────────────→ D1 16
   ↓                                         ↑
 E2 32 ──────────────────────────────→ D2 32
   ↓                                   ↑
 E3 64 ────────────────────────→ D3 64
   ↓                             ↑
 E4 128 ─────────────────→ D4 128
   ↓                        ↑
 E5 192 → 膨胀残差块 2、4 ───┘
```

共 9,328,417 个可训练参数。输出包括发射功率归一化的光通量率 (W/m²)/W、吸收功率密度 (W/m³)/W、有效体素掩膜与仿射。输入基准为 810 nm、1 mm 正交体素和半径 10 mm 的单圆盘。没有外部 ROI 输入时仍可预测。不能从吸收场恢复的体素用 valid_mask 标明。训练标签来自经核验的 [TPBMViewer](https://github.com/NNNox3684/TPBMViewer) MCX 仿真。

## 快速运行

使用 Python 3.10+。在隔离环境内安装与本机驱动匹配的 PyTorch 和 NumPy。训练建议使用支持半精度的 CUDA 设备。从仓库根目录执行。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

按[数据说明](docs/data_zh.md)准备批准使用的开发集。下面以仓库外的 data 和 runs 目录为例。拆分脚本只处理初始 split 全为 train 的开发清单。相同受试者、同一人重复扫描、已知家系整体留在一侧。至少需要两个独立分组。

```bash
python tools/split_dev.py ../data/manifest.jsonl ../data/internal.jsonl --fraction 0.2
python -m tpbmfield.benchmark ../data/internal.jsonl --log ../data/timing.jsonl --steps 26 --warmup 2
python -m tpbmfield.train ../data/internal.jsonl ../runs/single --config configs/base.json
```

中断时使用相同配置与输出目录恢复。评估仅限同一清单内的 dev 分组。完整数据训练前先检查单人内的拟合能力和模型误差。若清单中的 dev 为空，只会生成 last.pt。

```bash
python -m tpbmfield.train ../data/internal.jsonl ../runs/single --resume
python -m tpbmfield.evaluate ../data/internal.jsonl ../runs/single/best.pt ../runs/single/dev.json
```

单机 8 卡用下面命令单独运行，每卡一进程。并行规模、清单哈希或配置不同应重新指定输出目录。

```bash
torchrun --standalone --nproc-per-node=8 -m tpbmfield.train ../data/internal.jsonl ../runs/ddp8
```

## 推理

输入 head.npz 提供 labels、affine_mm、props。source.json 提供圆盘中心的 RAS 毫米坐标和向内单位向量。以下为格式示例，实际位置必须根据头模和源几何确定。

```json
{
  "position_mm": [0.0, 0.0, 110.0],
  "direction": [0.0, 0.0, -1.0],
  "radius_mm": 10.0,
  "wavelength_nm": 810,
  "power_w": 1.0,
  "source_type": "disk"
}
```

```bash
python -m tpbmfield.predict ../runs/single/best.pt ../data/head.npz ../data/source.json ../runs/single/field.npz
```

输出始终以 1 W 为参考。在光学参数不随功率变化时，可乘以实际发射瓦数得到对应场。输入范围校验不能替代头皮入射、间隙和光源覆盖检查。此实现服务于计算剂量学研究，未经验证的预测不能作为实际照射参数。
