# 从 MCX 吸收功率密度生成训练样本

`tools/prepare_mcx.py` 只依赖 Python 和 NumPy。它读取已审核的开发数据，每个光源姿态输出一份三维光通量率。脚本不运行 MCX，也不负责判定受试者的授权状态。运行前请把获准的开发受试者单独列为白名单，限定输入目录和索引表为开发集，禁止传入独立验证数据。头模、光场、种子记录、清单和校验报告均须放在代码库外。

## 物理量与坐标

- 输入是沿时间门积分后的连续波吸收功率密度 Q，单位 W/m³。不能将原始光子计数、单个时间门、能量密度或未经单位转换的 MCX 输出直接传入。
- 对标签为 `l` 的体素，使用该组织在发射波长下的吸收系数。若系数以 mm⁻¹ 表示，则每瓦发射功率的光通量率为 `phi = Q / (1000 * mua_mm[l] * power_w)`，单位 (W/m²)/W。分母采用发射功率，入射损失和逃逸损失保留在结果中。每个 Q 必须配同批次、同 ROI 的每瓦平均光通量率 `F`。
- 有效监督掩膜是 `(labels != 0) & (props[labels, 0] > 0)`。空气及吸收系数为零的体素无法通过 Q 反演，数组中写零仅作占位，训练损失和评价指标均须排除这些体素。有效组织内采样值为零仍属于观测。若实际标签缺少材料行、无效区域含非零 Q 或 ROI 包含无效体素，转换会中止。
- 三维数组均沿 XYZ 排列。`affine_mm @ [i, j, k, 1]` 给出体素中心的 RAS 毫米坐标。光源位置是发射盘中心，方向是同一世界坐标系下朝头内的单位向量。脚本保持原网格、原掩膜及光源几何，无重采样、转置和重新选址。

## 输入与调用

随仓库提供的训练加载器要求正交的 1 mm 各向同性网格、810 nm 均匀准直圆盘和大于 0 且不超过 50 mm 的光斑半径。转换器也能保留其他分辨率与波长的原始参数，转换成功不意味着当前模型能够处理该条件。

以下命令中的大写参数均为占位符。每次指定一个新的输出目录。身份标识仅允许 ASCII 字母、数字、下划线和短横线。

通用的头模输入是一个 NPZ 文件，含三维 `labels`（uint8）、`M1` 和 `DLPFC`（同网格布尔掩膜）。标签和掩膜的 SHA-256 取连续 C 序数组的原始字节，不含 NPY 头。其余文件的 SHA-256 均按文件完整字节计算。

### 单种子计时批

```sh
python tools/prepare_mcx.py --scope development --subject SUBJECT --input INPUT_NPZ --plan PLAN_JSON --timing TIMING_DIR --out OUTPUT_DIR
```

计划为 JSON 数组。每项包含 `subject_id`、`job_id`、`target`、`labels_sha256`、`roi_sha256`、`timing_seed` 和 `project`。两个靶区均需提供掩膜哈希。`project` 提供以下信息。

| 字段 | 所需内容 |
| --- | --- |
| `model` | `origin_mm`、`direction` 方向余弦矩阵、`spacing_mm` |
| `materials` | 各组织的 `label, mua_mm, mus_mm, g, n, wavelength_nm`。散射系数取 μs |
| `source` | `type=disk`、`position_mm, direction, radius_mm, wavelength_nm, power_w` |

每个 `TIMING_DIR/JOB` 提供 float32 的 `seed_00.npy` 和 `seed_00.json`。后者包含 `study=timing`、`seed, job_id, plan_sha256, q_sha256, roi_sha256, power_w, photons, integrated_w, absorbed_power_w, F`。实际光子预算取自种子记录。脚本只读该种子，不会将其他重复或计时批混进归档均值。

### 同机均值归档

```sh
python tools/prepare_mcx.py --scope development --subject SUBJECT --input INPUT_NPZ --plan HEAD_JSON --index INDEX_CSV --root PHASE_A=ROOT_A --root PHASE_B=ROOT_B --job JOB --out OUTPUT_DIR
```

- `HEAD_JSON` 需含 `affine`、光学 `materials`、`labels_sha256` 及按靶区索引的 `roi_sha256`。也可传入与头模一致的双靶任务计划。不得用热学参数代替光学材料。
- `INDEX_CSV` 需先按受试者、靶区、距离和毫度角去重，零位角度留空。每人全部记录应来自同一台设备。表中需含 `subject_id, target, d_mm, angle_mdeg, host, phase, job_id, physical_job_id, q_sha256, zero_q_sha256, labels_sha256, roi_sha256, mesh_sha256, n_seeds, source_W, F`。`source_W` 是体积分得到的吸收功率。即使只抽查一行，也要提供含对应零位的完整开发索引。
- 对每个 `phase` 提供一个 `--root` 映射。按索引的实际 `job_id` 读取 `ROOT/fields/SUBJECT/TARGET/JOB.npz` 和 `ROOT/jobs/SUBJECT/TARGET/JOB/{pose,result}.json`。若使用同机替代记录，`pose.original_job_id` 必须与 `physical_job_id` 匹配。旧机上的原始记录不再加入训练。
- 归档须含 `absorption_w_m3`、`axes=XYZ`、`units=W/m^3`、`affine_ras_mm`、`voxel_volume_m3`、任务身份、网格与 ROI 哈希、发射参数、种子列表及总光子数。脚本核对姿态质控、批次签名、F 和功率。均值 Q 只贡献一个样本，无法据此恢复各个种子的噪声。
- 可重复 `--job` 小批抽查，去掉该参数则转换指定受试者全部已索引姿态。批量时重复 `--subject`，并将 `--input` 和 `--plan` 分别指向保存 `SUBJECT.npz` 和 `SUBJECT.json` 的目录。不得将同一受试者的不同姿态、种子或重算记录切分到不同数据集。

## 产物与验收

| 文件 | 内容 |
| --- | --- |
| `heads/SUBJECT.npz` | `labels`、4×4 的 `affine_mm`、按标签值索引的 `props[:, (μa, μs, g, n)]`、`roi_M1`、`roi_DLPFC` |
| `fields/JOB.npy` | 与头模网格一致的三维 float32 光通量率，支持内存映射 |
| `manifest.jsonl` | 每行一个样本，含 `subject, id, head, field, position_mm, direction, radius_mm, wavelength_nm, power_w, photons, target, split`。路径相对清单，输出按 1 W 归一化，`split=train` |
| `audit.json` | 输入与输出文件摘要、种子、体积分、同批次 ROI 读数和相对误差、有效监督体素数 |

脚本按 `sum(Q) * abs(det(affine_mm[:3, :3])) * 1e-9` 复算吸收功率，要求与批次记录之差小于发射功率的 10⁻⁷，恢复的 ROI 均值相对误差小于 10⁻⁶。通过这些检查仅说明数据转换与参考记录一致，不能证明蒙特卡洛结果收敛或模型可泛化。

输出清单在所有姿态通过检查后写入。相同命令可复用字节一致的文件，若发现冲突或损坏会停止并保留已有文件。每份未压缩光场占用 `4 × X × Y × Z` 字节磁盘空间，批量运行前应预留足够空间。
