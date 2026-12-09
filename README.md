# RGB-D Instance Map · 三维实例建图与文本检索

从带相机位姿的 RGB-D 序列构建实例点云，用自然语言检索物体。结果返回地图实例 ID 和相似度，并可沿观测索引查回原始图像、裁剪及三维点云。

## 演示

### 文本查询定位三维实例

![文本查询在同一张三维实例地图中轮流高亮椅子和床](assets/rgbd_text_retrieval.gif)

在 ARKitScenes `47333462` 的同一候选库上，SigLIP 2 把办公室椅子查询排到 **ID 2**，床查询排到 **ID 1**。右侧显示实测余弦分数和 Top-1 的来源视角数，椅子实例由三帧观测融合。[检索结果](reports/stage04_text_retrieval.md) · [复现命令](docs/REPRODUCTION.md#双实例文本检索运行)

### RGB-D 帧对配准

![从同步视角比较 TUM RGB-D 帧对在点到点 ICP 前后的对齐](assets/rgbd_icp_pair.gif)

在 TUM `freiburg1_desk` 上将源帧 `matches[10]` 配准到目标帧 `matches[0]`。两组共用同一显示视角和比例。自实现 ICP 将 0.10 m 阈值内的最近邻 RMSE 从 **63.98 mm 降至 25.16 mm**，有效对应比例从 **25.5% 升至 81.3%**。[帧对实验记录](reports/stage02_rgbd_pair.md) · [复现命令](docs/REPRODUCTION.md#rgb-d-帧对配准运行)

## 系统实现

```text
RGB-D、内参、参考位姿
  → 时间关联与深度反投影 → 世界坐标中的逐帧实例点云
  → 跨帧关联与体素融合 → 带来源记录的地图 ID
  → 导出实例视角 → SigLIP 2 图文编码与多视角聚合 → 文本排序
```

- **几何与建图**：实现 TUM、ARKitScenes 数据适配，保留逐帧时间、坐标变换和点云来源。同类候选按质心距离筛选，可增加体素 IoU 门槛；每帧对同一地图实例最多更新一次。
- **图文检索**：二维分割复用 Grounding DINO + SAM 2，图文特征复用 SigLIP 2。项目实现观测裁剪、特征索引、归一化聚合、余弦排序，以及支持多正例 ID 的评估。
- **配准对照**：独立实现 SVD 刚体拟合、最近邻筛选和点到点 ICP，与 Open3D 对比。它用于单独的 TUM 帧对及短序列试验；下方 ARKitScenes 实例地图使用数据集提供的位姿。

## 实验结果

| 实验 | 观察结果 | 记录 |
| --- | --- | --- |
| 三帧椅子融合 | 合并为 1 个实例、2,621 个彩色点；合成近邻双椅仅用质心距离时错合并，加入体素 IoU 门槛后在该构造样例中保留两个 ID | [点云与关联对照](docs/REPRODUCTION.md#跨帧实例地图运行) |
| 短序列 ICP 累计 | 步长为 1 时，两段的末帧平移误差分别为 175.43 mm 和 983.39 mm；不同起点不是采样参数对照 | [漂移与失败帧分析](reports/stage02_sequence.md) |
| 首视角与多视角检索 | 一个开发场景、两个留出场景的 Top-1 分别为 6/6、8/8、4/4；两种表示在这些固定查询上没有观察到排名差异 | [比较协议与逐条结果](reports/stage05_retrieval_comparison.md) |

![三帧掩码观测和融合后的椅子点云](assets/stage03_instance_map.png)

**失败样例**：相似餐椅场景中，餐桌框会混入椅子画面；另有一把受遮挡的椅子与餐桌共用一个掩码，未得到独立地图 ID。检索指标仅针对已入库、已核对的目标，不衡量检测召回、地图准确率或遮挡恢复。[掩码与裁剪对照](reports/stage05_retrieval_comparison.md#第二个留出场景42446540)

## 运行

在仓库根目录运行。几何依赖见 [requirements-geometry.txt](requirements-geometry.txt)，数据获取、模型准备和输入输出路径见[复现指南](docs/REPRODUCTION.md)。

有完整的 TUM `freiburg1_desk` 序列后，可先运行已知位姿融合，生成 `fused_map.ply`：

```powershell
python -m scripts.fuse_known_poses --sequence data/tum/rgbd_dataset_freiburg1_desk --stride 20 --max-frames 30 --voxel-size 0.02 --output outputs/tum_reference_map
```

| 目标 | 执行说明 |
| --- | --- |
| 从 TUM 序列构建参考地图并验证帧间配准 | [已知位姿融合](docs/REPRODUCTION.md#已知位姿融合运行) · [RGB-D 帧对配准](docs/REPRODUCTION.md#rgb-d-帧对配准运行) |
| 从 ARKitScenes 分割观测生成实例点云 | [ARKitScenes 数据与观测准备](docs/STAGE_03.md) · [跨帧实例地图](docs/REPRODUCTION.md#跨帧实例地图运行) |
| 生成特征库并运行文本查询 | [同场景双实例检索](docs/REPRODUCTION.md#双实例文本检索运行) · [批量检索评估](docs/REPRODUCTION.md#批量检索评估运行) |

代码按 `rgbd_map/`（可复用几何与数据模块）、`scripts/`（命令行入口）和 `experiments/`（对照及测试）组织。实测记录在 `reports/`，代表性结果在 `assets/`。原始数据、权重和完整输出不随仓库发布。

## 适用范围

面向静态室内场景的离线重建和物体检索，不是完整 SLAM。实例点云只覆盖实际观测到的表面，重复 ID、误分割和漏检仍会影响下游。TUM 与 ARKitScenes 的数据分发及许可见各自的[数据准备说明](docs/STAGE_01.md#数据和环境)和[官方许可](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE)。
