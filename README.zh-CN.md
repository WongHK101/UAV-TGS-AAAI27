# UAV-TGS

[English](README.md) · **简体中文**

这是论文 **When Rendering Quality Misleads: The Hidden Failure of UAV Thermal Novel View Synthesis** 的官方仓库。

🎉 好消息！我们的 UAV-TGS 被 **AAAI-27** 录用啦！🥳

## 摘要

无人机热成像广泛用于电力设施、农业、交通、建筑和环境等领域的巡检与监测，但大多数作业成果仍以二维形式呈现。热红外新视角合成让巡检人员能够在三维场景中自由浏览。然而，即使模型在留出视角上的渲染质量良好，重建的几何结构仍可能严重崩塌。热红外图像纹理较少，且与 RGB 图像之间存在残余错位，因而难以充分约束场景几何。模型可以通过调整高斯基元的中心、协方差、不透明度和拓扑结构来减小图像残差，却未必能保持场景的几何一致性。

我们提出了共享几何的 UAV-TGS 方法，由 RGB 观测确定场景几何，由热红外观测学习该模态特有的外观。我们对 RGB 几何锚点进行局部稳定化处理，消除少量影响显著的异常高斯，再通过严格的热外观迁移，保持沿视线的表面顺序和透射率不变。

我们还构建了一个无人机 RGB–热红外基准数据集，采用正射与四向倾斜条带航线采集，覆盖 11 个场景，共包含 8,232 对图像。在 6 个代表性场景中，UAV-TGS 的绝对深度误差中位数比几何表现最好的外部方法低 42.5%，渲染速度是最快外部方法的 2.58 倍。

[技术补充材料（英文 PDF）](docs/UAV-TGS-Technical-Supplement.pdf)：包含预处理流程、逐场景结果、视觉对比、LiDAR 评测及统计检验。模型与基线的具体配置见[训练设置](docs/reproduction.md#training-settings-for-the-six-scene-comparison)。

<a name="评测基准"></a>

## 数据集

[百度网盘下载](https://pan.baidu.com/s/18z7gjRkVMu6s8XgJ0iMVPQ)

提取码请通过邮件联系 [hhq@st.gxu.edu.cn](mailto:hhq@st.gxu.edu.cn) 或 [1047927843@qq.com](mailto:1047927843@qq.com) 获取。

**11 个场景，共 8,232 对 RGB 与热红外图像**，完整数据集约 134 GB。体验 Building 只需将 `protocol/` 和 `scenes/Building/` 下载到同一目录。已对齐的图像、温度数组和相机位姿见[数据目录说明](docs/data.md)。

## 快速上手

按[安装指南](docs/installation.md)配置并激活环境，在仓库根目录运行以下两条命令。请使用数据集以外的新目录保存输出。

```bash
python examples/train_building.py /path/to/dataset ../runs/Building
python novel_view_metrics.py -m ../runs/Building/thermal --mode orbit --N 8 --render-only
```

第一条命令使用数据集自带的相机位姿训练 Building 模型。第二条命令渲染 8 个新视角的热图，结果保存在 `../runs/Building/thermal/novel_views/`。

## 补充视频

两段视频均对比六种方法在六个场景中的表现，原片均为 1080p、30 帧/秒，时长 30 秒。

**自由视角环绕** · [下载 MP4 原片](https://raw.githubusercontent.com/WongHK101/UAV-TGS-AAAI27/main/media/aaai27/UAV-TGS_FreeView.mp4)

https://github.com/user-attachments/assets/d6672b32-0a86-400e-82f3-c3322a5ae133

**从留出视角水平直飞** · [下载 MP4 原片](https://raw.githubusercontent.com/WongHK101/UAV-TGS-AAAI27/main/media/aaai27/UAV-TGS_HeldoutView.mp4)

https://github.com/user-attachments/assets/fb15ff20-3642-4fe5-864e-5dd285c999a7

<a name="引用"></a>

## 引用、许可与致谢

*When Rendering Quality Misleads: The Hidden Failure of UAV Thermal Novel View Synthesis.* AAAI-27, 2027.

数据集采用 [CC BY-NC 4.0（署名—非商业性使用）](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans) 许可。数据集商业授权请联系 [hhq@st.gxu.edu.cn](mailto:hhq@st.gxu.edu.cn) 或 [1047927843@qq.com](mailto:1047927843@qq.com)。代码沿用原版 [Gaussian-Splatting License](LICENSE.md)。

感谢 [3D Gaussian Splatting 原作者](https://github.com/graphdeco-inria/gaussian-splatting)公开参考实现。使用 UAV-TGS 时，也请引用 Kerbl、Kopanas、Leimkühler 和 Drettakis 的原作 [*3D Gaussian Splatting for Real-Time Radiance Field Rendering*](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)，ACM TOG 42(4)，2023。
