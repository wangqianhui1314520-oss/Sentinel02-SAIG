# 检测模型与许可（#02 车辆穿行分析）

本包随附三个未经改动的官方 YOLOX ONNX 权重，均为 Megvii-BaseDetection / YOLOX
Release 0.1.1rc0 原件，Copyright (c) 2021-2022 Megvii Inc.，上游许可为
Apache License 2.0（全文见 [detector-apache-2.0.txt](detector-apache-2.0.txt)，随包分发）。

| 文件 | 字节 | SHA-256 | 官方原件 |
| --- | --- | --- | --- |
| models/yolox_s.onnx | 35,858,002 | c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx |
| models/yolox_m.onnx | 101,259,744 | 21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.onnx |
| models/yolox_l.onnx | 216,746,733 | 7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411 | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx |

输入均为 640×640、BGR 0..255、右下填充 114；启动时校验 SHA-256，不符即拒绝加载。
推理仅用 ONNX Runtime CPU ExecutionProvider，遥测关闭，不联网、不用显卡。

## 使用方式与类别

- 只使用 COCO 80 类中的 6 类：0 person（行人）、1 bicycle（非机动车）、
  2 car、3 motorcycle、5 bus、7 truck（机动车）。摩托车默认计入机动车，可在界面切换演示口径。
- 默认引擎 `lmst`：YOLOX-L 整图 + YOLOX-M 整图 + YOLOX-S 2×2 重叠切片，
  三路候选经自研融合（同类 IoU 聚类 + 峰值/均值加权）与全图 NMS 去重后输出。
- 解码、切片、融合、NMS 与驶入/快速穿行规则均为本项目自行实现（detector.py / engines.py /
  fusion.py / analysis.py），不依赖其它题目目录、不依赖 torch 或 AGPL 权重。

## 边界

通用 COCO 检测器并非专用车流模型：电动车与摩托车、自行车易混淆；遮挡、远处小目标、
重叠车辆仍可能漏检或重复。分数为候选框置信度，不是事件成立概率；所有提示仅供人工复核。