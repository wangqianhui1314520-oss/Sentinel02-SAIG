# AI 模型与辅助使用说明（#02 车辆穿行分析）

## 运行时检测模型（随包、离线）
- YOLOX-S / YOLOX-M / YOLOX-L（COCO 80 类中仅用 6 类），Megvii 官方 ONNX，Apache-2.0。
- 推理：ONNX Runtime CPU ExecutionProvider，本机完成，遥测关闭，不联网、不调用任何云端大模型 API。
- 默认融合引擎 `lmst` = YOLOX-L 整图 + YOLOX-M 整图 + YOLOX-S 2×2 重叠切片；
  缺 `yolox_l.onnx` 时自动降级为 `mw`+`st`。解码 / 切片 / 融合 / NMS / 驶入与快速穿行规则均为本项目自研代码。
- 来源、字节数与 SHA-256 见 [detector-source.md](detector-source.md)。

## 开发过程 AI 辅助
- 使用豆包（Doubao）大模型（办公 / 多环境模式）辅助代码编写、调试、准确率实验分析与文档撰写。
- 生成式 AI 仅用于开发辅助与示例图合成，不参与运行时判定；所有检测结论仅供人工复核。
- 最终验收、素材合规与提交由参赛者人工确认。

## 示例素材生成
- `demo/` 5 张 PNG 为 AI 文生图合成（豆包内置图像生成），逐图内容描述与 SHA-256 见 [image.txt](image.txt)。
- 不含真实监控 / 视频 / 可识别真人正面人脸；不做人脸识别、身份比对或自动定性。

## 不包含
- 运行时无任何 LLM / 生成式模型权重；无 torch / transformers 依赖；无 AGPL 权重；无跨题目目录依赖。