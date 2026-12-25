# 图文生图：有序参考图输入（设计稿）

**已确认：** 同一次请求可传多张图片和一段文字。不要求先上传换取文件 UUID。保持原有纯文生图请求、SSE 输出和生成文件存储方式。本文描述已实现的输入契约。

## 请求契约

沿用 `POST /api/configs/igms/{config_uuid}/probe/`。在现有请求体上增加可选 `images` 数组；省略或空数组表示纯文生图。每个 `ImageReference` 通过 `type` 指定一种且仅一种来源。数组顺序就是提示词的图号，不按类型分组、不排序或去重。

- `application/json`：接受 `{"type":"url","url":"https://cdn.example.com/rabbit.jpg"}` 或 `{"type":"base64","media_type":"image/png","data":"<Base64>"}`。`data` 是原始 Base64 文本，不带 data URL 前缀。

## 处理边界

HTTP 层只解析 JSON 及引用；进入 provider 前只保留两种内部输入：HTTPS URL，或已经验证的图片字节和实际媒体类型。传输层的 Base64 不进入 provider 接口。保留现有 prompt 与生成选项；参考图数量与输出图数量 `count` 相互独立。

在调用模型前执行适用的能力、数量及大小检查。使用原有 FastAPI JSON 请求体；限制参考图数量、单图及解码后的总字节数。本地输入验证 Base64、实际图片格式和像素上限，不只相信后缀或声明的 MIME。URL 仅允许外部 HTTPS 来源，不记录签名查询串；本服务若需要下载，必须约束实际连接目的地址，不携带用户或供应商凭据。不得记录原始请求体、图片字节或 Base64。未实现图像输入的模型应明确拒绝带图请求，不提交任务。

## 取舍与验收

选择统一的有序列表。只用 UUID 会强制预上传；拆成 `urls[]` 和 `files[]` 会丢失交错顺序。只支持 JSON；本地文件使用原始 Base64。

验收包括：原有纯文本请求不变；JSON 中 URL/Base64 混传；拒绝 multipart 和 file 类型；无效引用、超限或不支持的输入不会调用模型；支持的 provider 真实收到各张参考图并产出新图。首版支持 Qwen Image 3.0 系列；OpenAI 和其他 Qwen 模型在收到参考图时明确拒绝。
