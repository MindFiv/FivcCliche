# Image generation

The image module treats generation as a provider-backed capability. It has two
entry points:

- `POST /api/images/generations/` for a direct application request. It returns
  Server-Sent Events (`text/event-stream`): `progress` events identify starting,
  provider generation, and storage phases; the final `complete` event contains
  stored file UUIDs and metadata; failures are returned as an `error` event.
  While generation is idle the stream emits SSE comments (`: keepalive`) so
  HTTP/2 gateways do not drop the connection. The same stream is used by
  `POST /api/configs/images/{uuid}/probe/`.
- `ImageGenerate` as a configured Agent Tool. Add a tool config whose function
  is `fivccliche.modules.agent_chats.tools.ImageGenerate`.

The request is intentionally provider-neutral:

```json
{
  "image_id": "default",
  "prompt": "a white rabbit sitting on the moon, watercolor",
  "aspect_ratio": "1:1",
  "count": 1,
  "key_prefix": "avatars/2026"
}
```

`key_prefix` is optional and must be a relative path made of alphanumeric
characters, `_`, `-`, and `.`, separated by `/`. It overrides the configured
prefix for that request. The resulting object key is:

```text
users/{user_uuid}/{key_prefix}/{file_uuid}
```

The prefix is passed to `IStorageProvider.get_storage` through the existing
storage abstraction. It therefore works with both S3-compatible storage and
Aliyun OSS without exposing bucket credentials or vendor URLs to the caller.

## Configuration

Image configs are user-or-global rows at `/api/configs/images/`:

```json
{
  "id": "default",
  "model_type": "openai",
  "model": "gpt-image-1",
  "api_key": "...",
  "key_prefix": "images",
  "extra": {}
}
```

`api_key` is write-only. A personal config with the same `id` takes precedence
over a global config for that user. The current built-in adapters are:

- `openai` (default): Images API responses containing `b64_json`.
- `dashscope`: Qwen Image via the native DashScope API.

`IImageProvider` creates a platform-specific `IImageGenerator`. The generator
owns its `ImageOptions` and exposes `stream_async(prompt)`, yielding provider
progress when available and one encoded image event per result. Provider-specific
options belong in `extra`; adapters reject unknown options. Both adapters support
text-to-image only. The synchronous OpenAI adapter yields images without
inventing progress percentages.

### Qwen Image (DashScope)

Create a config with `POST /api/configs/images/`:

```json
{
  "id": "qwen",
  "model_type": "dashscope",
  "model": "qwen-image-3.0",
  "api_key": "<DashScope API key>",
  "key_prefix": "images/qwen",
  "extra": {"prompt_extend": true, "watermark": false}
}
```

Set `"image_id": "qwen"` in the generation request or in the `ImageGenerate`
tool construction context (not in the tool call arguments).
The platform name is `dashscope`, not `qwen`. Omit `base_url` for Beijing, or
set it to `https://dashscope-intl.aliyuncs.com` for Singapore. Workspace URLs
such as `https://<WorkspaceId>.cn-beijing.maas.aliyuncs.com` are also accepted.
A Bailian console full generation URL is reduced to its origin before the
allow-list check. Use an API key and model available in the selected region.
Do not use the OpenAI-compatible `/compatible-mode/v1` endpoint.

- [Qwen Image 3.0 and 2.1](https://help.aliyun.com/zh/model-studio/qwen-image-generation-and-editing-api-reference):
  `qwen-image-3.0`, `qwen-image-3.0-pro`, `qwen-image-2.1-pro` and
  `qwen-image-2.1-turbo` submit an asynchronous job. During polling, status
  changes appear as `phase: generating` with `message: PENDING` or `RUNNING`
  and `progress: null`. No percentage is inferred.
- [Qwen Image 2.0](https://help.aliyun.com/zh/model-studio/qwen-image-api):
  `qwen-image-2.0` and `qwen-image-2.0-pro` use synchronous generation without
  intermediate job states.

Supported aspect ratios: `1:1`, `16:9`, `9:16`, `4:3`, `3:4`, `3:2`, `2:3`.
The application accepts `count` from 1 to 4. `extra` supports boolean
`prompt_extend` and `watermark`, integer `seed` (0–2147483647), and string
`negative_prompt` (2.0 and 3.0 only). The API origin allow-list still applies to submission and polling. Result downloads
accept HTTPS on port 443 without a vendor hostname allow-list. The adapter connects
directly to a resolved public IP, verifies TLS against the original hostname, and
never forwards API credentials, uses environment proxies, or follows redirects
for downloads. Deployments must allow direct outbound HTTPS to the result CDN.

## Shared orchestration

`fivccliche.utils.images` owns the generation workflow shared by HTTP generation,
config probes, and the Agent tool, following the orchestration in `utils/chats`.
`stream_images_async` resolves configuration, relays generator events, validates
images, and persists completed files. `generate_images_async` consumes that stream
for the Agent tool. Configuration lookup SQL stays in `agent_configs/utils.py`.
Platform generators remain independent of storage.

## Storage lifecycle

The server validates the returned bytes with Pillow, creates `StorageFile`
rows as `PENDING`, uploads through the configured storage provider, verifies the
object with `HEAD`, and only then transitions rows to `READY`. A failed upload
or verification leaves a `PENDING` row for the existing storage cleanup job.
Only the application/API orchestration layer knows about storage. The generator
returns progress and image bytes without a Storage dependency. The HTTP API
consumes the stream, stores each completed batch, and then emits file UUIDs plus
MIME type and dimensions, never Base64 or a vendor's expiring URL. The Agent
Tool consumes the same stream and returns the same stored-file references.

Run `fivccliche migrate` after upgrading so the `user_image` table is created;
this project uses SQLModel `create_all` and does not ship Alembic migrations.
