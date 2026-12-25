# Image generation

The image module treats generation as a provider-backed capability. It has two
entry points:

- `POST /api/configs/igms/{config_uuid}/probe/` for direct generation using that exact readable configuration. It returns
  Server-Sent Events (`text/event-stream`): `progress` events identify starting,
  provider generation, and storage phases; the final `complete` event contains
  stored file UUIDs and metadata; failures are returned as an `error` event.
  While generation is idle the stream emits SSE comments (`: keepalive`) so
  HTTP/2 gateways do not drop the connection.
- `ImageGenerate` as a configured Agent Tool. Add a tool config whose function
  is `fivccliche.modules.agent_configs.tools.ImageGenerate`.

The IGM probe and the agent image tool share the generation workflow in `src/fivccliche/modules/agent_configs/images.py`. It resolves model configuration and persists generated files; these are module responsibilities, not shared utility functions.

The IGM workflow resolves the `file` component with `deps.get_storage_provider_async("file")`. It implements `IStorageProvider` in `modules/storages/services.py` and delegates object access to the default provider. Each successful direct upload is verified and committed as one `READY` file. A later failure does not roll back earlier files; the probe reports an error instead of returning a partial result. The workflow never imports the storage ORM.

The request is intentionally provider-neutral:

```json
{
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
users/{user_uuid}/{key_prefix}/{object_uuid}
```

The prefix is passed to `IStorageProvider.get_storage` through the existing
storage abstraction. It therefore works with both S3-compatible storage and
Aliyun OSS without exposing bucket credentials or vendor URLs to the caller.

## Configuration

The Agent tool selects an image generation model configuration (`UserIGM`) by `model_id`, which matches its `id` (for example `qwen`), not its upstream `model` (for example `qwen-image-3.0`). IGM configs are user-or-global rows at `/api/configs/igms/`:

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
options belong in `extra`; adapters reject unknown options. Both adapters support text-to-image. Qwen Image 3.0 also accepts ordered reference images. The synchronous OpenAI adapter yields images without
inventing progress percentages.

### Qwen Image (DashScope)

Create a config with `POST /api/configs/igms/`:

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

Set `"model_id": "qwen"` in the `ImageGenerate`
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

`fivccliche.modules.agent_configs.images` owns the generation workflow shared by the config probe and the Agent tool, following the orchestration in `utils/chats`.
`stream_images_async` resolves configuration, relays generator events, validates
images, and persists completed files. The Agent tool consumes the final result directly; the probe uses
`utils/sse.py` for HTTP framing and keepalives. Configuration lookup SQL stays in `agent_configs/utils.py`.
Platform generators remain independent of storage.

## Storage lifecycle

The server validates the returned bytes with Pillow. The `file` provider uploads each
object, checks its size and content type with `HEAD`, then creates its `READY` row.
The returned `file_uuid` identifies that database row, not the object key.
An upload or verification failure creates no row for that object.
Only the application/API orchestration layer knows about storage. The generator
returns progress and image bytes without a Storage dependency. The HTTP API
consumes the stream, stores each completed batch, and then emits file UUIDs plus
MIME type and dimensions, never Base64 or a vendor's expiring URL. The Agent
Tool consumes the same stream and returns the same stored-file references.

On upgrade, stop the old application and run `fivccliche migrate` before serving requests.
It renames the existing `user_image` table to `user_igm` in place, preserving config UUIDs,
ownership and credentials. Fresh installs create `user_igm` directly. If both tables already
exist, migration stops rather than guessing how to merge them.

Client change: use `model_id` instead of `image_id` in stored
`ImageGenerate` tool contexts, and `/api/configs/igms/` instead of `/api/configs/images/`
for config CRUD and probes. For direct generation use the configuration probe instead of the standalone generation endpoint. Do not send `model_id` in its body. Returned file UUIDs are unchanged.


## Ordered reference images

The IGM probe accepts the existing JSON body plus an optional `images` array. With no references it uses the original text-only path. Qwen Image 3.0 (including Pro) accepts up to three references in order. Other adapters reject nonempty references rather than silently ignoring them. `count` still controls the number of outputs.

```json
{"prompt":"Put the subject of image 1 in the scene from image 2","images":[{"type":"url","url":"https://cdn.example.com/subject.jpg"},{"type":"base64","media_type":"image/png","data":"<raw Base64>"}]}
```

Only JSON is supported: encode local files as raw Base64. Reference order follows the array. HTTPS URLs must be reachable by the model service (this application does not fetch input URLs). Local PNG, JPEG and WebP inputs are decoded and checked: at most 4 MiB each, 10 MiB combined, 16,777,216 pixels each, no animations. SSE and private output storage are unchanged.
