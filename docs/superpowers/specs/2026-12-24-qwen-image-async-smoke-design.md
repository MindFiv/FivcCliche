# Qwen Image async smoke test

Add `scripts/smoke_qwen_image.py` to exercise the existing DashScope image provider without a database, object storage, or FastAPI server. Use `qwen-image-3.0` and the supplied Beijing workspace origin. Leave production routing unchanged: the provider submits one job to `/api/v1/services/aigc/image-generation/generation` with `X-DashScope-Async: enable`, polls it, and downloads the result. Do not resubmit automatically on failure.

Read `DASHSCOPE_API_KEY` from the local environment or the ignored project `.env`; fail before network access if absent. Do not log credentials, raw vendor responses, or signed result URLs. Request one square image with a simple, non-sensitive prompt. Verify that the returned bytes decode, save under the ignored `.tmp/` directory using the detected format, and report the local path and dimensions. Only an image returned by the live provider counts as a successful smoke test.
