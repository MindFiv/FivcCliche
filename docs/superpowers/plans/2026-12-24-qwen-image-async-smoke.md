# Qwen async smoke test implementation plan

**Goal:** Generate and validate one real image without exposing credentials or signed URLs.

**Architecture:** An opt-in script calls the existing DashScope provider; the provider owns request construction, polling and download. Production routing, databases and storage are untouched.

**Tech stack:** Python, python-dotenv, Pillow, pytest.

- [x] Exercise missing credentials and invalid/valid image events offline in `tests/test_smoke_qwen_image.py`.
- [x] Implement `scripts/smoke_qwen_image.py` with environment-first key lookup, a single provider stream, image decoding and format-aware output under `.tmp/`.
- [x] Run `.venv/bin/python -m pytest tests/test_smoke_qwen_image.py tests/test_agent_images_dashscope.py -q` and check formatting/lint.
- [x] With configured credentials run `.venv/bin/python scripts/smoke_qwen_image.py` once; inspect the output or report a sanitized failure.

Live run: one job reached `PENDING` and `RUNNING`; the provider then raised `ImageProviderError` before yielding an image. No live artifact was saved and no replacement job was submitted.

Follow-up: a read-only lookup located the original job in `SUCCEEDED`. Its result used `dashscope-a717.oss-accelerate.aliyuncs.com`, which the provider previously rejected before download. After allowing only this additional host, the original image was retrieved and decoded (2048 × 2048 PNG). No new job was submitted.

Final download policy: the temporary single-host exception was replaced with public-IP-pinned HTTPS downloads. A read-only download from the same task matched the original PNG byte for byte. API submission and polling retain their origin allow-list.
