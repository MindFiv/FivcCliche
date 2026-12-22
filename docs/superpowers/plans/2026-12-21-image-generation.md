# Text-to-image implementation plan

**Goal:** Provide independent generation and an opt-in Agent tool with private, prefixed objects.

**Architecture:** Resolve a user or global config, then use a named provider for vendor I/O. Keep prefix and ownership out of the vendor contract. Record pending objects before PUT and verify them before publishing file references.

**Tech stack:** FastAPI, SQLModel, fivcglue, httpx, Pillow, pytest/pg0.

- [x] Add integration tests for config CRUD, user/global precedence, prefix validation, image adapter behavior, HTTP/tool generation, object privacy, and upload verification failures.
- [x] Add image config persistence, write-only credentials, CRUD, scoped resolution, standalone generation, and exact-config probe endpoints.
- [x] Add `IImageProvider` / `IImageGenerator`; implement OpenAI and DashScope adapters in separate platform modules, and validate generated image bytes.
- [x] Share orchestration in `utils/images.py`, add the Agent `ImageGenerate` tool, and persist verified outputs through the existing storage abstraction using PENDING-to-READY transitions.
- [x] Document API, configuration, key-prefix behavior, storage lifecycle, first-release limits, and `user_image` table initialization.
- [x] Run fresh full tests, formatting check, lint, typecheck, and diff review.
