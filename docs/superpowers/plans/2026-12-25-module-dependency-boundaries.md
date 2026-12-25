# Remove sibling-module imports: implementation plan

**Goal:** Keep the existing IGM probe, agent tool and voice APIs unchanged while eliminating source imports between sibling packages in `src/fivccliche/modules/`.

**Approach:** Contracts and data shared across module boundaries belong in `services.interfaces`; owning modules supply registered implementations. Do not solve an import problem by relocating business logic to root `utils`, importing implementations lazily, or adding pass-through wrappers. Preserve uncommitted changes. No version bump, new HTTP endpoint, or live provider call is planned.

### 1. Capture the boundary and current behavior

- [x] Extend `tests/test_utils_layering.py` with a separate AST check for sibling imports, including package-level, nested, type-only and relative imports. Keep same-module imports and imports from shared service interfaces legal. Report file, line and target. Run it against the current tree to confirm it identifies chats → configs and configs → storages; do not hard-code exceptions.
- [x] Establish a passing baseline for the IGM probe, image tool, SSE stream, storage transitions and chat ASR/TTS tests. Record which failure and ownership cases already have coverage; add missing behavior tests with fake providers before moving the corresponding code.

### 2. Make `storages` own generated-file persistence

The IGM workflow resolves the `file` component with `deps.get_storage_provider_async("file")`. It implements `IStorageProvider` in `modules/storages/services.py` and delegates object access to the default provider. Each successful direct upload is verified and committed as one `READY` file. A later failure does not roll back earlier files; the probe reports an error instead of returning a partial result. The workflow never imports the storage ORM.

### 3. Move built-in configurable tools to their owning module

- [x] Move `src/fivccliche/modules/agent_chats/tools.py` to `src/fivccliche/modules/agent_configs/tools.py`. Keep class names, invocation arguments, tool context, and output unchanged. The chat runtime executes configured tools; it does not own their definitions. The image tool and probe can now call the same module-local generation workflow. Do **not** create an application-level image service or move probe types into the interfaces layer merely to cross the old package boundary.
- [x] Inventory both Python imports and dotted function strings in discovery/registration, fixtures, seed configs, scripts and documentation. Update new registrations and examples to canonical `fivccliche.modules.agent_configs.tools.*` paths. Check the actual loader and persisted tool-config format before cutover: if old dotted paths are stored or supplied externally, support the explicit old built-in identifiers in the resolver or provide a tested data migration. Do not retain a forwarding import in `agent_chats/tools.py`; do not rewrite arbitrary user functions.
- [x] Test discovery and invocation by new identifier and loading a pre-existing tool configuration with the old identifier. Verify the tool still selects `model_id` from context, the probe still selects the exact readable config UUID, and ordered URL/Base64 inputs, text-only generation, SSE events and errors remain unchanged.

### 4. Remove remaining voice config imports

- [x] Inspect existing config provider/repository contracts before adding methods. Reuse them only if they preserve current lookup identifiers, readability, and inactive/missing config behavior. Otherwise add narrow typed ASR/TTS lookup operations and implement them in `modules/agent_configs`.
- [x] Switch the remaining voice lookup consumers in `modules/agent_chats/routers.py` to the contract. The relocated tools may use config lookups inside their own module. Keep authorization queries in configs and credentials out of HTTP responses/logs. Test own/global/other-user and unknown config cases for the affected call sites.

### 5. Acceptance and documentation

- [x] Ensure both import-boundary tests pass without exemptions. Run affected generation, multi-image, SSE, storage and voice tests; then run `make lint`, `make typecheck`, `make test` and `git diff --check`.
- [x] Update `docs/agent_images.md` and the example in `docs/architecture.md` with the actual contracts and ownership. Verify public routes, JSON bodies and public tool names remain unchanged and existing configured function identifiers still resolve. No real API key is required.

## Acceptance record

The shared import guard checks both forbidden dependency directions. Tool configuration reads map only the two legacy built-in paths; no forwarding module or database migration is needed. The manifest registers the named `file` storage provider. Tests cover its registration, private ownership and per-file failure semantics.
