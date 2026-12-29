# Changelog

All notable changes to the `llm-providers` workspace are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.4] - 2026-12-29

### Fixed
- OpenRouter dialect: reasoning output is no longer silently dropped — `reasoning`
  (string) and `reasoning_details` (parts array) are parsed alongside DeepSeek's
  `reasoning_content` in both the streaming and non-streaming paths.
- OpenRouter vendor-prefixed model IDs (`vendor/model`) infer their brand from the
  segment after the last `/`, so `deepseek/deepseek-v4.1-flash` resolves to the
  deepseek profile (reasoning effort, thinking flags, output ceiling) instead of
  the capability-blind default.
- Usage accounting recognizes DeepSeek's `prompt_cache_hit_tokens` as a fallback
  for cache-read tokens.

## [0.3.2] - 2026-12-04

### Added
- **A failure says WHICH link broke** (llm-trait 0.3.0). `LlmError::failure_class()`
  returns a `FailureClass` — `Dns`, `Tls`, `Connect`, `Timeout`, `Auth`,
  `NotFound`, `RateLimited`, `ServerSide`, `BadRequest`, `Stream`, `Config`,
  `Unknown` — so a caller stops parsing error text to learn what happened.
  Transport failures collapse into flat strings on the way up (see
  `http_client`), so the text markers are load-bearing; they are pinned
  against real error strings in the tests.
- **The established rate-limit wording is a true 429** even when the status
  is missing or lies — shared-account providers return "rate limit exceeded"
  under odd statuses.
- **The provider doctor probes in three tiers** and names the breakpoint:
  DNS, TLS, 401, 404, 429-quota and timeout each report where the chain
  stopped, so "the model does not answer" becomes "the key is wrong" or "the
  endpoint does not resolve" instead of one opaque error.
- **Endpoint presets (experimental / not live-tested).** `endpoint_presets` is a
  data table — `name → base_url + the API-key environment variable + the
  recommended model` — so a product can offer "pick DeepSeek, never copy a URL";
  adding a provider is one row, no branches. The head two rows are the
  OpenAI-compatible variants: **Gemini** (`…/v1beta/openai`) and **Azure
  OpenAI** (the deployment-shaped URL, with the model → deployment mapping
  spelled out — the deployment name is not the model name).
- **Gemini difference profile** (`model_registry::gemini`): brand profiles plus
  the usage-field alias table the wire parser normalizes with — the OpenAI
  `usage` spelling and the native `usageMetadata` one both parse. The
  system-instruction and tool-schema dialect differences are documented there;
  their fixes are trigger-gated (a live account / a real schema 400).
- **Azure endpoint profile** (`model_registry::azure`): the deployment-shaped
  chat URL (`…/openai/deployments/{deployment}/chat/completions?api-version=…`,
  default GA version, base_url override wins) and `api-key` authentication
  instead of `Authorization: Bearer`. Entra ID / OAuth is out of scope.

### Fixed
- **A missing CA bundle is an error, not a panic.** The provider reports it
  and keeps running; it no longer aborts the process on a broken TLS setup.
- **A base_url that already names its API version is no longer
  double-versioned.** `…/v1beta/openai` (the Gemini-compatible shape) used to
  get a spurious `/v1` inserted; now only a base with no version segment of its
  own gets one.

### Changed
- **Dependency patch bumps.** `clap` 4.6.8 → 4.6.10; `actions/checkout` 5 → 7.

### Added
- **Endpoint presets (experimental / not live-tested).** `endpoint_presets` is a
  data table — `name → base_url + the API-key environment variable + the
  recommended model` — so a product can offer "pick DeepSeek, never copy a URL";
  adding a provider is one row, no branches. The head two rows are the
  OpenAI-compatible variants: **Gemini** (`…/v1beta/openai`) and **Azure
  OpenAI** (the deployment-shaped URL, with the model → deployment mapping
  spelled out — the deployment name is not the model name).
- **Gemini difference profile** (`model_registry::gemini`): brand profiles plus
  the usage-field alias table the wire parser normalizes with — the OpenAI
  `usage` spelling and the native `usageMetadata` one both parse. The
  system-instruction and tool-schema dialect differences are documented there;
  their fixes are trigger-gated (a live account / a real schema 400).
- **Azure endpoint profile** (`model_registry::azure`): the deployment-shaped
  chat URL (`…/openai/deployments/{deployment}/chat/completions?api-version=…`,
  default GA version, base_url override wins) and `api-key` authentication
  instead of `Authorization: Bearer`. Entra ID / OAuth is out of scope.

### Fixed
- **A missing CA bundle is an error, not a panic.** The provider reports it
  and keeps running; it no longer aborts the process on a broken TLS setup.
- **A base_url that already names its API version is no longer
  double-versioned.** `…/v1beta/openai` (the Gemini-compatible shape) used to
  get a spurious `/v1` inserted; now only a base with no version segment of its
  own gets one.

### Changed
- **Dependency patch bumps.** `clap` 4.6.8 → 4.6.10; `actions/checkout` 5 → 7.

## [0.3.1] - 2026-11-27

### Changed
- **Dual-licensed as MIT OR Apache-2.0.** The crate's license field now carries
  both, matching the rest of the family.
- **CI runs on every release platform.** Linux, macOS and Windows all build and
  test; a platform-primitive gate rejects hand-rolled `HOME` lookups.
- **Dependency patch bumps.** `clap` 4.6.7 → 4.6.8, `bytes` 1.12.1 → 1.12.2.

## [0.3.0] - 2026-11-16

### Added
- **The request says what may be cached, and the answer says what was.**
  (llm-trait 0.2.0) `ChatRequest` gains `cache_through: Option<usize>` — the
  breakpoint trails the newest complete turn, so the stable prefix is named
  rather than guessed — and `UsageInfo` gains
  `cache_read_tokens: Option<u32>`, the hit count the provider actually
  reports. `with_cache_through(n)` sets the breakpoint; the OpenAI and
  Anthropic protocols carry the claim and the count in their own wire shape.

- **The harness may say that a model may batch its tool calls.**
  (llm-trait 0.2.0) `ChatRequest` gains `parallel_tool_calls: Option<bool>`
  with `with_parallel_tool_calls(allow)`. This is a *permission*, not a
  request for parallelism: it says the harness can run the calls
  concurrently and will not be confused by interleaved results. Each
  provider carries it as its protocol allows — OpenAI sends
  `parallel_tool_calls`, Anthropic has no such field and the model batches
  on its own, and a provider without it ignores this. `None` makes no claim.

### Changed
- **Breaking (dependency):** `llm-trait` requirement bumped from 0.1.4 to
  0.2.0, keeping the family on a single version of the trait crate. The
  trait's public structs gained fields, so every consumer that built them
  exhaustively must be recompiled against the new version.

## [0.2.0] - 2026-11-09

### Added
- **The registry admits what it does not know.** `ModelRegistry::lookup_known`
  resolves a model id (or a known brand alias) to its profile and answers
  `None` for anything it has never heard of — no fallback to the wire
  default. Callers that must not invent capability facts (a model picker's
  "can this one see images?" bits) ask here instead of `lookup`, whose
  fallback is a wire default, never knowledge.
- **Machine-composed user turns are tagged as synthetic** (llm-trait 0.1.5):
  the `User` variant carries a `synthetic` flag, so a window seed, a
  tool-failure notice, a background wake or a max-turns nudge can never
  masquerade as the user's own task trail. The flag is `#[serde(default)]` and
  skipped when false — persisted rows and the wire are unchanged, so a
  transcript written before this release still loads.

### Changed
- **Protocol adapters live in directories.** `protocol/anthropic` and
  `protocol/openai` moved from single files into modules; no API change.

## [0.1.5] - 2026-10-31

### Added
- **`ChatMessage::Tool.images`** (llm-trait 0.1.4): a tool result can now carry
  pictures the model is meant to *look at* — a screenshot, a rendered diagram —
  beside its textual face. The field rides the persisted transcript too, so a
  session resumed later still hands the model what it was shown.
  `ChatMessage::tool_with_images()` is the constructor; the field is
  `#[serde(default)]`, so transcripts written before it still load.
- **Provider-side picture delivery** (llm-unified): a provider whose tool-result
  shape can carry images sends them; one that cannot says so in the content
  rather than dropping the picture silently.

### Fixed
- **Lenient `stop_reason` parsing** (llm-unified): MiniMax sends `""` on some
  paths and other relays send values this build does not know yet. Both degrade
  to `None` instead of failing the whole SSE event.

## [0.1.4] - 2026-10-11

### Added
- **`ProviderConfig.rate_limit_retry_delay`** (llm-unified): separate, longer
  backoff for HTTP 429 rate limiting — 30s base, exponential, capped at 60s.
  5xx/transport errors keep the existing `retry_delay` policy (1s base, capped
  at 30s).

### Fixed
- **Anthropic SSE parser tolerates OpenAI-style `data: [DONE]` terminators**
  (llm-unified): some relays append `[DONE]` after `message_stop`; previously the
  whole stream failed with "Failed to parse SSE event", dropping an already
  completed reply.
- **SSE parsers skip comment-style keep-alive sentinels** (llm-unified,
  anthropic/openai symmetric): providers like MiMo embed heartbeats such as
  `data: : PROCESSING`, which were treated as fatal stream errors and burned
  full retry rounds on every heartbeat. Genuinely malformed JSON remains fatal —
  events are never silently dropped.

## [0.1.3] - 2026-09-11

### Added
- **`ChatRequest.model`** field + `with_model()` builder method (llm-trait):
  optional per-request model override enabling multi-model routing (e.g.
  "lite" for sub-agents, "advanced" for architecture decisions) without
  creating multiple providers.
- OpenAI and Anthropic protocols honour `request.model` when set, falling
  back to the provider's default model otherwise (llm-unified).

## [0.1.2] - 2026-09-06

### Changed
- `rand` dependency bumped from 0.9 to 0.10 (internal jitter use only; no
  public API surface changes).
- CI: `actions/checkout` 5 → 7, `actions/upload-artifact` 5 → 7,
  `codecov/codecov-action` 5 → 7, `actions/cache` 4 → 6.
- Default branch migrated from `master` to `main`; CI and contributor docs
  updated accordingly.

## [0.1.1] - 2026-08-29

### Added
- `LlmError::status()` — inspect the HTTP status code carried by an `LlmApi` error.
- `GenericProvider::with_http_client()` — inject a custom `HttpClient` to stub
  transport in tests or wrap requests in custom middleware.
- `impl FromStr for FinishReason` — string parsing via `"length".parse()`,
  alongside the existing inherent `FinishReason::from_str`.
- Unit tests covering retry behaviour through an injected mock HTTP client
  (5xx retried, 4xx not retried).
- `examples/quickstart.rs`, runnable against a real endpoint.
- MIT `LICENSE`; crate metadata (`license`, `repository`, `description`,
  `keywords`, `categories`, `rust-version`) for both crates.
- Documentation set: `README.md`, `CONTRIBUTING.md`, `SECURITY.md`,
  `CODE_OF_CONDUCT.md`, `docs/architecture.md`, `docs/adding-a-provider.md`.
- CI (fmt, clippy with `-D warnings`, build + test on stable/beta/MSRV, docs,
  fuzz build, llvm-cov coverage) and Dependabot for Cargo and GitHub Actions.
- `codecov.yml` with an 85% project / 80% patch threshold, excluding
  `tests/`, `examples/`, `fuzz/` and the `llm-cli` binary.
- 27 new unit tests covering previously untested public API: `LlmConfig::from_env`
  (all required-variable branches), `HttpResponse` text/stream semantics, the
  credential-redacting `Debug` impls, `ResponseFormat::to_api_value`,
  `FinishReason` string conversions, and `ProtocolParseError` display.
  Workspace coverage is now 94.1% regions / 93.9% lines (284 tests, CLI binary
  excluded; was ~92.6% regions before these tests).

### Changed
- **Breaking:** `Debug` for `LlmConfig` and `RawRequest` no longer prints
  credentials — `api_key` renders as `<redacted>` and authentication-related
  headers are redacted. This prevents accidental key leakage in logs and panics.
- `LlmConfig::default()` is now a derived `Default` impl.
- Internal audit identifiers (`P0-1`, `P2-13`, …) removed from code comments and
  assertion messages in favour of plain-language explanations.
- Provider-specific example endpoints in tests and doc comments replaced with
  neutral placeholders.
- `llm-unified` now declares `llm-trait = { version = "0.1" }`, required to
  publish both crates to crates.io.

### Fixed
- `max_tokens_with_profile_uses_profile_value` asserted a stale MiMo
  `max_output_tokens` value (8192) after the registry moved to 128K. The test now
  checks the registry value *and* that it reaches the wire request.

## [0.1.0] — 2026-08-25

### Added

**`llm-trait` 0.1.0** — interface layer:
- `LlmProvider` trait: unified `chat()` / `stream()` / `capabilities()` / `info()`
- `RawAdapter` trait: low-level protocol adapter interface
- `HttpClient` trait + `ReqwestHttpClient`, with `HttpResponse` hiding reqwest types
- `LlmConfig` / `Protocol` configuration types
- `ChatRequest` / `ChatResponse` / `ChatStream` / `StreamChunk` request & response types
- `ChatMessage` with system/user/assistant/tool/custom variants, images, and
  ephemeral messages
- `Capabilities` / `ProviderInfo` / `UsageInfo` metadata types
- `LlmError` unified error type
- `ReasoningConfig` / `ReasoningEffort` / `ReasoningMode` / `ReasoningSpec`

**`llm-unified` 0.1.0** — implementation layer:
- `OpenAiProtocol`: OpenAI Chat Completions adapter
- `AnthropicProtocol`: Anthropic Messages adapter
- `GenericProvider`: turns any `RawAdapter` into an `LlmProvider`, with retries
  and exponential backoff
- `ProfiledProvider`: overrides `capabilities()` / `info()` from a `ModelProfile`
- `ModelRegistry`: `model@protocol` profiles with brand-prefix and URL fallbacks
- `create_provider()` / `create()` / `from_env()` factory functions
- `llm-cli` binary for endpoint verification
- Fuzz targets for both response parsers and URL domain matching

### Architecture

- Two-crate split: consumers depend on `llm-trait` only; `llm-unified` holds
  implementations
- Protocol reuse: all OpenAI-compatible endpoints share `OpenAiProtocol`
- Model knowledge centralised in the registry instead of scattered per-provider code

### Breaking changes (relative to the previous in-tree client)

- `StreamClient` trait → replaced by `LlmProvider`
- `LlmClient` trait → merged into `LlmProvider`
- `LlmProvider` enum → replaced by the `Protocol` enum
- `OpenAiAdapter` / `AnthropicAdapter` → `OpenAiProtocol` / `AnthropicProtocol`
  wrapped by `GenericProvider`
- `GenericStreamClient` → `GenericProvider`

[Unreleased]: https://github.com/hibuka-labs/llm-providers/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hibuka-labs/llm-providers/releases/tag/v0.1.0
