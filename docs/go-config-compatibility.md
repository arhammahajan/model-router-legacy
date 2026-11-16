# Go config compatibility inventory (Python baseline)

Status: inventory only. Go implementation is in progress; nothing here claims Go
already supports any key. Source of truth is the Python code cited per row
(`model_router/*.py`, `config.example.toml`, `router_metadata/`, `tests/`).
Do not read live `router.toml`, `.env` files, credentials, or logs.

Conventions: **preserve** = keep the TOML shape and semantics in Go;
**reject** = fail startup/request with a migration diagnostic, never ignore;
**later** = defer to a post-parity milestone. Error examples below are shapes
only; they carry no secret values.

## 1. File loading, env expansion, strictness

- Formats: `.toml`, `.json`, `.yaml`/`.yml` (PyYAML required), schemeless files
  sniffed as JSON-then-TOML (`config.py:72-107`). **Preserve TOML + JSON;
  later: decide YAML** (extra dependency in Go).
- `${ENV_VAR}` expansion applies to every string (`config.py:44-61`): missing or
  whitespace-only variable is a startup error. A bare `$` that is not part of
  `${...}` is left alone (`price $5` passes through); after valid `${NAME}`
  substitutions, any leftover `${` is a startup error naming the `${ENV_VAR}`
  form. Expansion runs after file parse, before validation.
- Credential auto-load: `~/.config/ai/credentials.env` (or
  `$XDG_CONFIG_HOME/ai/credentials.env`) is loaded first; existing environment
  wins; `export KEY=...`, quotes, `#` comments supported
  (`config.py:1108-1166`). **Preserve.**
- Unknown-field policy is strict at every validated schema boundary: each table
  checked by `_config_table` rejects unknown keys and wrong JSON types before
  defaults apply (`config.py:117-127`). Numbers must be `int`/`float` exactly
  (bool is rejected where int is expected); finite and `<=
  threading.TIMEOUT_MAX`. Strictness stops at free-form payloads: arbitrary
  members inside `litellm_kwargs` are stored unvalidated, and `[[models]]`
  `metadata` accepts any mapping (see §6, §8). **Preserve;** this is what
  makes "reject with diagnostic" reliable at the boundaries it covers.
- Offline check: `python -m pytest tests/test_validation.py -q` plus
  `build_config()` fixtures asserting `SystemExit` messages (see §13).

## 2. `[server]` — preserve all

| Key | Default | Validation / semantics | Ref |
| --- | --- | --- | --- |
| `host` | `127.0.0.1` | Non-empty string, stripped. | `config.py:853` |
| `port` | `4000` | Integer 1–65535. | `config.py:857-859` |
| `auth_mode` | unset (keys allowed) | `none` \| `required`. `none` + any `api_keys` is an error; `required` + zero keys is an error. | `config.py:864-879` |
| `api_keys` | `[]` | Array of non-empty strings, stripped, order-preserving dedup. `MODEL_ROUTER_API_KEYS` (comma) and `MODEL_ROUTER_API_KEY` are appended unless `auth_mode = "none"`. Clients send `Authorization: Bearer`, `x-api-key`, or `api-key`. | `config.py:861-879` |
| `allow_dynamic_routes` | `true` | Boolean. Note the example file sets `false`; the code default is open. | `config.py:1087` |
| `bearer_session_compat` | `false` | Boolean; `true` + any API key is an error (unauthenticated only). Enables §7 harness helpers. | `config.py:404-409` |
| `max_body_bytes` | `67108864` | Positive int; enforced before **and** after decompression. | `config.py:881-886` |
| `max_connections` / `max_generations` | `32` / `8` | Positive ints; `max_generations <= max_connections`; no queue — overload is HTTP 503. Token-count requests hold no generation slot. | `config.py:411-416` |
| `header_read_timeout` | `10` (s) | Absolute, request line + headers. | `config.py:417-424` |
| `body_read_timeout` | `30` (s) | Absolute, body + chunk framing. | same |
| `write_timeout` | `30` (s) | **Per downstream write, not stream duration.** | same |

## 3. `[retry]` — preserve (portable, not LiteLLM)

| Key | Default | Semantics | Ref |
| --- | --- | --- | --- |
| `max_attempts` | `1` | Int 1–20, includes the initial send. Every attempt uses the same provider/model. `1` disables replay. | `config.py:360-372`, `transport.py:154-218` |
| `statuses` | `[429, 503]` | Only `429` or `500–599` entries are configurable. | same |
| `connect_errors` | `true` | Retries pre-send `ConnectError`/`ConnectTimeout` only. | same |
| `backoff_base` / `backoff_max` | `0.5` / `8` (s) | Cap = `min(backoff_max, base * 2^(attempt-1))`; sleep uniform in `[cap/2, cap]`; `base <= max` required. `Retry-After` (seconds or HTTP-date) is a **minimum**, never capped; unaffordable wait → 504. | `transport.py:64-86` |
| `deadline` | `600` (s) | One absolute budget covering dispatch, upstream I/O, backoff, **and stream consumption**. Expiry → 504. | `transport.py:18-49` |

Transport rules (all portable, all preserve): one component owns retries —
adapters/SDKs get `num_retries=0, max_retries=0` and hidden replay is blocked
(`adapters.py:143-152`, `transport.py:174-179`); read/write timeouts,
truncated responses, SSE failures, ambiguous send/read, and started downstream
output are **never** replayed (→ 502/504 with `upstream_outcome_unknown`);
per-operation timeout is `min(remaining, provider.timeout)`, connect clamped to
`min(20, provider.timeout)`; `follow_redirects = False`; httpx environment
proxy/CA selection is honored — audit for cross-origin credential leaks in Go.

## 4. `[providers.*]` portable surface — preserve

- `dialect` (required): one of `openai-chat`, `openai-responses`, `anthropic`,
  `gemini` (`config.py:510-514`). `base_url` (required): `http(s)://`,
  trailing `/` stripped (`config.py:516-518`). Upstream path derivation
  (`headers.py:108-128`): chat appends `/chat/completions` unless present;
  responses appends `/responses`; anthropic appends `/v1/messages` (bases
  ending `/v1/messages` or `/v1` accepted); gemini appends `/v1beta` unless the
  base ends `/v1beta` or `/v1`.
- `timeout` default `600`, positive (`constants.py:42`, `config.py:522-539`).
- `headers` default `{}`: keys must be HTTP tokens, values printable ASCII
  (`config.py:141-148`). Merged case-insensitively with **auth winning last**
  on both native and translated paths; a static `Authorization` is silently
  replaced, never sent (`config.py:253-259`, `headers.py:194-221`).
- Translation forwards only destination-dialect opt-ins: anthropic
  `anthropic-beta/version` (+ default `2023-06-01`), openai `openai-beta`,
  gemini none (`constants.py:195-200`, `headers.py:163-182`). Client
  credentials, hop-by-hop, representation, and framing headers never forward
  (`constants.py:87-133`).
- `compatibility` default `strict`; explicit `"lossy"` opts into diagnosed
  approximation with `x-model-router-loss` on JSON/SSE; client JSON cannot
  select either (`config.py:550-555`). Legacy `drop_params = true` selects
  lossy; both present must agree or startup fails. **Preserve both spellings.**
- `auth_header`: `""` (provider default) | `bearer` | `x-api-key` | `api-key`
  (`config.py:599-608`). Provider defaults (`config.py:223-234`): anthropic →
  `x-api-key`; gemini → `x-goog-api-key`; else `Authorization: Bearer`.
- `count_tokens` (`None` default): `true` allowed **only** on `anthropic`
  dialect or startup fails. `None` enables only for exact
  `https://api.anthropic.com` netloc (userinfo/ports/look-alikes rejected);
  `false` disables even there; `true` asserts a compatible endpoint elsewhere
  (`config.py:610-613`, `config.py:204-217`). Unsupported route → 400, never an
  estimate.
- `dialect` may be overridden per `[[models]]` route (§8).

## 5. Credentials — exact precedence and isolation (preserve)

Resolution order (`config.py:467-501`): if `api_key` is present and non-null
it wins (stripped); else `api_key_env` is read from the environment; else
`api_key_file` is read and stripped; else `""`. Rules:

- `api_key_env`/`api_key_file`, when present, must be non-empty strings;
  resolved values that are missing/empty are startup errors. `api_key = null`
  is an error unless an env/file source is also configured. Literal
  `os.environ/NAME` values are rejected — use `api_key_env`.
- **Omitted and literal-empty `api_key` are identical**: both send the public
  placeholder `model-router-no-auth` in passthrough and translated requests
  (`config.py:220-221`). Unauthenticated servers must accept/ignore it.
- **Top-level key always wins**: `litellm_call_kwargs` unconditionally
  overwrites any credential inside `litellm_kwargs`, and forces
  `drop_params = False`, `_skip_mcp_handler = True`
  (`config.py:236-271`).
- Ambient keys never act as fallback: global LiteLLM `proxy_auth`,
  `client_session`, `num_retries`, `retry_policy`, `fallbacks`,
  `context_window_fallback_dict`, `additional_drop_params`, and
  `litellm.drop_params` are refused at request time (HTTP 500), not swapped
  (`adapters.py:117-152`). Client `Authorization`/`x-api-key`/`api-key` never
  become upstream credentials (`constants.py:105-119`).
- Migration errors (shapes only, no values):
  `providers.<name>: environment variable '<NAME>' is not set or is empty`,
  `providers.<name>: 'api_key' cannot be null; omit it for an unauthenticated upstream` (bare null only; null + env/file resolves),
  `providers.<name>: use api_key_env for environment references`.

## 6. `litellm_kwargs` and `litellm_provider` — mostly reject

`litellm_kwargs` is a LiteLLM implementation artifact, not portable config.
Only these members have defined router semantics today:

| Member | Treatment |
| --- | --- |
| `headers` / `extra_headers` | Validated as header maps; merge order inbound < kwargs.headers < kwargs.extra_headers < provider.headers < auth; session/static-session rules apply (`config.py:523-525`, `headers.py:172-182`). **Preserve.** |
| `api_base` | Defaults to `base_url`; anthropic strips trailing `/v1/messages` then `/v1`. Operator-set values are kept. **Preserve with the same normalization.** |
| `timeout` | `setdefault` from provider timeout. **Preserve.** |
| everything else (`custom_llm_provider`, `num_retries`, `max_retries`, `retry_policy`, `fallbacks`, `context_window_fallback_dict`, `additional_drop_params`, `drop_params`, credential keys, `os.environ/*` values, `thinking` overrides) | **Proposed Go disposition: reject** at startup with a migration diagnostic naming the key and the portable replacement (retry §3, compatibility §4, credentials §5). Python baseline stores these members unvalidated (see §13); request-time guards, not startup rejection, enforce retry/credential isolation there. Never silently drop. |

`litellm_provider` defaults by dialect (`openai`/`anthropic`/`gemini`,
`config.py:541-545`). A custom value that does not match the adapter the
route needs fails requests with `retry_adapter_unsupported` (HTTP 500,
`app.py:216-220`) — surprising, and worth a startup-time reject in Go instead.
`app.py:247-250` also strips `custom_llm_provider` overrides from
`litellm_kwargs` on the translated path.

## 7. Session, harness compat — preserve

Provider session knobs (`config.py:557-597`):

- `session_header`: optional; lowercased; must be a dedicated identity token —
  credential, hop-by-hop, `accept`, `accept-encoding`, `anthropic-beta`,
  `anthropic-version`, `openai-beta` are rejected.
- `session_source_headers`: ordered subset of the 7 reviewed native headers
  (default all: `x-claude-code-session-id`, `session-id`, `session_id`,
  `thread-id`, `conversation_id`, `x-session-id`, `x-mavis-session-id`); no
  duplicates; `[]` disables native extraction.
- `session_prompt_cache_key` (default `false`): opts into `prompt_cache_key`
  fallback — translated calls consume it as affinity, native calls keep the
  JSON field. Warning: shared cache keys merge affinity across chats.
- `session_missing`: `omit` (default) | `reject` (400 `missing_session_id`).
  Any of the three policy keys without `session_header` is a startup error.
- Static session headers (any reserved name, any case) in provider
  `headers`/`litellm_kwargs.headers`/`extra_headers` are forbidden.
- Identity values: 1–256 chars `[A-Za-z0-9._:/-]*`, leading letter/digit, no
  whitespace; duplicates incl. case variants → 400 `invalid_session_id`;
  explicit `session_header` wins, native sources precede body fallback; never
  generated or prompt-derived (`headers.py:50-105`).

`server.bearer_session_compat` extras, active only when enabled
(`client_compat.py`, `app.py:195-204`): Gemini `sessionId` payload consumed and
removed → `agy-acp-<sha256>` identity; public `router-session-<uuidv4>` tokens
accepted in `Authorization`/`x-goog-api-key`/`x-api-key`/query (2+ distinct →
400); chat `Bearer router-session-…` becomes `x-session-id` fallback and merges
leading plain `{role,content}` system messages; `x-model-router-reasoning-effort`
carries exact Gemini-client effort for non-Gemini targets, validated against
the route capability contract.

## 8. `[[models]]`, dynamic routes — preserve

- Each entry: `name`, `provider` (both stripped non-empty; provider must exist),
  `model` (defaults to the part after `provider/` when `name` has that prefix,
  else `name`), `dialect` (defaults to provider's), `metadata` (free-form dict,
  surfaced read-only in listings), `enabled` (default `true`; disabled routes
  resolve to nothing), `aliases` (array of non-empty strings; blank entries
  skipped; any collision across names+aliases is a startup error)
  (`config.py:1011-1074`). Provider names must be non-empty, unpadded, `/`-free.
- Registry precedence: explicit `[[models]]` > llama_cpp discovery >
  catalog routes; catalog exact `model_providers` IDs win over `rules`
  (first matching regex wins); unmapped catalog IDs are omitted with a
  diagnostic, never assigned a default dialect (`discovery.py:746-800`).
- Dynamic routes: with `allow_dynamic_routes` (default **true**), an unlisted
  `provider/model-id` is sent with that provider's default dialect
  (`discovery.py:1526`). Disabled aliases are not access control — dynamic IDs
  and other aliases can expose the same upstream model.

## 9. Discovery, catalog, capabilities, persistence

- `[catalog]`: `url` required `http(s)`; `headers` validated; `timeout`
  default `30`; `refresh_seconds` default `300`, `0` = exactly one startup
  attempt; at least one `model_providers` exact entry or `[[catalog.rules]]`
  (`match` compiled regex + known `provider`) required; `metadata_source`
  `null` | `"opencode-go-v1"` only (`config.py:908-997`). Failures back off
  with jitter in `[cap/2, cap]`, cap `5 * 2^(n-1)` capped at 300s.
  Discovered routes use the mapped provider's dialect; capabilities come from
  live data or the frozen `opencode-go-v1` review on exact ID + reviewed
  dialect. Listings/readiness/diagnostics read cached state; `/livez` (also
  `/health`, `/healthz`) never dials out.
- `[llama_cpp]`: `servers` (URL string or `{url,name,api_key*,headers}` table,
  or array thereof), `ports` (ints 1–65535 → `http://127.0.0.1:port`), default
  chain `servers/ports` → `LLAMA_SERVER_URL` (`;`/`,` split) →
  `http://127.0.0.1:9931`; URLs deduped; explicit names unique, generated
  `llama-<host-path>` names get `-2, -3…` suffixes in config order, reserved
  before probing including unhealthy servers. `timeout` (probe) default `2.0`;
  `refresh_seconds` default `30.0` (`0` = one attempt); `context_fallback`
  default `128000` positive int — a labeled fallback, never a measured limit;
  `prefix` string; `aliases` default `true`; `compatibility` default `strict`;
  `[llama_cpp.limit_overrides."id"]` limited to `context_window`,
  `trained_context_window`, `max_input_tokens`, `max_output_tokens`
  (`>= 1` or `null`), `default_output_tokens` (`>= 0` or `null`) — override
  reported/estimated values without enforcing server limits; unspecified maxima
  stay unknown (`config.py:646-815`).
- `[capabilities.overrides."<public-id incl. prefix>"]`: advisory enrichment
  only — cannot create routes or hold credentials. Unknown leaves fail
  validation (`router_metadata.validate_overrides`). Omitted leaves keep
  discovered evidence; TOML has no null so claims cannot be withdrawn in TOML
  — JSON configs can use `null`. A `false` parent suppresses dependent claims.
  Booleans are tri-state: `true` / `false` / `null` (unknown) — never conflate
  `null` with `false` (`docs/capabilities.md`, `router_metadata/__init__.py`).
- `[discovery_cache]`: omitted by default. `path` required, `max_age_seconds`
  default `86400`. Private POSIX files, atomic write, 8 MiB cap; persists only
  availability/selected metadata + capability facts — endpoints, headers, and
  credentials always come from live config. Restored facts are served stale
  until live discovery replaces them. **Preserve shape; later: exact file mode
  and schema version.**

## 10. Absent vs false/zero/empty (do not collapse)

- `count_tokens`: absent (`None`) = first-party auto-detect; `false` =
  force-disable; `true` = operator assertion. Absent ≠ false.
- `compatibility`: absent = `strict`, unless legacy `drop_params = true`
  (then lossy). `drop_params = false` + absent compatibility = strict.
- `model`/`dialect`/`metadata`/`enabled`/`aliases`: absent = derived /
  provider default / `{}` / `true` / none. `enabled = false` keeps the name
  reserved but unroutable.
- Credentials: absent ≡ literal `""` (placeholder auth). Bare `api_key = null`
  with no env/file source, and `os.environ/*` values, are validation errors;
  `api_key = null` **with** `api_key_env`/`api_key_file` configured is
  permitted and resolves from that source (§5). Empty strings are valid, not
  errors.
- `refresh_seconds`: absent = periodic; `0` = single attempt (still admits
  cached/stale state); failed rounds keep last-usable routes.
- `session_source_headers`: absent = all 7 native headers; `[]` = disabled.
  `session_missing` absent = `omit`.
- Limits: JSON `null` withdraws a capability claim; TOML cannot express it.
  `limit_overrides` `null` leaf = unknown (differs from `0`, which is rejected
  except for `default_output_tokens`).

## 11. Recommended Go disposition summary

- **Preserve explicitly**: all of §2, §3, §4, §5, §7, §8; `litellm_kwargs`
  subset (`headers`, `extra_headers`, `api_base`, `timeout`) with identical
  merge/normalization; catalog/llama/discovery-cache shapes; capabilities
  override paths; `${ENV}` + credentials.env behavior; strict unknown-field
  rejection with the same messages where feasible.
- **Reject with migration diagnostic**: any other `litellm_kwargs` member;
  `litellm_provider` values outside the dialect's supported adapter;
  `os.environ/*` indirections; `additional_drop_params`; global-retry/fallback
  keys; static session headers; `count_tokens = true` on non-anthropic
  dialects; `session_*` policy without `session_header`; catalog rules naming
  unknown providers.
- **Later milestone**: YAML config support; discovery-cache file-mode/schema
  details; search-replacement bindings (not present in current Python config —
  no presumably-compatible key exists yet, so do not invent one); any new
  provider-auth workflows beyond configured HTTP credentials.

## 12. Potential pitfalls for the Go implementation

1. `allow_dynamic_routes` defaults to `true` in code while the example sets
   `false` — Go must keep `true` or every dynamic `provider/model` user breaks.
2. Empty-string credentials are valid and send the placeholder; only
   missing/empty env/file resolutions fail. Do not treat `""` as "no auth
   header".
3. Anthropic `api_base` suffix stripping and per-dialect URL building must be
   reimplemented exactly (§4); Gemini also accepts `/v1` bases.
4. Header merge is case-insensitive with auth last; a configured
   `Authorization` must not survive. Only destination-dialect beta headers
   forward on translated paths.
5. `Retry-After` is a floor under the jittered backoff (`max(delay, hint)` per
  `transport.py:64-86`, consistent with §3) — not added on top of it; an
  unaffordable wait is a 504 naming possible billing — not a silent drop.
6. `write_timeout` is per-write; the total stream budget is `retry.deadline`
   and it covers stream consumption too. A trickling stream must not reset it.
7. Cached/stale discovery facts must stay labeled stale; `null` capability ≠
   `false`; unknown catalog IDs are omitted, not defaulted.
8. Session identity is never generated or prompt-derived; duplicates across
   case variants fail; shared `prompt_cache_key` values merge affinity.
9. `max_body_bytes` applies pre- and post-decompression; error bodies that
   echo config must never include credential-bearing lines (YAML parser rule).
10. LiteLLM parity is not the goal: `num_retries`-style keys, global fallbacks,
    `additional_drop_params`, and MCP execution (`_skip_mcp_handler`) must not
    reappear as Go features.

## 13. Offline verification (no network, no secrets)

```bash
python -m pytest tests/test_validation.py tests/test_translation_policy.py \
  tests/test_retries.py tests/test_count_tokens.py -q
python - <<'EOF'
from model_router.config import build_config
# Python baseline: unknown litellm_kwargs members are STORED, not rejected.
raw = {"providers": {"p": {"dialect": "anthropic", "base_url": "https://x.example",
        "api_key": "k", "litellm_kwargs": {"num_retries": 3}}},
       "models": [{"name": "m", "provider": "p", "model": "m1"}]}
cfg = build_config(raw)
assert cfg.providers["p"].litellm_kwargs["num_retries"] == 3, \
    "baseline changed: build_config no longer stores num_retries"
print("OK baseline accepts (stores) num_retries:",
      dict(cfg.providers["p"].litellm_kwargs))
# Proposed Go migration behavior (NOT Python): reject this key at startup
# with a diagnostic naming the portable retry replacement (§3, §6).
EOF
```

Fixture ideas backed by `tests/`: unknown-field rejection
(`test_validation.py`), legacy `drop_params` agreement
(`test_translation_policy.py:188`), retry-key override ignored/blocked
(`test_retries.py:119`, `test_protocol_contracts.py:36`), credential
precedence and `os.environ/` rejection (`test_model_router.py:1357-1492`),
`count_tokens` host gating (`test_count_tokens.py`), stale-refresh retention
in `test_*discovery*.py`.
