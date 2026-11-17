# Go bearer_session_compat Contract (M4 design freeze, source-grounded)

Status: design only. No runtime implementation is claimed.
Source: stable Python HEAD at `f8af773`; current Go at the same commit.
Method: `git show HEAD:model_router/*.py` only. No inspection of working-tree
`gemini.py`, `router.toml`, live env/credentials/cache/logs.
`docs/rewrite-system-design.md` does not exist at HEAD; read as absent.

## 1. Scope

Freeze `server.bearer_session_compat` semantics for the Go port. Own only this
document. No code/tests/config/fixtures/README/tasks edits. Provisional Go
rejection (`config.go:781-791`: `=true` always startup-rejected) stays until
this contract is implemented in a later slice.

## 2. Source facts (Python HEAD)

- Admission (`config.py:392,406-409`): boolean; `true` + any `api_keys`
  startup-rejects (`SystemExit`, "requires unauthenticated client access").
  `false` is default; flag is inert when `false`.
- Auth gate (`discovery.py:789-815` `authorized`): `api_keys` empty means open.
  Otherwise candidates are `Authorization: Bearer <k>` (case-insensitive
  scheme, strip), `x-api-key`/`api-key`/`x-goog-api-key` headers, plus
  `?key=` values **only when the caller passes them** — `http.py:292,383`
  passes `query.get("key", [])` only on Gemini discovery/generation paths.
  Non-Gemini ingress (`http.py:339,383`) uses headers only. Compare is
  `hmac.compare_digest`.
- Gemini opt-in (`app.py:195-202`, `client_compat.py:prepare_gemini`):
  runs only when flag enabled **and** `ingress == gemini`, before
  `_validate_ingress`. Sources: `Authorization: Bearer <router-session-uuid>`,
  `x-goog-api-key`/`x-api-key` exact-token match, `?key=` values. Non-matching
  values ignored. `>1` distinct tokens: 400 `invalid_session_id`.
- `sessionId` body field (`prepare_gemini`): non-string/non-null is 400;
  field always stripped from forwarded body. Truthy string wins over the
  per-launch token and maps to `agy-acp-<sha256(canonical-json(session))>`.
  `None`/`""`/absent falls back to the launch token (may be `None`).
  Native session headers take priority later in `_session_id`, not here.
  Headers are **not** mutated ("stay intact so duplicate identity headers
  still reach validation"). Credential headers/query keys "already excluded
  from upstream requests" via `_DROP_REQUEST_HEADERS`/URL building.
- Chat opt-in (`app.py:204-205`, `prepare_chat`): only when flag enabled
  **and** `ingress == openai-chat`, after `_validate_ingress`. Exact match
  `Bearer router-session-<uuid4>` only; anything else returns inputs
  unchanged. On match: strips `Authorization`, injects
  `x-session-id: <token>` **unless** a native header
  (`x-opencode-session` + `_NATIVE_SESSION_HEADERS`) already present. Also
  merges leading plain `{"role","content"}` string-content system messages
  with `"\n\n"`. Named/structured system messages stop the merge.
- Effort (`app.py:197-202`, `prepare_gemini_effort`): only Gemini ingress +
  flag + `x-model-router-reasoning-effort` header present. Value must be in
  the route's published `metadata.router.reasoning.effort.values.value`
  list or 400. Rejects non-object `generationConfig`/`thinkingConfig`,
  rejects combination with `thinkingLevel`/`thinkingBudget`. `target ==
  gemini`: maps `none`->`thinkingBudget:0`, `minimal/low/medium/high`->
  `thinkingLevel` upper; other published values (e.g. `xhigh/max`) are 400
  "Native Gemini cannot express this effort". Non-Gemini target: returns
  `(payload, effort)`; caller sets
  `translation.params["reasoning_effort"]` with origin header
  (`app.py:236-238`). Header never forwarded (translation opt-ins exclude it).
- Session resolution (`headers.py:_session_id`): no-op (`None`) when
  `provider.session_header` empty. Otherwise validates **every** reviewed
  native header value even when it loses or native selection is disabled;
  duplicates incl. case variants are 400 `invalid_session_id`; grammar is
  `[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}`, 400 otherwise. `Connection`-nominated
  names skipped entirely. Precedence: first enabled candidate in
  `(session_header, session_source_headers..., natives...)`, then
  `prompt_cache_key` body fallback (when enabled), then `fallback`
  (compat token), then `session_missing: reject`->400 `missing_session_id`
  else `None`. Native routes with `prompt_cache_key` affinity consume the
  field before protocol validation (`app.py:221-224`).
- Emission (`headers.py:_session_request_headers`): consumes all native
  identity headers (`session_header`, `x-opencode-session`, natives) and
  emits only `provider.session_header: <selected>` when selected.
- Credentials: `Provider.auth_headers()` from provider config only
  (`bearer`->`Authorization: Bearer`, explicit `auth_header`, or
  dialect default anthropic `x-api-key` / gemini `x-goog-api-key` / else
  bearer). `_DROP_REQUEST_HEADERS` always strips inbound `authorization`,
  `x-api-key`, cookies; `_serialized_json_headers` reframes to JSON.
- Responses ingress has **no** compat path (only gemini/chat). Anthropic
  ingress has none. Count-tokens path (`count_tokens.py`) forwards with
  `session_id=None`: affinity never counted.
- Read paths (`GET /v1/models`, `/v1beta/models`, `/livez`, `/readyz`,
  `/diagnostics`, `/`, unknown-route log labels): unaffected by the flag;
  no session extraction, no body rewrite, auth only.
- Errors are value-free (`invalid_session_id`, `missing_session_id`,
  "Conflicting public session tokens"); raw query/body tokens are not
  echoed; `request_outcome` logging omits queries/model IDs
  (`http.py` log block); sanitizer redacts bearer tails.

## 3. Current Go baseline (same commit)

- Config admits the key but forces `false`; `true` is a startup error
  pointing at a later milestone (`config.go:781-791`). `false` behaves as
  Python-disabled (parity confirmed by `test_compatibility_off_*`, Go
  `session_test.go` disabled-path tests).
- `router/session.go:PrepareSession` + `transport.OutboundHeaders` already
  implement the provider-session half: typed request-scoped `Session{ID,Has}`,
  validate-all/duplicate/Connection/`prompt_cache_key`-consume-on-translated
  only/body-raw-passthrough, single-identity emission under
  `provider.SessionHeader`, `EffectiveDialect` dest for `native` while
  `AuthHeaders(provider)` stays provider-owned, query-key Gemini-only
  (`native.go:authedQuery`), count path `session=None` equivalent
  (`native_count.go`), all-16 ingressxdest dispatch, request+response IR.
- Missing in Go: the compat pre-step (token regex, `sessionId->agy-acp-*`
  fallback, chat `Authorization->x-session-id` + system-merge, effort
  carrier). No `router-session-*` regex, no `sha256` mapping, no system
  merge, no `x-model-router-reasoning-effort` handling exists yet.

## 4. Frozen semantics (Go MUST match Python when enabled)

| # | Rule |
|---|------|
| F1 | Admission: `boolean`; `true` requires zero effective `api_keys` (config + `MODEL_ROUTER_API_KEY(S)` env); violation is startup-fail, value-free. `false` disables F2-F8 entirely (inputs byte-identical downstream). |
| F2 | Gemini path only (`POST /v1beta/...:generateContent|streamGenerateContent` + models list/get auth): collect distinct `router-session-<uuid4>` tokens from Bearer/`x-goog-api-key`/`x-api-key`/`?key=`; `>1`->400 `invalid_session_id` pre-I/O. Ordinary keys ignored. |
| F3 | `sessionId`: strip always on this path; type-check (`string\|null`); truthy->`agy-acp-sha256(canonical-json)` fallback; falsy/absent->launch token (maybe none). Native-header priority resolves later in `PrepareSession`, never here. |
| F4 | Chat path only (`POST /v1/chat/completions` + aliases): exact `Bearer router-session-<uuid>` match; else no-op. On match strip `Authorization`, inject `x-session-id` fallback only if no native header present, merge leading plain system messages. Runs after ingress validation, before `PrepareSession`. |
| F5 | Responses/Anthropic/count/GET/read paths: no compat step. Count forwards `Session{}`. `?key=` accepted only on Gemini paths; all other ingress use headers only. |
| F6 | Effort: Gemini ingress + header present only. Validate against route `metadata.router.reasoning.effort.values`; reject non-object configs and Gemini-thinking conflicts; native-Gemini map or 400 for inexpressible values; bridged target carries typed `reasoning_effort` + origin, header never forwarded. |
| F7 | Precedence: compat fallback < explicit configured header < configured sources < body `prompt_cache_key` ordering per `_session_id` (compat is the `fallback` arg). Native `prompt_cache_key` consumed on translated routes only; native passthrough preserves body bytes. |
| F8 | Upstream: exactly one identity header (`provider.session_header`) or none; all compat carriers (`Authorization`, `x-api-key`, `x-goog-api-key`, `?key=`, `sessionId`, effort header) never cross. Credential = provider config only. |

## 5. Smallest typed boundary (proposal, no behavior change beyond F1-F8)

Extract+validate once at ingress/routing (new `router.PrepareCompat(ingress,
headers, queryKeys, body, contract)` returning `(body', compatFallback,
compatEffort?, rerr)` before `_validate_ingress`-equivalent, chat step after
as in Python), carry `Session` + `Effort` as request-scoped values into
`serve*` handlers, transport emits `OutboundHeaders(..., sess)` + typed
effort param. No ambient stores/globals/per-bridge policy copies, no model
credential rewrites. Body edits use raw-message envelopes (`sessionId`,
`prompt_cache_key`, system-merge on chat-compat only) so unrelated bytes and
numeric fidelity (large ints) survive; errors pre-I/O and value-free;
retry keeps one selected identity across attempts; credential isolation
(client keys auth-check only) and compatibility loss policy
(`compatibility="lossy"` diagnostics, no silent drops) unchanged.

## 6. Source vs hardening vs unresolved

- Source facts: F1-F8 mechanics above with file:line refs in section 2.
- Deliberate hardenings (keep): value-free errors, `?key=` Gemini-only,
  `Connection` skip, validate-losers, unknown-query rejection, count never
  translated/estimated, framing enforcement last.
- Unresolved (do not guess; probe hermetically): (a) exact uuid4-regex
  (`[89ab]` variant nibble) vs looser future tokens — freeze exact for now;
  (b) canonical-JSON form of `sessionId` hash for non-string JSON scalars
  (Python `json.dumps(session, sort_keys=True)` of a str; Go must match
  `json.Marshal(string)` quoting incl. non-ASCII/escapes — needs an offline
  golden probe); (c) header-name case behavior of injected `x-session-id`
  when provider destination differs — emission canonicalizes, selection is
  case-insensitive; (d) `auth_mode="none"` + env keys interplay stays
  Python-equivalent (env keys count toward the F1 zero-keys rule).

## 7. Trust-boundary note and reversible decision

Python's `true`+keys startup rejection is a source fact, not an invention.
Go today rejects `true` unconditionally (build-missing), which is stricter
than Python (Python allows `true` with zero keys). Recommended bounded,
reversible step for the implementing slice: keep startup-fail on
`true`+any-effective-key (F1), and — instead of today's blanket
"not implemented" — implement F2-F8 behind it so `true`+keyless boots.
If the boundary review prefers fail-closed everywhere, keep today's error
string; either way no new restriction on `false` or on authenticated mode.

## 8. Proof inventory (later slices, not this doc)

Blackbox: 4 Gemini carriers x 4 dialects affinity matrix; ACP-win +
consumed-body; conflict-400; duplicate-native-400; disabled-flag byte
parity; effort exact/native-map/reject/ignored-when-off; chat strip+inject+
merge + native-wins; count-no-session; `?key=` non-Gemini ignored; read-path
auth unaffected. Unit: regex/grammar/case/duplicates/`Connection`/hash
goldens (incl. unicode `sessionId`)/system-merge edges. Race: concurrent
distinct sessions keep affinity, no shared state (`-race`). Mutation:
drop `fallback` arg, skip duplicate check, forward a carrier, widen
`?key=` scope, echo token in error — all must fail tests. Old-test
migration: extend `session_test`/`transport_session_test`/route-dialect
suites; no changes to enrichment/Muse/resources/YAML/tools scope.

## 9. Report

- Artifact: `docs/go-bearer-session-compat-contract.md` only (this file).
- Base SHA: `f8af773`.
- Core decisions: freeze F1-F8 exactly as Python; single request-scoped
  compat+session+effort boundary; unconditional-`true` rejection narrows to
  F1 `true`+keys on implementation.
- Open: hash-canonical golden (b), no broader scope, no runtime claim.
