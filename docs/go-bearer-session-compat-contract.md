# Go bearer_session_compat Contract (M4 design freeze, source-grounded)

Status: design only. No runtime implementation is claimed.
Source: stable Python HEAD via `git show HEAD:model_router/*.py` only.
Base: local main `3f224a6`. No working-tree `gemini.py`/`router.toml` reads,
no live env/credentials/cache/log reads, no code/test/config edits here.
`docs/rewrite-system-design.md` is absent (no such file); not used, not invented.

## 1. Scope

Freeze `server.bearer_session_compat` semantics for the Go port. Own only this
document. Provisional Go rejection (`config.go:781-791`: `=true` always
startup-rejected) stays until this contract is implemented in a later slice.

## 2. Source facts (Python HEAD)

- Admission (`config.py:392,406-409` + `config.py:863-877`): boolean;
  `false` is default and inert. Effective keys are built **before** the compat
  check: `server.api_keys` (stripped) plus `MODEL_ROUTER_API_KEYS` (comma-split)
  plus `MODEL_ROUTER_API_KEY`, de-duplicated order-preserved — **unless**
  `auth_mode == "none"`, which ignores both env vars entirely. `auth_mode ==
  "none"` with non-empty configured `api_keys` is a startup conflict
  (`SystemExit`). `auth_mode == "required"` with zero effective keys is a
  startup failure. Compat `true` with any effective key startup-rejects
  (`SystemExit`, "requires unauthenticated client access"). No live env is
  read by this document; the above is frozen construction logic.
- Auth gate (`discovery.py:789-815` `authorized`): `api_keys` empty means open.
  Otherwise candidates are `Authorization: Bearer <k>` (**case-insensitive**
  scheme, strip), `x-api-key`/`api-key`/`x-goog-api-key` headers, plus `?key=`
  values **only when the caller passes them** — `http.py:292,383` passes
  `query.get("key", [])` only on Gemini discovery/generation paths.
  Non-Gemini ingress (`http.py:339,383`) uses headers only. Compare is
  `hmac.compare_digest`. This general ingress rule is separate from the
  compat-token grammar below and must not be conflated with it.
- Gemini opt-in (`app.py:195-202`, `client_compat.py:prepare_gemini`): runs
  only when flag enabled **and** `ingress == gemini`, inside `_dispatch`
  (generation only), before `_validate_ingress`. Token grammar is strict:
  `Authorization` requires exact case-sensitive `"Bearer "` prefix
  (`value.startswith("Bearer ")`, slice `[7:]`, no scheme case-fold, no
  strip); header names match case-insensitively (`x-goog-api-key`/`x-api-key`
  via `lower()`); every candidate must `_SESSION_TOKEN.fullmatch` —
  `router-session-` + lowercase UUID4
  (`[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}`).
  Uppercase hex never matches. `query_keys` entries use the same fullmatch.
  `>1` distinct tokens: 400 `invalid_session_id`. Non-matching values are
  ignored (ordinary keys pass through to normal auth). Do not broaden this
  grammar: no case-insensitive scheme, no uppercase hex, no partial match.
- `sessionId` body field (`prepare_gemini`): non-string/non-null is 400;
  field always stripped from forwarded body on this path. Truthy string wins
  over the per-launch token and maps to `agy-acp-<sha256(canonical-json)>`
  where canonical JSON is `json.dumps(session, sort_keys=True)` with default
  `ensure_ascii=True` — **not** Go `json.Marshal(string)`. `None`/`""`/absent
  falls back to the launch token (may be `None`). Native session headers take
  priority later in `_session_id`, not here. Headers are **not** mutated
  ("stay intact so duplicate identity headers still reach validation").
  Credential headers/query keys "already excluded from upstream requests" via
  `_DROP_REQUEST_HEADERS`/URL building. Root-executed Python stdlib probes
  (frozen goldens, exact quoting incl. escapes):
  - `"abc"` -> bytes `"abc"` ->
    `6cc43f858fbb763301637b5af970e2a46b46f461f27e5a0f41e009c59b827b25`
  - `"é"` -> bytes `"\u00e9"` ->
    `abc3932c9ec58f042750738c49034e7ee67cf556d6be86832ac3dda38decb703`
  - `"😀"` -> bytes `"\ud83d\ude00"` (surrogate pair, one escape per unit) ->
    `e30439cb87e140c0b998ad3095285abfec0294e2a8916f9a8f30d85734e6f82b`
  - `"<>&"` -> bytes `"<>&"` (literal, no HTML escape) ->
    `de0b609d2f9f5af97658414422d275ed44984bc2eaa807e7ba5f308b4e436365`
- Chat opt-in (`app.py:204-205`, `prepare_chat`): only when flag enabled
  **and** `ingress == openai-chat`, after `_validate_ingress`. Exact match
  `_SESSION.fullmatch(authorization)` — full `Bearer router-session-<uuid4>`,
  case-sensitive scheme, lowercase token — only; anything else returns inputs
  unchanged. On match: strips `Authorization` (all case variants), injects
  `x-session-id: <token>` **unless** a native header (`x-opencode-session` +
  `_NATIVE_SESSION_HEADERS`, which already contains `x-session-id`) is present.
  The injected header is therefore a **native-source header candidate** under
  `_session_id` ordering (selected only if the provider configured that name),
  **not** the generic `fallback` argument (which only `prepare_gemini`
  produces). Also merges leading plain `{"role","content"}` string-content
  system messages with `"\n\n"`. Named/structured system messages stop merge.
- Effort (`app.py:197-202`, `prepare_gemini_effort`): only Gemini ingress +
  flag + `x-model-router-reasoning-effort` header present. The `contract`
  argument is the **rendered canonical router contract** from
  `discovery._route_entry` (trusted `_capabilities` + `capability_overrides`
  + freshness via `router_metadata.render`) — explicitly **not** raw
  `route.metadata.router`, which `_route_entry` distrusts as upstream data.
  Value must be in the rendered `reasoning.effort.values.value` list or 400.
  Rejects non-object `generationConfig`/`thinkingConfig`, rejects combination
  with `thinkingLevel`/`thinkingBudget`. `target == gemini`: maps
  `none`->`thinkingBudget:0`, `minimal/low/medium/high`->`thinkingLevel`
  upper; other published values (e.g. `xhigh/max`) are 400 "Native Gemini
  cannot express this effort". Non-Gemini target: returns `(payload, effort)`;
  caller sets `translation.params["reasoning_effort"]` with origin header
  (`app.py:236-238`), which then flows through `_prepare_gemini_translation`
  / `_prepare_translation` and reviewed native llama controls
  (`_apply_llama_thinking`: explicit native fields win; unknown/`max` adds
  nothing). There is no generic effort-param emit outside this path. Header
  never forwarded (`_DROP_REQUEST_HEADERS` covers it).
- Session resolution (`headers.py:_session_id`): no-op (`None`, no validation)
  when `provider.session_header` empty. Otherwise validates **every**
  reviewed native header value even when it loses or native selection is
  disabled; duplicates incl. case variants are 400 `invalid_session_id`;
  grammar is `[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}`, 400 otherwise.
  `Connection`-nominated names skipped entirely (neither validated nor
  selected). Precedence, first enabled candidate wins: (a) explicit
  configured `provider.session_header`; (b) configured
  `provider.session_source_headers` in order; (c) `prompt_cache_key` body
  fallback **only when** `provider.session_prompt_cache_key` is set; (d) the
  `fallback` argument (Gemini compat token) last, validated with the same
  grammar. A custom configured header means native headers are
  validated-but-losing unless also configured as header/sources. Explicit
  `session_source_headers=[]` leaves only (a) enabled. Native routes with
  `prompt_cache_key` affinity consume the field before protocol validation
  (`app.py:221-224`); native passthrough preserves body bytes.
- Emission (`headers.py:_session_request_headers`): when
  `provider.session_header` is set, consumes all native identity headers
  (`session_header`, `x-opencode-session`, natives) and emits only
  `provider.session_header: <selected>` when selected. When unset, headers
  pass through unchanged. This enabled/disabled split is exact: no carrier
  stripping is claimed for disabled or unmarked native traffic, where headers
  keep their ordinary values.
- Credentials: `Provider.auth_headers()` from provider config only
  (`bearer`->`Authorization: Bearer`, explicit `auth_header`, or dialect
  default anthropic `x-api-key` / gemini `x-goog-api-key` / else bearer).
  `_DROP_REQUEST_HEADERS` always strips inbound `authorization`, `x-api-key`,
  `api-key`, `x-goog-api-key`, `x-model-router-reasoning-effort`, cookies/hop
  headers; `_serialized_json_headers` reframes to JSON.
- Generation-only compat: `app._dispatch` serves generation paths only.
  Compat runs on `POST` Gemini `generateContent`/`streamGenerateContent`
  (`gemini.parse_method_path`) and `POST /v1/chat/completions` (+
  `/chat/completions` alias). It never runs on `GET` model list/get
  (`gemini.is_list_path`/`parse_model_path`), which are auth-only with no
  token collection, no `sessionId`/effort handling. Responses, Anthropic,
  count-tokens (forwards with `session_id=None`: affinity never counted),
  `/livez`/`/readyz`/`/diagnostics`/`/`, and unknown-route labels have no
  compat step. `?key=` is accepted only on Gemini paths; all other ingress
  uses headers only.
- Errors are value-free (`invalid_session_id`, `missing_session_id`,
  "Conflicting public session tokens"); raw query/body tokens are not
  echoed; `request_outcome` logging omits queries/model IDs (`http.py` log
  block); sanitizer redacts bearer tails.

## 3. Current Go baseline (same base)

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
- Missing in Go: the compat pre-step (strict token regex, `sessionId` hash
  with `ensure_ascii` quoting, chat `Authorization->x-session-id` +
  system-merge, effort carrier). No `router-session-*` regex, no `sha256`
  mapping, no system merge, no `x-model-router-reasoning-effort` handling.
  Go also has neither the canonical capability facts/render
  (`router_metadata.render` equivalent) nor reasoning-effort support in the
  Generation IR — the effort half has no destination to land in yet.

## 4. Frozen semantics (Go MUST match Python when enabled)

| # | Rule |
|---|------|
| F1 | Admission: `boolean`; `true` requires zero **effective** `api_keys` built as config keys + `MODEL_ROUTER_API_KEYS`/`MODEL_ROUTER_API_KEY` env, except `auth_mode="none"` ignores env entirely; `none` + configured keys is a startup conflict; `required` + zero effective keys is startup-fail; compat violation is startup-fail, value-free. `false` disables F2-F8 entirely (inputs byte-identical downstream). |
| F2 | Gemini **generation POST only** (`generateContent`/`streamGenerateContent` via `_dispatch`): collect distinct `router-session-<uuid4>` tokens (exact case-sensitive `Bearer `, lowercase-UUID fullmatch) from Bearer/`x-goog-api-key`/`x-api-key`/`?key=`; `>1`->400 `invalid_session_id` pre-I/O. Ordinary keys ignored. GET list/get are auth-only, no compat. |
| F3 | `sessionId`: strip always on this path; type-check (`string\|null`); truthy->`agy-acp-sha256(json.dumps(session, sort_keys=True, ensure_ascii=True))` per frozen goldens in section 2; falsy/absent->launch token (maybe none). Native-header priority resolves later in `PrepareSession`, never here. |
| F4 | Chat generation POST only (`/v1/chat/completions` + `/chat/completions`): exact `Bearer router-session-<uuid4>` fullmatch; else no-op. On match strip `Authorization`, inject `x-session-id` as a native-source candidate only if no native header present, merge leading plain system messages. Runs after ingress validation, before `PrepareSession`. |
| F5 | Responses/Anthropic/count/GET/read paths: no compat step. Count forwards `Session{}`. `?key=` accepted only on Gemini paths; all other ingress use headers only. |
| F6 | Effort: Gemini generation ingress + header present only. Validate against the **rendered canonical router contract** (trusted capabilities + overrides), never raw upstream metadata; reject non-object configs and Gemini-thinking conflicts; native-Gemini map or 400 for inexpressible values; bridged target carries typed `reasoning_effort` + origin through `_prepare_gemini_translation`/`_prepare_translation` and reviewed llama controls, header never forwarded. Go admission of the flag requires this whole path, not a subset. |
| F7 | Precedence in `PrepareSession`: explicit configured `session_header` > configured `session_source_headers` in order > body `prompt_cache_key` (only when `session_prompt_cache_key` set) > Gemini `fallback` compat token last. Chat-injected `x-session-id` is a native-source header candidate under this ordering (selected only if the provider configured that name), never the generic fallback. `Connection`-nominated names skipped entirely; explicit `[]` sources leave only the configured header; empty `session_header` disables resolution entirely. `prompt_cache_key` consumed on translated routes only; native passthrough preserves body bytes. |
| F8 | Upstream when session resolution is enabled: exactly one identity header (`provider.session_header`) or none; compat carriers consumed on their enabled paths (`Authorization` stripped on chat match, `sessionId` stripped on Gemini path, `?key=` never forwarded by URL building, effort header dropped). Disabled/unmarked native traffic keeps ordinary header values unchanged; no cross-path stripping is claimed there. Credential = provider config only. |

## 5. Smallest typed boundary (proposal, no behavior change beyond F1-F8)

Extract+validate once at ingress/routing (new `router.PrepareCompat(ingress,
headers, queryKeys, body, contract)` returning `(body', compatFallback,
compatEffort?, rerr)` before `_validate_ingress`-equivalent, chat step after
as in Python), carry `Session` + `Effort` as request-scoped values into
`serve*` handlers, transport emits `OutboundHeaders(..., sess)` + typed
effort param. No ambient stores/globals/per-bridge policy copies, no model
credential rewrites. Body edits use raw-message envelopes (`sessionId`,
`prompt_cache_key`, system-merge on chat-compat only) preserving exact
numeric **values** and unrelated raw subvalues; re-serialized output after a
mutation carries no whole-body byte-identity claim — only untouched bodies
are byte-identical. Errors pre-I/O and value-free; retry keeps one selected
identity across attempts; credential isolation (client keys auth-check only)
and compatibility loss policy (`compatibility="lossy"` diagnostics, no
silent drops) unchanged.

## 6. Source vs hardening vs genuinely unresolved

- Source facts: F1-F8 mechanics above with file:line refs in section 2.
- Deliberate hardenings (keep): value-free errors, `?key=` Gemini-only,
  `Connection` skip, validate-losers, unknown-query rejection, count never
  translated/estimated, framing enforcement last.
- Genuinely unresolved (needs root decision, no implementation until
  reviewed): the sequencing in section 7 — whether the next bounded unit is
  the session-mechanics slice (F1-F5,F7-F8, flag still startup-blocked) or
  the canonical capability-contract slice (render + Generation-IR effort
  support) that unblocks effort and full flag admission. Either way effort
  is never silently dropped nor partially admitted under the same flag.

## 7. Trust-boundary note and minimal safe sequencing

Python's `true`+keys startup rejection is a source fact, not an invention.
Go today rejects `true` unconditionally (build-missing), which is stricter
than Python (Python allows `true` with zero keys). The effort source gap
(section 2/3: no canonical capability render, no reasoning in the Generation
IR, distrust of raw `metadata.router`) means the flag cannot be admitted
with session mechanics alone without either dropping effort or faking
capabilities — both forbidden. Minimal safe sequence: (i) session-mechanics
slice implementing F1-F5,F7-F8 with the flag still startup-blocked (no
admission change, fully testable); (ii) bounded capability-contract slice
(render trusted capabilities + overrides, carry effort values into the
Generation IR with `_prepare_gemini_translation` mapping and llama
controls); (iii) effort (F6) plus flag admission (`true`+keyless boots,
`true`+any-effective-key stays startup-fail). If the boundary review prefers
fail-closed everywhere meanwhile, keep today's `config.go:781-791` string;
either way no new restriction on `false` or on authenticated mode.

## 8. Proof inventory (later slices, not this doc)

Blackbox: 4 Gemini carriers x 4 dialects affinity matrix; ACP-win +
consumed-body; conflict-400; duplicate-native-400; disabled-flag byte
parity; effort exact/native-map/reject/ignored-when-off; chat strip+inject+
merge + native-wins + Connection-skip; count-no-session; `?key=` non-Gemini
ignored; read-path auth unaffected. Unit: strict regex/grammar/case
(uppercase-hex reject, `bearer `-lowercase-scheme reject)/duplicates/
`Connection`/hash goldens (unicode, surrogate-pair, `<>&` literal)/
system-merge edges. Race: concurrent distinct sessions keep affinity, no
shared state (`-race`). Mutation: drop `fallback` arg, skip duplicate check,
forward a carrier, widen `?key=` scope, echo token in error, trust raw
metadata for effort — all must fail tests. Old-test migration: extend
`session_test`/`transport_session_test`/route-dialect suites; no changes to
enrichment/Muse/resources/YAML/tools scope.

## 9. Report

- Artifact: `docs/go-bearer-session-compat-contract.md` only (this file).
- Base: local main `3f224a6`.
- Core decisions: freeze F1-F8 exactly as Python per sections 2/4; chat
  token travels as header candidate, not fallback; hash uses
  `ensure_ascii=True` goldens; effort needs the canonical contract + IR
  before admission; enabled-vs-disabled carrier handling split; byte
  identity only for untouched bodies.
- Open: section 7 sequencing choice for root; no broader scope, no runtime
  claim. Recommended next unit: session-mechanics slice (F1-F5,F7-F8)
  with flag still blocked.
