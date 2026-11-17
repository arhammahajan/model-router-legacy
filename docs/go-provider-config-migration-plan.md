# Go provider-config migration plan (M4 slice)

Status: research / inventory only. No behavior change in this doc.
Root decides implementation. Session-affinity work (`fillSessionPolicy` +
transport/session plumbing) proceeds in parallel and owns all
`session_*` fields; this slice must not make code assumptions about it.

Scope: the smallest runnable coherent slice that migrates the
`litellm_kwargs` / `litellm_provider` portable subset into Go
(`go/internal/config`, `go/internal/transport`, existing
native/translated dispatch seam) without per-bridge duplication and
without a new semantic IR or framework. Credentials/auth wording is
last and value-free by policy.

## 1. Python baseline: stored vs request-time effect

Source: stable Python HEAD in this worktree. Probes below are hermetic
(`build_config` fixtures + pure header/URL helpers, `uv run`, no network).

### 1.1 What `litellm_call_kwargs` actually does (translated path only)

`model_router/config.py:236-271` (`Provider.litellm_call_kwargs`):

- `api_base`: `kwargs.setdefault("api_base", api_base or self.base_url)`,
  where `api_base` starts as `self.base_url` and is suffix-stripped **only**
  for `litellm_provider == "anthropic"` (`/v1/messages`, then `/v1`,
  `config.py:241-249`). Operator-set `litellm_kwargs.api_base` always wins
  (probe: `base_url=https://up.example/v1` + `api_base=https://other.example/x`
  yields `api_base=https://other.example/x`).
- `api_key`: unconditionally overwritten from resolved config credential
  (`config.py:252`); effective key falls back to the public placeholder
  (`config.py:220-221`, `constants.py:56`).
- headers: `kwargs.headers` + `kwargs.extra_headers` merged
  case-insensitively via `_set_header`, then `provider.headers`, then
  `auth_headers()` (`config.py:253-259`, `headers.py:156-160`). Probe:
  `X-Prov: prov` (provider) beats `kh-prov` (kwargs.headers);
  `X-Kh: ke-over` (extra_headers) beats `kh` (headers). Both
  `kwargs["headers"]` and `kwargs["extra_headers"]` are set to the same
  merged dict (`config.py:262-264`).
- `timeout`: `kwargs.setdefault("timeout", self.timeout)`
  (`config.py:265`). Operator-set `kwargs.timeout` wins over
  `provider.timeout` on the translated path (probe: kwargs `22` beats
  provider `11`). Native path ignores both and uses `provider.timeout`
  directly (`app.py:309`).
- `drop_params`: forced `False`; loss is handled by router policy before
  adapters (`config.py:266-268`).
- `skip_mcp`: `setdefault("_skip_mcp_handler", True)` when requested
  (`config.py:269-270`).

### 1.2 Native path ignores `litellm_kwargs` transport knobs

`App._passthrough` (`model_router/app.py:277-311`):

- URL from `provider.base_url` via `_upstream_url`
  (`headers.py:108-128`), never from `kwargs.api_base`.
- Body is the client JSON with `model` rewritten to the upstream id
  (Gemini: model + streaming mode move into the URL path,
  `app.py:290-294`, `headers.py:131-146`).
- Timeout is `httpx.Timeout(provider.timeout, connect=min(20, timeout))`
  (`app.py:309`); `kwargs.timeout` has no effect here.
- Headers from `_upstream_request_headers`
  (`headers.py:194-221`): inbound minus drop-set, then `provider.headers`,
  then `auth_headers()`, then session consume, then framing clamp.
  `litellm_kwargs.headers/extra_headers` are **not** consulted on this path.

### 1.3 `litellm_provider`: default vs request-time guard

- Defaults by dialect (`config.py:541-545`, probe J):
  `openai-chat`/`openai-responses` -> `"openai"`, `anthropic` -> `"anthropic"`,
  `gemini` -> `"gemini"`.
- Stored, not validated, at startup; any other member of `litellm_kwargs`
  is likewise stored unvalidated (`config.py:547-549`, `go-config-compatibility.md:145`).
- Enforcement is request-time in `App._dispatch` (`app.py:212-220`): the
  translated route requires `provider.litellm_provider` **and**
  `litellm_kwargs.get("custom_llm_provider")` (None or equal) to match the
  expected adapter for the **destination** dialect
  (`openai-chat/responses->openai`, `anthropic->anthropic`,
  `gemini->gemini`); otherwise HTTP 500 `retry_adapter_unsupported`.
  `app.py:247-250` additionally strips `custom_llm_provider` from the
  translated kwargs copy.
- Translated model addressing depends on it: `f"{litellm_provider}/{upstream}"`
  (`app.py:368,433,522`), with the Chat->Responses bridge using the
  `"responses/"` model prefix (`app.py:360-366`) and Responses->Chat setting
  `use_chat_completions_api` (`app.py:437-438`); Gemini ingress first becomes
  Chat params (`app.py:229-240`, `protocol.py:289-311`) and Gemini-destination
  reasoning levels consult `VertexGeminiConfig.is_gemini_3_or_newer`
  (`adapters.py:174-183`, `protocol.py:422-423`).

### 1.4 Runtime distinction table (the ambiguity being resolved)

| Knob | Native (same-dialect) request effect | Translated (bridge) request effect |
| --- | --- | --- |
| `provider.base_url` | **Used.** URL built per dialect (`headers.py:108-128`); Gemini appends `/v1beta` unless `/v1beta`/`/v1` present, model+method in path (`headers.py:124-146`). | **Not used directly.** Only the fallback for `api_base` (below). |
| `litellm_kwargs.api_base` | Ignored. | **Wins** when set (`setdefault`, `config.py:249`); Anthropic default strips `/v1/messages` then `/v1` (`config.py:241-248`). Mismatch vs `base_url` silently redirects the translated route only. |
| `provider.timeout` | **Used** for read/connect (`app.py:309`). Probe K confirms. | Default only; `kwargs.timeout` wins when set (`config.py:265`). |
| `litellm_kwargs.timeout` | Ignored. | **Wins** when set. Dissent from native timeout is silent today. |
| `provider.headers` | Merged over filtered inbound, then auth (`headers.py:207-212`). | Merged last-before-auth over kwargs headers; filtered to destination opt-ins first (`headers.py:163-182`, `config.py:256-257`). |
| `litellm_kwargs.headers` / `extra_headers` | Ignored (native helper never reads them). | Merged `headers < extra_headers < provider.headers < auth`, case-insensitive; lowercased on the translated seam (`config.py:253-257`, `headers.py:172-181`). |
| `litellm_provider` / `custom_llm_provider` | No effect (no adapter on native path). | Selects/guards the adapter; mismatch is request-time 500 (`app.py:216-220`); `custom_llm_provider` stripped on the translated copy (`app.py:247-250`). |
| Static `Authorization` + non-bearer auth | **Both sent** on anthropic/gemini (probe B: `Authorization: Bearer static` survives alongside `x-api-key`/`x-goog-api-key`); replaced only when auth name collides (openai probe A yields single `Authorization: Bearer K`). Same on translated kwargs. | Same double-credential shape via `litellm_call_kwargs`; the `_TranslationHTTPTransport` then overlays opt-in headers + auth (`adapters.py:91-104`). |

Endpoint normalization matrix (probe C, `headers.py:108-128` vs
`config.py:240-249`):

- Anthropic native URL accepts `…`, `…/v1`, `…/v1/messages`; translated
  `api_base` default strips to the origin (`https://h.example`).
- Chat native appends `/chat/completions` unless present; translated
  `api_base` keeps a full `…/chat/completions` base as-is.
- Responses native appends `/responses` unless present; same keep-as-is rule.
- Gemini native appends `/v1beta` unless `/v1beta`/`/v1`; translated
  `api_base` keeps either suffix as-is.

## 2. What "remove the SDK but preserve meaning" requires

1. **Freeze the route endpoint through retries.** Today a config with both
   `base_url` and a divergent `kwargs.api_base` sends native traffic to one
   origin and translated traffic to another, and operator `kwargs.timeout`
   splits deadlines the same way. Go must not reproduce a silent split:
   resolve **one** normalized endpoint + **one** timeout per provider at
   startup and reuse it for every attempt (consistent with the
   immutable-during-request transport rule in the system design, sections
   9-10). Concretely: normalize `api_base := kwargs.api_base or
   stripped(base_url)` once, keep native URL derivation from the same stored
   origin, and reject divergence rather than guessing (section 4).
2. **No credential-origin leaks.** Python forwards ambient/global LiteLLM
   state by refusing it at request time (`adapters.py:117-152`, HTTP 500 for
   `proxy_auth/client_session/retry/fallback/drop` globals) and never lets
   client credentials become upstream credentials
   (`constants.py:105-119`, `headers.py:194-221`). Go already owns this:
   redirects disabled (`transport.go:373-380`), hidden replay blocked
   (`transport.go:509-512`), proxy/CA via `ProxyFromEnvironment`
   (`transport.go:367-372`), all auth names scrubbed before the single
   selected credential (`transport.go:323-332`). The migration must not
   reintroduce global/fallback credential sources under new names.
3. **Operator-configured origins stay trusted; client input never moves the
   route.** Gemini model-in-path validation stays (`transport.go:191-223`
   mirrors `headers.py:131-146`); only `alt=sse` is forwarded as a query
   (`transport.go:218-222`).

## 3. Proposed normalized config types and seam (parallel-safe)

New Go shape (names illustrative; root picks final spelling):

```go
// internal/config — provider surface addition
type UpstreamEndpoint struct {
    Origin     string  // normalized base_url, trailing "/" stripped
    APIBase    string  // translated origin actually dialed
    APIBaseSet bool    // operator set litellm_kwargs.api_base
    Timeout    float64 // single resolved per-request timeout
    TimeoutSet bool    // operator set litellm_kwargs.timeout
    Headers    map[string]string // merged kwargs.headers<extra_headers<headers (auth excluded)
    StaticAuth map[string]string // exact static Authorization-class entries, for audit
}
```

Resolution rules (all at startup, value-free errors):

- `Origin`: existing `normalizeBaseURL` (`config.go:921-933`).
- `APIBase`: `kwargs.api_base` when present else `stripped(Origin)` with the
  Anthropic strip (`config.go:240-248` equivalent); then validate it is an
  `http(s)` origin/path with no userinfo/query/fragment (same predicate as
  `normalizeBaseURL`). Record `APIBaseSet`.
- `Timeout`: `kwargs.timeout` when present else `provider.timeout`
  (`config.go:265` equivalent, `finitePositive` bound). Record source for
  the divergence rule in section 4.
- `Headers`: validate `headers`/`extra_headers` with existing `checkHeaders`
  (`config.go:417-439`, printable-ASCII + token names + reserved-session ban
  across **all three** legacy sources, `config.py:591-597`), merge
  case-insensitively `kwargs.headers < kwargs.extra_headers <
  provider.headers` via canonical-lowercase last-wins (mirrors `_set_header`
  + lowercase seam, `headers.py:156-181`). Auth-class names are **excluded**
  from this map and reported in `StaticAuth` so the transport seam applies
  exactly one credential (section 5 deliberate change).
- `litellm_provider`: default per dialect (section 1.3); non-default values
  rejected at startup (section 4) instead of request-time 500.

Transport/server seam (no per-bridge duplication, no new IR):

- `transport.UpstreamURL(endpoint.Origin, dialect)` stays the native rule
  (`transport.go:119-149`); add `TranslatedBase(endpoint)` returning the
  stored `APIBase` (Anthropic callers append `/v1/messages` at send time,
  OpenAI/Gemini use it directly — the same split the SDK performed).
- `transport.OutboundHeaders` keeps its native/translated fork
  (`transport.go:271-349`); the translated fork takes the merged
  `endpoint.Headers` instead of re-merging per bridge, and keeps the
  destination opt-in filter (`translationOptIns`, `transport.go:75-80`
  mirroring `_TRANSLATION_HEADERS`, `constants.py:195-200`).
- Per-attempt timeout uses `min(remaining, endpoint.Timeout)` with connect
  clamped to `min(20, timeout)` — the existing `transport.go:481-486`
  already does this from `p.Timeout`; point it at the resolved endpoint
  value so native and translated agree.
- `dispatchNativeOrTranslated` (`native.go:241-283`) stays the single
  disposition seam; no per-pair config fork.

Ownership seam with parallel session work:

- Session team owns `fillSessionPolicy` (`config.go:935-1004`),
  `isReservedSessionHeader` (`config.go:453-461`), and any
  transport/session plumbing. This slice only **reads** the reserved set
  through the existing `checkHeaders` ban and never writes session fields.
- Shared touchpoint: the three-source reserved-session check must cover
  `headers`, `kwargs.headers`, `kwargs.extra_headers` exactly as Python does
  (`config.py:591-597`; probes H/I confirm both rejections). If the session
  team changes the reserved set, this slice's header validation follows it;
  neither side duplicates the list.

## 4. Supported allowlist and value-free startup rejection

Preserve (migrate with identical semantics):

- `litellm_kwargs.headers`, `litellm_kwargs.extra_headers` (validated maps,
  merged as above; `config.py:523-525`, `headers.py:172-182`).
- `litellm_kwargs.api_base` **only when it equals the normalized default**
  (i.e. operator restated the default or used an accepted suffix form);
  any divergent origin is rejected (section 2.1). Portable replacement:
  set `base_url` to the intended origin.
- `litellm_kwargs.timeout` **only when it equals `provider.timeout`**;
  any divergent value is rejected. Portable replacement: set
  `providers.<name>.timeout`.
- `litellm_provider` **only when it equals the dialect default**
  (`openai`/`anthropic`/`gemini`, `config.py:541-545`); anything else is
  rejected at startup instead of the current request-time 500
  (`app.py:216-220`). Portable replacement: use a native route for other
  adapters (same message the 500 already gives).

Reject at startup with a migration diagnostic naming the key and the
portable replacement (never values, never source lines):

- Credential/SDK-only: `api_key`, `api_base` (divergent),
  `custom_llm_provider`, `api_key_env`-style `os.environ/*` values,
  `thinking` overrides, any credential key inside `litellm_kwargs`
  (`adapters.py:135-152`, `config.py:236-271`).
- Retry/fallback: `num_retries`, `max_retries`, `retry_policy`, `fallbacks`,
  `context_window_fallback_dict` (router `[retry]` owns this;
  `transport.py:154-218`, `adapters.py:140-148`). Probe E confirms Python
  stores `num_retries: 3` today — Go must refuse it, not store it.
- Parameter-dropping: `additional_drop_params`, `drop_params` inside
  `litellm_kwargs`, global `litellm.drop_params` (router `compatibility`
  owns this; `adapters.py:135-137`).
- Execution: `_skip_mcp_handler` and any MCP/gateway keys (router never
  executes tools; `adapters.py:151-152`).
- Unknown `litellm_kwargs` members: reject (Python stores them,
  `config.py:547-549`; Go strictness `config.go:393-411` already rejects
  unknown provider keys — extend the same predicate inside the
  `litellm_kwargs` table instead of inventing a second strictness rule).

Error shape (illustrative, value-free):
`providers.<name>.litellm_kwargs.<key>: unsupported in this build; use
<portable replacement> instead` — e.g. `num_retries` -> `[retry]`,
`fallbacks` -> `[retry]`, `additional_drop_params`/`drop_params` ->
`compatibility`, credential keys -> top-level `api_key`/`api_key_env`/
`api_key_file`, `custom_llm_provider`/non-default `litellm_provider` ->
native route.

`litellm_provider` baseline vs proposal: Python keeps a mismatched provider
routable for native traffic and fails only translated requests with 500
`retry_adapter_unsupported`. Go startup rejection is stricter but safer:
a config that is half-routable today becomes an explicit startup error with
the same "use a native route" instruction, instead of a runtime 500 on first
translated call. Record as deliberate (section 6).

## 5. Credentials and headers (last, deliberate change documented)

- Precedence (case-insensitive, `_set_header` last-wins,
  `headers.py:156-160`; Go `transport.go:320-332`): inbound filtered first,
  then merged trusted headers, then **one** credential. Defaults stay:
  inbound `anthropic-version` default `2023-06-01` when absent
  (`headers.py:216-219`, `transport.go:333-344`); `Accept-Encoding:
  identity` + `Content-Type: application/json` enforced last
  (`headers.py:185-191,220-221`, `transport.go:346-348`).
- Inbound vs trusted: client credentials (`authorization`, `x-api-key`,
  `api-key`, `x-goog-api-key`), hop-by-hop + `Connection`-nominated,
  representation/framing, quota/billing attribution, cookie/user-agent,
  idempotency keys, and all session-identity names never forward
  (`constants.py:87-133`, `transport.go:33-70`, `headers.py:200-205`).
  Translated requests additionally forward only destination opt-ins:
  anthropic `anthropic-beta/version`, openai `openai-beta`, gemini none
  (`constants.py:195-200`, `transport.go:75-80`); probe F confirms
  wrong-dialect and non-opt-in inbound members drop.
- Case-insensitivity: Python lowercases on the translated seam
  (`headers.py:181`) and canonicalizes auth-last on native; Go canonicalizes
  via `http.CanonicalHeaderKey` with lowercase comparisons
  (`transport.go:289-331`). Preserve: `X-Foo`/`x-foo`/`X-FOO` collapse with
  provider-headers-wins (probe F).
- Reserved session headers from **all** legacy sources: `headers`,
  `litellm_kwargs.headers`, `litellm_kwargs.extra_headers` (Python
  `config.py:591-597`; Go `config.go:449-461,935-953`; probes H/I). Keep the
  ban in `checkHeaders` so the session team's reserved set stays single-
  sourced.
- Deliberate divergence to record: Python sends **both** a static
  `Authorization` and the dialect credential on anthropic/gemini (probe B),
  because auth-last only collides on the same name. Go scrubs every auth
  name before applying the single selected credential
  (`transport.go:323-332`). Keep Go's behavior (one credential on the wire,
  no second-credential surprise) and record it as intentional hardening, not
  parity: operator statics in `StaticAuth` (section 3) are audit-visible and
  never double-sent.

## 6. Per-route dialect override: separate slice, true dependencies

Python allows `[[models]].dialect` to override the provider dialect
(`config.py` route build), and dispatch keys off `ingress == route.dialect`
vs the bridge matrix (`app.py:208-224`). Go currently rejects any
per-route dialect that differs from the provider's (`config.go:1133-1143`)
with a milestone-4+ message.

Recommendation: keep the override out of this slice. Reasons:

- The override is coherent only with a per-route transport identity
  (endpoint + timeout + header merge pinned per route, not per provider),
  because today both the native URL builder and the translated `api_base`
  default derive from the **provider** dialect (`headers.py:108-128`,
  `config.py:240-249` vs route dialect at dispatch).
- The existing `dispatchNativeOrTranslated(ingress, routeDialect)`
  (`native.go:241-283`) already accepts a route dialect; no new
  `transporttype`/capability dimension is needed. What is missing is (a)
  resolving the section-3 endpoint per route-dialect and (b) capability
  provenance per route-dialect — both depend on discovery/capability slices,
  not on this config slice.
- True dependencies: session-affinity routing (route-grained identity),
  discovery/catalog capability facts per public route, and the
  `count_tokens` route/dialect interaction. Ship this slice per-provider;
  do the override as its own slice that reuses the same endpoint type keyed
  by route.

## 7. Smallest runnable slice (acceptance-linked)

1. Config: `litellm_kwargs` table support (`headers`, `extra_headers`,
   `api_base`, `timeout`) + `litellm_provider` default/validation, merged
   into `UpstreamEndpoint` (section 3); unknown/divergent members rejected
   value-free. No session-field changes.
2. Transport: `TranslatedBase` + resolved-timeout wiring; translated header
   fork consumes the pre-merged map (no per-bridge merge code).
3. Server: no dispatch change (seam already exists); Gemini path keeps
   model-in-URL + `?alt=sse`-only rule (`transport.go:191-223`).
4. Tests (all hermetic, fake upstream, no live network):
   - Startup-shape: each allowlist member accepted with exact normalization;
     each rejection member exits non-zero with key path + replacement, never
     values/source lines (extend `config_test.go` patterns).
   - Fake-upstream exact: native URL/timeout/headers vs translated
     URL/timeout/headers for all four dialects incl. Gemini `?alt=sse` and
     model-path traversal refusal; conflicting `api_base`/timeout cases
     rejected at startup rather than split-brained.
   - Case-insensitivity: `X-Foo` variants collapse; auth scrub leaves exactly
     one credential; reserved session names rejected from all three legacy
     sources.
   - Regression: full existing suite green — 188 external cases (173
     protocol/transport + 15 static-registry; runner is the count source),
     78 runner unit tests, six-package race suite — plus the parallel
     session slice's cases.

## 8. Probes run (evidence, no live network)

- `uv run` fixture probes A-K (section 1): precedence, double-credential,
  URL matrix, adapter guard source, storage-vs-enforcement, native timeout
  line. All outputs captured in-session; commands use inline dict fixtures
  only.
- Counts: `go` toolchain absent in this container, so Go totals are static:
  702 `func Test*` across `go/internal/{server,transport,config,protocol}`
  (grep); accepted external suite is 188/188 per `tasks/plan.md:204`,
  `tasks/todo.md:171`, `go/README.md:670` (runner-owned count).

## 9. Unresolved design choices (for root)

1. Divergent `api_base`/`timeout`: this plan proposes startup rejection.
   Alternative is silent provider-wins normalization with a warning — weaker,
   and it would bless configs whose Python meaning was a silent route split.
2. Double-credential (static `Authorization` + dialect key): keep Go's
   single-credential scrub and document, or reproduce Python's both-sent
   shape for wire parity? This plan recommends the scrub (section 5).
3. `litellm_provider` mismatch: startup rejection (this plan) vs preserving
   Python's native-OK/translated-500 split. Rejection is explicit and keeps
   the same "use a native route" guidance.
4. YAML config support stays deferred (existing inventory position,
   `go-config-compatibility.md:16`); this slice is TOML/JSON only.

## 10. Reviewed next implementation slice

After accepting the response IR architecture gate, implement the portable legacy
header subset first: litellm_kwargs.headers and extra_headers apply to translated
traffic only, merged case-insensitively in that order, then provider.headers,
then the existing credential/session emission. Validate every configured source,
including values that lose precedence. Preserve native header behavior and
snapshot defensive copies. Keep one header-emission path in transport.

Accept only the dialect's existing default litellm_provider spelling; reject
adapter mismatches at startup instead of native-success/translated-failure
splits. Preserve the Go single-credential scrub as intentional hardening. No
extra endpoint abstraction is needed for this header-only slice. Divergent
api_base/timeout mappings, credentials in kwargs, retries, SDK controls, and all
other kwargs remain explicitly rejected until their separate endpoint slice.
Do not silently accept an unsupported key or flatten translated headers into
native provider headers. YAML and per-route dialect overrides remain deferred.

Implementation status: the header-only slice is integrated via `94c5504` and
the eleven independent contracts via `b2fac92`. `Provider.TranslatedHeaders`
retains only the merged legacy maps, separate from native `Headers`;
`OutboundHeaders` applies them only when ingress differs from destination,
before provider headers and existing auth/session emission. Snapshots copy the
new map on ingest and return. Full six-package race tests, vet, 245/245 external
cases, and 78 runner units pass. Independent boundary review remains pending.

Independent boundary review is accepted with no findings; its adversarial
config/transport tests are integrated as `920cb0a` and pass under race detection.

## 11. Reviewed endpoint-alias slice

Next, admit redundant legacy aliases without introducing split routing:
`litellm_kwargs.api_base` is accepted only when its validated, suffix-expanded
generation endpoint equals the provider base's generation endpoint. Reuse one
pure URL derivation implementation for both startup comparison and transport;
do not copy suffix rules into each config or bridge path. Keep the declared
provider base unchanged (including first-party count-token capability checks).
No URL equivalence beyond existing trailing-slash/suffix rules is implied.

`litellm_kwargs.timeout` is accepted only when finite, positive, and equal to the
effective provider timeout, including its default. Divergence fails startup with
guidance to use the provider-level setting. These aliases never create a second
endpoint or timeout, and never change native/translated/retry behavior. Credential,
SDK, retry, fallback, YAML, and per-route dialect features remain outside this slice.

Implementation is integrated via `2110544`, with nine independent contracts via
`d958a76`. `internal/endpoint.GenerationEndpoint` is the single suffix derivation;
config compares its outputs and discards redundant aliases, while transport keeps
its existing UpstreamURL signature. No additional Provider state was introduced.
Full seven-package race tests, vet, 254/254 external cases, and 78 runner tests
pass. Independent boundary review is pending.

Independent endpoint-alias boundary review is accepted with no functional
findings. Tests integrated as `d97495a` cover conservative equivalence, strict
timeout admission, declared-base token-count capability, unsupported kwargs,
and custom-prefix native/bridge routing through one endpoint.
