# Model Router Go Rewrite — System Design

Status: Draft for discussion. Go and occasional solo maintenance are agreed
constraints; the boundaries and rollout below are proposals, not implemented
behavior. This document develops the [rewrite vision](rewrite-vision.md).

## 1. Purpose and constraints

Build a local router that lets coding harnesses reach configured models through
OpenAI Chat, OpenAI Responses, Anthropic Messages, and Gemini APIs. Preserve native
protocol behavior where possible and make cross-protocol losses explicit.

The primary design constraint is maintenance by one person who may leave the
project unattended for months. Prefer a small dependency set, explicit control
flow, and tests that explain observable contracts. Go is chosen for an approachable
HTTP service and convenient binary distribution. Throughput benchmarks are not
the reason for the rewrite.

The rewrite removes LiteLLM from the runtime. It does not add multi-tenancy,
billing, a database, a management UI, arbitrary provider SDKs, or a plugin system.
Provider authentication initially covers the configured HTTP credentials already
supported by the router, rather than cloud-specific credential workflows.

## 2. Compatibility baseline

The [README](../README.md), [example configuration](../config.example.toml),
[reasoning policy](../README.md#reasoning-translation), and
[tool contract](tool-translation.md) describe current behavior. Existing tests
provide evidence; implementation-specific LiteLLM restrictions are reviewed before
they become requirements of the replacement.

The target includes:

- All four ingress and upstream dialects, including native forwarding and
  cross-protocol generation with streaming and nonstreaming responses.
- Strict translation by default; configured lossy translation with
  `x-model-router-loss` diagnostics. Client bodies cannot select that policy.
- Reasoning and tool fidelity, including namespaced and custom tools under their
  documented compatibility rules.
- Reviewed mappings for harness-native tools across dialects, and an optional
  router-owned search service when a usable native search service is unavailable.
- Existing model discovery, catalogs, capability provenance, session affinity,
  and harness compatibility behavior.
- Anthropic token counting by declared upstream passthrough only. The router
  does not generate a local token estimate.
- Existing authentication, credential isolation, capacity limits, deadlines,
  retry restrictions, health endpoints, and CLI workflows.

Preserve existing TOML and endpoint shapes wherever their meaning survives removal
of LiteLLM. Inventory `litellm_kwargs`, aliases, and legacy options before claiming
configuration compatibility. Translate supported settings explicitly; reject
unsupported settings with migration instructions rather than ignoring them.

Stateful Responses features remain available through native forwarding where the
upstream supports them. Cross-protocol requests referring to upstream-owned state
remain unsupported; the router does not implement a conversation store.

## 3. Process and ownership

One process owns an HTTP server, a validated configuration, upstream connection
pools, and a periodically refreshed route registry. No sidecar or Python runtime
is required in the final deployment.

```mermaid
flowchart TD
    Harness[Harness / SDK] --> HTTP[HTTP boundary: auth, limits, ingress]
    HTTP --> Resolve[Resolve route and session from registry snapshot]
    Resolve --> Native[Native request preparation]
    Resolve --> Decode[Decode source dialect]
    Decode --> Plan[Plan translation and enforce loss policy]
    Plan --> Encode[Encode destination request]
    Native --> Transport[HTTP transport: credentials, deadline, retries]
    Encode --> Transport
    Transport --> Upstream[Configured upstream]
    Upstream --> Response{Response path}
    Response --> Pass[Native body forwarding]
    Response --> Translate[Decode response or stream events and encode ingress]
    Pass --> Harness
    Translate --> Harness
```

Each request pins one immutable route and capability snapshot. Discovery updates
affect subsequent requests, not a running generation. Transport configuration is
immutable during a request. Reuse connection pools when their proxy, TLS, and
credential-isolation requirements match; request cancellation must not close
another request's pool.

Proposed package boundaries:

| Package | Owns |
| --- | --- |
| `cmd/model-router` | Startup, flags, shutdown, exit codes |
| `internal/config` | TOML, environment and credential resolution, validation |
| `internal/server` | Endpoints, auth, admission, HTTP errors and response commitment |
| `internal/router` | Registry snapshots, route selection, request orchestration |
| `internal/protocol` | IR, loss records, four dialect codecs and translation planning |
| `internal/transport` | Upstream HTTP, credential/header rules, deadlines and retry decisions |
| `internal/discovery` | Catalog and local-server refresh, stale state, optional persistence |
| `internal/toolruntime` | Opt-in search execution, backend adapters, bounded continuation loop |

These are ownership boundaries, not a requirement to build seven frameworks.
Keep reasoning and tool planning alongside protocol code initially. Add an
interface only where it separates a real dependency or competing implementations.
Protocol code performs no network I/O and does not read process environment.
The optional tool runtime uses the shared HTTP policy infrastructure with separate
search-service credentials and limits; protocol codecs never execute tools.

## 4. Request lifecycle

1. Identify endpoint and ingress dialect. Enforce connection admission, client
   authentication, absolute header/body read limits, and body size limits,
   including after decompression.
2. Parse routing fields, resolve the public model, and pin its route snapshot.
   Apply configured harness compatibility and extract reviewed session identity.
3. Acquire a generation slot without a waiting queue. Token-count requests do
   not acquire a generation slot. Hold the slot until completion or cleanup.
4. For native requests, prepare forwarding. For translated requests, decode,
   plan, enforce compatibility, and construct the upstream request.
5. Dispatch under one upstream deadline covering preparation, attempts, backoff,
   and response consumption. Ingress read deadlines remain separate.
6. Validate the upstream response and prepare downstream headers. Translate or
   forward the body, enforcing cancellation, write deadlines, and buffer bounds.
7. Close the upstream body and release request resources and capacity on every
   exit path, including client disconnect and shutdown.

The handler owns cleanup. A request context carries cancellation and its absolute
deadline; no detached goroutine may continue generating after the handler exits.
Managed discovery workers have process lifetime and explicit shutdown ownership.

## 5. Native forwarding

Native calls without configured tool replacement bypass the semantic IR. Unknown
native protocol fields must not be silently removed by decoding into a closed Go
struct.

Preserve body bytes where no mutation is required. Model alias replacement and
explicit harness compatibility transformations may require rewriting JSON; do
not promise byte identity for those requests. Gemini also places the model and
generation method in the upstream URL. Native response bodies pass through
without semantic normalization; HTTP framing and filtered headers may change.

Native forwarding still enforces router authentication, upstream credential
selection, reviewed headers, URL/query rules, size limits, and retry policy.
Client credentials never become upstream credentials. Redirects must not provide
an alternate path around these rules.

## 6. Translation model and loss policy

Use a typed semantic IR rather than using Chat Completions as the universal
intermediate format. The IR represents:

- Ordered messages and content blocks: text, media, tool calls/results, and
  reasoning blocks with explicit handling of provider-private state.
- Tool definitions, namespaces, call identities, schemas, and selection policy.
- Generation controls, structured output, reasoning intent, and streaming mode.
- Response content, finish reasons, usage, and stream events.

Distinguish absent, explicit null, zero, and false wherever the source contract
does. Preserve JSON numbers without an implicit floating-point conversion.
Do not use an unrestricted `map[string]any` as the semantic model. A bounded
`json.RawMessage` can preserve a schema or opaque value at a named boundary; it
does not authorize forwarding that value into another dialect.

The translation pipeline is:

```text
decode source -> semantic IR + source diagnostics
plan for destination + route capabilities -> translation plan + all known losses
enforce strict/lossy policy -> encode the prepared plan
```

Decoding cannot silently discard unsupported source fields. Every admitted field
must be represented, diagnosed, or rejected. Malformed input and unknown fields
on translated requests are validation errors; lossy mode is not permission to
accept arbitrary input.

A loss retains the source field path, reason, and action (`approximated` or
`dropped`), without request values, prompt text, or secrets. Reasoning controls
are planned together. Tool planning preserves call/history identity and records
any emulation guarantees that are lost. Capability facts retain the existing
distinction between false and unknown.

Build one translation plan and encode it once, avoiding a dry-run encoder whose
behavior can drift from actual encoding. Strict policy refuses any planned loss
before upstream I/O. Lossy policy applies only documented transformations and
serializes diagnostics using the existing header contract.

Quirks are narrowly scoped functions selected by explicit provider/model facts,
with focused wire-level cases. Avoid a generic plugin mechanism or implicit
provider detection from prompts and credentials.

## 7. Harness tools and replacement services

Tool portability is a rewrite goal across the four dialects. It covers the
contract a harness sends, not just a tool name. Distinguish execution ownership:

| Tool category | Execution owner | Router responsibility |
| --- | --- | --- |
| Harness functions and freeform tools | Harness | Translate definitions, choices, calls, history, results and stream events; restore original identities |
| Versioned native client tools, such as bash/editor/computer | Harness | Use reviewed version-specific schemas and codecs; diagnose changed constraints |
| Provider-hosted search and other services | Upstream provider | Preserve or translate only when actual service support and result fidelity are established |
| Explicitly replaced search | Router calling configured backend | Expose a callable search contract, execute it, continue generation and render source-facing results |

Do not execute shell, editing, or computer actions in the router. Supporting a
harness tool does not require access to the harness's filesystem or execution
environment. Use the same reversible tool plan for definitions, historical calls,
returned calls, and results. Namespaces, versions, call IDs, forced choices,
parallel constraints, grammar guarantees and tool errors are part of the contract.

Maintain a reviewed matrix of tool contract/version × ingress × destination.
Each entry records exact, approximated, unsupported, or unknown support and the
required capability facts. "All translations" is the coverage goal, not a claim
that every provider-native feature has an exact equivalent. Unknown versions and
unsupported mappings produce specific diagnostics, not guessed schemas.

### Search replacement boundary

Search replacement is explicitly configured by the operator and disabled by
default. Bindings select a reviewed source tool contract and a named search
backend. Never infer replacement from a function named `search`, prompt text, or
a failed upstream request. Replacement selection happens before dispatch, not
after a possibly accepted generation fails.

The router can translate only traffic it receives. If a harness runs a built-in
search independently of the model API, a harness integration or exposed tool
endpoint is needed. Verify the actual wire contract for each target harness
before claiming transparent support.

Backend adapters return a common search result containing stable source IDs,
titles, URLs, snippets and optional retrieved text/provenance. Keep search and
page retrieval separate capabilities: a search backend need not fetch full pages.
Candidate adapters include:

- [SearXNG Search API](https://docs.searxng.org/dev/search_api.html): supports JSON
  results when the instance enables that output format. Treat engine availability
  and supported filters as backend capabilities.
- [Firecrawl Search](https://docs.firecrawl.dev/features/search): returns search
  results and can optionally retrieve page content through scrape options.

Start with one adapter and fake-service conformance tests. The normalized result
contract allows additional services without changing the dialect codecs. Domain,
time, location and result-count filters must be supported, explicitly approximated,
or rejected; do not silently ignore requested restrictions.

### Router-owned execution loop

1. Plan the configured replacement as a router-owned tool with a collision-safe
   upstream function identity. Diagnose service substitution and contract changes.
2. Ask the selected model to generate. Decode router-owned calls and validate
   their complete arguments before any search-service request.
3. Execute only the bound search capability. Append the model call and matching
   result to request-local history, preserving tool-call identities.
4. Continue with the same model and route until a final answer or a tool call
   owned by the harness must be returned. Never consume harness-owned calls.
5. Encode supported source-facing search activity, results, citations and errors.
   Preserve provenance across continuation requests and subsequent harness turns.

The runtime is a bounded orchestration loop, not an unrestricted agent. The
outer generation slot remains held; all model rounds and search calls share the
outer cancellation/deadline budget. Define maximum rounds, calls, parallel search
requests, result bytes, and cumulative generation/usage budgets. Aggregate usage
across internal rounds where the ingress contract permits it; do not report only
the final round or mix search charges into model token usage.

Mixed router-owned and harness-owned calls require a reviewed continuation
contract. It must account for every call/result and preserve pending-call state
across the harness round trip without an implicit conversation store. Reject
unsupported mixed cases rather than guessing an execution order. Likewise,
provider-private reasoning state needed for continuation must be carried by a
reviewed codec or make the combination unsupported.

Do not replay completed search calls when retrying a later model round. Keep
request-local execution records keyed by call identity; reject conflicting reuse.
Backend failures become a reviewed tool-error result or a terminal request
failure, never an invented successful result.

Search results are untrusted content, never system instructions. Backend URLs and
credentials come from trusted configuration. If page retrieval is enabled, enforce
its URL, redirect, and private-network access policy at the fetch boundary; a
self-hosted configured SearXNG endpoint can still be explicitly allowed. Bound and
sanitize results before forwarding them to a model. Search queries and page text
are excluded from ordinary logs.

### Fidelity and native behavior

Using SearXNG or Firecrawl does not reproduce a provider's search ranking,
grounding, billing or proprietary citations. Treat replacement as an explicit
approximation under the loss policy. Strict mode continues to reject it; allowing
lossy translation alone does not enable external tool execution. The operator
must also enable the replacement binding.

Generate citations only from actual backend results and supported source-facing
representations. Never invent provider signatures, opaque resource IDs, encrypted
search results, or evidence that a provider-native search ran. If a harness
requires an opaque contract that cannot be reproduced, require an integration or
report the mapping as unsupported.

Replacement also applies to same-dialect routes when configured: matching wire
protocols do not imply the upstream offers hosted search. Such requests use a
reviewed transformation path rather than opaque native passthrough. Unknown
fields that path cannot preserve are rejected or diagnosed, never silently lost.
Unmodified native routes retain the forwarding behavior in section 5.

Streaming must hide internal synthetic function calls while exposing the reviewed
source-facing search lifecycle. Preserve interleaved text and search ordering,
bounded buffering, stable citation identities and the existing post-commit failure
rules. Do not advertise streaming replacement support until these events and
multi-round continuations pass harness-level checks.

## 8. Response translation and streaming

Request and response translation are distinct directions. A request codec alone
does not establish support for a dialect pair.

Streaming uses a bounded, incremental parser, a semantic event decoder, and an
ingress event encoder. The event model must cover response start, content-block
start/delta/end, fragmented tool arguments, reasoning, usage, completion, and
failure. Exact event variants and valid sequences are a design checkpoint before
the first streaming implementation.

Track both the upstream protocol state and downstream commitment. A truncated
stream must not be reported as successful completion. Support Gemini JSON-array
streaming as well as SSE, and preserve dialect-specific terminal framing.

- Before committing downstream headers, failures can return an ordinary HTTP
  error in the ingress dialect.
- After commitment, keep the HTTP status, emit an ingress-native error when that
  protocol supports it, and terminate without a synthetic success marker.
- Downstream backpressure limits upstream reads. Buffering an entire generation
  is forbidden. Whole tool-call reconstruction is permitted only within explicit
  bounds required by the destination contract.
- Disconnect, deadline expiry, and downstream write failure cancel upstream work
  and close its body. Do not replay a generation to repair a stream.

`x-model-router-loss` can describe only losses known before headers are committed.
For an unrepresentable upstream response feature discovered later, the proposed
default is a translation failure, including in lossy mode. Do not silently drop
it or pretend it was reported in the header. Decide whether any alternative
in-band loss mechanism is needed before broadening this behavior.

## 9. Transport and failure policy

One component owns retries; codecs and HTTP libraries must not add independent
replay. Preserve the existing policy: one attempt by default, configured status
retries and eligible pre-send connection failures, same provider/model, bounded
backoff, and `Retry-After` within the absolute deadline.

An ambiguous send/read failure, truncated response, or started downstream output
is never retried. A generation might already have been accepted and billed.
Audit Go transport replay behavior, including request-body replay hooks, before
claiming this invariant. Preserve environment proxy/CA behavior deliberately
without permitting credentials to leak across origins.

Use ingress-specific error envelopes and sanitized, stable error codes. Preserve
safe upstream status and retry metadata according to existing behavior. Do not
log raw bodies or blindly copy upstream headers.

## 10. Discovery, operations, and shutdown

Explicit routes take precedence over local discovery, then catalog routes.
Refresh workers publish complete snapshots and preserve documented stale-route
behavior on refresh failure. Health and model-list endpoints read cached state;
they do not trigger network discovery. Persisted discovery data never supplies
credentials or overrides trusted endpoint configuration.

Preserve `/livez`, `/readyz`, authenticated `/diagnostics`, model catalogs,
`--validate-config`, and `--check-readiness`. Keep structured logs small: request
identifier, route, dialect pair, status, attempts, duration, and failure code.
Avoid session identifiers, request content, and secrets in ordinary logs.

On shutdown, stop accepting work, stop refresh workers, allow a bounded drain,
cancel remaining requests, and close idle upstream connections. The drain limit
must be explicit; a long generation cannot prevent process exit indefinitely.

## 11. Migration and verification

Build a separate Go executable alongside the pinned Python router. Do not first
rewrite the Python adapters into the target architecture. Both implementations
can be driven by the same external HTTP conformance runner.

Extract portable cases from the Python suite. Each case specifies client input,
configured routes/capabilities, fake upstream behavior, expected upstream wire
requests, and expected client-visible output. Normalize only nondeterministic
values such as generated IDs and timestamps; assert identity relationships and
event order. Never duplicate a live generation to compare implementations.

| Milestone | Reviewable result |
| --- | --- |
| 1. Contract extraction | External runner can launch either executable; initial native and translated cases run against Python |
| 2. First Go route | Chat ingress to Anthropic upstream: native scaffold, text and ordinary function tools, strict/lossy policy, JSON/SSE, cancellation and fake-upstream wire assertions |
| 3. Protocol coverage | Four native paths and all twelve cross-dialect directions, including stream lifecycle and feature-specific refusal cases |
| 4. Operational parity | Discovery, catalogs, affinity, token counting, limits, auth, retry/deadline policy, and supported configuration migration |
| 5. Tool expansion | Reviewed harness-native tool matrix and one opt-in search backend, including continuation, citation, streaming and failure checks |
| 6. Cutover | Harness smoke checks, installable binaries for declared platforms, documented rollback to Python |

Expand cases through each milestone rather than postponing operational checks
until the end. The first Go route must already exercise the real transport,
credential boundary, deadlines, and resource cleanup.

For release, every dialect pair needs request/response and streaming checks for
its claimed features. Failure cases cover unknown fields, reasoning and tool
losses, malformed/truncated streams, oversized frames/tool arguments, disconnect,
deadline expiry, overload, credential isolation, and forbidden replay. Use the Go
race detector for concurrent registry and request lifecycle checks.

Record intentional behavior changes separately from regressions. Do not require
parity with an adapter bug simply because the old suite encodes it. Python remains
the production option until the selected deployment's complete harness workflows
pass; partial Go milestones are development artifacts.

Search replacement cases additionally cover filter support, backend errors,
duplicate call identities, mixed ownership, loop exhaustion, result size limits,
cancellation during search, cumulative usage and citation provenance. Use fake
search services for offline checks and explicitly enabled live backend smoke tests
before claiming operational support.

## 12. Decisions still needed

- IR content variants and event state machines, demonstrated with difficult
  reasoning, multimodal, and namespaced/custom-tool examples.
- Full configuration compatibility inventory, especially `litellm_kwargs` and
  legacy options; supported mappings versus explicit migration errors.
- Exact request, response, frame, reconstructed-tool, and diagnostic-header size
  limits, starting from current behavior rather than arbitrary new defaults.
- Whether post-commit response losses ever need an in-band reporting mechanism;
  the draft currently proposes failure instead of silent degradation.
- Go toolchain baseline, TOML library, supported build targets, and shutdown drain
  limit. Select dependencies when implementation needs are concrete.
- Final binary/repository naming and the location of the Go source tree. Keep the
  existing Python entry points available during migration.
- First harness/tool versions to support, verified wire captures, and which tools
  require a harness integration rather than model-API interception.
- First search backend, replacement configuration shape, execution budgets,
  mixed-call continuation representation, and citation/event codecs. These are
  prerequisites for enabling search replacement, not implementation details to
  fill in after advertising support.
