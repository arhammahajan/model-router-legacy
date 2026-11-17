# Go Route Dialect Override Contract (M4 design slice)

Status: design-only, no runtime change. Base SHA `194b3798ef58f4986b2164eaf50fc0d0a1702e08`
(`currentmain194b379`: typed status/CLI/diagnostics + `64b74b7` scheduler busy ownership,
`22e7135` auth-union + source counts, `194b379` Unicode redaction).
Owns ONLY this file, `<=330` lines. No code/fixtures/tasks/README change.

## 0. Freeze question

Python `model_router/config.py:1014,1039` accepts any of 4 dialects per `[[models]]`
route (`dialect = model_raw.get("dialect", provider.dialect)`); Go
`go/internal/config/config.go:1367-1376` rejects `s != providers[provider].Dialect`
with `per-route dialect overrides are not implemented in this build (milestone 4+)`.
This slice freezes the override semantic so an explicit route dialect means
*actual egress protocol*, never a mutation of the trusted provider record.

## 1. Python source facts (do not re-assume)

- `Route` (`config.py:275-295`): `{name, provider_name, upstream_model, dialect,
  metadata, enabled, _provider, _capabilities, _dynamic}`. `dialect` defaults to
  provider dialect, else any of `DIALECTS`. `_provider` pins transport identity.
- Dispatch (`app.py:75-110,188-270`): `provider = route._provider or provider(route)`.
  Branch key is `ingress == route.dialect` for native vs bridge. Expected adapter is
  keyed by **`provider.dialect`** (`app.py:210-220`), not `route.dialect`.
- Native (`app.py:281-350`): URL via `_upstream_url(provider, ingress)`; body sets
  `body["model"] = route.upstream_model` (Gemini strips model/stream into path).
- Translated (`protocol.py:315-512` + `app.py:226-270`): losses computed against
  `(ingress, route.dialect)`; `_enforce_policy(provider, losses)` uses
  `provider.drop_params`; opt-in filter in `_translation_header_provider(provider,
  inbound)` is keyed by **`provider.dialect`** (`headers.py:190-210`).
- Headers (`headers.py:160-260`): `_upstream_request_headers(provider, ingress, ...)`
  applies `provider.headers`, then `provider.auth_headers()`, then session, then
  `anthropic-version` default, then framing. `auth_headers()` (`config.py:223-234`):
  explicit `auth_header` wins; else anthropic->`x-api-key`, gemini->`x-goog-api-key`,
  else `Bearer`. Key is always `provider.effective_api_key`.
- `count_tokens` (`count_tokens.py:30-60`): refuses unless **both**
  `route.dialect == anthropic` AND `provider.count_tokens_enabled` (provider dialect
  must be anthropic or explicit `count_tokens=true`; default only first-party host).
  Pre-I/O `RouterError(400, count_tokens_unsupported)`. No estimation, no bridge.
- Cache (`discovery.py:276-301`): fingerprint covers provider fields + per-route
  `[name, provider, upstream_model, dialect, enabled]`; digest-only on disk.
  Catalog/llama/dynamic routes inherit `provider.dialect`
  (`discovery.py:486-508,556-608,872-887,1236-1240`); explicit routes pin theirs.
- Aliases/disabled: aliases share the route record; `enabled=false` reserves the
  name (`snapshot Resolve -> DisabledReserved` in Go; Python duplicate/reserved
  errors at `config.py:1060-1090`). Diagnostics today report provider dialect;
  route `metadata` is opaque passthrough, not egress truth.

## 2. Go source facts (current seam)

- `Provider{Dialect, BaseURL, ..., AuthHeader, CountTokens, LitellmProvider,
  TranslatedHeaders, SessionHeader/...}` and `Model{Name, Provider, Upstream,
  Aliases, Disabled, Metadata}` (`config.go:95-165`).
- Admission: omitted dialect = provider default; explicit equal = harmless no-op;
  different = startup fail-closed (`config.go:1367-1376`).
- URL seam: `transport.UpstreamURL(base, dialect)` -> `endpoint.GenerationEndpoint`
  exact suffix rules, no host/port/case/path normalization
  (`transport.go:118-132`, `endpoint/endpoint.go`). Reused by config alias check.
- Header seam: `transport.OutboundHeaders(in, p, ingress, sess...)` derives
  `dest := p.Dialect`, `native := dest == src(ingress)` (`transport.go:256-340`).
  Opt-ins (`translationOptIns[dest]`), legacy `TranslatedHeaders` (translated only),
  `AuthHeaders(p)` (from `p.Dialect` + `p.AuthHeader`) all keyed by provider dialect.
- Native dispatch: `dispatchNativeOrTranslated(ingress, routeDialect)` covers all 16
  pairs (`native.go:240-280`); callers currently pass provider dialect as route
  dialect. `serveNativeForward` + `UpstreamURL(p.BaseURL, p.Dialect)` + 12 bridge
  handlers in `server/*_to_*.go` all take `p.Dialect` today.
- `CountTokensEnabled(p)` + `handleCountTokens` (`transport.go:134-165`,
  `native_count.go:1-90`): `provider.Dialect == anthropic` AND enabled; else
  pre-I/O 400, no upstream I/O, no generation slot.
- `litellm_kwargs.api_base` is validated-then-discarded: must normalize and its
  `GenerationEndpoint == GenerationEndpoint(BaseURL, Dialect)`, else startup error;
  never stored as second endpoint (`config.go:1070-1090`). `timeout` same pattern.
  `litellm_provider` defaults per dialect, header-only startup policy; no SDK revive.
- `Snapshot.Resolve` returns fresh `copyModel/copyProvider` copies
  (`snapshot.go:164-210`); diagnostics `provider_details[].dialect` is configured
  provider dialect (`server.go:322-375`), honest until a route-catalog slice lands.

## 3. Root choice: two dialects, distinct roles

- `Provider.Dialect` = **trusted configured credential/shape identity**: selects
  `AuthHeaders`, session/lossy/retry/timeout ownership, adapter-expectation guard,
  diagnostics `provider_details`. Only trusted config chooses it.
- `Route.EffectiveDest` = **actual egress protocol**: selects URL suffix dialect,
  native-vs-bridge classification, opt-in/legacy/framing tables, count_tokens route
  gate, parser/serializer path. Explicit route carries it; aliases inherit it;
  catalog/llama/dynamic fall back to provider default.
- Do NOT implement override as `clone Provider + set Dialect = route.dialect`: that
  silently re-derives credential shape (`x-api-key` vs `Bearer` vs `x-goog-api-key`),
  session/lossy/retry identity, and adapter guard from an untrusted route field.
  Source proof: Python already splits them (`route.dialect` for dispatch vs
  `provider.dialect` for adapter/opt-ins); the bug to fix is making the split
  explicit and consistent, not collapsing it.

## 4. Minimal typed design (single seam, no new IR)

```go
// config.go: Model gains one optional resolved field; zero value = inherit.
type Model struct {
    // ... existing ...
    Dialect string `json:",omitempty"` // effective dest; "" means provider default
}
func (m *Model) EffectiveDialect(p *Provider) string {
    if m.Dialect != "" { return m.Dialect }
    return p.Dialect
}
```

- Normalization (config admission only): accept omitted (store `""`), explicit equal
  (store `""` or equal spelling; prefer `""` to keep snapshots canonical), explicit
  different (validate `in {openai-chat, openai-responses, anthropic, gemini}`,
  non-empty string; else startup error naming `models[i].dialect`). Malformed
  (non-string) = startup error. `enabled=false` + override still admitted (reserved,
  never resolves). No second endpoint/key/header/session/timeout per route.
- Resolution: `LookupModel` / `Snapshot.Resolve` keep returning `(Model, Provider)`
  copies; add `EffectiveDialect(p)` call at use sites. `copyModel` must carry the
  field; concurrent-resolve/deepcopy tests cover it.
- Emission seam (one change, 16 paths): thread `dest := model.EffectiveDialect(p)`
  into `UpstreamURL(p.BaseURL, dest)`, `OutboundHeaders(..., dest, ...)` (new
  signature takes explicit `dest`; `AuthHeaders` keeps provider-owned choice — see
  section 5), `dispatchNativeOrTranslated(ingress, dest)`, legacy-header gate
  (`ingress != dest`), Gemini/count URL builders, and body/parser selection.
  No per-bridge `CopyProvider` forks, no double-encode, no new policy tables.

## 5. Credential / header shape: explicit, never silent adapt

`AuthHeaders(p)` stays provider-owned. A route override from a Bearer-default
provider to e.g. `anthropic` MUST NOT silently emit `x-api-key` with the same key
material, nor silently keep `Bearer` against an Anthropic-shaped upstream. Both
are credential-shape guesses. Freeze: startup admission requires the operator to
state the wire credential explicitly when `dest != p.Dialect` and the default
shapes differ. Recommended reversible form: require explicit per-provider
`auth_header` (or per-dialect credential table in a later slice) covering all 4
dests; fail closed at startup otherwise with a migration hint pointing at the
provider block. Narrower alternative (document + justify): allow override only
when `AuthHeaders(p)` is already correct for `dest` (explicit `auth_header` set);
otherwise reject. Either way: no silent adapt, one stored endpoint/key set.

## 6. count_tokens honors BOTH sources

Gate: `routeDest == anthropic && CountTokensEnabled(provider)`. Never infer
capability from the override: an override *to* anthropic on a non-count provider
still refuses pre-I/O (`count_tokens_unsupported`); an override *away* from
anthropic refuses even if the provider counts. Error shape stays ingress-native
400 with no upstream I/O and no generation slot, mirroring §2.

## 7. Endpoint alias freeze (fail-closed, one endpoint)

`litellm_kwargs.api_base` precedent stands: redundant-alias validated + discarded,
never a second runtime endpoint. Extend the same rule to overrides: if a full
Chat-alias base (e.g. `.../chat/completions`) is default-equivalent under
`GenerationEndpoint(base, providerDialect)` but NOT equivalent under
`GenerationEndpoint(base, routeDest)`, startup rejects with a hint to fix
`base_url` (bare origin/path) rather than guessing path normalization. If
`base_url` is a full endpoint for another dialect such that no exact-suffix rule
represents the requested dest, reject as unrepresentable — not as incapable.
Python-native-accept vs translated-SDK-fail divergences are classified honestly
as Go-strict-by-design in diagnostics notes; no capability guess.

## 8. Listing / diagnostics / cache / reservation (this slice)

- `/v1/models` + `provider_details`: unchanged (configured provider dialect stays
  honest). Full per-route dest catalog is a later slice; do not smuggle it here.
- Cache fingerprint: include route `Dialect` (already in Python digest inputs,
  §1); rotation of an override invalidates by digest; persistence fresh-maps use
  provider default for catalog/llama/dynamic.
- Aliases inherit the route dest; disabled reservations never resolve regardless
  of dest; dynamic `provider/model` uses provider default; catalog/llama use
  provider default.

## 9. Test plan (hermetic, fake upstream only; no runtime change here)

- Config: omitted/equal/different/alias-inherit/disabled/malformed/non-string/
  unknown-dialect; startup error strings name `models[i].dialect`.
- Matrix: 4 ingress x 4 routeDest, native + bridged, fake upstream asserting URL
  suffix, `AuthHeaders` explicit choice, dest opt-ins only, legacy headers iff
  `ingress != dest`, session single-identity, lossy strict-vs-carry, retry/
  backpressure identity stays provider-owned, query non-forwarding (`?key=` never),
  public-alias rewrite preserves bytes.
- count_tokens: 0-upstream refusals for (non-anthropic dest) and (anthropic dest +
  non-count provider); success path only when both gates pass.
- Snapshot: deepcopy/concurrent-resolve carry dest; disabled never resolves.
- Cache: override rotation changes digest only; fresh maps default catalog/llama.
- Leak: no header/session crossover across dests in shared-transport tests.
- Ownership: new fixtures owned by this slice; baseline 311 + runner 78 inventory
  untouched; no listing/enrichment/bearer-compat/YAML/tool-variant scope.

## 10. Recommendation (reversible, no M4/production claim)

Ship §4 + §5-strict + §6 + §7 as the next thin M4 slice; keep §8 honest-minimal.
If §5-strict proves too narrow, relax only by adding an explicit per-dest
credential statement — never by silent adaptation or provider cloning.
