# G9/G10 tool-boundary fixture matrix (offline, bounded)

Base: main `1f3360f`. Fixtures only; no runner changes, no execution,
no invented wire shapes. Native cases assert raw requests forward
unchanged to the fake upstream (`json_equal_request` or exact tool
paths, `exact_requests: 1`). Translated cases assert explicit pre-I/O
refusal (`status: 400`, `exact_requests: 0`) in **both** lossy and
strict configs unless noted. Strict = config omits `compatibility`
(default strict); lossy = `compatibility = "lossy"`.

Prior coverage (6 files, 3 pairs): Anthropic `bash_20250124` native +
translated lossy refusal; Gemini `googleSearch` native + translated
lossy refusal; Responses `web_search_preview` native + translated lossy
refusal.

## New fixtures (17 files)

| Family | Exact shape (evidence) | Native fixture (200, forwarded) | Translated refusal → Chat (400, 0 I/O) |
| --- | --- | --- | --- |
| Anthropic editor (G9) | `type: text_editor_20250728`, `name: str_replace_based_edit_tool`; no beta header required. Evidence: platform.claude.com computer-use doc quickstart + AWS Bedrock Anthropic tool table ("Latest text editor tool", `text_editor_20250728` / `str_replace_based_edit_tool`; earlier `text_editor_20250124` / `str_replace_editor`). Tracked: `model_router/tools.py:80` `text_editor_*` prefix; `docs/go-tool-expansion-contract.md:43`. | `m5_tool_boundary_anthropic_editor_native.json` | `..._editor_translated_refusal.json` (lossy) + `..._editor_translated_strict.json` (strict), both `client_text_contains: text_editor_20250728` |
| Anthropic computer (G9) | `type: computer_20250124`, `name: computer`, `display_width/height_px`, beta `computer-use-2025-01-24`. Evidence: platform.claude.com "Earlier tool versions" table (`computer_20250124`); AWS Bedrock computer-use table (same type + beta). Tracked: `computer_*` prefix (`tools.py:80`, contract §2). | `m5_tool_boundary_anthropic_computer_native.json` (beta header forwarded) | `..._computer_translated_refusal.json` (lossy) + `..._computer_translated_strict.json` (strict) |
| Anthropic unknown version (G9) | `type: text_editor_20990101` (future/unreviewed; refusal only, no execution or mapping). Evidence: G9 gate "unknown versions stay refused" (`docs/go-rewrite-completion-gates.md:131-139`); Python `decide_tool` typed-client prefix rule (`tools.py:80`). | n/a (native forwards opaquely; no native claim) | `..._unknown_translated_refusal.json` (lossy) + `..._unknown_translated_strict.json` (strict) |
| Responses file search (G10) | `type: file_search`, `vector_store_ids: ["vs_abc123"]`. Evidence: OpenAI file-search guide (`developers.openai.com/api/docs/guides/tools-file-search`), Responses `file_search` + `vector_store_ids` + `include: file_search_call.results`. Tracked: contract §2 hosted set; `tools.py:27` `_NATIVE_RESPONSES_HISTORY`. | `m5_tool_boundary_responses_filesearch_native.json` (`json_equal_request`) | `..._filesearch_translated_refusal.json` (lossy) + `..._filesearch_translated_strict.json` (strict), `error.code: invalid_generation_parameter` |
| Gemini URL context (G10) | `{"urlContext": {}}`. Evidence: Gemini URL-context docs (`aistudio.google.com/docs/url-context`, `ai.google.dev/gemini-api/docs/.../url-context`); Go allowed hosted keys `go/internal/protocol/gemini_decode_tools.go:200-202` (`urlContext`, `fileSearch`, `googleSearch`, …). | `m5_tool_boundary_gemini_urlcontext_native.json` (`json_equal_request`) | `..._urlcontext_translated_refusal.json` (lossy) + `..._urlcontext_translated_strict.json` (strict), `INVALID_ARGUMENT` + `urlContext` |
| Gemini file search (G10) | `{"fileSearch": {}}`. Evidence: same Go allowed-keys line + Gemini file-search docs (`aistudio.google.com/docs/file-search`). Minimal `{}` shape matches existing `googleSearch: {}` native pattern; no options/store IDs invented. | `m5_tool_boundary_gemini_filesearch_native.json` | `..._filesearch_translated_refusal.json` (lossy) + `..._filesearch_translated_strict.json` (strict), `INVALID_ARGUMENT` + `fileSearch` |

## Behavior pinned

- Native (same-protocol) requests are forwarded unchanged; no tool
  execution is added by the router (contract §3: harness-owned client
  tools, provider-hosted upstream services, router adds no hosted
  execution; `_skip_mcp_handler` stays set).
- Cross-protocol versioned/hosted tools have no reviewed mapping and
  refuse pre-I/O in both modes (Go: `decodeAnthropicToolForDest`,
  `decodeResponsesToolForDest`, `gemini_decode_tools.go:200-213`;
  Python: `decide_tool` unsupported + strict 400 / lossy drop).
- Unknown versions refuse like any unreviewed versioned type.
- No shell/editor/computer/hosted execution, no MCP gateway
  execution, no guessed endpoints or model switches.

## Validation (offline)

- `python3 -c json.load` over all 23 `m5_tool_boundary_*` cases: valid.
- `python3 go/conformance/run.py --backend go --list`: 23 boundary
  cases discovered (6 prior + 17 new).
- `python3 go/conformance/test_run.py`: 78 passed.
- No Go toolchain on this host; no live calls, keys, or env used.
  Backend execution (`run.py --case … --backend go`) left for a host
  with the Go toolchain; fixtures follow the exact prior refusal
  templates (`exact_requests: 0`, prior error shapes).
