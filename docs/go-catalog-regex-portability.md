# Catalog Pattern Portability: Go RE2 vs Python re

Status: design gate for catalog `[[rules]]` match expressions. This document
is the proof behind `go/internal/catalog/pattern.go`. It records the exact
offline probes (stdlib Python `re` 3.14 plus Go `regexp`), the divergences
they demonstrated, the admitted subset with per-construct reasoning, and the
known hard gaps. The rejection set shrinks only by extending this proof,
never by silent acceptance.

No Python runs anywhere in production or CI for this gate: the probes were
throwaway scripts in `/tmp`, and their exact inputs and results are baked
below and in `pattern_test.go` (Go side only). The package adds no
dependencies and invokes no Python runtime.

Contract reference: `docs/go-catalog-refresh-contract.md` §3 (portable
subset), §9 probe 1 (regex-parity probe), §10 D1–D3. Root review ending
stands: Go compilation alone does not prove parity.

## 1. API

```go
import "github.com/model-router/model-router-go/internal/catalog"

re, err := catalog.Compile(match)
```

- `Compile(pattern string) (*regexp.Regexp, error)`: lexical admission
  check for the portable subset, then `regexp.Compile`. The admission scan
  runs first so that Go-only syntax fails with a portable-reason error
  rather than an RE2 message.
- Matching is `re.MatchString(id)`: unanchored search, the exact equivalent
  of Python `pattern.search(id)` (contract §1: search, **not** full match).
  Anchor explicitly (`^…$`) for exactness.
- Every failure is a static package-level sentinel (`ErrEmptyPattern`,
  `ErrGroupConstruct`, `ErrBackreference`, `ErrShorthandClass`,
  `ErrWordBoundary`, `ErrPOSIXClass`, `ErrGoOnlyEscape`, `ErrEndAnchor`,
  `ErrInvalidEscape`, `ErrBraceQuantifier`, `ErrInvalidRepetition`,
  `ErrInvalidPattern`). None interpolates the rule text, so rejections are
  value-free in ordinary logs; the caller prefixes
  `catalog.rules[index].match` context. `TestCompileErrorValueFree` pins
  this with a canary string.
- `Compile` performs no ID normalization and enforces no model-ID shape:
  IDs pass through verbatim. Never mutate IDs to force parity (§6).

## 2. Method

Two throwaway probes, same input lists on both sides:

- Python: `python3` stdlib `re` only (`re.compile`, `.search`,
  `.group(0)`/spans, `str.strip`). Version `3.14.10`.
- Go: a `/tmp` module using only `regexp` + `strings`, run with the repo
  toolchain (`go run`).

Probe inputs were chosen from the root's candidate-divergence list plus
follow-ups where the first round surprised (notably `\z`, bare braces, and
the strip table). Anything below marked "identical" was observed equal on
the exact inputs shown, not assumed from documentation.

## 3. Demonstrated divergences (both compile, different meaning, or one side only)

Each row was executed. "PY" and "GO" are the observed results.

| # | Pattern | Input | PY | GO | Gate |
|---|---------|-------|----|----|------|
| 1 | `\d` | `٣` (U+0663) | match `٣` | no match | reject shorthand |
| 2 | `\w` | `é` | match `é` | no match | reject shorthand |
| 3 | `\s` | NBSP (U+00A0) | match | no match | reject shorthand |
| 4 | `a\b` | `aé` | no match | match `a` | reject `\b \B` |
| 5 | `a\B` | `aé` | match `a` | no match | reject `\b \B` |
| 6 | `(?i)i` | `İ` (U+0130) | match | no match | reject all `(?…)` flags |
| 7 | `a{,3}` | `aaa` | match `aaa` | no match (literal) | reject `{,` |
| 8 | `a{,3}` | `a{,3}` | match `a` | match `a{,3}` | reject `{,` |
| 9 | `[[:alpha:]]` | `a` | no match (+FutureWarning) | match `a` | reject `[[:` |
| 10 | `foo$` | `foo\n` | match `foo` | no match | allow `$` only under the strip precondition (§5) |
| 11 | `\Afoo\z`-family | — | `\z` behaves as end anchor on tested inputs | `\z` is end anchor | reject `\z \Z` anyway: `\Z` does not compile in Go, `\z` is undocumented in Python; version-dependent, no stable contract |

One-side-only compiles (also executed):

- Go-only (Python `re.error: bad escape`): `\p{L}`, `\Qabc\E`, `\x{41}`.
  Rejected lexically with portable reasons.
- Python-only (Go `invalid escape sequence`): `\u0041`. Rejected lexically.
- Python-only, Go-refused: `(?=a)` `(?!)` `(?<=a)` `(?<!a)` `(?>a)`
  `(?#comment)` `(?P=n)` `\1`-style refs. Rejected lexically.
- Refused by both (backstop `ErrInvalidPattern`, never echoed):
  `*`, `a**`, `a*??`, `+`, `?`, `{2}` leader, `(`, `)`, `[abc`, `\cA`,
  `[\A]`, `\E`, `a{3,2}`, huge `{10…0}` counts.

Corrections to the initial candidate list from the root brief: `(?P<n>…)`
named groups compile on both sides with the same match result (still
rejected — only `(?:…)` is admitted, rewrite is mechanical); `\x{…}` is
Go-only while `\u…` is Python-only (opposite directions, both rejected);
`[[:…:]]` compiles on both sides (not Go-only) with different meaning;
`(?i)` casefold divergence needed a better witness than ASCII (`İ`, row 6:
`ß`/`SS` and `s`/`S` agreed on both sides).

## 4. Admitted subset and why each member is safe

Admitted only with an executed probe behind it. "Identical" means equal
observed results on the listed inputs under both engines.

- Literals: ASCII letters/digits, space, `/ : -` and other inert
  characters; non-ASCII literals (`é`) and explicit ranges (`[é-ü]`
  matches `ê` on both). No engine treats these specially.
- Escaped ASCII punctuation and space (`\. \* \+ \? \/ \: \-` …):
  probed identical (`a\.b`/`\/`/`\:`/`[a\-z]` all match the literal).
- Control escapes `\t \n \r \f \v \a` and `\\`: probed identical
  (`\t`, `\a` match on both).
- `\xHH` (exactly two hex digits): probed identical (`\x41`→`A`).
- Character classes `[...]`, ranges, negation (`[^/]+/[^/]+` on `a/b`
  both match; on `ab` both miss), `]` as first-class literal, escaped
  class members. POSIX `[[:`, shorthand classes inside classes (`[\d]`),
  and `[\A]` are rejected (§3).
- Grouping `(…)` and `(?:…)`; alternation `|` (`foo|bar` on `bar` both
  match `bar`); `.` (both refuse `\n`: `.` on `\n` misses on both).
- Quantifiers `* + ?` and single lazy suffix `*? +? ?? {m,n}?`
  (probed: `a+?`→`a`, `a{2,3}?`→`aa` on `aaa`, both sides).
- Counted repeats `{m} {m,} {m,n}` only after a repeatable atom, with
  `m<=n` and canonical decimal bounds without leading zeros (`a{2}`, `a{2,}`, `a{0}b` probed identical). `{0}` matches
  empty on both sides and is admitted as written.

Root review additionally demonstrated that `a{01}`, `a{01,2}`, `a{1,02}`,
`a{00}`, and `a{000,}` match `a` under Python but not Go: RE2 accepts the
brace form as literal text. These forms now fail with ErrBraceQuantifier;
canonical single-zero bounds remain admitted. Regression tests were red before
the admission check and green after it.
- Anchors `^ $ \A`: probed identical (`^foo` misses `x\nfoo` on both;
  `\Afoo` matches `foo`, misses `xfoo`, on both). `$` is admitted only
  under the strip precondition (§5) because of row 10.

Deliberately rejected despite compiling identically today (conservative,
mechanical rewrites documented in §7): `(?P<n>…)` named groups, bare
literal `{`/`{2}`-leader forms that both sides read as literals or
refuse, and every `(?…)` form besides `(?:…)` including `(?s:…)`/`(?m:…)`
whose flags are plausibly but not provably identical — flags ship as a
class because `(?i)` is proven divergent and per-flag admission would
need per-flag proof.

## 5. Strip precondition (normative for the future mapping worker)

Catalog IDs are stripped before matching (Python `model_id.strip()`,
contract §1). `$`/`^` parity depends on replicating that strip exactly.
The strip audit (same 32-point table both sides) found one divergence:

- Python `str.strip()` removes U+001C–U+001F (file/group/record/unit
  separators); Go `strings.TrimSpace` does **not** (it uses
  `unicode.IsSpace`, which omits them). All other probed points agree,
  including `\t\n\v\f\r`, space, U+0085, U+00A0, U+1680, U+2000–U+200A,
  U+2028/2029, U+202F, U+205F, U+3000 (stripped by both) and U+0000,
  controls, U+007F, U+180E, U+FEFF (kept by both).

Requirement: the future Go mapping worker MUST NOT use `strings.TrimSpace`.
It must strip exactly Python's set (Unicode White_Space plus U+001C–U+001F),
e.g. `strings.Trim(id, "\t\n\x0b\x0c\r \x1c\x1d\x1e\x1f\u0085\u00a0\u1680"+
"\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"+
"\u2028\u2029\u202f\u205f\u3000")`. With identical stripping, a trailing
newline can never reach the matcher, which is what makes `$` portable
despite row 10. This helper does not strip; it only compiles patterns.

## 6. Known hard gaps (not admitted, no mapping claimed yet)

Independent review regressions (`0be6385`) cover additional bracket, escape,
quantifier, alternation, Unicode, anchor, and invalid-UTF8 cases. The offline
Python 3.14.10 / Go 1.24.6 probes found no additional drift in that bounded set;
this is not an exhaustive equivalence proof. The exact-ID-strip precondition
and conservative rejections remain required.

- Case-insensitive matching: `(?i)` can never be admitted wholesale
  (row 6). A future per-literal proof (e.g. ASCII-only character classes
  with explicit upper/lower alternatives) needs its own probe set; the
  general mapping is unwritten.
- Lookaround, backreferences, atomic groups, `\p{…}` Unicode properties:
  no RE2 counterpart or no Python counterpart; no mapping proposed.
  Operators must rewrite the rule, not wait for admission.
- `\z \Z`: no stable cross-language contract (§3 row 11). Use `$`.
- The scan is intentionally lexical, not a regex parser: it may reject a
  portable-equivalent pattern (e.g. a literal `{` needing `\{`, or a
  same-match `(?P<n>…)` needing `(?:…)`). False positives are documented
  and value-free; quiet drift is the failure mode being avoided, not
  over-strictness.

## 7. Rewrite examples for operators

| Rejected rule | Portable rewrite | Notes |
|---|---|---|
| `(?i)^openai/gpt-4$` | `^(?:openai/gpt-4\|OPENAI/GPT-4)$` | spell out cases; `(?i)` folds `İ`/`i` differently |
| `\d+` | `[0-9]+` | ASCII digits on both sides |
| `gpt-\w+` | `gpt-[0-9A-Za-z_]+` | explicit word-char set… but note: still ASCII-only; if the catalog needs non-ASCII words there is no portable shorthand — list the characters |
| `\s+` | `[ \t\n\r\f\v]+` | explicit blank set (add NBSP ` ` literally if the catalog needs it) |
| `a{,3}` | `a{0,3}` | identical bounded repeat on both sides |
| `[[:alpha:]]+` | `[A-Za-z]+` | explicit range |
| `(?P<org>[^/]+)/.*` | `(?:[^/]+)/.*` | captures are irrelevant to search |
| `foo\Z` / `foo\z` | `foo$` | IDs are stripped before matching (§5) |
| `a{b` | `a\{b` | explicit literal-brace escape |
| `\p{L}+` | explicit literal or range | no portable property syntax |

## 8. Limits of this gate

- The subset proof covers match/no-match and leftmost-match results on
  the recorded inputs, under `search`/`MatchString` semantics only. It
  says nothing about capture contents, split behavior, or engines other
  than Python `re` and Go `regexp`.
- Probe language versions matter: Python `3.14.10` for the record above.
  A newer Python changing undocumented behavior (e.g. `\z`) does not
  silently widen this gate — admission changes require new probes.
- This gate owns only pattern admission. Config validation, registry
  publication, and the discovery worker are later slices; this package
  must not grow config, router, server, or discovery code.
