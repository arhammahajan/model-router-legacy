// Discovery persistence: optional route-only disk cache (schema v2).
//
// Go owns schema v2; a Python v1 file loads as incompatible, never parsed.
// Endpoints, keys, headers, metadata and capabilities are never persisted
// and never read. The file carries route IDs and full alias names only;
// providers are re-resolved from trusted config at restore.
package discovery

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"unicode/utf16"

	"github.com/model-router/model-router-go/internal/config"
)

// --- secret corpus + sanitizer (mirrors Python ErrorSanitizer) ---

func cacheSecrets(cfg *config.Config) []string {
	var out []string
	add := func(s string) {
		if s != "" {
			out = append(out, s)
			if len(s) > 7 && strings.EqualFold(s[:7], "bearer ") {
				out = append(out, strings.TrimSpace(s[7:]))
			}
		}
	}
	for _, k := range cfg.Server.APIKeys {
		add(strings.TrimSpace(k))
	}
	for _, p := range cfg.Providers {
		add(p.APIKey)
		for _, v := range p.Headers {
			add(v)
		}
		for _, v := range p.TranslatedHeaders {
			add(v)
		}
		addURLSecrets(&out, p.BaseURL)
	}
	if cfg.Catalog != nil {
		for _, v := range cfg.Catalog.Headers {
			add(v)
		}
		addURLSecrets(&out, cfg.Catalog.URL)
	}
	if cfg.Llama != nil {
		for _, v := range cfg.Llama.Headers {
			add(v)
		}
		for _, s := range cfg.Llama.Servers {
			add(s.APIKey)
			for _, v := range s.Headers {
				add(v)
			}
			addURLSecrets(&out, s.URL)
		}
	}
	return out
}

func addURLSecrets(out *[]string, raw string) {
	u, err := url.Parse(raw)
	if err != nil {
		return
	}
	if u.User != nil {
		// net/url has already percent-decoded userinfo. Decoding again
		// changes literal percent escapes and can miss the real secret.
		if name := u.User.Username(); name != "" {
			*out = append(*out, name)
		}
		if pw, ok := u.User.Password(); ok && pw != "" {
			*out = append(*out, pw)
		}
	}
	q := u.Query()
	for _, vals := range q {
		for _, v := range vals {
			if v != "" {
				*out = append(*out, v)
			}
		}
	}
}

type cacheSanitizer struct {
	secrets []string
}

func newCacheSanitizer(cfg *config.Config) *cacheSanitizer {
	raw := cacheSecrets(cfg)
	expanded := make([]string, 0, len(raw)*5)
	for _, s := range raw {
		if s == "" {
			continue
		}
		expanded = append(expanded, s)
		expanded = append(expanded, url.PathEscape(s))
		expanded = append(expanded, url.QueryEscape(s))
		// Python quote(s, safe="") uses %20, while QueryEscape uses +.
		expanded = append(expanded, strings.ReplaceAll(url.QueryEscape(s), "+", "%20"))
		if inner, ok := jsonInner(s); ok {
			expanded = append(expanded, inner)
		}
		if inner, ok := jsonInnerASCII(s); ok && inner != s {
			expanded = append(expanded, inner)
		}
	}
	sort.Slice(expanded, func(i, j int) bool { return len(expanded[i]) > len(expanded[j]) })
	return &cacheSanitizer{secrets: expanded}
}

func jsonInner(s string) (string, bool) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	err := enc.Encode(s)
	raw := bytes.TrimSuffix(buf.Bytes(), []byte{'\n'})
	if err != nil || len(raw) < 2 {
		return "", false
	}
	return string(raw[1 : len(raw)-1]), true
}

func jsonInnerASCII(s string) (string, bool) {
	inner, ok := jsonInner(s)
	if !ok {
		return "", false
	}
	var b strings.Builder
	for _, r := range inner {
		if r > 0xffff {
			hi, lo := utf16.EncodeRune(r)
			fmt.Fprintf(&b, "\\u%04x\\u%04x", hi, lo)
		} else if r > 127 {
			fmt.Fprintf(&b, "\\u%04x", r)
		} else {
			b.WriteRune(r)
		}
	}
	return b.String(), true
}

// These admission patterns mirror the generic credential classes in
// Python ErrorSanitizer. Matches are rejected, never rewritten into IDs.
var cacheCredentialPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)bearer\s+[^\s"',;<>\[\]{}]+`),
	regexp.MustCompile(`(?i)(?:[\p{L}\p{N}_-]*(?:key|token|secret|password|credential)|authorization|cookie)["']?\s*[:=]\s*["']?[^\s"',;&<>\[\]{}]+`),
	regexp.MustCompile(`(?:sk-[\p{L}\p{N}_.-]+|AIza[\p{L}\p{N}_-]{20,}|gsk_[\p{L}\p{N}_]{20,})`),
}

func (c *cacheSanitizer) sanitizeOne(s string) string {
	for _, secret := range c.secrets {
		if secret != "" {
			s = strings.ReplaceAll(s, secret, "<redacted>")
		}
	}
	return s
}

// safeID applies full admission: basic checks plus secret-corpus sanitizer.
func (c *cacheSanitizer) safeID(s string) bool {
	if !basicSafeID(s) {
		return false
	}
	for _, pattern := range cacheCredentialPatterns {
		if pattern.MatchString(s) {
			return false
		}
	}
	return c.sanitizeOne(s) == s
}

// --- deterministic identity (digest only, no byte-compat claim) ---

func cacheIdentity(cfg *config.Config) string {
	type providerView struct {
		Dialect           string            `json:"dialect"`
		BaseURL           string            `json:"base_url"`
		APIKey            string            `json:"api_key"`
		Headers           map[string]string `json:"headers"`
		Timeout           float64           `json:"timeout"`
		Lossy             bool              `json:"lossy"`
		AuthHeader        string            `json:"auth_header"`
		LitellmProvider   string            `json:"litellm_provider"`
		TranslatedHeaders map[string]string `json:"translated_headers,omitempty"`
		SessionHeader     string            `json:"session_header,omitempty"`
		SessionSources    []string          `json:"session_sources,omitempty"`
		SessionCacheKey   bool              `json:"session_cache_key,omitempty"`
		SessionMissing    string            `json:"session_missing,omitempty"`
	}
	type modelView struct {
		Provider string   `json:"provider"`
		Upstream string   `json:"upstream"`
		Aliases  []string `json:"aliases,omitempty"`
		Disabled bool     `json:"disabled,omitempty"`
	}
	providers := map[string]providerView{}
	names := make([]string, 0, len(cfg.Providers))
	for n := range cfg.Providers {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		p := cfg.Providers[n]
		providers[n] = providerView{
			Dialect: p.Dialect, BaseURL: p.BaseURL, APIKey: p.APIKey,
			Headers: copyStrMap(p.Headers), Timeout: p.Timeout, Lossy: p.Lossy,
			AuthHeader: p.AuthHeader, LitellmProvider: p.LitellmProvider,
			TranslatedHeaders: copyStrMap(p.TranslatedHeaders),
			SessionHeader:     p.SessionHeader, SessionSources: append([]string(nil), p.SessionSourceHeaders...),
			SessionCacheKey: p.SessionPromptCacheKey, SessionMissing: p.SessionMissing,
		}
	}
	models := map[string]modelView{}
	for _, m := range cfg.Models {
		models[m.Name] = modelView{Provider: m.Provider, Upstream: m.Upstream, Aliases: append([]string(nil), m.Aliases...), Disabled: m.Disabled}
	}
	type catalogView struct {
		URL            string            `json:"url"`
		Headers        map[string]string `json:"headers"`
		ModelProviders map[string]string `json:"model_providers"`
		Rules          []string          `json:"rules"`
	}
	var cat *catalogView
	if cfg.Catalog != nil {
		rules := make([]string, 0, len(cfg.Catalog.Rules))
		for _, r := range cfg.Catalog.Rules {
			rules = append(rules, r.Match+"\x00"+r.Provider)
		}
		sort.Strings(rules)
		cat = &catalogView{URL: cfg.Catalog.URL, Headers: copyStrMap(cfg.Catalog.Headers), ModelProviders: copyStrMap(cfg.Catalog.ModelProviders), Rules: rules}
	}
	type llamaServerView struct {
		URL     string            `json:"url"`
		Name    string            `json:"name"`
		APIKey  string            `json:"api_key"`
		Headers map[string]string `json:"headers"`
	}
	type llamaView struct {
		Servers []llamaServerView `json:"servers"`
		Headers map[string]string `json:"headers"`
		Prefix  string            `json:"prefix"`
		Expose  bool              `json:"expose_aliases"`
		Compat  string            `json:"compatibility"`
	}
	var llama *llamaView
	if cfg.Llama != nil {
		lv := &llamaView{Headers: copyStrMap(cfg.Llama.Headers), Prefix: cfg.Llama.Prefix, Expose: cfg.Llama.ExposeAliases, Compat: cfg.Llama.Compatibility}
		for _, s := range cfg.Llama.Servers {
			lv.Servers = append(lv.Servers, llamaServerView{URL: s.URL, Name: s.Name, APIKey: s.APIKey, Headers: copyStrMap(s.Headers)})
		}
		llama = lv
	}
	doc := map[string]any{"providers": providers, "models": models, "catalog": cat, "llama": llama}
	raw, _ := json.Marshal(doc)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func copyStrMap(m map[string]string) map[string]string {
	if m == nil {
		return map[string]string{}
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
