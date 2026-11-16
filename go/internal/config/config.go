// Package config loads and validates the router TOML configuration.
//
// Supported subset (milestones 1-2): [server], [retry], [providers.*],
// [[models]]. Any other table, or any unknown key inside a supported table,
// is a startup error with a migration hint — settings are never silently
// ignored. See SUPPORTED.md (go/README.md) for the documented subset.
package config

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Dialects spoken by upstreams and ingress endpoints.
const (
	DialectOpenAIChat      = "openai-chat"
	DialectOpenAIResponses = "openai-responses"
	DialectAnthropic       = "anthropic"
	DialectGemini          = "gemini"
)

// UnauthenticatedUpstreamKey is sent when a provider config has no key,
// mirroring the Python router's "model-router-no-auth" placeholder.
const UnauthenticatedUpstreamKey = "model-router-no-auth"

// Defaults mirror config.example.toml / Python defaults.
const (
	DefaultHost              = "127.0.0.1"
	DefaultPort              = 4000
	DefaultMaxBodyBytes      = 64 * 1024 * 1024
	DefaultMaxConnections    = 32
	DefaultMaxGenerations    = 8
	DefaultHeaderReadTimeout = 10.0
	DefaultBodyReadTimeout   = 30.0
	DefaultWriteTimeout      = 30.0
	DefaultProviderTimeout   = 600.0
	DefaultMaxAttempts       = 1
	DefaultBackoffBase       = 0.5
	DefaultBackoffMax        = 8.0
	DefaultDeadline          = 600.0
)

// Server holds the [server] table.
type Server struct {
	Host                string
	Port                int
	AuthMode            string // "none" | "required"
	APIKeys             []string
	AllowDynamicRoutes  bool
	MaxBodyBytes        int64
	MaxConnections      int
	MaxGenerations      int
	HeaderReadTimeout   float64
	BodyReadTimeout     float64
	WriteTimeout        float64
	BearerSessionCompat bool
}

// Retry holds the [retry] table.
type Retry struct {
	MaxAttempts   int
	Statuses      []int
	ConnectErrors bool
	BackoffBase   float64
	BackoffMax    float64
	Deadline      float64
}

// Provider holds one [providers.<name>] table.
type Provider struct {
	Name          string
	Dialect       string
	BaseURL       string
	APIKey        string // resolved, stripped; "" means unauthenticated
	Headers       map[string]string
	Timeout       float64
	Lossy         bool // compatibility = "lossy" (or legacy drop_params = true)
	AuthHeader    string
	CountTokens   *bool
	SessionHeader string
	// Session affinity beyond header passthrough is not implemented in
	// milestones 1-2; the fields are accepted so configs load, but any
	// non-empty session wiring is rejected at validation with guidance.
	SessionSourceHeaders  []string
	SessionPromptCacheKey bool
	SessionMissing        string
	CompatibilityRaw      string
}

// Model holds one [[models]] entry.
type Model struct {
	Name     string
	Provider string
	Upstream string // upstream model id ("model" key in TOML)
	Aliases  []string
}

// Config is the validated router configuration.
type Config struct {
	Server    Server
	Retry     Retry
	Providers map[string]*Provider
	Models    []Model
	// modelIndex resolves public name or alias -> model entry.
	modelIndex map[string]*Model
}

// LookupModel resolves a public model name or alias to its route.
func (c *Config) LookupModel(name string) (*Model, *Provider, bool) {
	m, ok := c.modelIndex[name]
	if !ok {
		return nil, nil, false
	}
	p, ok := c.Providers[m.Provider]
	if !ok {
		return nil, nil, false
	}
	return m, p, true
}

// EffectiveKey returns the stripped key or the unauthenticated placeholder.
func (p *Provider) EffectiveKey() string {
	if strings.TrimSpace(p.APIKey) == "" {
		return UnauthenticatedUpstreamKey
	}
	return strings.TrimSpace(p.APIKey)
}

// IsLossy reports whether the provider opts into diagnosed approximation.
func (p *Provider) IsLossy() bool { return p.Lossy }

// tomlValue is a parsed TOML value in the supported subset.
type tomlValue struct {
	kind string // "string","int","float","bool","array","table"
	str  string
	num  float64
	b    bool
	arr  []tomlValue
	tab  map[string]tomlValue
}

// table accumulates keys for one TOML table path.
type table struct {
	keys map[string]tomlValue
}

// parsed is the raw parse result: tables in encounter order.
type parsed struct {
	order  []string
	tables map[string]*table
	models []map[string]tomlValue // [[models]] entries in order
}

// Load reads, parses and validates path. Env ${VAR} expansion applies to the
// raw file text before parsing; missing/empty variables are errors.
func Load(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	expanded, err := expandEnv(string(raw))
	if err != nil {
		return nil, err
	}
	p, err := parseTOML(expanded)
	if err != nil {
		return nil, err
	}
	return buildConfig(p)
}

func expandEnv(s string) (string, error) {
	var out strings.Builder
	for _, line := range strings.Split(s, "\n") {
		// Expand only code: a ${...} inside a # comment is documentation.
		code, comment := splitCommentLine(line)
		expanded, err := expandLine(code)
		if err != nil {
			return "", err
		}
		out.WriteString(expanded + comment + "\n")
	}
	return out.String(), nil
}

// splitCommentLine separates trailing # comments, respecting quotes.
func splitCommentLine(line string) (code, comment string) {
	inStr := byte(0)
	for i := 0; i < len(line); i++ {
		c := line[i]
		if inStr != 0 {
			if c == '\\' && inStr == '"' {
				i++
				continue
			}
			if c == inStr {
				inStr = 0
			}
			continue
		}
		if c == '"' || c == '\'' {
			inStr = c
			continue
		}
		if c == '#' {
			return line[:i], line[i:]
		}
	}
	return line, ""
}

func expandLine(s string) (string, error) {
	var out strings.Builder
	for i := 0; i < len(s); {
		if s[i] == '$' && i+1 < len(s) && s[i+1] == '{' {
			end := strings.IndexByte(s[i+2:], '}')
			if end < 0 {
				return "", fmt.Errorf("config: unterminated ${...} expansion")
			}
			name := s[i+2 : i+2+end]
			val, ok := os.LookupEnv(name)
			if !ok || strings.TrimSpace(val) == "" {
				return "", fmt.Errorf("config: environment variable %s is missing or empty", name)
			}
			out.WriteString(val)
			i += 2 + end + 1
			continue
		}
		out.WriteByte(s[i])
		i++
	}
	return out.String(), nil
}

func parseTOML(s string) (*parsed, error) {
	p := &parsed{tables: map[string]*table{}}
	cur := ""
	isModels := false
	var curModel map[string]tomlValue
	flushModel := func() {
		if isModels && curModel != nil {
			p.models = append(p.models, curModel)
			curModel = nil
		}
	}
	for ln, line := range strings.Split(s, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if strings.HasPrefix(line, "[[") {
			if !strings.HasSuffix(line, "]]") {
				return nil, fmt.Errorf("config line %d: bad table header", ln+1)
			}
			name := strings.TrimSpace(line[2 : len(line)-2])
			if name != "models" {
				return nil, fmt.Errorf("config line %d: unsupported array table [[%s]] "+
					"(only [[models]] is supported in this build)", ln+1, name)
			}
			flushModel()
			isModels = true
			cur = ""
			curModel = map[string]tomlValue{}
			continue
		}
		if strings.HasPrefix(line, "[") {
			if !strings.HasSuffix(line, "]") {
				return nil, fmt.Errorf("config line %d: bad table header", ln+1)
			}
			flushModel()
			isModels = false
			cur = strings.TrimSpace(line[1 : len(line)-1])
			top := strings.SplitN(cur, ".", 2)[0]
			switch top {
			case "server", "retry", "providers":
			default:
				return nil, fmt.Errorf("config line %d: unsupported table [%s] "+
					"(supported: [server], [retry], [providers.<name>], [[models]]; "+
					"discovery/catalog/search are not implemented in this build)", ln+1, cur)
			}
			if _, ok := p.tables[cur]; !ok {
				p.order = append(p.order, cur)
				p.tables[cur] = &table{keys: map[string]tomlValue{}}
			}
			continue
		}
		key, val, err := parseKV(line)
		if err != nil {
			return nil, fmt.Errorf("config line %d: %w", ln+1, err)
		}
		if isModels {
			if curModel == nil {
				return nil, fmt.Errorf("config line %d: key outside any table", ln+1)
			}
			curModel[key] = val
			continue
		}
		if cur == "" {
			return nil, fmt.Errorf("config line %d: key outside any table", ln+1)
		}
		p.tables[cur].keys[key] = val
	}
	flushModel()
	return p, nil
}

func parseKV(line string) (string, tomlValue, error) {
	idx := strings.IndexByte(line, '=')
	if idx < 0 {
		return "", tomlValue{}, fmt.Errorf("expected key = value, got %q", line)
	}
	key := strings.TrimSpace(line[:idx])
	rest := strings.TrimSpace(line[idx+1:])
	// strip trailing comment outside strings
	rest = stripComment(rest)
	v, err := parseValue(rest)
	if err != nil {
		return "", tomlValue{}, err
	}
	if key == "" {
		return "", tomlValue{}, fmt.Errorf("empty key in %q", line)
	}
	return key, v, nil
}

func stripComment(s string) string {
	inStr := byte(0)
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr != 0 {
			if c == '\\' && inStr == '"' {
				i++
				continue
			}
			if c == inStr {
				inStr = 0
			}
			continue
		}
		if c == '"' || c == '\'' {
			inStr = c
			continue
		}
		if c == '#' {
			return strings.TrimSpace(s[:i])
		}
	}
	return s
}

func parseValue(s string) (tomlValue, error) {
	if s == "" {
		return tomlValue{}, fmt.Errorf("empty value")
	}
	switch {
	case strings.HasPrefix(s, "\""):
		str, err := parseBasicString(s)
		return tomlValue{kind: "string", str: str}, err
	case strings.HasPrefix(s, "'"):
		if len(s) < 2 || !strings.HasSuffix(s, "'") {
			return tomlValue{}, fmt.Errorf("unterminated literal string %q", s)
		}
		return tomlValue{kind: "string", str: s[1 : len(s)-1]}, nil
	case strings.HasPrefix(s, "["):
		return parseArray(s)
	case strings.HasPrefix(s, "{"):
		return parseInlineTable(s)
	case s == "true":
		return tomlValue{kind: "bool", b: true}, nil
	case s == "false":
		return tomlValue{kind: "bool", b: false}, nil
	default:
		n, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return tomlValue{}, fmt.Errorf("unsupported value %q", s)
		}
		if strings.ContainsAny(s, ".eE") {
			return tomlValue{kind: "float", num: n}, nil
		}
		return tomlValue{kind: "int", num: n}, nil
	}
}

func parseBasicString(s string) (string, error) {
	var out strings.Builder
	i := 1
	for ; i < len(s); i++ {
		c := s[i]
		if c == '\\' {
			i++
			if i >= len(s) {
				return "", fmt.Errorf("bad escape in %q", s)
			}
			switch s[i] {
			case 'n':
				out.WriteByte('\n')
			case 't':
				out.WriteByte('\t')
			case 'r':
				out.WriteByte('\r')
			case '"':
				out.WriteByte('"')
			case '\\':
				out.WriteByte('\\')
			case 'u', 'U':
				n := 4
				if s[i] == 'U' {
					n = 8
				}
				if i+n >= len(s) {
					return "", fmt.Errorf("bad unicode escape in %q", s)
				}
				cp, err := strconv.ParseUint(s[i+1:i+1+n], 16, 32)
				if err != nil {
					return "", fmt.Errorf("bad unicode escape in %q", s)
				}
				out.WriteRune(rune(cp))
				i += n
			default:
				return "", fmt.Errorf("unsupported escape in %q", s)
			}
			continue
		}
		if c == '"' {
			rest := strings.TrimSpace(s[i+1:])
			if rest != "" {
				return "", fmt.Errorf("trailing data after string in %q", s)
			}
			return out.String(), nil
		}
		out.WriteByte(c)
	}
	return "", fmt.Errorf("unterminated string %q", s)
}

func splitTop(s string, open, close byte, sep byte) ([]string, error) {
	var parts []string
	depth := 0
	inStr := byte(0)
	start := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if inStr != 0 {
			if c == '\\' && inStr == '"' {
				i++
				continue
			}
			if c == inStr {
				inStr = 0
			}
			continue
		}
		switch {
		case c == '"' || c == '\'':
			inStr = c
		case c == open || c == '[' && open != '{':
			// arrays and tables may nest inside each other
			depth++
		case c == close || (open == '[' && c == ']'):
			depth--
			if depth < 0 {
				return nil, fmt.Errorf("unbalanced brackets in %q", s)
			}
		case c == sep && depth == 0:
			parts = append(parts, s[start:i])
			start = i + 1
		}
	}
	parts = append(parts, s[start:])
	return parts, nil
}

func parseArray(s string) (tomlValue, error) {
	if !strings.HasSuffix(strings.TrimSpace(s), "]") {
		return tomlValue{}, fmt.Errorf("unterminated array %q", s)
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	if inner == "" {
		return tomlValue{kind: "array", arr: nil}, nil
	}
	parts, err := splitTop(inner, '[', ']', ',')
	if err != nil {
		return tomlValue{}, err
	}
	var arr []tomlValue
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		v, err := parseValue(part)
		if err != nil {
			return tomlValue{}, err
		}
		arr = append(arr, v)
	}
	return tomlValue{kind: "array", arr: arr}, nil
}

func parseInlineTable(s string) (tomlValue, error) {
	if !strings.HasSuffix(strings.TrimSpace(s), "}") {
		return tomlValue{}, fmt.Errorf("unterminated inline table %q", s)
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	tab := map[string]tomlValue{}
	if strings.TrimSpace(inner) == "" {
		return tomlValue{kind: "table", tab: tab}, nil
	}
	parts, err := splitTop(inner, '{', '}', ',')
	if err != nil {
		return tomlValue{}, err
	}
	for _, part := range parts {
		k, v, err := parseKV(part)
		if err != nil {
			return tomlValue{}, err
		}
		k = strings.Trim(k, "\"'")
		tab[k] = v
	}
	return tomlValue{kind: "table", tab: tab}, nil
}

// --- validation ---

func buildConfig(p *parsed) (*Config, error) {
	cfg := &Config{Providers: map[string]*Provider{}}
	// server
	srv := Server{
		Host: DefaultHost, Port: DefaultPort, AuthMode: "required",
		AllowDynamicRoutes: true, MaxBodyBytes: DefaultMaxBodyBytes,
		MaxConnections: DefaultMaxConnections, MaxGenerations: DefaultMaxGenerations,
		HeaderReadTimeout: DefaultHeaderReadTimeout, BodyReadTimeout: DefaultBodyReadTimeout,
		WriteTimeout: DefaultWriteTimeout,
	}
	if t, ok := p.tables["server"]; ok {
		if err := fillServer(&srv, t); err != nil {
			return nil, err
		}
	}
	cfg.Server = srv
	// retry
	r := Retry{MaxAttempts: DefaultMaxAttempts, Statuses: []int{429, 503},
		ConnectErrors: true, BackoffBase: DefaultBackoffBase,
		BackoffMax: DefaultBackoffMax, Deadline: DefaultDeadline}
	if t, ok := p.tables["retry"]; ok {
		if err := fillRetry(&r, t); err != nil {
			return nil, err
		}
	}
	cfg.Retry = r
	// providers
	names := []string{}
	for name := range p.tables {
		if strings.HasPrefix(name, "providers.") {
			names = append(names, strings.TrimPrefix(name, "providers."))
		}
	}
	sort.Strings(names)
	for _, name := range names {
		if strings.Contains(name, ".") {
			return nil, fmt.Errorf("providers.%s: nested provider tables are not supported", name)
		}
		prov, err := fillProvider(name, p.tables["providers."+name])
		if err != nil {
			return nil, err
		}
		cfg.Providers[name] = prov
	}
	// models
	for i, m := range p.models {
		model, err := fillModel(i, m)
		if err != nil {
			return nil, err
		}
		if _, ok := cfg.Providers[model.Provider]; !ok {
			return nil, fmt.Errorf("[[models]] entry %d (%q): unknown provider %q",
				i, model.Name, model.Provider)
		}
		cfg.Models = append(cfg.Models, *model)
	}
	cfg.modelIndex = map[string]*Model{}
	for i := range cfg.Models {
		m := &cfg.Models[i]
		if _, dup := cfg.modelIndex[m.Name]; dup {
			return nil, fmt.Errorf("duplicate model name or alias %q", m.Name)
		}
		cfg.modelIndex[m.Name] = m
		for _, a := range m.Aliases {
			if _, dup := cfg.modelIndex[a]; dup {
				return nil, fmt.Errorf("duplicate model name or alias %q", a)
			}
			cfg.modelIndex[a] = m
		}
	}
	if err := validateServer(&cfg.Server); err != nil {
		return nil, err
	}
	if err := validateRetry(&cfg.Retry); err != nil {
		return nil, err
	}
	return cfg, nil
}

func cstr(v tomlValue) (string, bool) {
	if v.kind == "string" {
		return v.str, true
	}
	return "", false
}
func cnum(v tomlValue) (float64, bool) {
	if v.kind == "int" || v.kind == "float" {
		return v.num, true
	}
	return 0, false
}
func cbool(v tomlValue) (bool, bool) {
	if v.kind == "bool" {
		return v.b, true
	}
	return false, false
}

var serverKeys = map[string]bool{
	"host": true, "port": true, "auth_mode": true, "api_keys": true,
	"max_body_bytes": true, "max_connections": true, "max_generations": true,
	"header_read_timeout": true, "body_read_timeout": true, "write_timeout": true,
	"allow_dynamic_routes": true, "bearer_session_compat": true,
}

func fillServer(srv *Server, t *table) error {
	for k := range t.keys {
		if !serverKeys[k] {
			return fmt.Errorf("server.%s: unsupported setting in this build", k)
		}
	}
	if v, ok := t.keys["host"]; ok {
		s, ok := cstr(v)
		if !ok {
			return fmt.Errorf("server.host must be a string")
		}
		srv.Host = s
	}
	if v, ok := t.keys["port"]; ok {
		n, ok := cnum(v)
		if !ok || n != float64(int(n)) {
			return fmt.Errorf("server.port must be an integer")
		}
		srv.Port = int(n)
	}
	if v, ok := t.keys["auth_mode"]; ok {
		s, ok := cstr(v)
		if !ok || (s != "none" && s != "required") {
			return fmt.Errorf("server.auth_mode must be \"none\" or \"required\"")
		}
		srv.AuthMode = s
	}
	if v, ok := t.keys["api_keys"]; ok {
		if v.kind != "array" {
			return fmt.Errorf("server.api_keys must be an array of strings")
		}
		for _, e := range v.arr {
			s, ok := cstr(e)
			if !ok {
				return fmt.Errorf("server.api_keys must be an array of strings")
			}
			srv.APIKeys = append(srv.APIKeys, strings.TrimSpace(s))
		}
	}
	// MODEL_ROUTER_API_KEY(S) env fallback mirrors Python behavior.
	if env := strings.TrimSpace(os.Getenv("MODEL_ROUTER_API_KEY")); env != "" {
		srv.APIKeys = append(srv.APIKeys, env)
	}
	if env := strings.TrimSpace(os.Getenv("MODEL_ROUTER_API_KEYS")); env != "" {
		for _, part := range strings.Split(env, ",") {
			if strings.TrimSpace(part) != "" {
				srv.APIKeys = append(srv.APIKeys, strings.TrimSpace(part))
			}
		}
	}
	setInt := func(key string, dst *int64) error {
		if v, ok := t.keys[key]; ok {
			n, ok := cnum(v)
			if !ok || n != float64(int64(n)) {
				return fmt.Errorf("server.%s must be an integer", key)
			}
			*dst = int64(n)
		}
		return nil
	}
	var body, conns, gens int64
	if err := setInt("max_body_bytes", &body); err != nil {
		return err
	}
	if body != 0 {
		srv.MaxBodyBytes = body
	}
	if err := setInt("max_connections", &conns); err != nil {
		return err
	}
	if conns != 0 {
		srv.MaxConnections = int(conns)
	}
	if err := setInt("max_generations", &gens); err != nil {
		return err
	}
	if gens != 0 {
		srv.MaxGenerations = int(gens)
	}
	setFloat := func(key string, dst *float64) error {
		if v, ok := t.keys[key]; ok {
			n, ok := cnum(v)
			if !ok {
				return fmt.Errorf("server.%s must be a number", key)
			}
			*dst = n
		}
		return nil
	}
	for _, f := range []struct {
		k string
		d *float64
	}{{"header_read_timeout", &srv.HeaderReadTimeout}, {"body_read_timeout", &srv.BodyReadTimeout}, {"write_timeout", &srv.WriteTimeout}} {
		if err := setFloat(f.k, f.d); err != nil {
			return err
		}
	}
	if v, ok := t.keys["allow_dynamic_routes"]; ok {
		b, ok := cbool(v)
		if !ok {
			return fmt.Errorf("server.allow_dynamic_routes must be boolean")
		}
		srv.AllowDynamicRoutes = b
	}
	if v, ok := t.keys["bearer_session_compat"]; ok {
		b, ok := cbool(v)
		if !ok {
			return fmt.Errorf("server.bearer_session_compat must be boolean")
		}
		srv.BearerSessionCompat = b
	}
	return nil
}

func validateServer(s *Server) error {
	if s.AuthMode == "none" && len(s.APIKeys) > 0 {
		return fmt.Errorf("server.auth_mode='none' conflicts with server.api_keys")
	}
	if s.AuthMode == "required" && len(s.APIKeys) == 0 {
		// Mirror Python: required mode resolves keys from env at load; an
		// explicit empty list is a startup error.
		return fmt.Errorf("server.auth_mode='required' needs server.api_keys or MODEL_ROUTER_API_KEY(S)")
	}
	if s.BearerSessionCompat && len(s.APIKeys) > 0 {
		return fmt.Errorf("server.bearer_session_compat requires unauthenticated client access")
	}
	if s.MaxConnections <= 0 || s.MaxGenerations <= 0 {
		return fmt.Errorf("server.max_connections and server.max_generations must be positive")
	}
	if s.MaxGenerations > s.MaxConnections {
		return fmt.Errorf("server.max_generations must not exceed max_connections")
	}
	if s.MaxBodyBytes <= 0 {
		return fmt.Errorf("server.max_body_bytes must be positive")
	}
	for _, f := range []struct {
		n string
		v float64
	}{{"header_read_timeout", s.HeaderReadTimeout}, {"body_read_timeout", s.BodyReadTimeout}, {"write_timeout", s.WriteTimeout}} {
		if f.v <= 0 {
			return fmt.Errorf("server.%s must be positive", f.n)
		}
	}
	return nil
}

var retryKeys = map[string]bool{
	"max_attempts": true, "statuses": true, "connect_errors": true,
	"backoff_base": true, "backoff_max": true, "deadline": true,
}

func fillRetry(r *Retry, t *table) error {
	for k := range t.keys {
		if !retryKeys[k] {
			return fmt.Errorf("retry.%s: unsupported setting in this build", k)
		}
	}
	if v, ok := t.keys["max_attempts"]; ok {
		n, ok := cnum(v)
		if !ok || n != float64(int(n)) {
			return fmt.Errorf("retry.max_attempts must be an integer between 1 and 20")
		}
		r.MaxAttempts = int(n)
	}
	if v, ok := t.keys["statuses"]; ok {
		if v.kind != "array" {
			return fmt.Errorf("retry.statuses must be an array of status codes")
		}
		r.Statuses = nil
		for _, e := range v.arr {
			n, ok := cnum(e)
			if !ok || n != float64(int(n)) {
				return fmt.Errorf("retry.statuses must be an array of status codes")
			}
			r.Statuses = append(r.Statuses, int(n))
		}
	}
	if v, ok := t.keys["connect_errors"]; ok {
		b, ok := cbool(v)
		if !ok {
			return fmt.Errorf("retry.connect_errors must be boolean")
		}
		r.ConnectErrors = b
	}
	if v, ok := t.keys["backoff_base"]; ok {
		n, ok := cnum(v)
		if !ok {
			return fmt.Errorf("retry.backoff_base must be a number")
		}
		r.BackoffBase = n
	}
	if v, ok := t.keys["backoff_max"]; ok {
		n, ok := cnum(v)
		if !ok {
			return fmt.Errorf("retry.backoff_max must be a number")
		}
		r.BackoffMax = n
	}
	if v, ok := t.keys["deadline"]; ok {
		n, ok := cnum(v)
		if !ok {
			return fmt.Errorf("retry.deadline must be a number")
		}
		r.Deadline = n
	}
	return nil
}

func validateRetry(r *Retry) error {
	if r.MaxAttempts < 1 || r.MaxAttempts > 20 {
		return fmt.Errorf("retry.max_attempts must be an integer between 1 and 20")
	}
	for _, s := range r.Statuses {
		if s != 429 && (s < 500 || s > 599) {
			return fmt.Errorf("retry.statuses: only 429 and 5xx are configurable (got %d)", s)
		}
	}
	for _, f := range []struct {
		n string
		v float64
	}{{"backoff_base", r.BackoffBase}, {"backoff_max", r.BackoffMax}, {"deadline", r.Deadline}} {
		if f.v <= 0 {
			return fmt.Errorf("retry.%s must be positive", f.n)
		}
	}
	return nil
}

var providerKeys = map[string]bool{
	"dialect": true, "base_url": true, "api_key": true, "api_key_env": true,
	"api_key_file": true, "headers": true, "timeout": true, "compatibility": true,
	"drop_params": true, "auth_header": true, "count_tokens": true,
	"session_header": true, "session_source_headers": true,
	"session_prompt_cache_key": true, "session_missing": true,
}

func fillProvider(name string, t *table) (*Provider, error) {
	where := "providers." + name
	for k := range t.keys {
		if !providerKeys[k] {
			return nil, fmt.Errorf("%s.%s: unsupported setting in this build "+
				"(litellm_kwargs and other LiteLLM-era options have no mapping; "+
				"see go/README.md)", where, k)
		}
	}
	p := &Provider{Name: name, Headers: map[string]string{}, Timeout: DefaultProviderTimeout}
	if v, ok := t.keys["dialect"]; ok {
		s, ok := cstr(v)
		if !ok {
			return nil, fmt.Errorf("%s.dialect must be a string", where)
		}
		switch s {
		case DialectOpenAIChat, DialectOpenAIResponses, DialectAnthropic, DialectGemini:
			p.Dialect = s
		default:
			return nil, fmt.Errorf("%s.dialect must be one of openai-chat, openai-responses, anthropic, gemini", where)
		}
	} else {
		return nil, fmt.Errorf("%s.dialect is required", where)
	}
	if v, ok := t.keys["base_url"]; ok {
		s, ok := cstr(v)
		if !ok || strings.TrimSpace(s) == "" {
			return nil, fmt.Errorf("%s.base_url must be a non-empty string", where)
		}
		p.BaseURL = strings.TrimRight(strings.TrimSpace(s), "/")
	} else {
		return nil, fmt.Errorf("%s.base_url is required", where)
	}
	key, err := resolveCredential(where, t.keys)
	if err != nil {
		return nil, err
	}
	p.APIKey = key
	if v, ok := t.keys["headers"]; ok {
		if v.kind != "table" {
			return nil, fmt.Errorf("%s.headers must be an inline table", where)
		}
		for hk, hv := range v.tab {
			s, ok := cstr(hv)
			if !ok {
				return nil, fmt.Errorf("%s.headers.%s must be a string", where, hk)
			}
			p.Headers[hk] = s
		}
	}
	if v, ok := t.keys["timeout"]; ok {
		n, ok := cnum(v)
		if !ok || n <= 0 {
			return nil, fmt.Errorf("%s.timeout must be a positive number", where)
		}
		p.Timeout = n
	}
	if v, ok := t.keys["compatibility"]; ok {
		s, ok := cstr(v)
		if !ok || (s != "strict" && s != "lossy") {
			return nil, fmt.Errorf("%s.compatibility must be \"strict\" or \"lossy\"", where)
		}
		p.CompatibilityRaw = s
		p.Lossy = s == "lossy"
	}
	if v, ok := t.keys["drop_params"]; ok {
		b, ok := cbool(v)
		if !ok {
			return nil, fmt.Errorf("%s.drop_params must be boolean", where)
		}
		if b {
			// Legacy LiteLLM-era spelling selects the diagnosed lossy policy.
			p.Lossy = true
		}
	}
	if v, ok := t.keys["auth_header"]; ok {
		s, ok := cstr(v)
		if !ok || (s != "bearer" && s != "x-api-key" && s != "api-key" && s != "") {
			return nil, fmt.Errorf("%s.auth_header must be \"bearer\", \"x-api-key\" or \"api-key\"", where)
		}
		p.AuthHeader = s
	}
	if v, ok := t.keys["count_tokens"]; ok {
		b, ok := cbool(v)
		if !ok {
			return nil, fmt.Errorf("%s.count_tokens must be boolean", where)
		}
		if p.Dialect != DialectAnthropic {
			return nil, fmt.Errorf("%s.count_tokens is only valid on anthropic-dialect providers", where)
		}
		p.CountTokens = &b
	}
	if v, ok := t.keys["session_header"]; ok {
		s, ok := cstr(v)
		if !ok {
			return nil, fmt.Errorf("%s.session_header must be a string", where)
		}
		p.SessionHeader = s
	}
	if v, ok := t.keys["session_source_headers"]; ok {
		if v.kind != "array" {
			return nil, fmt.Errorf("%s.session_source_headers must be an array of strings", where)
		}
		for _, e := range v.arr {
			s, ok := cstr(e)
			if !ok {
				return nil, fmt.Errorf("%s.session_source_headers must be an array of strings", where)
			}
			p.SessionSourceHeaders = append(p.SessionSourceHeaders, s)
		}
	}
	if v, ok := t.keys["session_prompt_cache_key"]; ok {
		b, ok := cbool(v)
		if !ok {
			return nil, fmt.Errorf("%s.session_prompt_cache_key must be boolean", where)
		}
		p.SessionPromptCacheKey = b
	}
	if v, ok := t.keys["session_missing"]; ok {
		s, ok := cstr(v)
		if !ok || (s != "omit" && s != "reject") {
			return nil, fmt.Errorf("%s.session_missing must be \"omit\" or \"reject\"", where)
		}
		p.SessionMissing = s
	}
	if p.SessionHeader == "" && (len(p.SessionSourceHeaders) > 0 || p.SessionPromptCacheKey || p.SessionMissing != "") {
		return nil, fmt.Errorf("%s: session_* options require session_header", where)
	}
	if p.SessionHeader != "" || p.SessionPromptCacheKey {
		// Session affinity routing is a milestone-4 concern; accepting the
		// config while refusing to run keeps the failure explicit.
		return nil, fmt.Errorf("%s: session affinity is not implemented in this build "+
			"(milestone 4); remove the session_* options", where)
	}
	return p, nil
}

func resolveCredential(where string, keys map[string]tomlValue) (string, error) {
	var raw *tomlValue
	if v, ok := keys["api_key"]; ok {
		v := v
		raw = &v
	}
	if v, ok := keys["api_key_env"]; ok {
		s, ok := cstr(v)
		if !ok {
			return "", fmt.Errorf("%s.api_key_env must be a string", where)
		}
		val, present := os.LookupEnv(s)
		if !present || strings.TrimSpace(val) == "" {
			return "", fmt.Errorf("%s: api_key_env %s is missing or empty", where, s)
		}
		return val, nil
	}
	if v, ok := keys["api_key_file"]; ok {
		s, ok := cstr(v)
		if !ok {
			return "", fmt.Errorf("%s.api_key_file must be a string", where)
		}
		path := s
		if strings.HasPrefix(path, "~/") {
			home, err := os.UserHomeDir()
			if err != nil {
				return "", fmt.Errorf("%s: cannot expand api_key_file: %v", where, err)
			}
			path = filepath.Join(home, path[2:])
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return "", fmt.Errorf("%s: cannot read api_key_file: %v", where, err)
		}
		if strings.TrimSpace(string(data)) == "" {
			return "", fmt.Errorf("%s: api_key_file is empty", where)
		}
		return string(data), nil
	}
	if raw == nil {
		// Omitted key: unauthenticated upstream placeholder at send time.
		return "", nil
	}
	s, ok := cstr(*raw)
	if !ok {
		return "", fmt.Errorf("%s.api_key must be a string (omit it for an unauthenticated upstream)", where)
	}
	return s, nil
}

func fillModel(i int, m map[string]tomlValue) (*Model, error) {
	for k := range m {
		switch k {
		case "name", "provider", "model", "aliases", "metadata":
		default:
			return nil, fmt.Errorf("[[models]] entry %d: unsupported key %q in this build", i, k)
		}
	}
	get := func(k string) (string, error) {
		v, ok := m[k]
		if !ok {
			return "", fmt.Errorf("[[models]] entry %d: missing %q", i, k)
		}
		s, ok := cstr(v)
		if !ok || strings.TrimSpace(s) == "" {
			return "", fmt.Errorf("[[models]] entry %d: %q must be a non-empty string", i, k)
		}
		return s, nil
	}
	name, err := get("name")
	if err != nil {
		return nil, err
	}
	provider, err := get("provider")
	if err != nil {
		return nil, err
	}
	upstream, err := get("model")
	if err != nil {
		return nil, err
	}
	model := &Model{Name: name, Provider: provider, Upstream: upstream}
	if v, ok := m["aliases"]; ok {
		if v.kind != "array" {
			return nil, fmt.Errorf("[[models]] entry %d: aliases must be an array of strings", i)
		}
		for _, e := range v.arr {
			s, ok := cstr(e)
			if !ok {
				return nil, fmt.Errorf("[[models]] entry %d: aliases must be an array of strings", i)
			}
			model.Aliases = append(model.Aliases, s)
		}
	}
	return model, nil
}
