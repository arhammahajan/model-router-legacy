// Package router compat implements the opt-in bearer_session_compat
// pre-step for Gemini and Chat generation ingress. It owns compat
// collection and mutation only: strict token grammar, sessionId
// ensure_ascii hashing, Chat marked-token handling and the Gemini effort
// carrier. Protocol owns closed intent constructors and planning;
// transport solely emits; the server seam owns ordering and the pinned
// snapshot. No globals, no session store, no whole-body buffering beyond
// the existing bound.
package router

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/model-router/model-router-go/internal/capability"
	"github.com/model-router/model-router-go/internal/config"
	"github.com/model-router/model-router-go/internal/protocol"
)

// CompatFallback is the final typed Gemini fallback identity. Has=false
// means no fallback token was collected. It travels explicitly from the
// compat pre-step into PrepareSession; there is no ambient store.
type CompatFallback struct {
	ID  string
	Has bool
}

// NoCompatFallback is the explicit empty fallback for non-compat paths.
func NoCompatFallback() CompatFallback { return CompatFallback{} }

var (
	compatToken  = regexp.MustCompile(`^router-session-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`)
	compatMarked = regexp.MustCompile(`^Bearer (router-session-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})$`)
)

const compatEffortHeader = "x-model-router-reasoning-effort"

// nativeCompatHeaders are the native-session names (plus the router-owned
// token) consulted for Chat injection presence. Presence includes empty
// and Connection-nominated values here; affinity later skips or validates
// them. This set never broadens the affinity validator's names.
var nativeCompatHeaders = []string{
	"x-opencode-session",
	"x-claude-code-session-id", "session-id", "session_id", "thread-id",
	"conversation_id", "x-session-id", "x-mavis-session-id",
}

// PrepareGeminiCompat is the Gemini generation POST pre-step, run only when
// the compat flag is enabled on Gemini ingress. It collects valid
// router-session tokens from Authorization (exact case-sensitive "Bearer "
// prefix, no trim) plus x-goog-api-key/x-api-key headers and Gemini ?key=
// values, consumes the sessionId body member (string|null validated, truthy
// wins as agy-acp-sha256 over the canonical ensure_ascii bytes, otherwise
// the launch token), and handles the single effort carrier against the
// published canonical values with native alias hardening. Headers are never
// mutated. Bodies without sessionId stay byte-identical; untouched bodies
// with no sessionId and no native effort mutation return the original
// bytes. Distinct tokens >1 reject, even against a native winner.
func PrepareGeminiCompat(hdr http.Header, queryKeys []string, body []byte,
	published capability.OptionalStringList, target string) (out []byte, fb CompatFallback, effort protocol.ReasoningIntent, rerr *protocol.RouterError) {
	badSession := func() *protocol.RouterError {
		return &protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "Conflicting public session tokens"}
	}
	_ = badSession
	tokens := map[string]bool{}
	for name, values := range hdr {
		if strings.EqualFold(name, "authorization") {
			for _, v := range values {
				if !strings.HasPrefix(v, "Bearer ") {
					continue
				}
				cand := v[len("Bearer "):]
				if compatToken.MatchString(cand) {
					tokens[cand] = true
				}
			}
			continue
		}
		lower := strings.ToLower(name)
		if lower != "x-goog-api-key" && lower != "x-api-key" {
			continue
		}
		for _, v := range values {
			if compatToken.MatchString(v) {
				tokens[v] = true
			}
		}
	}
	for _, k := range queryKeys {
		if compatToken.MatchString(k) {
			tokens[k] = true
		}
	}
	if len(tokens) > 1 {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "Conflicting public session tokens"}
	}
	var launch string
	for t := range tokens {
		launch = t
	}
	if !utf8.Valid(body) {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	effBody := body
	if raw, ok := top["sessionId"]; ok {
		trimmed := bytes.TrimSpace(raw)
		if string(trimmed) == "null" {
			delete(top, "sessionId")
			reb, err := json.Marshal(top)
			if err != nil {
				return nil, CompatFallback{}, protocol.AbsentReasoning(),
					&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
			}
			effBody = reb
		} else if len(trimmed) > 0 && trimmed[0] == '"' {
			id, empty, herr := canonicalSessionHash(trimmed)
			if herr != nil {
				return nil, CompatFallback{}, protocol.AbsentReasoning(), herr
			}
			delete(top, "sessionId")
			reb, err := json.Marshal(top)
			if err != nil {
				return nil, CompatFallback{}, protocol.AbsentReasoning(),
					&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
			}
			effBody = reb
			if !empty {
				return finishGeminiEffort(hdr, effBody, top, published, target, CompatFallback{ID: id, Has: true})
			}
		} else {
			return nil, CompatFallback{}, protocol.AbsentReasoning(),
				&protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "'sessionId' must be a string or null"}
		}
	}
	var fbOut CompatFallback
	if launch != "" {
		if !validSessionValue(launch) {
			return nil, CompatFallback{}, protocol.AbsentReasoning(),
				&protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "Conflicting public session tokens"}
		}
		fbOut = CompatFallback{ID: launch, Has: true}
	}
	return finishGeminiEffort(hdr, effBody, top, published, target, fbOut)
}

// finishGeminiEffort validates and applies the single effort carrier on the
// session-stripped envelope. No carrier leaves the body as passed in.
func finishGeminiEffort(hdr http.Header, effBody []byte, top map[string]json.RawMessage,
	published capability.OptionalStringList, target string, fb CompatFallback) ([]byte, CompatFallback, protocol.ReasoningIntent, *protocol.RouterError) {
	vals := headerValues(hdr, compatEffortHeader)
	if len(vals) == 0 {
		return effBody, fb, protocol.AbsentReasoning(), nil
	}
	if len(vals) > 1 {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "Unsupported or invalid reasoning effort for translation"}
	}
	level := vals[0]
	if !published.Set || !containsPublished(published.List, level) {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "Requested effort is not published for this model"}
	}
	genRaw, genKey, genPresent, genCollision := findAlias(top, "generationConfig", "generation_config")
	if genCollision {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'generationConfig' sets generationConfig more than once (camelCase and snake_case)"}
	}
	var genObj map[string]json.RawMessage
	if genPresent {
		if string(bytes.TrimSpace(genRaw)) == "null" {
			genObj = map[string]json.RawMessage{}
		} else {
			if err := json.Unmarshal(genRaw, &genObj); err != nil || genObj == nil {
				return nil, CompatFallback{}, protocol.AbsentReasoning(),
					&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "'generationConfig' must be an object"}
			}
		}
		thinkRaw, _, thinkPresent, thinkCollision := findAlias(genObj, "thinkingConfig", "thinking_config")
		if thinkCollision {
			return nil, CompatFallback{}, protocol.AbsentReasoning(),
				&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'thinkingConfig' sets thinkingConfig more than once (camelCase and snake_case)"}
		}
		var thinkObj map[string]json.RawMessage
		if thinkPresent {
			if string(bytes.TrimSpace(thinkRaw)) == "null" {
				thinkObj = map[string]json.RawMessage{}
			} else {
				if err := json.Unmarshal(thinkRaw, &thinkObj); err != nil || thinkObj == nil {
					return nil, CompatFallback{}, protocol.AbsentReasoning(),
						&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "'thinkingConfig' must be an object"}
				}
			}
		} else {
			thinkObj = map[string]json.RawMessage{}
		}
		if hasThinkingControl(thinkObj) {
			return nil, CompatFallback{}, protocol.AbsentReasoning(),
				&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "Router effort cannot be combined with Gemini thinking controls"}
		}
	} else {
		genObj = map[string]json.RawMessage{}
		thinkObj := map[string]json.RawMessage{}
		_ = thinkObj
		// No generationConfig at all: no controls can be present.
		_ = genKey
	}
	if target == config.DialectGemini {
		mutated, rerr := mutateNativeThinking(top, genKey, genPresent, level)
		if rerr != nil {
			return nil, CompatFallback{}, protocol.AbsentReasoning(), rerr
		}
		return mutated, fb, protocol.AbsentReasoning(), nil
	}
	intent, ok := protocol.NewCompatEffort(level)
	if !ok {
		return nil, CompatFallback{}, protocol.AbsentReasoning(),
			&protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "Requested effort is not published for this model"}
	}
	return effBody, fb, intent, nil
}

// mutateNativeThinking applies the validated carrier directly to the native
// Gemini body, preserving the selected generationConfig container spelling.
// none -> thinkingBudget 0; minimal/low/medium/high -> thinkingLevel UPPER;
// any other published literal -> 400 with no invented budget.
func mutateNativeThinking(top map[string]json.RawMessage, genKey string, genPresent bool, level string) ([]byte, *protocol.RouterError) {
	badGen := &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "'generationConfig' must be an object"}
	_ = badGen
	container := "generationConfig"
	if genPresent {
		container = genKey
	}
	var genObj map[string]json.RawMessage
	if genPresent {
		raw := top[genKey]
		if string(bytes.TrimSpace(raw)) == "null" {
			genObj = map[string]json.RawMessage{}
		} else if err := json.Unmarshal(raw, &genObj); err != nil || genObj == nil {
			return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "'generationConfig' must be an object"}
		}
	} else {
		genObj = map[string]json.RawMessage{}
	}
	thinkKey := "thinkingConfig"
	if _, ok := genObj["thinking_config"]; ok {
		if _, dup := genObj["thinkingConfig"]; dup {
			return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'thinkingConfig' sets thinkingConfig more than once (camelCase and snake_case)"}
		}
		thinkKey = "thinking_config"
	}
	var thinkObj map[string]json.RawMessage
	if raw, ok := genObj[thinkKey]; ok {
		if string(bytes.TrimSpace(raw)) == "null" {
			thinkObj = map[string]json.RawMessage{}
		} else if err := json.Unmarshal(raw, &thinkObj); err != nil || thinkObj == nil {
			return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "'thinkingConfig' must be an object"}
		}
	} else {
		thinkObj = map[string]json.RawMessage{}
	}
	switch level {
	case "none":
		zero, _ := json.Marshal(0)
		thinkObj["thinkingBudget"] = zero
	case "minimal", "low", "medium", "high":
		up, _ := json.Marshal(strings.ToUpper(level))
		thinkObj["thinkingLevel"] = up
	default:
		return nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidGeneration, Msg: "Native Gemini cannot express this effort"}
	}
	tb, err := json.Marshal(thinkObj)
	if err != nil {
		return nil, &protocol.RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode upstream request"}
	}
	genObj[thinkKey] = tb
	gb, err := json.Marshal(genObj)
	if err != nil {
		return nil, &protocol.RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode upstream request"}
	}
	top[container] = gb
	out, err := json.Marshal(top)
	if err != nil {
		return nil, &protocol.RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode upstream request"}
	}
	return out, nil
}

// PrepareChatCompat is the Chat generation POST pre-step, run only when the
// compat flag is enabled on Chat ingress after the existing body/model
// checks. An exact marked Bearer token is stripped (all Authorization
// casings) and re-injected as x-session-id only when no native header name
// is present (presence includes empty and Connection-nominated values).
// Leading plain system messages merge with "\n\n". Unmarked inputs return
// the original body and header untouched. Marked bodies validate minimal
// message object/role/content shapes before merging.
func PrepareChatCompat(hdr http.Header, body []byte) (out []byte, hdrOut http.Header, rerr *protocol.RouterError) {
	matched := map[string]bool{}
	for name, values := range hdr {
		if !strings.EqualFold(name, "authorization") {
			continue
		}
		for _, v := range values {
			if m := compatMarked.FindStringSubmatch(v); m != nil {
				matched[m[1]] = true
			}
		}
	}
	if len(matched) == 0 {
		return body, hdr, nil
	}
	if len(matched) > 1 {
		return nil, nil, &protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "Conflicting public session tokens"}
	}
	var token string
	for t := range matched {
		token = t
	}
	cloned := http.Header{}
	for k, vs := range hdr {
		if strings.EqualFold(k, "authorization") {
			continue
		}
		cp := append([]string(nil), vs...)
		cloned[k] = cp
	}
	present := false
	for _, n := range nativeCompatHeaders {
		for k := range cloned {
			if strings.EqualFold(k, n) {
				present = true
				break
			}
		}
		if present {
			break
		}
	}
	if !present {
		cloned.Set("x-session-id", token)
	}
	if !utf8.Valid(body) {
		return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	var top map[string]json.RawMessage
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&top); err != nil || top == nil {
		return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'body' must be a JSON object"}
	}
	rawMsgs, ok := top["messages"]
	if !ok || string(bytes.TrimSpace(rawMsgs)) == "null" {
		return body, cloned, nil
	}
	var msgs []map[string]json.RawMessage
	dec2 := json.NewDecoder(bytes.NewReader(rawMsgs))
	dec2.UseNumber()
	if err := dec2.Decode(&msgs); err != nil || msgs == nil {
		return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'messages' must be an array of objects"}
	}
	for i, m := range msgs {
		if m == nil {
			return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'messages' must be an array of objects"}
		}
		var role string
		rawRole, hasRole := m["role"]
		if !hasRole || string(bytes.TrimSpace(rawRole)) == "null" {
			return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'messages' must be an array of objects"}
		}
		if err := json.Unmarshal(rawRole, &role); err != nil {
			_ = i
			return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'messages' must be an array of objects"}
		}
		if rawContent, hasContent := m["content"]; hasContent && string(bytes.TrimSpace(rawContent)) != "null" {
			var s string
			if err := json.Unmarshal(rawContent, &s); err != nil {
				// Structured content stops the merge but stays valid.
				var arr []json.RawMessage
				var obj map[string]json.RawMessage
				if json.Unmarshal(rawContent, &arr) != nil && json.Unmarshal(rawContent, &obj) != nil {
					return nil, nil, &protocol.RouterError{Status: 400, Code: protocol.CodeInvalidRequest, Msg: "'messages' must be an array of objects"}
				}
			}
		}
	}
	count := 0
	for _, m := range msgs {
		if len(m) != 2 {
			break
		}
		var role string
		if err := json.Unmarshal(m["role"], &role); err != nil || role != "system" {
			break
		}
		rawContent, ok := m["content"]
		if !ok {
			break
		}
		var s string
		if err := json.Unmarshal(rawContent, &s); err != nil {
			break
		}
		count++
	}
	if count < 2 {
		return body, cloned, nil
	}
	parts := make([]string, 0, count)
	for _, m := range msgs[:count] {
		var s string
		_ = json.Unmarshal(m["content"], &s)
		parts = append(parts, s)
	}
	mergedRole, _ := json.Marshal("system")
	mergedContent, _ := json.Marshal(strings.Join(parts, "\n\n"))
	merged := map[string]json.RawMessage{"role": mergedRole, "content": mergedContent}
	rest := make([]map[string]json.RawMessage, 0, len(msgs)-count+1)
	rest = append(rest, merged)
	rest = append(rest, msgs[count:]...)
	mb, err := json.Marshal(rest)
	if err != nil {
		return nil, nil, &protocol.RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode upstream request"}
	}
	top["messages"] = mb
	outBody, err := json.Marshal(top)
	if err != nil {
		return nil, nil, &protocol.RouterError{Status: 500, Code: "encoding_error", Msg: "failed to encode upstream request"}
	}
	return outBody, cloned, nil
}

func findAlias(obj map[string]json.RawMessage, camel, snake string) (raw json.RawMessage, key string, present bool, collision bool) {
	cRaw, cOk := obj[camel]
	sRaw, sOk := obj[snake]
	if cOk && sOk {
		return nil, "", true, true
	}
	if cOk {
		return cRaw, camel, true, false
	}
	if sOk {
		return sRaw, snake, true, false
	}
	return nil, "", false, false
}

func hasThinkingControl(thinkObj map[string]json.RawMessage) bool {
	for _, k := range []string{"thinkingLevel", "thinking_level", "thinkingBudget", "thinking_budget"} {
		if _, ok := thinkObj[k]; ok {
			return true
		}
	}
	return false
}

func containsPublished(list []string, want string) bool {
	for _, s := range list {
		if s == want {
			return true
		}
	}
	return false
}

// canonicalSessionHash parses one raw JSON string value and returns the
// agy-acp-sha256 identity over the canonical ensure_ascii bytes. empty
// reports a decoded empty string (select fallback). Malformed JSON strings
// and invalid UTF8 reject value-free.
func canonicalSessionHash(raw json.RawMessage) (id string, empty bool, rerr *protocol.RouterError) {
	bad := func() *protocol.RouterError {
		return &protocol.RouterError{Status: 400, Code: "invalid_session_id", Msg: "'sessionId' must be a string or null"}
	}
	if len(raw) < 2 || raw[0] != '"' || raw[len(raw)-1] != '"' {
		return "", false, bad()
	}
	if !utf8.Valid(raw) {
		return "", false, bad()
	}
	var canon bytes.Buffer
	canon.WriteByte('"')
	n := 0
	i := 1
	end := len(raw) - 1
	for i < end {
		c := raw[i]
		if c == '"' {
			return "", false, bad()
		}
		if c == '\\' {
			i++
			if i >= end {
				return "", false, bad()
			}
			e := raw[i]
			switch e {
			case '"':
				canon.WriteString(`\"`)
				n++
			case '\\':
				canon.WriteString(`\\`)
				n++
			case '/':
				canon.WriteByte('/')
				n++
			case 'b':
				canon.WriteString(`\b`)
				n++
			case 'f':
				canon.WriteString(`\f`)
				n++
			case 'n':
				canon.WriteString(`\n`)
				n++
			case 'r':
				canon.WriteString(`\r`)
				n++
			case 't':
				canon.WriteString(`\t`)
				n++
			case 'u':
				if i+4 >= len(raw) {
					return "", false, bad()
				}
				hexDigits := string(raw[i+1 : i+5])
				v, ok := parseHex4(hexDigits)
				if !ok {
					return "", false, bad()
				}
				i += 4
				if v >= 0xD800 && v <= 0xDBFF {
					// Possible surrogate pair: look for a following \uXXXX low surrogate.
					if i+1 < end && raw[i+1] == '\\' && i+2 < end && raw[i+2] == 'u' {
						if i+6 < len(raw) {
							lowHex := string(raw[i+3 : i+7])
							if low, ok := parseHex4(lowHex); ok && low >= 0xDC00 && low <= 0xDFFF {
								cp := 0x10000 + (v-0xD800)*0x400 + (low - 0xDC00)
								writeEscaped(&canon, cp)
								n++
								i += 6
								break
							}
						}
					}
					writeEscaped(&canon, int(v))
					n++
				} else {
					writeEscaped(&canon, int(v))
					n++
				}
			default:
				return "", false, bad()
			}
			i++
			continue
		}
		if c < 0x20 {
			return "", false, bad()
		}
		if c < 0x80 {
			switch c {
			case '"':
				return "", false, bad()
			case '\\':
				return "", false, bad()
			default:
				if c == 0x7F {
					canon.WriteString(`\u007f`)
				} else {
					canon.WriteByte(c)
				}
				n++
			}
			i++
			continue
		}
		r, size := utf8.DecodeRune(raw[i:end])
		if r == utf8.RuneError && size <= 1 {
			return "", false, bad()
		}
		writeEscaped(&canon, int(r))
		n++
		i += size
	}
	canon.WriteByte('"')
	if n == 0 {
		return "", true, nil
	}
	sum := sha256.Sum256(canon.Bytes())
	return "agy-acp-" + hex.EncodeToString(sum[:]), false, nil
}

func parseHex4(s string) (int, bool) {
	if len(s) != 4 {
		return 0, false
	}
	var v int
	for i := 0; i < 4; i++ {
		c := s[i]
		var d int
		switch {
		case c >= '0' && c <= '9':
			d = int(c - '0')
		case c >= 'a' && c <= 'f':
			d = int(c-'a') + 10
		case c >= 'A' && c <= 'F':
			d = int(c-'A') + 10
		default:
			return 0, false
		}
		v = v*16 + d
	}
	return v, true
}

// writeEscaped appends one code point in Python json ensure_ascii style:
// short escapes, \u00xx for other controls and DEL, literals for printable
// ASCII, \uXXXX for BMP (lowercase hex, lone surrogates preserved) and
// surrogate pairs for astral planes.
func writeEscaped(buf *bytes.Buffer, cp int) {
	switch cp {
	case 0x08:
		buf.WriteString(`\b`)
		return
	case 0x09:
		buf.WriteString(`\t`)
		return
	case 0x0A:
		buf.WriteString(`\n`)
		return
	case 0x0C:
		buf.WriteString(`\f`)
		return
	case 0x0D:
		buf.WriteString(`\r`)
		return
	case 0x22:
		buf.WriteString(`\"`)
		return
	case 0x5C:
		buf.WriteString(`\\`)
		return
	}
	if cp < 0x20 || cp == 0x7F {
		const hexd = "0123456789abcdef"
		buf.WriteString(`\u00`)
		buf.WriteByte(hexd[(cp>>4)&0xF])
		buf.WriteByte(hexd[cp&0xF])
		return
	}
	if cp < 0x80 {
		buf.WriteByte(byte(cp))
		return
	}
	if cp < 0x10000 {
		const hexd = "0123456789abcdef"
		buf.WriteString(`\u`)
		buf.WriteByte(hexd[(cp>>12)&0xF])
		buf.WriteByte(hexd[(cp>>8)&0xF])
		buf.WriteByte(hexd[(cp>>4)&0xF])
		buf.WriteByte(hexd[cp&0xF])
		return
	}
	// Astral: surrogate pair, lowercase.
	v := cp - 0x10000
	hi := 0xD800 + (v >> 10)
	lo := 0xDC00 + (v & 0x3FF)
	const hexd = "0123456789abcdef"
	buf.WriteString(`\u`)
	buf.WriteByte(hexd[(hi>>12)&0xF])
	buf.WriteByte(hexd[(hi>>8)&0xF])
	buf.WriteByte(hexd[(hi>>4)&0xF])
	buf.WriteByte(hexd[hi&0xF])
	buf.WriteString(`\u`)
	buf.WriteByte(hexd[(lo>>12)&0xF])
	buf.WriteByte(hexd[(lo>>8)&0xF])
	buf.WriteByte(hexd[(lo>>4)&0xF])
	buf.WriteByte(hexd[lo&0xF])
}
