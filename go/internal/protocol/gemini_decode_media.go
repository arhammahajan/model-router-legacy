// Gemini ingress bounded image vertical: inlineData image parts to Chat
// image_url data URLs.
//
// Source (verified November 2026, primary docs only; grounded from
// HEAD:model_router/gemini.py):
//
//	GenerateContentRequest Content/Part inlineData{mimeType,data,displayName}:
//	https://ai.google.dev/api/generate-content
//	Chat Completions content array with image_url data URLs:
//	https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
//
// Decisions:
//   - Finite common MIME allowlist: image/png, image/jpeg, image/webp,
//     image/gif (the intersection the Python bridge carries as image_url).
//     Well-formed but unlisted types (video, audio, pdf, heic, ...) keep the
//     existing diagnosed media loss/refusal, never a silent drop.
//   - Only user-role inlineData images bridge. Model-produced inlineData
//     keeps the existing model-media loss; fileData (URI references) keeps
//     the existing file-reference loss; FunctionResponse parts keep their
//     existing multimodal-result loss. No URL/file references are fetched,
//     no pixels are decoded.
//   - Malformed inline shape (unknown members, wrong types, bad MIME
//     syntax, invalid or unbounded base64) is 400 pre-I/O in both modes.
//   - Bounded base64 via the existing per-field bound (Limits.MaxArgsChars,
//     the same cap used for tool args/results/schemas); the payload is
//     validated as base64 but never decoded to pixels and is preserved
//     exactly (including the original MIME case is normalized to lowercase
//     for the data URL, matching the Python bridge).
package protocol

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
)

var gdecImageAllow = map[string]bool{
	"image/png":  true,
	"image/jpeg": true,
	"image/webp": true,
	"image/gif":  true,
}

var gdecMIME = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9.+-]*/[A-Za-z0-9][A-Za-z0-9.+-]*$`)

// gdecValidateInlineImage validates one inlineData payload before any loss
// or I/O. It returns the image when the MIME is in the bounded allowlist,
// ok=false when the payload is well-formed but unrepresentable (caller
// records the existing diagnosed loss), and a 400 when malformed.
func gdecValidateInlineImage(path string, raw json.RawMessage, lim Limits) (img *ImageContent, ok bool, rerr *RouterError) {
	bad := func(msg string) *RouterError {
		return &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: msg}
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData' must be an object", path))
	}
	obj, rerr := gdecObject(m, gdecInlineDataKeys, path+".inlineData")
	if rerr != nil {
		return nil, false, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: rerr.Msg}
	}
	mimeRaw, okMime := obj["mimeType"]
	dataRaw, okData := obj["data"]
	if !okMime || isNull(mimeRaw) || !okData || isNull(dataRaw) {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData' must set mimeType and data", path))
	}
	var mime, data string
	if err := json.Unmarshal(mimeRaw, &mime); err != nil || mime == "" {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.mimeType' must be a non-empty string", path))
	}
	if err := json.Unmarshal(dataRaw, &data); err != nil || data == "" {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.data' must be a non-empty string", path))
	}
	if !gdecMIME.MatchString(mime) {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.mimeType' must be a media type", path))
	}
	if len(data) > lim.MaxArgsChars {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.data' exceeds the size bound", path))
	}
	if rerr := gdecValidateBase64(path+".inlineData.data", data); rerr != nil {
		return nil, false, rerr
	}
	lower := strings.ToLower(mime)
	if !gdecImageAllow[lower] {
		return nil, false, nil
	}
	return &ImageContent{MIME: lower, Data: data}, true, nil
}

// gdecValidateBase64 checks the bounded base64 shape without decoding
// pixels: only the base64 alphabet (plus surrounding whitespace and the
// URL-safe -_ the Python bridge tolerates), valid padding, and a successful
// standard-or-URL-safe decode discarded immediately.
func gdecValidateBase64(where, data string) *RouterError {
	bad := &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: fmt.Sprintf("'%s' must be base64", where)}
	for i := 0; i < len(data); i++ {
		c := data[i]
		if c <= ' ' {
			continue
		}
		if c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' ||
			c == '+' || c == '/' || c == '=' || c == '-' || c == '_' {
			continue
		}
		return bad
	}
	stripped := strings.Map(func(r rune) rune {
		if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
			return -1
		}
		return r
	}, data)
	if len(stripped) == 0 || len(stripped)%4 != 0 {
		return bad
	}
	if _, err := base64.StdEncoding.DecodeString(stripped); err != nil {
		if _, err := base64.URLEncoding.DecodeString(stripped); err != nil {
			if _, err := base64.RawStdEncoding.DecodeString(strings.TrimRight(stripped, "=")); err != nil {
				return bad
			}
		}
	}
	return nil
}
