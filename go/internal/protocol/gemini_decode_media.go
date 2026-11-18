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
//     decoded bytes remain exact. The Chat data URL uses standard padded
//     base64 and lowercased MIME. No pixels are decoded.
package protocol

import (
	"encoding/json"
	"fmt"
	"strings"
)

// gdecValidateInlineImage validates inlineData before loss policy or I/O.
// A nil image with no error is a well-formed but unsupported media type.
func gdecValidateInlineImage(path string, raw json.RawMessage, lim Limits) (image *ImageContent, named bool, err *RouterError) {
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
	if !imageMIME.MatchString(mime) {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.mimeType' must be a media type", path))
	}
	if len(data) > lim.MaxArgsChars {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.data' exceeds the size bound", path))
	}
	canon, valid := CanonicalImageBase64(data)
	if !valid {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.data' must be base64", path))
	}
	if len(canon) > lim.MaxArgsChars {
		return nil, false, bad(fmt.Sprintf("'%s.inlineData.data' exceeds the size bound", path))
	}
	if display, present := obj["displayName"]; present && !isNull(display) {
		if name, valid := decodeUnicodeString(display); !valid || name == "" {
			return nil, false, bad(fmt.Sprintf("'%s.inlineData.displayName' must be a non-empty string", path))
		}
		named = true
	}
	lower := strings.ToLower(mime)
	if !imageAllow[lower] {
		return nil, named, nil
	}
	return &ImageContent{MIME: lower, Data: canon}, named, nil
}
