// Shared neutral image validation for the bounded image verticals.
//
// Both directions bridge the same finite MIME set (image/png, image/jpeg,
// image/webp, image/gif) between Gemini inlineData and Chat image_url data
// URLs, preserving order and exact bytes. Neither direction owns the MIME
// allowlist, the MIME syntax rule, or the base64 canonicalization: this
// file is the single owner so the two decoders cannot drift.
//
// Source (verified November 2026, primary docs only; grounded from
// HEAD:model_router/gemini.py):
//
//	GenerateContentRequest Content/Part inlineData{mimeType,data,displayName}:
//	https://ai.google.dev/api/generate-content
//	Chat Completions content array with image_url data URLs:
//	https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
//	ProtoJSON bytes accept padded or unpadded standard or URL-safe base64;
//	Chat data URLs use standard padded base64:
//	https://protobuf.dev/programming-guides/json/
//	Data URLs:
//	https://www.rfc-editor.org/rfc/rfc2397
package protocol

import (
	"encoding/base64"
	"regexp"
	"strings"
)

// imageAllow is the finite common MIME set bridged in both directions.
var imageAllow = map[string]bool{
	"image/png":  true,
	"image/jpeg": true,
	"image/webp": true,
	"image/gif":  true,
}

// imageMIME is the shared media-type syntax rule.
var imageMIME = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9.+-]*/[A-Za-z0-9][A-Za-z0-9.+-]*$`)

// CanonicalImageBase64 validates base64 (padded or unpadded standard or
// URL-safe, matching ProtoJSON bytes) and returns the standard padded
// encoding of the same bytes. Chat data URLs always use standard padded
// base64, so both directions canonicalize to it without decoding pixels.
func CanonicalImageBase64(data string) (string, bool) {
	if data == "" || strings.ContainsAny(data, "\r\n") {
		return "", false
	}
	encoding := base64.StdEncoding
	if strings.ContainsAny(data, "-_") {
		encoding = base64.URLEncoding
	}
	if !strings.ContainsRune(data, '=') {
		encoding = encoding.WithPadding(base64.NoPadding)
	}
	decoded, err := encoding.Strict().DecodeString(data)
	if err != nil {
		return "", false
	}
	return base64.StdEncoding.EncodeToString(decoded), true
}

// ValidateImagePayload checks a MIME/data pair already extracted from either
// wire shape. Malformed MIME syntax, empty or invalid/unbounded base64 is a
// 400; a well-formed but unlisted MIME returns (nil, false, nil) so the
// caller records the existing diagnosed media loss. The returned ImageContent
// carries lowercased MIME and standard padded base64.
func ValidateImagePayload(path, field, mime, data string, lim Limits) (*ImageContent, bool, *RouterError) {
	bad := func(msg string) *RouterError {
		return &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: msg}
	}
	if !imageMIME.MatchString(mime) {
		return nil, false, bad("'" + path + "." + field + "' must be a media type")
	}
	if len(data) > lim.MaxArgsChars {
		return nil, false, bad("'" + path + "." + field + "' exceeds the size bound")
	}
	canon, valid := CanonicalImageBase64(data)
	if !valid {
		return nil, false, bad("'" + path + "." + field + "' must be base64")
	}
	if len(canon) > lim.MaxArgsChars {
		return nil, false, bad("'" + path + "." + field + "' exceeds the size bound")
	}
	lower := strings.ToLower(mime)
	if !imageAllow[lower] {
		return nil, false, nil
	}
	return &ImageContent{MIME: lower, Data: canon}, true, nil
}

// SplitImageDataURL splits a data: URL into its MIME header and base64
// payload. isData is false for non-data (remote) URLs, which the caller
// keeps as the existing diagnosed loss without fetching. A data: URL
// without a comma separator, without a ;base64 marker, or with an empty
// MIME header is malformed (true).
func SplitImageDataURL(url string) (mime, data string, isData, malformed bool) {
	if !strings.HasPrefix(url, "data:") {
		return "", "", false, false
	}
	comma := strings.Index(url, ",")
	if comma < 0 {
		return "", "", true, true
	}
	header := url[len("data:"):comma]
	payload := url[comma+1:]
	if payload == "" {
		return "", "", true, true
	}
	if !strings.HasSuffix(header, ";base64") {
		return "", "", true, true
	}
	mime = header[:len(header)-len(";base64")]
	if mime == "" {
		return "", "", true, true
	}
	return mime, payload, true, false
}
