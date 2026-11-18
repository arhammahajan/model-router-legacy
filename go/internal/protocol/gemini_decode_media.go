// Gemini ingress bounded media verticals: user inlineData image/audio/PDF
// parts to Chat image_url/input_audio/file blocks.
//
// Source (verified November 2026, primary docs only; grounded from
// HEAD:model_router/gemini.py media()):
//
//	GenerateContentRequest Content/Part inlineData{mimeType,data,displayName}:
//	https://ai.google.dev/api/generate-content
//	Chat Completions content array with image_url/input_audio/file blocks:
//	https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
//
// Decisions:
//   - Finite MIME sets from the Python bridge: image/png, image/jpeg,
//     image/webp, image/gif to image_url; audio/wav, audio/x-wav,
//     audio/wave to input_audio wav and audio/mpeg, audio/mp3 to mp3;
//     application/pdf to file with file_data data:application/pdf;base64
//     and a safe filename (displayName when it matches [\w. -]{1,100},
//     else "document.pdf"). Well-formed but unlisted types (video, heic,
//     ...) keep the existing diagnosed media loss/refusal, never a silent
//     drop.
//   - Only user-role inlineData media bridges to Chat. Model-produced
//     inlineData keeps the existing model-media loss; fileData (URI
//     references) keeps the existing file-reference loss;
//     FunctionResponse parts keep their existing multimodal-result loss. No
//     URL/file references are fetched, no pixels or audio are decoded.
//   - Malformed inline shape (unknown members, wrong types, bad MIME
//     syntax, invalid or unbounded base64, bad displayName) is 400 pre-I/O
//     in both modes.
//   - Bounded base64 via the existing per-field bound (Limits.MaxArgsChars,
//     the same cap used for tool args/results/schemas); the decoded bytes
//     remain exact. MIME is lowercased and base64 is canonicalized to
//     standard padded form via the shared policy in media_image.go.
//   - displayName: image and audio display names have no Chat equivalent
//     and are diagnosed as dropped losses while the media still bridges.
//     A safe PDF displayName is preserved exactly as the Chat filename with
//     no loss; an unsafe one falls back to "document.pdf" with an explicit
//     dropped loss (never leaking the value). Absent displayName uses the
//     default with no loss.
package protocol

import (
	"encoding/json"
	"fmt"
)

// gdecValidateInlineImage validates inlineData before loss policy or I/O.
// A nil image with no error is a well-formed but unsupported media type.
func gdecValidateInlineImage(path string, raw json.RawMessage, lim Limits) (image *ImageContent, named bool, err *RouterError) {
	block, named, _, rerr := gdecValidateInlineMedia(path, raw, lim)
	if rerr != nil {
		return nil, false, rerr
	}
	if block == nil || block.Kind != ContentKindImage {
		return nil, named, nil
	}
	img := block.Image
	return &img, named, nil
}

// gdecValidateInlineMedia validates user inlineData before loss policy or
// I/O and returns the closed ordered content variant to bridge. A nil
// block with no error is a well-formed but unlisted media type; the caller
// records the existing diagnosed media loss. named reports a present valid
// displayName (image/audio: always a loss; PDF: only meaningful with
// filenameFallback). filenameFallback is true only for a PDF whose
// displayName is present but unsafe, where the block already carries the
// default filename and the caller must diagnose the fallback.
func gdecValidateInlineMedia(path string, raw json.RawMessage, lim Limits) (block *ContentBlock, named bool, filenameFallback bool, err *RouterError) {
	bad := func(msg string) *RouterError {
		return &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: msg}
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil || m == nil {
		return nil, false, false, bad(fmt.Sprintf("'%s.inlineData' must be an object", path))
	}
	obj, rerr := gdecObject(m, gdecInlineDataKeys, path+".inlineData")
	if rerr != nil {
		return nil, false, false, &RouterError{Status: 400, Code: CodeInvalidRequest, Msg: rerr.Msg}
	}
	mimeRaw, okMime := obj["mimeType"]
	dataRaw, okData := obj["data"]
	if !okMime || isNull(mimeRaw) || !okData || isNull(dataRaw) {
		return nil, false, false, bad(fmt.Sprintf("'%s.inlineData' must set mimeType and data", path))
	}
	var mime, data string
	if err := json.Unmarshal(mimeRaw, &mime); err != nil || mime == "" {
		return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.mimeType' must be a non-empty string", path))
	}
	if err := json.Unmarshal(dataRaw, &data); err != nil || data == "" {
		return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.data' must be a non-empty string", path))
	}
	image, rerr := validateImagePayload(path+".inlineData.mimeType", path+".inlineData.data", mime, data, lim)
	if rerr != nil {
		return nil, false, false, rerr
	}
	if image != nil {
		if display, present := obj["displayName"]; present && !isNull(display) {
			if name, valid := decodeUnicodeString(display); !valid || name == "" {
				return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.displayName' must be a non-empty string", path))
			}
			named = true
		}
		return &ContentBlock{Kind: ContentKindImage, Image: *image}, named, false, nil
	}
	audio, rerr := validateAudioPayload(path+".inlineData.mimeType", path+".inlineData.data", mime, data, lim)
	if rerr != nil {
		return nil, false, false, rerr
	}
	if audio != nil {
		if display, present := obj["displayName"]; present && !isNull(display) {
			if name, valid := decodeUnicodeString(display); !valid || name == "" {
				return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.displayName' must be a non-empty string", path))
			}
			named = true
		}
		return &ContentBlock{Kind: ContentKindAudio, Audio: *audio}, named, false, nil
	}
	canon, isPDF, rerr := validatePDFData(path+".inlineData.mimeType", path+".inlineData.data", mime, data, lim)
	if rerr != nil {
		return nil, false, false, rerr
	}
	if isPDF {
		filename := pdfDefaultFilename
		if display, present := obj["displayName"]; present && !isNull(display) {
			name, valid := decodeUnicodeString(display)
			if !valid || name == "" {
				return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.displayName' must be a non-empty string", path))
			}
			named = true
			if pdfSafeFilename(name) {
				filename = name
			} else {
				filenameFallback = true
			}
		}
		return &ContentBlock{Kind: ContentKindFile, File: FileContent{MIME: pdfMIME, Data: canon, Filename: filename}}, named, filenameFallback, nil
	}
	if display, present := obj["displayName"]; present && !isNull(display) {
		if name, valid := decodeUnicodeString(display); !valid || name == "" {
			return nil, false, false, bad(fmt.Sprintf("'%s.inlineData.displayName' must be a non-empty string", path))
		}
		named = true
	}
	return nil, named, false, nil
}
