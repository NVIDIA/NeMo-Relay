// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// callbacks.go defines the Go callback type aliases used by the NeMo Relay
// middleware and subscriber systems, and the CGo trampoline functions that
// bridge Go closures to C function pointers.
//
// The trampoline mechanism works as follows: when a Go closure is registered
// (e.g., via [RegisterToolSanitizeRequestGuardrail]), it is stored in a
// global closure registry keyed by a monotonically increasing integer ID.
// That ID is passed as the void* user_data parameter to the C FFI. When the
// C side invokes the callback, the corresponding //export trampoline function
// is called, which looks up the closure by ID and invokes it with Go-native
// arguments. The goFreeTrampoline is called by the C side when the callback
// is deregistered, removing the closure from the registry.

package nemo_relay

/*
#include <stdint.h>
extern void nemo_relay_set_last_error_cause_ids(const uint64_t*, uintptr_t);
#include <stdbool.h>
#include <stdlib.h>

typedef struct FfiScopeHandle FfiScopeHandle;
typedef struct FfiToolHandle FfiToolHandle;
typedef struct FfiLLMHandle FfiLLMHandle;
typedef struct FfiLLMRequest FfiLLMRequest;
typedef struct FfiEvent FfiEvent;
typedef struct FfiLlmSanitizeRequestCodec FfiLlmSanitizeRequestCodec;
typedef struct FfiLlmSanitizeResponseCodec FfiLlmSanitizeResponseCodec;
typedef struct NemoRelayLlmSanitizeRequestContext {
	uint32_t codec_kind;
	const char* codec_id;
	const FfiLlmSanitizeRequestCodec* codec;
} NemoRelayLlmSanitizeRequestContext;
typedef struct NemoRelayLlmSanitizeResponseContext {
	uint32_t codec_kind;
	const char* codec_id;
	const FfiLlmSanitizeResponseCodec* codec;
} NemoRelayLlmSanitizeResponseContext;
typedef NemoRelayLlmSanitizeRequestContext NemoRelayLlmRequestContext;
typedef NemoRelayLlmSanitizeResponseContext NemoRelayLlmResponseContext;
typedef struct FfiLlmOptimizationRecorder FfiLlmOptimizationRecorder;
typedef struct NemoRelayLlmExecutionContext { const char* execution_context_json;
	NemoRelayLlmRequestContext request_codec;
	const NemoRelayLlmResponseContext* response_codec; const FfiLlmOptimizationRecorder* optimization_recorder;
} NemoRelayLlmExecutionContext;

extern int32_t nemo_relay_llm_handle_retain_optimization_recorder(const FfiLLMHandle*, FfiLlmOptimizationRecorder**);
extern FfiLlmOptimizationRecorder* nemo_relay_llm_optimization_recorder_retain(const FfiLlmOptimizationRecorder*);
extern void nemo_relay_llm_optimization_recorder_free(FfiLlmOptimizationRecorder*);
extern int32_t nemo_relay_llm_optimization_record(const FfiLlmOptimizationRecorder*, const char*, bool*);

typedef struct FfiLlmStreamSource FfiLlmStreamSource;
typedef struct FfiLlmStreamContinuation FfiLlmStreamContinuation;
extern void* nemo_relay_stream_continuation_callback_data(const FfiLlmStreamContinuation*);
extern FfiLlmStreamContinuation* nemo_relay_stream_continuation_retain(const FfiLlmStreamContinuation*);
extern FfiLlmStreamSource* nemo_relay_stream_continuation_call(const FfiLlmStreamContinuation*, const char*);
extern void nemo_relay_stream_continuation_free(FfiLlmStreamContinuation*);
typedef FfiLlmStreamSource* (*NemoRelayLlmStreamExecCb)(void*, const char*);
typedef FfiLlmStreamSource* (*NemoRelayLlmStreamExecNextFn)(const char*, void*);
typedef FfiLlmStreamSource* (*NemoRelayLlmStreamExecInterceptCb)(void*, const char*, const char*, NemoRelayLlmExecutionContext, NemoRelayLlmStreamExecNextFn, void*);
typedef void (*NemoRelayFreeFn)(void* user_data);
typedef char* (*NemoRelayToolSanitizeFn)(void* user_data, const char* name, const char* args_json);
typedef char* (*NemoRelayToolConditionalFn)(void* user_data, const char* name, const char* args_json);
typedef char* (*NemoRelayToolExecFn)(void* user_data, const char* args_json);
typedef FfiLLMRequest* (*NemoRelayLlmSanitizeRequestCb)(void* user_data, const FfiLLMRequest* request, NemoRelayLlmSanitizeRequestContext context);
typedef char* (*NemoRelayLlmConditionalCb)(void* user_data, const FfiLLMRequest* request);
typedef char* (*NemoRelayLlmExecFn)(void* user_data, const char* native_json);
typedef char* (*NemoRelayLlmSanitizeResponseCb)(void* user_data, const char* response_json, NemoRelayLlmSanitizeResponseContext context);
typedef void (*NemoRelayEventSubscriberFn)(void* user_data, const FfiEvent* event);
typedef char* (*NemoRelayEventMetadataInjectorFn)(void* user_data, const FfiEvent* event);
typedef char* (*NemoRelayEventSanitizeFn)(void* user_data, const FfiEvent* event, const char* fields_json);
typedef struct FfiPluginContext FfiPluginContext;

// Middleware chain next function types
typedef char* (*NemoRelayToolExecNextFn)(const char* args_json, void* next_ctx);
typedef char* (*NemoRelayToolExecInterceptCb)(void* user_data, const char* context_json, NemoRelayToolExecNextFn next_fn, void* next_ctx);
typedef char* (*NemoRelayLlmExecNextFn)(const char* native_json, void* next_ctx);
typedef char* (*NemoRelayLlmExecInterceptCb)(void* user_data, const char* name, const char* native_json, NemoRelayLlmExecutionContext context, NemoRelayLlmExecNextFn next_fn, void* next_ctx);

// Helper to call the tool exec next function pointer from Go
static inline char* callToolExecNext(NemoRelayToolExecNextFn next_fn, const char* args_json, void* next_ctx) {
	return next_fn(args_json, next_ctx);
}

// Helper to call the LLM exec next function pointer from Go
static inline char* callLlmExecNext(NemoRelayLlmExecNextFn next_fn, const char* native_json, void* next_ctx) {
	return next_fn(native_json, next_ctx);
}

// LLMRequest accessors (also declared in types.go, needed here for trampolines)
extern FfiLLMRequest* nemo_relay_llm_request_new(const char* headers_json, const char* content_json);
extern void nemo_relay_llm_request_free(FfiLLMRequest* request);
extern char* nemo_relay_llm_request_headers(const FfiLLMRequest* ptr);
extern char* nemo_relay_llm_request_content(const FfiLLMRequest* ptr);
extern void nemo_relay_string_free(char* ptr);
extern void nemo_relay_set_last_error_message(const char* msg);
extern char* nemo_relay_llm_sanitize_request_codec_decode(const FfiLlmSanitizeRequestCodec*, const FfiLLMRequest*);
extern FfiLLMRequest* nemo_relay_llm_sanitize_request_codec_encode(const FfiLlmSanitizeRequestCodec*, const char*, const FfiLLMRequest*);
extern char* nemo_relay_llm_sanitize_response_codec_decode(const FfiLlmSanitizeResponseCodec*, const char*);

// Codec callback typedefs (kept for trampoline use at execute time)
typedef char* (*NemoRelayCodecDecodeCb)(void* user_data, const FfiLLMRequest* request);
typedef char* (*NemoRelayCodecEncodeCb)(void* user_data, const char* annotated_json, const FfiLLMRequest* original_request);
typedef NemoRelayCodecDecodeCb NemoRelayCodecDecodeFn;
typedef NemoRelayCodecEncodeCb NemoRelayCodecEncodeFn;
static inline FfiLlmStreamSource* callLlmStreamNext(NemoRelayLlmStreamExecNextFn next, const char* request, void* context) { return next(request, context); }
extern char* nemo_relay_string_clone(const char*);
*/
import "C"

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
	"weak"
)

// ---------------------------------------------------------------------------
// Global closure registry: maps integer IDs to Go closures.
// The ID is passed as void* user_data to C callbacks.
// ---------------------------------------------------------------------------

var errEventMetadataInjectorCallbackNil = errors.New("event metadata injector callback is nil")
var errConditionalMiddlewareGuardrailCallbackNil = errors.New("conditional middleware guardrail callback is nil")

var (
	closureRegistryMu sync.Mutex
	closureRegistry   = make(map[uintptr]interface{})
	closureNextID     atomic.Uint64
	closureTokenAlloc = func() unsafe.Pointer {
		return C.malloc(C.size_t(unsafe.Sizeof(uintptr(0))))
	}
)

func setLastErrorMessage(msg string) {
	cMsg := C.CString(msg)
	defer C.free(unsafe.Pointer(cMsg))
	C.nemo_relay_set_last_error_message(cMsg)
}

func setCallbackError(err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	setLastErrorMessage(err.Error())
	var failure *callbackFailure
	if errors.As(err, &failure) {
		C.nemo_relay_set_last_error_cause_ids((*C.uint64_t)(unsafe.Pointer(unsafe.SliceData(failure.ids))), C.uintptr_t(len(failure.ids)))
	}
}

const nemoRelayStatusInternal C.int32_t = 5

func recoverCallbackPanic(kind string, onPanic func()) {
	if r := recover(); r != nil {
		setLastErrorMessage(fmt.Sprintf("%s callback panicked: %v", kind, r))
		if onPanic != nil {
			onPanic()
		}
	}
}

func registerStreamCallbacks(callbacks *streamCallbacks) unsafe.Pointer {
	return registerClosure(weak.Make(callbacks))
}

func lookupStreamCallbacks(userData unsafe.Pointer) *streamCallbacks {
	return lookupClosure(userData).(weak.Pointer[streamCallbacks]).Value()
}

// registerClosure stores fn in the global registry and returns an
// unsafe.Pointer that encodes the registry key. The returned pointer is
// suitable for passing as void* user_data to C callbacks.
func registerClosure(fn interface{}) unsafe.Pointer {
	id := uintptr(closureNextID.Add(1))
	closureRegistryMu.Lock()
	closureRegistry[id] = fn
	closureRegistryMu.Unlock()

	// Allocate the callback token in C-owned memory so we don't pass a Go
	// pointer through C and can release it explicitly on deregistration.
	p := (*uintptr)(closureTokenAlloc())
	if p == nil {
		panic("nemo_relay: failed to allocate callback token")
	}
	*p = id
	return unsafe.Pointer(p)
}

func closureID(userData unsafe.Pointer) uintptr {
	return *(*uintptr)(userData)
}

func lookupClosure(userData unsafe.Pointer) interface{} {
	id := closureID(userData)
	closureRegistryMu.Lock()
	fn := closureRegistry[id]
	closureRegistryMu.Unlock()
	return fn
}

func unregisterClosure(userData unsafe.Pointer) {
	id := closureID(userData)
	closureRegistryMu.Lock()
	delete(closureRegistry, id)
	closureRegistryMu.Unlock()
	C.free(userData)
}

// ---------------------------------------------------------------------------
// Go callback type definitions
// ---------------------------------------------------------------------------

// ToolSanitizeFunc is a callback that receives a tool name and its arguments
// as JSON, and returns the (possibly modified) arguments. It is used by both
// sanitize guardrails and request intercepts for tools.
type ToolSanitizeFunc func(name string, args json.RawMessage) json.RawMessage

// ToolConditionalFunc is a callback that decides whether a tool call should
// proceed. It returns nil to allow execution, or a non-nil pointer to an error
// message string to reject the call.
type ToolConditionalFunc func(name string, args json.RawMessage) *string

// ConditionalMiddlewareGuardrailFunc decides whether one matching global
// runtime registration remains eligible. A nil reason enables the target.
type ConditionalMiddlewareGuardrailFunc func(kinds []RuntimeRegistrationKind, registrationName string) *string

// ToolExecutionFunc is a callback that executes a tool call, receiving the
// arguments as JSON and returning the canonical result or an error.
type ToolExecutionFunc func(args json.RawMessage) (ToolExecutionResult, error)

// ToolExecutionInterceptFunc is a callback for tool execution intercepts
// following the middleware chain pattern. It receives the full call context and
// a `next` function. Call `next` to invoke the next intercept in the chain
// (or the original tool implementation if this is the innermost intercept).
// Skip calling `next` to short-circuit the chain entirely. The callback returns
// the canonical outcome containing the tool result, optional annotation, and
// any pending marks.
// ToolExecutionContext is the per-call context delivered to a tool execution
// intercept. ToolCallID is the provider-issued correlation identifier recorded
// on the managed tool call. It is nil when the call did not record one and may
// point to an empty string when the caller explicitly supplied one. It lets an
// intercept that completes execution without invoking the remaining chain
// associate its result with the originating tool call.
//
// ExecutionContext is an optional application-owned JSON object, separate from
// Args and event metadata. It is nil when omitted. Altering this callback value
// does not alter the context held by later middleware.
//
// New fields may be added, so callers must not rely on this struct being
// exhaustive.
type ToolExecutionContext struct {
	ExecutionContext *ApplicationExecutionContext `json:"execution_context,omitempty"`
	ToolName         string                       `json:"tool_name"`
	Args             json.RawMessage              `json:"args"`
	ToolCallID       *string                      `json:"tool_call_id,omitempty"`
}

// ToolExecutionInterceptFunc is a callback for tool execution intercepts
// that receives the full call context instead of only the arguments. Call
// `next` with the arguments to invoke the next intercept in the chain (or the
// original tool implementation), or skip calling it to short-circuit.
type ToolExecutionInterceptFunc func(ctx ToolExecutionContext, next func(json.RawMessage) (ToolExecutionResult, error)) (ToolExecutionInterceptOutcome, error)

// LLMCodecKind identifies the active codec state supplied to a sanitizer.
type LLMCodecKind string

const (
	// LLMCodecNone means no codec was active.
	LLMCodecNone LLMCodecKind = "none"
	// LLMCodecBuiltin means a Relay built-in codec was active.
	LLMCodecBuiltin LLMCodecKind = "builtin"
	// LLMCodecRuntime means a runtime-registered codec was active.
	LLMCodecRuntime LLMCodecKind = "runtime"
	// LLMCodecOpaque means an active codec has no registered identity.
	LLMCodecOpaque LLMCodecKind = "opaque"
)

// LLMCodec identifies the codec active for one managed LLM sanitizer callback.
// ID is present for built-in and runtime codec identities.
type LLMCodec struct {
	CodecKind LLMCodecKind
	CodecID   *string
}

// LLMSanitizeRequestContext provides request codec context to sanitizer callbacks.
type LLMSanitizeRequestContext struct {
	Codec    LLMCodec
	resolved *LLMRequestSanitizeCodec
}

// LLMRequestContext is the request codec context exposed to execution intercepts.
type LLMRequestContext = LLMSanitizeRequestContext

// ResolveCodec returns the active callback-scoped request codec, if any.
func (context LLMSanitizeRequestContext) ResolveCodec() *LLMRequestSanitizeCodec {
	return context.resolved
}

// LLMSanitizeResponseContext provides response codec context to sanitizer callbacks.
type LLMSanitizeResponseContext struct {
	Codec    LLMCodec
	resolved *LLMResponseSanitizeCodec
}

// LLMResponseContext is the response codec context exposed to execution intercepts.
type LLMResponseContext = LLMSanitizeResponseContext

// LLMExecutionContext gives an LLM execution intercept access to codecs and
// optimization recording for the current call. RequestCodec is always present.
// ResponseCodec is available for unary execution and nil for streaming execution.
// All capabilities expire when the callback returns.
type LLMExecutionContext struct {
	ExecutionContext *LLMApplicationExecutionContext
	// SONAR_IGNORE_START: Callback capabilities retain the invocation context only until the callback expires.
	callContext context.Context
	// SONAR_IGNORE_END
	recorder      unsafe.Pointer
	invocation    *llmSanitizeCodecInvocation
	RequestCodec  LLMRequestContext
	ResponseCodec *LLMResponseContext
}

// ResolveCodec returns the active callback-scoped response codec, if any.
func (context LLMSanitizeResponseContext) ResolveCodec() *LLMResponseSanitizeCodec {
	return context.resolved
}

// ErrLLMCodecExpired is returned when a callback-scoped codec capability is
// used after its sanitizer or execution callback has returned.
var ErrLLMCodecExpired = errors.New("LLM codec capability is no longer active")

// ErrLLMSanitizeCodecExpired is retained as an alias for callers that already
// compare the sanitizer-specific error value.
var ErrLLMSanitizeCodecExpired = ErrLLMCodecExpired

type llmSanitizeCodecInvocation struct {
	mu     sync.RWMutex
	active bool
}

func newLLMSanitizeCodecInvocation() *llmSanitizeCodecInvocation {
	return &llmSanitizeCodecInvocation{active: true}
}

func (invocation *llmSanitizeCodecInvocation) acquire() (func(), error) {
	invocation.mu.RLock()
	if !invocation.active {
		invocation.mu.RUnlock()
		return nil, ErrLLMSanitizeCodecExpired
	}
	return invocation.mu.RUnlock, nil
}

func (invocation *llmSanitizeCodecInvocation) invalidate() {
	invocation.mu.Lock()
	invocation.active = false
	invocation.mu.Unlock()
}

// LLMRequestSanitizeCodec is a callback-scoped request codec capability.
type LLMRequestSanitizeCodec struct {
	ptr        unsafe.Pointer
	invocation *llmSanitizeCodecInvocation
}

// LLMResponseSanitizeCodec is a callback-scoped response codec capability.
type LLMResponseSanitizeCodec struct {
	ptr        unsafe.Pointer
	invocation *llmSanitizeCodecInvocation
}

func acquireLLMSanitizeCodec(
	ptr unsafe.Pointer,
	invocation *llmSanitizeCodecInvocation,
) (unsafe.Pointer, func(), error) {
	if ptr == nil || invocation == nil {
		return nil, nil, ErrLLMSanitizeCodecExpired
	}
	release, err := invocation.acquire()
	if err != nil {
		return nil, nil, err
	}
	return ptr, release, nil
}

// LLMRequestFunc sanitizes an emitted LLM request. It receives the request
// first and codec context second; returning omit true removes observability.
type LLMRequestFunc func(request LLMRequest, context LLMSanitizeRequestContext) (sanitized LLMRequest, omit bool)

// LLMResponseFunc sanitizes an emitted LLM response. It receives the response
// first and codec context second; returning omit true removes observability.
type LLMResponseFunc func(response json.RawMessage, context LLMSanitizeResponseContext) (sanitized json.RawMessage, omit bool)

// LLMConditionalFunc is a callback that decides whether an LLM call should
// proceed. It returns nil to allow execution, or a non-nil pointer to an error
// message string to reject the call.
type LLMConditionalFunc func(headers, content json.RawMessage) *string

// LLMExecutionFunc is a callback that executes an LLM call, receiving the
// serialized LLMRequest as JSON and returning the response JSON or an error.
type LLMExecutionFunc func(requestJSON json.RawMessage) (json.RawMessage, error)

// LLMExecutionInterceptFunc is a callback for LLM execution intercepts
// following the middleware chain pattern. It receives the serialized LLMRequest
// as JSON, the invocation's codec context, and a `next` function. Call `next`
// to invoke the next intercept in the chain (or the original LLM implementation
// if this is the innermost intercept). Skip calling `next` to short-circuit the
// chain entirely.
type LLMExecutionInterceptFunc func(requestJSON json.RawMessage, context LLMExecutionContext, next func(json.RawMessage) (json.RawMessage, error)) (json.RawMessage, error)

// CollectorFunc is a callback invoked with each intercepted chunk during a
// streaming LLM response. It is used to accumulate chunks on the Go side for
// aggregation. The chunk JSON is only valid for the duration of the call.
// It runs on a runtime worker thread. A returned error or panic ends the stream
// and is reported by [LlmStream.Next], or Close if it has not been delivered.
type CollectorFunc func(chunkJSON json.RawMessage) error

// FinalizerFunc is a callback invoked exactly once when a streaming LLM
// response is exhausted or closed. It takes no arguments and must
// return JSON representing the aggregated response (nil means JSON null). It
// runs on a runtime worker thread. An error, panic, or invalid JSON marks the
// LLM end event ERROR with a null response and is returned from [LlmStream.Close].
type FinalizerFunc func() (json.RawMessage, error)

// EventSubscriberFunc is a callback invoked for each lifecycle event emitted
// by the runtime. The concrete value is one of the event variant types that
// implement [Event]. The Go binding snapshots FFI event fields before invoking
// the callback, so it is safe to retain the event after the callback returns.
type EventSubscriberFunc func(event Event)

// EventMetadata contains flat metadata additions proposed by an injector.
// Relay validates keys and values and never overwrites metadata already present
// on the event.
type EventMetadata map[string]any

// EventMetadataInjectorFunc inspects an event and proposes metadata additions.
// Return nil metadata with a nil error for a valid no-op. Returning an error
// rejects this callback's additions without preventing event delivery.
type EventMetadataInjectorFunc func(event Event) (EventMetadata, error)

// EventSanitizeFields contains the observability fields an event sanitizer may replace.
//
// A sanitizer result replaces all three fields; it does not patch the input fields.
// Start with the provided fields and modify only the fields you intend to change.
// A zero-value json.RawMessage serializes as JSON null and clears its corresponding
// event field, so a newly constructed EventSanitizeFields clears every field left
// at its zero value.
type EventSanitizeFields struct {
	Data            json.RawMessage `json:"data"`
	CategoryProfile json.RawMessage `json:"category_profile"`
	Metadata        json.RawMessage `json:"metadata"`
}

// EventSanitizeFunc sanitizes mark or scope event observability fields.
type EventSanitizeFunc func(event Event, fields EventSanitizeFields) EventSanitizeFields

// CodecFunc is a bidirectional codec with decode and encode methods.
// Decode receives the full LLM request (headers + content) as JSON and returns
// the AnnotatedLLMRequest as JSON. Encode receives the annotated request JSON
// and the original request JSON, and returns the merged content JSON.
type CodecFunc struct {
	Decode func(headersJSON, contentJSON json.RawMessage) (json.RawMessage, error)
	Encode func(annotatedJSON json.RawMessage, originalHeadersJSON, originalContentJSON json.RawMessage) (json.RawMessage, error)
}

// Decode normalizes an opaque request through the active codec.
func (codec *LLMRequestSanitizeCodec) Decode(request LLMRequest) (json.RawMessage, error) {
	if codec == nil {
		return nil, ErrLLMSanitizeCodecExpired
	}
	ptr, release, err := acquireLLMSanitizeCodec(codec.ptr, codec.invocation)
	if err != nil {
		return nil, err
	}
	defer release()
	request = request.withDefaults()
	if !json.Valid(request.Headers) || !json.Valid(request.Content) {
		return nil, &RelayError{Code: StatusInvalidJSON, Message: "invalid LLM request JSON"}
	}
	cHeaders := C.CString(string(request.Headers))
	defer C.free(unsafe.Pointer(cHeaders))
	cContent := C.CString(string(request.Content))
	defer C.free(unsafe.Pointer(cContent))
	cRequest, err := callPointer(func() *C.FfiLLMRequest { return C.nemo_relay_llm_request_new(cHeaders, cContent) })
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_llm_request_free(cRequest)
	out, err := callPointer(func() *C.char {
		return C.nemo_relay_llm_sanitize_request_codec_decode((*C.FfiLlmSanitizeRequestCodec)(ptr), cRequest)
	})
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_string_free(out)
	return json.RawMessage(C.GoString(out)), nil
}

// Encode merges normalized changes onto the original opaque request.
func (codec *LLMRequestSanitizeCodec) Encode(annotated json.RawMessage, original LLMRequest) (LLMRequest, error) {
	if codec == nil {
		return LLMRequest{}, ErrLLMSanitizeCodecExpired
	}
	ptr, release, err := acquireLLMSanitizeCodec(codec.ptr, codec.invocation)
	if err != nil {
		return LLMRequest{}, err
	}
	defer release()
	original = original.withDefaults()
	if !json.Valid(original.Headers) || !json.Valid(original.Content) || !json.Valid(annotated) {
		return LLMRequest{}, &RelayError{Code: StatusInvalidJSON, Message: "invalid LLM codec input JSON"}
	}
	cHeaders := C.CString(string(original.Headers))
	defer C.free(unsafe.Pointer(cHeaders))
	cContent := C.CString(string(original.Content))
	defer C.free(unsafe.Pointer(cContent))
	cOriginal, err := callPointer(func() *C.FfiLLMRequest { return C.nemo_relay_llm_request_new(cHeaders, cContent) })
	if err != nil {
		return LLMRequest{}, err
	}
	defer C.nemo_relay_llm_request_free(cOriginal)
	cAnnotated := C.CString(string(annotated))
	defer C.free(unsafe.Pointer(cAnnotated))
	out, err := callPointer(func() *C.FfiLLMRequest {
		return C.nemo_relay_llm_sanitize_request_codec_encode((*C.FfiLlmSanitizeRequestCodec)(ptr), cAnnotated, cOriginal)
	})
	if err != nil {
		return LLMRequest{}, err
	}
	defer C.nemo_relay_llm_request_free(out)
	headers := C.nemo_relay_llm_request_headers(out)
	defer C.nemo_relay_string_free(headers)
	content := C.nemo_relay_llm_request_content(out)
	defer C.nemo_relay_string_free(content)
	return LLMRequest{Headers: json.RawMessage(C.GoString(headers)), Content: json.RawMessage(C.GoString(content))}, nil
}

// Decode normalizes an opaque response through the active codec.
func (codec *LLMResponseSanitizeCodec) Decode(response json.RawMessage) (json.RawMessage, error) {
	if codec == nil {
		return nil, ErrLLMSanitizeCodecExpired
	}
	ptr, release, err := acquireLLMSanitizeCodec(codec.ptr, codec.invocation)
	if err != nil {
		return nil, err
	}
	defer release()
	if !json.Valid(response) {
		return nil, &RelayError{Code: StatusInvalidJSON, Message: "invalid LLM response JSON"}
	}
	cResponse := C.CString(string(response))
	defer C.free(unsafe.Pointer(cResponse))
	out, err := callPointer(func() *C.char {
		return C.nemo_relay_llm_sanitize_response_codec_decode((*C.FfiLlmSanitizeResponseCodec)(ptr), cResponse)
	})
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_string_free(out)
	return json.RawMessage(C.GoString(out)), nil
}

// PendingMarkSpec describes a mark Relay materializes under a managed lifecycle.
type PendingMarkSpec struct {
	Name            string          `json:"name"`
	Category        *string         `json:"category,omitempty"`
	CategoryProfile json.RawMessage `json:"category_profile,omitempty"`
	Data            json.RawMessage `json:"data,omitempty"`
	DataSchema      *DataSchema     `json:"data_schema,omitempty"`
	Metadata        json.RawMessage `json:"metadata,omitempty"`
	Severity        LogSeverity     `json:"severity,omitempty"`
}

// LLMRequestInterceptOutcome is the canonical result of an LLM request intercept.
type LLMRequestInterceptOutcome struct {
	Request                   LLMRequest                    `json:"request"`
	AnnotatedRequest          json.RawMessage               `json:"annotated_request"`
	PendingMarks              []PendingMarkSpec             `json:"pending_marks"`
	OptimizationContributions []LLMOptimizationContribution `json:"optimization_contributions"`
}

// ToolExecutionResult is the canonical application-visible result of a tool
// execution. Result contains the protocol payload. Annotation carries optional
// Relay-adjacent metadata without changing that payload.
type ToolExecutionResult struct {
	Result     json.RawMessage `json:"result"`
	Annotation json.RawMessage `json:"annotation,omitempty"`
}

func normalizeToolExecutionAnnotation(annotation json.RawMessage) json.RawMessage {
	if bytes.Equal(bytes.TrimSpace(annotation), []byte("null")) {
		return nil
	}
	return annotation
}

func normalizeToolExecutionResult(result ToolExecutionResult) ToolExecutionResult {
	result.Annotation = normalizeToolExecutionAnnotation(result.Annotation)
	return result
}

func decodeToolExecutionResult(payload []byte) (ToolExecutionResult, error) {
	var result ToolExecutionResult
	if err := json.Unmarshal(payload, &result); err != nil {
		return ToolExecutionResult{}, err
	}
	if result.Result == nil {
		return ToolExecutionResult{}, errors.New("canonical tool execution result is missing required result field")
	}
	return normalizeToolExecutionResult(result), nil
}

// ToolExecutionInterceptOutcome is the canonical result of a tool execution
// intercept. Result and Annotation are passed to the remaining middleware and
// application. PendingMarks are Relay-owned lifecycle metadata emitted after
// the tool-end event and are not included in the application-visible result.
type ToolExecutionInterceptOutcome struct {
	Result       json.RawMessage   `json:"result"`
	Annotation   json.RawMessage   `json:"annotation,omitempty"`
	PendingMarks []PendingMarkSpec `json:"pending_marks"`
}

// LLMRequestInterceptFunc is a callback for LLM request intercepts. When
// annotatedJSON is non-nil, request.Content is read-only, request.Headers may
// be changed, and the returned annotation is authoritative for provider body
// content. Without an annotation, the full request is writable.
type LLMRequestInterceptFunc func(
	name string,
	request LLMRequest,
	annotatedJSON json.RawMessage,
) (LLMRequestInterceptOutcome, error)

func codecDecodePayload(codec *CodecFunc, headers, content json.RawMessage) (json.RawMessage, error) {
	return codec.Decode(headers, content)
}

func codecEncodePayload(codec *CodecFunc, annotated, originalHeaders, originalContent json.RawMessage) (json.RawMessage, error) {
	return codec.Encode(annotated, originalHeaders, originalContent)
}

func llmRequestInterceptPayload(
	fn LLMRequestInterceptFunc,
	name string,
	headers, content json.RawMessage,
	annotatedJSON json.RawMessage,
) (LLMRequestInterceptOutcome, error) {
	return fn(name, LLMRequest{Headers: headers, Content: content}, annotatedJSON)
}

func pluginValidatePayload(plugin Plugin, pluginConfigJSON json.RawMessage) (json.RawMessage, error) {
	var pluginConfig map[string]any
	if pluginConfigJSON != nil {
		if err := jsonUnmarshal(pluginConfigJSON, &pluginConfig); err != nil {
			return nil, err
		}
	}
	diagnostics, err := plugin.Validate(pluginConfig)
	if err != nil {
		return nil, err
	}
	if diagnostics == nil {
		diagnostics = []ConfigDiagnostic{}
	}
	return jsonMarshal(diagnostics)
}

func pluginRegisterPayload(plugin Plugin, pluginConfigJSON json.RawMessage, ctx *PluginContext) error {
	var pluginConfig map[string]any
	if pluginConfigJSON != nil {
		if err := jsonUnmarshal(pluginConfigJSON, &pluginConfig); err != nil {
			return err
		}
	}
	return plugin.Register(pluginConfig, ctx)
}

func codecDecodeCStringForTest(codec *CodecFunc, request LLMRequest) *C.char {
	result, err := codecDecodePayload(codec, request.Headers, request.Content)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return codecCallbackString(result)
}

func codecEncodeCStringForTest(codec *CodecFunc, annotated json.RawMessage, request LLMRequest) *C.char {
	result, err := codecEncodePayload(codec, annotated, request.Headers, request.Content)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return codecCallbackString(result)
}

func codecDecodeResultForTest(codec *CodecFunc, request LLMRequest) (json.RawMessage, error) {
	result, err := callPointer(func() *C.char { return codecDecodeCStringForTest(codec, request) })
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_string_free(result)
	return json.RawMessage(C.GoString(result)), nil
}

func codecEncodeResultForTest(codec *CodecFunc, annotated json.RawMessage, request LLMRequest) (json.RawMessage, error) {
	result, err := callPointer(func() *C.char { return codecEncodeCStringForTest(codec, annotated, request) })
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_string_free(result)
	return json.RawMessage(C.GoString(result)), nil
}

func pluginValidateCStringForTest(plugin Plugin, raw json.RawMessage) *C.char {
	payload, err := pluginValidatePayload(plugin, raw)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(payload))
}

func pluginRegisterStatusForTest(plugin Plugin, raw json.RawMessage, ctx *PluginContext) C.int32_t {
	if err := pluginRegisterPayload(plugin, raw, ctx); err != nil {
		setCallbackError(err)
		return 5
	}
	return 0
}

func pluginValidateResultForTest(plugin Plugin, raw json.RawMessage) (json.RawMessage, error) {
	result, err := callPointer(func() *C.char { return pluginValidateCStringForTest(plugin, raw) })
	if err != nil {
		return nil, err
	}
	defer C.nemo_relay_string_free(result)
	return json.RawMessage(C.GoString(result)), nil
}

func pluginRegisterErrorForTest(plugin Plugin, raw json.RawMessage, ctx *PluginContext) error {
	return callStatus(func() C.int32_t { return pluginRegisterStatusForTest(plugin, raw, ctx) })
}

// ---------------------------------------------------------------------------
// CGo trampoline functions (//export)
// These are called from C with the closure ID as user_data.
// ---------------------------------------------------------------------------

//export goToolSanitizeTrampoline
func goToolSanitizeTrampoline(userData unsafe.Pointer, name *C.char, argsJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("tool sanitize", func() { cResult = nil })
	fn := lookupClosure(userData).(ToolSanitizeFunc)
	goName := C.GoString(name)
	goArgs := json.RawMessage(C.GoString(argsJSON))
	result := fn(goName, goArgs)
	return relayCallbackString(string(result))
}

//export goToolConditionalTrampoline
func goToolConditionalTrampoline(userData unsafe.Pointer, name *C.char, argsJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("tool conditional guardrail", func() { cResult = nil })
	fn := lookupClosure(userData).(ToolConditionalFunc)
	goName := C.GoString(name)
	goArgs := json.RawMessage(C.GoString(argsJSON))
	result := fn(goName, goArgs)
	if result == nil {
		return nil
	}
	return relayCallbackString(*result)
}

//export goConditionalMiddlewareGuardrailTrampoline
func goConditionalMiddlewareGuardrailTrampoline(userData unsafe.Pointer, kindsJSON *C.char, registrationName *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("conditional middleware guardrail", func() { cResult = nil })
	fn := lookupClosure(userData).(ConditionalMiddlewareGuardrailFunc)
	var kinds []RuntimeRegistrationKind
	if err := json.Unmarshal([]byte(C.GoString(kindsJSON)), &kinds); err != nil {
		setCallbackError(err)
		return nil
	}
	reason := fn(kinds, C.GoString(registrationName))
	if reason == nil {
		return nil
	}
	return relayCallbackString(*reason)
}

//export goToolExecTrampoline
func goToolExecTrampoline(userData unsafe.Pointer, argsJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("tool execution", func() { cResult = nil })
	fn := lookupClosure(userData).(ToolExecutionFunc)
	goArgs := json.RawMessage(C.GoString(argsJSON))
	result, err := fn(goArgs)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	result = normalizeToolExecutionResult(result)
	resultJSON, err := jsonMarshal(result)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(resultJSON))
}

func logSubscriberPanic() {
	if r := recover(); r != nil {
		_ = Error("callbacks", "event subscriber callback panicked", map[string]any{"panic": fmt.Sprint(r)})
	}
}

//export goEventSubscriberTrampoline
func goEventSubscriberTrampoline(userData unsafe.Pointer, event *C.FfiEvent) {
	defer logSubscriberPanic()
	fn := lookupClosure(userData).(EventSubscriberFunc)
	goEvent := newEvent(event)
	fn(goEvent)
}

//export goEventMetadataInjectorTrampoline
func goEventMetadataInjectorTrampoline(userData unsafe.Pointer, event *C.FfiEvent) (cResult *C.char) {
	defer recoverCallbackPanic("event metadata injector", func() { cResult = nil })
	fn := lookupClosure(userData).(EventMetadataInjectorFunc)
	metadata, err := fn(newEvent(event))
	if err != nil {
		setCallbackError(err)
		return nil
	}
	if metadata == nil {
		metadata = EventMetadata{}
	}
	result, err := json.Marshal(metadata)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(result))
}

//export goEventSanitizeTrampoline
func goEventSanitizeTrampoline(userData unsafe.Pointer, event *C.FfiEvent, fieldsJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("event sanitizer", func() { cResult = nil })
	fn := lookupClosure(userData).(EventSanitizeFunc)
	var fields EventSanitizeFields
	if err := json.Unmarshal([]byte(C.GoString(fieldsJSON)), &fields); err != nil {
		setCallbackError(err)
		return nil
	}
	result, err := json.Marshal(fn(newEvent(event), fields))
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(result))
}

//export goFreeTrampoline
func goFreeTrampoline(userData unsafe.Pointer) {
	streamCallbackOwners.Delete(userData)
	unregisterClosure(userData)
}

//export goLlmRequestTrampoline
func goLlmRequestTrampoline(userData unsafe.Pointer, request *C.FfiLLMRequest, context C.NemoRelayLlmSanitizeRequestContext) (cResult *C.FfiLLMRequest) {
	defer recoverCallbackPanic("LLM request sanitizer", func() { cResult = nil })
	fn := lookupClosure(userData).(LLMRequestFunc)
	cHeaders := C.nemo_relay_llm_request_headers(request)
	cContent := C.nemo_relay_llm_request_content(request)
	defer C.nemo_relay_string_free(cHeaders)
	defer C.nemo_relay_string_free(cContent)
	invocation := newLLMSanitizeCodecInvocation()
	defer invocation.invalidate()
	sanitized, omit := fn(LLMRequest{
		Headers: json.RawMessage(C.GoString(cHeaders)),
		Content: json.RawMessage(C.GoString(cContent)),
	}, llmSanitizeRequestContextFromC(context, invocation))
	if omit {
		return nil
	}
	sanitized = sanitized.withDefaults()
	cHeaders = C.CString(string(sanitized.Headers))
	cContent = C.CString(string(sanitized.Content))
	defer C.free(unsafe.Pointer(cHeaders))
	defer C.free(unsafe.Pointer(cContent))
	return C.nemo_relay_llm_request_new(cHeaders, cContent)
}

func llmSanitizeRequestContextFromC(
	context C.NemoRelayLlmSanitizeRequestContext,
	invocation *llmSanitizeCodecInvocation,
) LLMSanitizeRequestContext {
	var codecID *string
	if context.codec_id != nil {
		id := C.GoString(context.codec_id)
		codecID = &id
	}
	result := LLMSanitizeRequestContext{Codec: llmCodecIdentity(uint32(context.codec_kind), codecID)}
	if context.codec != nil {
		result.resolved = &LLMRequestSanitizeCodec{
			ptr:        unsafe.Pointer(context.codec),
			invocation: invocation,
		}
	}
	return result
}

func llmCodecIdentity(codecKind uint32, codecID *string) LLMCodec {
	kind := LLMCodecOpaque
	switch codecKind {
	case 0:
		kind = LLMCodecNone
	case 1:
		kind = LLMCodecBuiltin
	case 2:
		kind = LLMCodecRuntime
	case 3:
		kind = LLMCodecOpaque
	}
	return LLMCodec{CodecKind: kind, CodecID: codecID}
}

//export goLlmResponseTrampoline
func goLlmResponseTrampoline(userData unsafe.Pointer, responseJSON *C.char, context C.NemoRelayLlmSanitizeResponseContext) (cResult *C.char) {
	defer recoverCallbackPanic("LLM response sanitizer", func() { cResult = nil })
	fn := lookupClosure(userData).(LLMResponseFunc)
	invocation := newLLMSanitizeCodecInvocation()
	defer invocation.invalidate()
	sanitized, omit := fn(
		json.RawMessage(C.GoString(responseJSON)),
		llmSanitizeResponseContextFromC(context, invocation),
	)
	if omit {
		return nil
	}
	return relayCallbackString(string(sanitized))
}

func llmSanitizeResponseContextFromC(
	context C.NemoRelayLlmSanitizeResponseContext,
	invocation *llmSanitizeCodecInvocation,
) LLMSanitizeResponseContext {
	var codecID *string
	if context.codec_id != nil {
		id := C.GoString(context.codec_id)
		codecID = &id
	}
	resolved := (*LLMResponseSanitizeCodec)(nil)
	if context.codec != nil {
		resolved = &LLMResponseSanitizeCodec{
			ptr:        unsafe.Pointer(context.codec),
			invocation: invocation,
		}
	}
	return LLMSanitizeResponseContext{
		Codec:    llmCodecIdentity(uint32(context.codec_kind), codecID),
		resolved: resolved,
	}
}

//export goLlmConditionalTrampoline
func goLlmConditionalTrampoline(userData unsafe.Pointer, request *C.FfiLLMRequest) (cResult *C.char) {
	defer recoverCallbackPanic("LLM conditional guardrail", func() { cResult = nil })
	fn := lookupClosure(userData).(LLMConditionalFunc)

	// Extract headers and content from the incoming FfiLLMRequest
	cHeaders := C.nemo_relay_llm_request_headers(request)
	cContent := C.nemo_relay_llm_request_content(request)
	goHeaders := json.RawMessage(C.GoString(cHeaders))
	goContent := json.RawMessage(C.GoString(cContent))
	C.nemo_relay_string_free(cHeaders)
	C.nemo_relay_string_free(cContent)

	result := fn(goHeaders, goContent)
	if result == nil {
		return nil
	}
	return relayCallbackString(*result)
}

//export goStreamCollectorTrampoline
func goStreamCollectorTrampoline(userData unsafe.Pointer, chunkJSON *C.char) (status C.int32_t) {
	defer recoverCallbackPanic("stream collector", func() { status = nemoRelayStatusInternal })
	callbacks := lookupStreamCallbacks(userData)
	if callbacks == nil {
		setLastErrorMessage("stream released before the collector ran")
		return nemoRelayStatusInternal
	}
	if err := callbacks.collector(json.RawMessage(C.GoString(chunkJSON))); err != nil {
		setCallbackError(callbacks.providerErrors.record(err))
		return nemoRelayStatusInternal
	}
	return 0
}

//export goStreamFinalizerTrampoline
func goStreamFinalizerTrampoline(userData unsafe.Pointer) (cResult *C.char) {
	defer recoverCallbackPanic("stream finalizer", func() { cResult = nil })
	callbacks := lookupStreamCallbacks(userData)
	if callbacks == nil {
		setLastErrorMessage("stream released before the finalizer ran")
		return nil
	}
	response, err := callbacks.finalizer()
	if err != nil {
		setCallbackError(callbacks.providerErrors.record(err))
		return nil
	}
	if response == nil {
		response = json.RawMessage(`null`)
	}
	return relayCallbackString(string(response))
}

//export goLlmExecTrampoline
func goLlmExecTrampoline(userData unsafe.Pointer, nativeJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("LLM execution", func() { cResult = nil })
	fn := lookupClosure(userData).(LLMExecutionFunc)
	goJSON := json.RawMessage(C.GoString(nativeJSON))

	result, err := fn(goJSON)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(result))
}

//export goToolExecInterceptTrampoline
func goToolExecInterceptTrampoline(userData unsafe.Pointer, contextJSON *C.char, nextFn C.NemoRelayToolExecNextFn, nextCtx unsafe.Pointer) (cResult *C.char) {
	defer recoverCallbackPanic("tool execution intercept", func() { cResult = nil })
	fn := lookupClosure(userData).(ToolExecutionInterceptFunc)
	var goContext ToolExecutionContext
	if err := json.Unmarshal([]byte(C.GoString(contextJSON)), &goContext); err != nil {
		setCallbackError(err)
		return nil
	}
	goNext := func(args json.RawMessage) (ToolExecutionResult, error) {
		cArgs := C.CString(string(args))
		defer C.free(unsafe.Pointer(cArgs))
		result, err := callPointer(func() *C.char { return C.callToolExecNext(nextFn, cArgs, nextCtx) })
		if err != nil {
			return ToolExecutionResult{}, err
		}
		defer C.nemo_relay_string_free(result)
		return decodeToolExecutionResult([]byte(C.GoString(result)))
	}
	outcome, err := fn(goContext, goNext)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	if outcome.PendingMarks == nil {
		outcome.PendingMarks = []PendingMarkSpec{}
	}
	outcome.Annotation = normalizeToolExecutionAnnotation(outcome.Annotation)
	outcomeJSON, err := jsonMarshal(outcome)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(outcomeJSON))
}

//export goLlmExecInterceptTrampoline
func goLlmExecInterceptTrampoline(userData unsafe.Pointer, name *C.char, nativeJSON *C.char, context C.NemoRelayLlmExecutionContext, nextFn C.NemoRelayLlmExecNextFn, nextCtx unsafe.Pointer) (cResult *C.char) {
	defer recoverCallbackPanic("LLM execution intercept", func() { cResult = nil })
	// Go intentionally omits the interceptor name from its public callback shape.
	_ = name
	fn := lookupClosure(userData).(LLMExecutionInterceptFunc)
	goJSON := json.RawMessage(C.GoString(nativeJSON))
	invocation := newLLMSanitizeCodecInvocation()
	defer invocation.invalidate()
	goContext := LLMExecutionContext{
		recorder: unsafe.Pointer(context.optimization_recorder), invocation: invocation,
		RequestCodec: llmSanitizeRequestContextFromC(context.request_codec, invocation),
	}
	if context.execution_context_json != nil {
		var application LLMApplicationExecutionContext
		if err := json.Unmarshal([]byte(C.GoString(context.execution_context_json)), &application); err != nil {
			setCallbackError(err)
			return nil
		}
		goContext.ExecutionContext = &application
	}
	if context.response_codec != nil {
		responseCodec := llmSanitizeResponseContextFromC(*context.response_codec, invocation)
		goContext.ResponseCodec = &responseCodec
	}

	goNext := func(reqJSON json.RawMessage) (json.RawMessage, error) {
		cJSON := C.CString(string(reqJSON))
		defer C.free(unsafe.Pointer(cJSON))

		result, err := callPointer(func() *C.char { return C.callLlmExecNext(nextFn, cJSON, nextCtx) })
		if err != nil {
			return nil, err
		}
		defer C.nemo_relay_string_free(result)
		return json.RawMessage(C.GoString(result)), nil
	}

	result, err := fn(goJSON, goContext, goNext)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return relayCallbackString(string(result))
}

//export goCodecDecodeTrampoline
func goCodecDecodeTrampoline(userData unsafe.Pointer, request *C.FfiLLMRequest) (cResult *C.char) {
	defer recoverCallbackPanic("codec decode", func() { cResult = nil })
	codec := requestCodecFunctions(lookupClosure(userData))
	return codecDecodeCStringForTest(codec, llmRequestValue(request))
}

//export goCodecEncodeTrampoline
func goCodecEncodeTrampoline(userData unsafe.Pointer, annotatedJSON *C.char, originalRequest *C.FfiLLMRequest) (cResult *C.char) {
	defer recoverCallbackPanic("codec encode", func() { cResult = nil })
	codec := requestCodecFunctions(lookupClosure(userData))
	goAnnotated := json.RawMessage(C.GoString(annotatedJSON))
	return codecEncodeCStringForTest(codec, goAnnotated, llmRequestValue(originalRequest))
}

//export goLlmRequestInterceptTrampoline
func goLlmRequestInterceptTrampoline(
	userData unsafe.Pointer, name *C.char, request *C.FfiLLMRequest,
	annotatedJSON *C.char, outOutcomeJSON **C.char,
) (status C.int32_t) {
	defer recoverCallbackPanic("LLM request intercept", func() { status = nemoRelayStatusInternal })
	fn := lookupClosure(userData).(LLMRequestInterceptFunc)
	goName := C.GoString(name)
	cHeaders := C.nemo_relay_llm_request_headers(request)
	cContent := C.nemo_relay_llm_request_content(request)
	goHeaders := json.RawMessage(C.GoString(cHeaders))
	goContent := json.RawMessage(C.GoString(cContent))
	C.nemo_relay_string_free(cHeaders)
	C.nemo_relay_string_free(cContent)
	var goAnnotated json.RawMessage
	if annotatedJSON != nil {
		goAnnotated = json.RawMessage(C.GoString(annotatedJSON))
	}
	outcome, err := llmRequestInterceptPayload(fn, goName, goHeaders, goContent, goAnnotated)
	if err != nil {
		setCallbackError(err)
		return 5 // NemoRelayStatus::Internal
	}
	if outcome.PendingMarks == nil {
		outcome.PendingMarks = []PendingMarkSpec{}
	}
	if outcome.OptimizationContributions == nil {
		outcome.OptimizationContributions = []LLMOptimizationContribution{}
	}
	outcomeJSON, err := jsonMarshal(outcome)
	if err != nil {
		setCallbackError(err)
		return 5
	}
	*outOutcomeJSON = relayCallbackString(string(outcomeJSON))
	return 0 // NemoRelayStatus::Ok
}

//export goPluginValidateTrampoline
func goPluginValidateTrampoline(userData unsafe.Pointer, pluginConfigJSON *C.char) (cResult *C.char) {
	defer recoverCallbackPanic("plugin validate", func() { cResult = nil })
	plugin := lookupClosure(userData).(Plugin)
	var raw json.RawMessage
	if pluginConfigJSON != nil {
		raw = json.RawMessage(C.GoString(pluginConfigJSON))
	}
	return pluginValidateCStringForTest(plugin, raw)
}

//export goPluginRegisterTrampoline
func goPluginRegisterTrampoline(userData unsafe.Pointer, pluginConfigJSON *C.char, ctx *C.FfiPluginContext) (status C.int32_t) {
	defer recoverCallbackPanic("plugin register", func() { status = nemoRelayStatusInternal })
	plugin := lookupClosure(userData).(Plugin)
	var raw json.RawMessage
	if pluginConfigJSON != nil {
		raw = json.RawMessage(C.GoString(pluginConfigJSON))
	}
	return pluginRegisterStatusForTest(plugin, raw, &PluginContext{ptr: ctx})
}

// RecordOptimizationContribution tries to record evidence for this managed
// call. The context is valid only until its execution-intercept callback returns.
// False means no recorder is active or the runtime rejected the contribution.
func (context LLMExecutionContext) RecordOptimizationContribution(contribution LLMOptimizationContribution) (bool, error) {
	if context.invocation == nil {
		return false, nil
	}
	release, err := context.invocation.acquire()
	if err != nil {
		return false, err
	}
	defer release()
	if context.recorder == nil {
		return false, nil
	}
	payload, err := json.Marshal(contribution)
	if err != nil {
		return false, err
	}
	input := C.CString(string(payload))
	defer C.free(unsafe.Pointer(input))
	var accepted C.bool
	err = callStatus(func() C.int32_t {
		return C.nemo_relay_llm_optimization_record((*C.FfiLlmOptimizationRecorder)(context.recorder), input, &accepted)
	})
	return bool(accepted), err
}

//export goCodecResponseDecodeTrampoline
func goCodecResponseDecodeTrampoline(userData unsafe.Pointer, response *C.char) (result *C.char) {
	defer recoverCallbackPanic("response codec decode", func() { result = nil })
	state := lookupClosure(userData)
	var decode ResponseCodecFunc
	switch state := state.(type) {
	case ResponseCodecFunc:
		decode = state
	case *customCodecCallbacks:
		decode = state.response
	}
	value, err := decode(json.RawMessage(C.GoString(response)))
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return codecCallbackString(value)
}

//export goLlmStreamExecTrampoline
func goLlmStreamExecTrampoline(data unsafe.Pointer, request *C.char) (result *C.FfiLlmStreamSource) {
	defer recoverCallbackPanic("LLM execution", func() { result = nil })
	factory := lookupClosure(data).(weak.Pointer[streamFactory]).Value()
	if factory == nil {
		setLastErrorMessage("stream released before provider opened")
		return nil
	}
	defer runtime.KeepAlive(factory)
	source, err := factory.fn(factory.ctx, json.RawMessage(C.GoString(request)))
	if err != nil {
		err = factory.sources.providerErrors.record(err)
		setCallbackError(err)
		return nil
	}
	result, err = foreignStreamSource(source, factory.ctx, factory.sources)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	return result
}

//export goLlmStreamInterceptTrampoline
func goLlmStreamInterceptTrampoline(data unsafe.Pointer, name *C.char, request *C.char, context C.NemoRelayLlmExecutionContext, next C.NemoRelayLlmStreamExecNextFn, nextContext unsafe.Pointer) (result *C.FfiLlmStreamSource) {
	defer recoverCallbackPanic("stream intercept", func() { result = nil })
	fn := lookupClosure(data).(LLMStreamExecutionInterceptFunc)
	callbackData := C.nemo_relay_stream_continuation_callback_data((*C.FfiLlmStreamContinuation)(nextContext))
	var sources *streamSources
	if owner, ok := streamCallbackOwners.Load(callbackData); ok {
		sources = owner.(weak.Pointer[streamSources]).Value()
		if sources == nil {
			setLastErrorMessage("stream source owner is no longer live")
			return nil
		}
	}
	defer runtime.KeepAlive(sources)
	callContext := backgroundContext()
	if sources != nil && sources.factory != nil {
		callContext = sources.factory.ctx
	}
	invocation := newLLMSanitizeCodecInvocation()
	defer invocation.invalidate()
	goContext := LLMExecutionContext{callContext: callContext, recorder: unsafe.Pointer(context.optimization_recorder), invocation: invocation, RequestCodec: llmSanitizeRequestContextFromC(context.request_codec, invocation)}
	if context.execution_context_json != nil {
		var application LLMApplicationExecutionContext
		if err := json.Unmarshal([]byte(C.GoString(context.execution_context_json)), &application); err != nil {
			setCallbackError(err)
			return nil
		}
		goContext.ExecutionContext = &application
	}
	retained, err := callPointer(func() *C.FfiLlmStreamContinuation {
		return C.nemo_relay_stream_continuation_retain((*C.FfiLlmStreamContinuation)(nextContext))
	})
	if err != nil {
		setCallbackError(err)
		return nil
	}
	continuation := &nativeStreamContinuation{ptr: retained}
	if sources != nil {
		continuation.capture = sources.providerErrors
	}
	continuation.cleanup = runtime.AddCleanup(continuation, releaseStreamContinuation, retained)
	transferred := false
	defer func() {
		if !transferred {
			continuation.close()
		}
	}()
	goNext := continuation.open

	source, err := fn(json.RawMessage(C.GoString(request)), goContext, goNext)
	if err != nil {
		if sources != nil {
			err = sources.providerErrors.record(err)
		}
		continuation.close()
		setCallbackError(err)
		return nil
	}
	if source == nil {
		setLastErrorMessage("stream source is nil")
		return nil
	}
	source = &continuationSource{LLMStreamSource: source, continuation: continuation}
	result, err = foreignStreamSource(source, callContext, sources)
	if err != nil {
		setCallbackError(err)
		return nil
	}
	transferred = true
	return result
}

func requestCodecFunctions(state any) *CodecFunc {
	switch state := state.(type) {
	case *CodecFunc:
		return state
	case *customCodecCallbacks:
		return state.request
	default:
		panic("invalid request codec callback state")
	}
}

// LLMOptimizationRecorder records optimization evidence for an LLM
// call. It can outlive the original handle or intercept callback. Close
// releases its native reference. Recording after the LLM call ends returns false.
type LLMOptimizationRecorder struct {
	mu  sync.RWMutex
	ptr *C.FfiLlmOptimizationRecorder
}

// RetainOptimizationRecorder keeps a recorder for use after this callback returns.
// Call it while the callback is active. Close the recorder when finished.
func (context LLMExecutionContext) RetainOptimizationRecorder() (*LLMOptimizationRecorder, error) {
	if context.invocation == nil {
		return nil, ErrLLMCodecExpired
	}
	release, err := context.invocation.acquire()
	if err != nil {
		return nil, err
	}
	defer release()
	ptr, err := callPointer(func() *C.FfiLlmOptimizationRecorder {
		return C.nemo_relay_llm_optimization_recorder_retain((*C.FfiLlmOptimizationRecorder)(context.recorder))
	})
	if err != nil {
		return nil, err
	}
	return newLLMOptimizationRecorder(ptr), nil
}

func newLLMOptimizationRecorder(ptr *C.FfiLlmOptimizationRecorder) *LLMOptimizationRecorder {
	recorder := &LLMOptimizationRecorder{ptr: ptr}
	runtime.SetFinalizer(recorder, func(r *LLMOptimizationRecorder) { _ = r.Close() })
	return recorder
}

// RetainOptimizationRecorder acquires an independent recorder for a manual LLM
// call. Close the recorder when finished. LlmCallEnd ends recording even if
// the recorder is still live. Later records return false without an error.
func (handle *LLMHandle) RetainOptimizationRecorder() (*LLMOptimizationRecorder, error) {
	defer runtime.KeepAlive(handle)
	var nativeHandle *C.FfiLLMHandle
	if handle != nil {
		nativeHandle = handle.ptr
	}
	var recorder *C.FfiLlmOptimizationRecorder
	if err := callStatus(func() C.int32_t {
		return C.nemo_relay_llm_handle_retain_optimization_recorder(nativeHandle, &recorder)
	}); err != nil {
		return nil, err
	}
	return newLLMOptimizationRecorder(recorder), nil
}

// RecordOptimizationContribution returns whether Relay accepted the record.
func (recorder *LLMOptimizationRecorder) RecordOptimizationContribution(contribution LLMOptimizationContribution) (bool, error) {
	if recorder == nil {
		return false, errors.New("recorder is closed")
	}
	recorder.mu.RLock()
	defer recorder.mu.RUnlock()
	if recorder.ptr == nil {
		return false, errors.New("recorder is closed")
	}
	payload, err := json.Marshal(contribution)
	if err != nil {
		return false, err
	}
	input := C.CString(string(payload))
	defer C.free(unsafe.Pointer(input))
	var accepted C.bool
	err = callStatus(func() C.int32_t { return C.nemo_relay_llm_optimization_record(recorder.ptr, input, &accepted) })
	return bool(accepted), err
}

// Close waits for active records to finish and releases the recorder handle.
// It is safe to call more than once.
func (recorder *LLMOptimizationRecorder) Close() error {
	if recorder == nil {
		return nil
	}
	recorder.mu.Lock()
	ptr := recorder.ptr
	recorder.ptr = nil
	recorder.mu.Unlock()
	if ptr != nil {
		C.nemo_relay_llm_optimization_recorder_free(ptr)
	}
	runtime.SetFinalizer(recorder, nil)
	return nil
}

type nativeStreamContinuation struct {
	capture *providerErrorCapture
	cleanup runtime.Cleanup
	mu      sync.RWMutex
	ptr     *C.FfiLlmStreamContinuation
}

func (c *nativeStreamContinuation) open(request json.RawMessage) (LLMStreamSource, error) {
	if !json.Valid(request) {
		return nil, &RelayError{Code: StatusInvalidJSON, Message: "invalid stream continuation request JSON"}
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.ptr == nil {
		return nil, errors.New("streaming continuation is closed")
	}
	input := C.CString(string(request))
	defer C.free(unsafe.Pointer(input))
	source, err := callPointer(func() *C.FfiLlmStreamSource { return C.nemo_relay_stream_continuation_call(c.ptr, input) })
	if err != nil {
		return nil, c.capture.restore(err)
	}
	return ownedStreamSource(source, c.capture), nil
}
func releaseStreamContinuation(ptr *C.FfiLlmStreamContinuation) {
	C.nemo_relay_stream_continuation_free(ptr)
}

func (c *nativeStreamContinuation) close() {
	defer runtime.KeepAlive(c)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ptr != nil {
		c.cleanup.Stop()
		C.nemo_relay_stream_continuation_free(c.ptr)
		c.ptr = nil
	}
}

type continuationSource struct {
	LLMStreamSource
	continuation *nativeStreamContinuation
}

func (s *continuationSource) Close() error {
	defer s.continuation.close()
	if s.LLMStreamSource == nil {
		return nil
	}
	return s.LLMStreamSource.Close()
}

// relayCallbackString allocates result strings with the native library's allocator.
func relayCallbackString(value string) *C.char {
	input := C.CString(value)
	defer C.free(unsafe.Pointer(input))
	return C.nemo_relay_string_clone(input)
}

func codecCallbackString(value json.RawMessage) *C.char {
	if !json.Valid(value) {
		setLastErrorMessage("codec callback returned invalid JSON")
		return nil
	}
	return relayCallbackString(string(value))
}

// OpenShellCheckFunc consumes canonical HookInput JSON and returns HookOutcome JSON.
type OpenShellCheckFunc func(input json.RawMessage) (json.RawMessage, error)

//export goOpenShellCheckTrampoline
func goOpenShellCheckTrampoline(userData unsafe.Pointer, input *C.char, output **C.char) (status C.int32_t) {
	defer recoverCallbackPanic("OpenShell check", func() { status = nemoRelayStatusInternal })
	check := lookupClosure(userData).(OpenShellCheckFunc)
	outcome, err := check(json.RawMessage(C.GoString(input)))
	if err != nil {
		setCallbackError(err)
		return nemoRelayStatusInternal
	}
	*output = relayCallbackString(string(outcome))
	return 0
}
