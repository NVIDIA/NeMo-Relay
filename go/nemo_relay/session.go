// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"encoding/json"
	"errors"
	"sync"
)

var (
	// ErrSessionBusy means Close must be retried after outstanding calls end.
	ErrSessionBusy = errors.New("session has outstanding calls")
	// ErrSessionClosed means the session has begun closing.
	ErrSessionClosed = errors.New("session is closing or closed")
	// ErrCallEnded means a session call has already ended.
	ErrCallEnded = errors.New("session call has already ended")
)

// Session owns an isolated scope for concurrent manual LLM calls. An idle
// session holds no OS thread. Create it with NewSession and do not copy it.
type Session struct {
	mu      sync.Mutex
	stack   *ScopeStack
	scope   *ScopeHandle
	active  int
	closing bool
}

// NewSession opens a session scope. Call Close after all its calls end.
func NewSession(name string, scopeType ScopeType, opts ...ScopeOption) (*Session, error) {
	stack, err := NewScopeStack()
	if err != nil {
		return nil, err
	}
	s := &Session{stack: stack}
	err = stack.runBound(func() error {
		var err error
		s.scope, err = pushScope(callStatus, name, scopeType, opts...)
		return err
	})
	if err != nil {
		stack.Close()
		return nil, err
	}
	return s, nil
}

// SessionCall is a manual LLM call started by a Session. Do not copy it.
type SessionCall struct {
	mu      sync.Mutex
	session *Session
	handle  *LLMHandle
}

// StartLLM records the start of a call under the session scope. The session
// supplies the call's parent. End the call from any goroutine.
func (s *Session) StartLLM(name string, request LLMRequest, opts ...LLMCallOption) (*SessionCall, error) {
	s.mu.Lock()
	if s.closing || s.stack == nil {
		s.mu.Unlock()
		return nil, ErrSessionClosed
	}
	s.active++
	s.mu.Unlock()

	var call *SessionCall
	defer func() {
		if call == nil {
			s.releaseCall()
		}
	}()
	var handle *LLMHandle
	err := s.stack.runBound(func() error {
		var err error
		// Limit capacity so appending cannot modify a caller's option slice.
		handle, err = LlmCall(name, request, append(opts[:len(opts):len(opts)], WithLLMParent(s.scope))...)
		return err
	})
	if err != nil {
		return nil, err
	}
	call = &SessionCall{session: s, handle: handle}
	return call, nil
}

func (s *Session) releaseCall() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.active--
}

// End records the response and releases the session's claim on this call.
// An invalid response can be corrected and retried.
func (c *SessionCall) End(response json.RawMessage, opts ...LLMCallOption) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.handle == nil {
		return ErrCallEnded
	}
	if err := LlmCallEnd(c.handle, response, opts...); err != nil {
		return err
	}
	c.handle = nil
	c.session.releaseCall()
	c.session = nil
	return nil
}

// Close stops new calls. If calls are outstanding, it returns ErrSessionBusy.
// Retry after ending them. Closing an already closed session succeeds.
func (s *Session) Close(opts ...ScopeEndOption) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closing = true
	if s.active != 0 {
		return ErrSessionBusy
	}
	if s.stack == nil {
		return nil
	}
	if err := s.stack.runBound(func() error { return popScope(s.scope, opts...) }); err != nil {
		return err
	}
	s.stack.Close()
	s.stack = nil
	s.scope = nil
	return nil
}
