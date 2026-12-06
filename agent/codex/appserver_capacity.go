package codex

import (
	"fmt"
	"time"

	"github.com/godeps/cc-connect/core"
)

// A replay is safe only for a confirmed local capacity rejection before any
// work or reply. Native autonomous goals use their own scheduler.
type appCapacityRetry struct {
	params      map[string]any
	attempts    int
	workStarted bool
	wait        chan struct{}
}

func (s *appServerSession) observeItem(turn string, item map[string]any) {
	if kind, _ := item["type"].(string); kind == "" || kind == "userMessage" {
		return
	}
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	if s.retry != nil && s.userTurn != "" && s.currentTurn == s.userTurn && (turn == "" || turn == s.userTurn) {
		s.retry.workStarted = true
	}
}

func (s *appServerSession) scheduleCapacityRetry(turn, message string) bool {
	if !isCodexCapacityError(message) {
		return false
	}
	s.stateMu.Lock()
	r := s.retry
	if r == nil || turn == "" || r.workStarted || turn != s.userTurn || turn != s.currentTurn || s.goalStatus == "active" || r.attempts >= len(codexCapacityRetryDelays) {
		s.stateMu.Unlock()
		return false
	}
	delay := codexCapacityRetryDelays[r.attempts]
	r.attempts++
	attempt := r.attempts
	wait := make(chan struct{})
	s.retireTurnLocked()
	r.wait = wait
	s.retry = r
	s.stateMu.Unlock()
	s.deliver(core.Event{Type: core.EventThinking, Content: capacityRetryNotice(attempt, len(codexCapacityRetryDelays), delay)})
	go s.retryCapacityTurn(r, wait, delay)
	return true
}

func (s *appServerSession) retryCapacityTurn(r *appCapacityRetry, wait chan struct{}, delay time.Duration) {
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-s.contextDone():
		return
	case <-wait:
		return
	case <-timer.C:
	}
	s.turnMu.Lock()
	defer s.turnMu.Unlock()
	s.stateMu.Lock()
	if s.retry != r || r.wait != wait {
		s.stateMu.Unlock()
		return
	}
	close(wait)
	r.wait = nil
	if s.currentTurn != "" || s.goalStatus == "active" {
		s.retry = nil
		s.stateMu.Unlock()
		s.deliver(appServerErrorEvent(fmt.Errorf("codex capacity retry superseded by a new turn")))
		return
	}
	s.stateMu.Unlock()
	if err := s.requestTurnStart(r); err != nil {
		s.stateMu.Lock()
		pending := s.retry == r
		if pending {
			s.retry = nil
		}
		s.stateMu.Unlock()
		if pending {
			s.deliver(appServerErrorEvent(fmt.Errorf("codex capacity retry: %w", err)))
		}
	}
}

func (s *appServerSession) clearRetryLocked() {
	if s.retry != nil && s.retry.wait != nil {
		close(s.retry.wait)
	}
	s.retry = nil
}
