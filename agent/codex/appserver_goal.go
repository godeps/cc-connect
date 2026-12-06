package codex

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/godeps/cc-connect/core"
)

func goalHome(home string, env []string) string {
	if home == "" {
		home = os.Getenv("CODEX_HOME")
		for _, item := range env {
			if v, ok := strings.CutPrefix(item, "CODEX_HOME="); ok {
				home = v
			}
		}
	}
	if home == "" {
		if dir, err := os.UserHomeDir(); err == nil {
			home = filepath.Join(dir, ".codex")
		}
	}
	home, _ = filepath.Abs(home)
	return home
}

func goalScope(cli string, args []string, endpoint, work, home string, env []string) string {
	home = goalHome(home, env)
	work, _ = filepath.Abs(work)
	parts, _ := json.Marshal([]any{cli, args, endpoint, work, home})
	return fmt.Sprintf("%x", sha256.Sum256(parts))
}

// Lock the opaque thread ID inside the native storage namespace before a
// resume can start its scheduler. The OS releases the lock on bridge crashes.
func (s *appServerSession) acquireThreadLock(id string) error {
	dir := filepath.Join(s.lockHome, "cc-connect-thread-locks")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return fmt.Errorf("create Codex thread lock directory: %w", err)
	}
	path := filepath.Join(dir, fmt.Sprintf("%x.lock", sha256.Sum256([]byte(id))))
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	s.eventMu.Lock()
	defer s.eventMu.Unlock()
	if s.eventsClosed || !s.alive.Load() {
		_ = f.Close()
		return errors.New("codex transport already closed")
	}
	if err := lockGoalFile(f); err != nil {
		_ = f.Close()
		return fmt.Errorf("cannot acquire exclusive Codex thread attachment: %w", err)
	}
	s.threadLock = f
	return nil
}

func (s *appServerSession) releaseThreadLock() {
	if s.threadLock != nil {
		_ = s.threadLock.Close()
		s.threadLock = nil
	}
}

func (s *appServerSession) GoalSessionIdentity() core.GoalSessionIdentity {
	return core.GoalSessionIdentity{ThreadID: s.CurrentSessionID(), Scope: s.scope}
}

type threadGoal struct {
	Status    string `json:"status"`
	Objective string `json:"objective"`
}

type goalEnvelope struct {
	Goal *threadGoal `json:"goal"`
}

func (e *rpcError) Error() string { return strings.TrimSpace(e.Message) }

func definiteNoTurn(err error, operation string) bool {
	var rpc *rpcError
	return errors.As(err, &rpc) && rpc.Code == -32600 && rpc.Message == "no active turn to "+operation
}

func (a *Agent) SupportsGoalCommands() bool {
	a.mu.RLock()
	defer a.mu.RUnlock()
	return a.backend == "app_server"
}

func (s *appServerSession) GoalDetails() (string, error) {
	var v goalEnvelope
	version := s.observedGoalVersion()
	if err := s.request("thread/goal/get", map[string]any{"threadId": s.CurrentSessionID()}, &v); err != nil {
		return "", err
	}
	s.applyGoal(v.Goal, &version)
	data, err := json.Marshal(v.Goal)
	return string(data), err
}

func (s *appServerSession) GoalStatus() string {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.goalStatus
}

func (s *appServerSession) HasActiveTurn() bool {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.currentTurn != "" || (s.retry != nil && s.retry.wait != nil)
}

func (s *appServerSession) setTurnLocked(id string) {
	if s.currentTurn == id {
		return
	}
	if s.turnDone != nil {
		close(s.turnDone)
		s.turnDone = nil
	}
	s.currentTurn = id
	s.autonomous = id != "" && id != s.userTurn
	if id != "" {
		s.turnDone = make(chan struct{})
	}
}

func (s *appServerSession) activeTurnID() string {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.currentTurn
}

func (s *appServerSession) observedGoalVersion() uint64 {
	s.stateMu.Lock()
	defer s.stateMu.Unlock()
	return s.goalVersion
}

// A newer notification can arrive after the server has sent an RPC response
// and before the caller has resumed. Never overwrite that newer observation.
func (s *appServerSession) applyGoal(g *threadGoal, observed *uint64) {
	s.stateMu.Lock()
	if observed != nil && *observed != s.goalVersion {
		s.stateMu.Unlock()
		return
	}
	previous := s.goalStatus
	s.goalStatus = ""
	if g != nil {
		s.goalStatus = g.Status
	}
	s.goalVersion++
	if previous != s.goalStatus {
		s.deliver(core.Event{Type: core.EventGoalStatus, Content: s.goalStatus, SessionID: s.CurrentSessionID()})
	}
	s.stateMu.Unlock()
}

func (s *appServerSession) handleGoalNotification(method string, data json.RawMessage) {
	var v struct {
		goalEnvelope
		ThreadID string `json:"threadId"`
	}
	if json.Unmarshal(data, &v) != nil || !s.acceptsThreadNotification(method, v.ThreadID) {
		return
	}
	if method == "thread/goal/updated" && v.Goal == nil {
		return
	}
	s.applyGoal(v.Goal, nil)
}

func (s *appServerSession) refreshGoal() error {
	var v goalEnvelope
	version := s.observedGoalVersion()
	err := s.requestWithTimeout("thread/goal/get", map[string]any{"threadId": s.CurrentSessionID()}, &v, 8*time.Second)
	if err != nil {
		var rpc *rpcError
		if errors.As(err, &rpc) && (rpc.Code == -32601 || rpc.Message == "goals feature is disabled") {
			return nil
		}
		return err
	}
	s.applyGoal(v.Goal, &version)
	return nil
}

func (s *appServerSession) setGoal(status, objective string) error {
	params := map[string]any{"threadId": s.CurrentSessionID(), "status": status}
	if objective != "" {
		params["objective"] = objective
	}
	var v goalEnvelope
	version := s.observedGoalVersion()
	if err := s.request("thread/goal/set", params, &v); err != nil {
		return err
	}
	if v.Goal == nil {
		return errors.New("thread/goal/set returned no goal")
	}
	s.applyGoal(v.Goal, &version)
	return nil
}

// Pause the durable goal before interrupting the active turn. An idle goal can
// schedule a successor between the two operations if they run in reverse.
func (s *appServerSession) CancelTurn() error {
	s.turnMu.Lock()
	defer s.turnMu.Unlock()
	return s.cancelTurn()
}

func (s *appServerSession) cancelTurn() error {
	s.stateMu.Lock()
	s.clearRetryLocked()
	s.stateMu.Unlock()
	if s.GoalStatus() == "active" {
		if err := s.setGoal("paused", ""); err != nil {
			return fmt.Errorf("pause Codex goal: %w", err)
		}
	}
	if s.GoalStatus() == "active" {
		return errors.New("codex goal remains active after pause")
	}
	for {
		s.stateMu.Lock()
		turn, done := s.currentTurn, s.turnDone
		s.stateMu.Unlock()
		if turn == "" {
			return nil
		}
		params := map[string]any{"threadId": s.CurrentSessionID(), "turnId": turn}
		err := s.request("turn/interrupt", params, nil)
		if err != nil && !definiteNoTurn(err, "interrupt") {
			return fmt.Errorf("interrupt Codex turn: %w", err)
		}
		if done == nil {
			return nil
		}
		timer := time.NewTimer(8 * time.Second)
		select {
		case <-done:
			timer.Stop()
		case <-s.contextDone():
			timer.Stop()
			return s.contextErr()
		case <-timer.C:
			return fmt.Errorf("codex did not confirm interruption of turn %s", turn)
		}
	}
}

// Unknown slash commands normally pass through to the model. Preserve that
// behavior except for the explicit goal controls handled by the app-server.
func (s *appServerSession) sendGoalControl(input string) (bool, error) {
	line := strings.TrimSpace(input)
	if strings.HasPrefix(line, "[cc-connect sender_id=") {
		prefix, body, ok := strings.Cut(line, "\n")
		if ok && strings.HasSuffix(prefix, "]") {
			line = strings.TrimSpace(body)
		}
	}
	if line != "/goal" && !strings.HasPrefix(line, "/goal ") {
		return false, nil
	}
	arg := strings.TrimSpace(strings.TrimPrefix(line, "/goal"))
	switch arg {
	case "", "status", "show":
		data, err := s.GoalDetails()
		if err != nil {
			return true, err
		}
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: data, SessionID: s.CurrentSessionID()})
	case "pause":
		if err := s.cancelTurn(); err != nil {
			return true, err
		}
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: s.GoalStatus(), SessionID: s.CurrentSessionID()})
	case "clear":
		if err := s.cancelTurn(); err != nil {
			return true, err
		}
		v := s.observedGoalVersion()
		if err := s.request("thread/goal/clear", map[string]any{"threadId": s.CurrentSessionID()}, nil); err != nil {
			return true, err
		}
		s.applyGoal(nil, &v)
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: "cleared", SessionID: s.CurrentSessionID()})
	case "help":
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: "/goal <objective> | status | pause | resume | clear", SessionID: s.CurrentSessionID()})
	case "resume":
		if err := s.setGoal("active", ""); err != nil {
			return true, err
		}
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: s.GoalStatus(), SessionID: s.CurrentSessionID()})
	default:
		if err := s.setGoal("active", arg); err != nil {
			return true, err
		}
		s.deliver(core.Event{Type: core.EventResult, Done: true, Content: s.GoalStatus(), SessionID: s.CurrentSessionID()})
	}
	return true, nil
}
