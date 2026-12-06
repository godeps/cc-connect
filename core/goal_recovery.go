package core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type managedGoal struct {
	Identity      GoalSessionIdentity `json:"identity"`
	SessionKey    string              `json:"session_key"`
	BridgeSession string              `json:"bridge_session"`
	Platform      string              `json:"platform"`
	Workspace     string              `json:"workspace,omitempty"`
	WorkDir       string              `json:"work_dir,omitempty"`
	Paused        bool                `json:"paused,omitempty"`
	PausePending  bool                `json:"pause_pending,omitempty"`
}

type goalRecovery struct {
	mu      sync.Mutex
	path    string
	dirty   bool
	records map[string]managedGoal // interactive key to the bridge's owned thread
	running map[string]bool        // key presence owns recovery; value records a concurrent wakeup
}

func loadGoalRecovery(sessionStore string) *goalRecovery {
	g := &goalRecovery{records: make(map[string]managedGoal), running: make(map[string]bool)}
	if sessionStore == "" {
		return g
	}
	g.path = sessionStore + ".goals"
	data, err := os.ReadFile(g.path)
	if errors.Is(err, os.ErrNotExist) {
		return g
	}
	if err == nil {
		var records map[string]managedGoal
		if err = json.Unmarshal(data, &records); err == nil && records != nil {
			g.records = records
		}
	}
	if err != nil {
		slog.Error("load managed goals", "error", err)
	}
	return g
}

// saveLocked persists stop intent even when the backend pause fails. Keep the
// in-process decision on write failure so reconnect cannot undo the stop.
func (g *goalRecovery) saveLocked() error {
	if g.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(g.path), 0o700); err != nil {
		return fmt.Errorf("create managed goal store directory: %w", err)
	}
	data, err := json.Marshal(g.records)
	if err != nil {
		return fmt.Errorf("encode managed goals: %w", err)
	}
	if err := AtomicWriteFile(g.path, data, 0o600); err != nil {
		return fmt.Errorf("save managed goals: %w", err)
	}
	return nil
}

func (g *goalRecovery) lookup(key string) (managedGoal, bool) {
	if g == nil {
		return managedGoal{}, false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	record, ok := g.records[key]
	return record, ok
}

func (g *goalRecovery) update(key string, record managedGoal, remove bool) error {
	g.mu.Lock()
	defer g.mu.Unlock()
	old, exists := g.records[key]
	if remove {
		if !exists || old.Identity != record.Identity || old.BridgeSession != record.BridgeSession {
			return nil
		}
		delete(g.records, key)
	} else {
		if exists && old == record && !g.dirty {
			return nil
		}
		for owner, other := range g.records {
			if owner != key && other.Identity == record.Identity {
				return fmt.Errorf("goal thread already belongs to another bridge session")
			}
		}
		g.records[key] = record
	}
	err := g.saveLocked()
	g.dirty = err != nil
	return err
}

func (g *goalRecovery) routeKey(sessionKey, platform string) string {
	g.mu.Lock()
	defer g.mu.Unlock()
	var found string
	for key, record := range g.records {
		if record.SessionKey == sessionKey && record.Platform == platform {
			if found != "" {
				return ""
			}
			found = key
		}
	}
	return found
}

func (e *Engine) recoverGoalsForPlatform(p Platform) {
	e.goals.mu.Lock()
	var keys []string
	for key, record := range e.goals.records {
		if record.Platform == p.Name() && !record.Paused {
			keys = append(keys, key)
		}
	}
	e.goals.mu.Unlock()
	for _, key := range keys {
		e.scheduleGoalRecovery(key)
	}
}

func (e *Engine) scheduleGoalRecovery(key string) {
	e.goals.mu.Lock()
	record, ok := e.goals.records[key]
	if !ok || record.Paused || e.ctx.Err() != nil {
		e.goals.mu.Unlock()
		return
	}
	if _, running := e.goals.running[key]; running {
		e.goals.running[key] = true
		e.goals.mu.Unlock()
		return
	}
	e.goals.running[key] = false
	e.goals.mu.Unlock()
	go e.runGoalRecovery(key)
}

const (
	initialGoalRecoveryDelay = 250 * time.Millisecond
	maxGoalRecoveryDelay     = 30 * time.Second
)

func (e *Engine) runGoalRecovery(key string) {
	defer func() {
		e.goals.mu.Lock()
		woken := e.goals.running[key]
		delete(e.goals.running, key)
		e.goals.mu.Unlock()
		if woken {
			e.scheduleGoalRecovery(key)
		}
	}()
	delay := initialGoalRecoveryDelay
	for e.ctx.Err() == nil {
		record, ok := e.goals.lookup(key)
		if !ok || record.Paused {
			return
		}
		if !waitForGoalRecovery(e.ctx, delay) {
			return
		}
		run, retry, err := e.attachManagedGoal(key, record)
		if err != nil {
			slog.Warn("recover managed goal", "session", key, "error", err, "retry_in", delay)
		}
		if !retry {
			return
		}
		if run != nil {
			attached := time.Now()
			select {
			case <-e.ctx.Done():
				return
			case <-run.done:
			}
			if !run.disconnected {
				return
			}
			if time.Since(attached) >= maxGoalRecoveryDelay {
				delay = initialGoalRecoveryDelay
				continue
			}
		}
		delay *= 2
		if delay > maxGoalRecoveryDelay {
			delay = maxGoalRecoveryDelay
		}
	}
}

func waitForGoalRecovery(ctx context.Context, delay time.Duration) bool {
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func (e *Engine) attachManagedGoal(key string, record managedGoal) (*goalRuntime, bool, error) {
	p := e.lookupReadyPlatform(record.Platform)
	if p == nil {
		return nil, true, nil
	}
	router, ok := p.(ReplyContextReconstructor)
	if !ok {
		return nil, false, fmt.Errorf("platform %q cannot reconstruct the goal reply context", record.Platform)
	}
	replyCtx, err := router.ReconstructReplyCtx(record.SessionKey)
	if err != nil {
		return nil, true, fmt.Errorf("reconstruct goal reply context for platform %q: %w", record.Platform, err)
	}
	if replyCtx == nil {
		return nil, true, fmt.Errorf("platform %q returned an empty goal reply context", record.Platform)
	}

	agent, sessions := e.agent, e.sessions
	if record.Workspace != "" {
		agent, sessions, err = e.getOrCreateWorkspaceAgent(record.Workspace)
		if err != nil {
			return nil, true, err
		}
	}
	session := sessions.active(record.SessionKey)
	if session == nil || session.ID != record.BridgeSession || session.GetAgentSessionID() != record.Identity.ThreadID {
		return nil, false, nil
	}
	lockGen, locked := session.TryLock()
	if !locked {
		return nil, true, nil
	}

	closeSettled := e.lockInteractiveAfterClose(key)
	current, owned := e.goals.lookup(key)
	if current != record || !owned || e.ctx.Err() != nil || sessions.active(record.SessionKey) != session {
		e.interactiveMu.Unlock()
		session.UnlockWithoutUpdate(lockGen)
		return nil, false, nil
	}
	if !closeSettled || e.sessionResumeUnsafe(key, false) {
		e.interactiveMu.Unlock()
		session.UnlockWithoutUpdate(lockGen)
		return nil, false, errors.New("previous managed goal transport could not be confirmed closed")
	}
	state := e.getOrCreateInteractiveStateLocked(key, p, replyCtx, session, sessions, agent, record.SessionKey, record.Workspace, closeSettled)
	e.interactiveMu.Unlock()
	if state.goal == nil || state.goal.session == nil || !state.goal.session.Alive() {
		session.UnlockWithoutUpdate(lockGen)
		return nil, true, fmt.Errorf("exact goal attachment unavailable")
	}
	go e.drainGoalQueue(state, lockGen)
	return state.goal, true, nil
}

func (g *goalRecovery) ownedElsewhere(key, bridge, thread string) bool {
	if g == nil || thread == "" {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	for owner, record := range g.records {
		if (owner != key || record.BridgeSession != bridge) && record.Identity.ThreadID == thread {
			return true
		}
	}
	return false
}

func (e *Engine) resumeExactGoal(key string, agent Agent, record managedGoal, workspace string, p Platform, replyCtx any) (AgentSession, error) {
	if workspace != record.Workspace || record.WorkDir != "" && goalWorkDir(agent, workspace) != record.WorkDir {
		return nil, fmt.Errorf("managed goal workspace has changed")
	}
	resumer, ok := agent.(AgentGoalResumer)
	if !ok {
		return nil, fmt.Errorf("agent cannot attach to a managed goal")
	}
	as, err := resumer.ResumeGoalSession(e.ctx, record.Identity)
	if err != nil {
		return nil, fmt.Errorf("resume managed goal thread: %w", err)
	}
	identity, identified := as.(AgentGoalIdentityProvider)
	goal, goalCapable := as.(AgentGoalSession)
	if !goalCapable || !identified || as.CurrentSessionID() != record.Identity.ThreadID ||
		identity.GoalSessionIdentity() != record.Identity {
		e.closeAgentSessionWithTimeout(key, as, p, replyCtx)
		return nil, fmt.Errorf("agent returned a different managed goal identity")
	}
	if record.PausePending {
		// An offline stop can only save intent. Confirm it on an explicit
		// attachment before exposing native events or accepting new input.
		if err := goal.CancelTurn(); err != nil || activeGoal(goal.GoalStatus()) || goal.HasActiveTurn() {
			e.closeAgentSessionWithTimeout(key, as, p, replyCtx)
			if err == nil {
				err = errors.New("backend still executing after pause")
			}
			return nil, fmt.Errorf("confirm pending goal pause: %w", err)
		}
		record.PausePending = false
		if err := e.goals.update(key, record, false); err != nil {
			slog.Error("save confirmed goal pause", "session", key, "error", err)
		}
	}
	return as, nil
}

func goalWorkDir(agent Agent, workspace string) string {
	if info, ok := agent.(interface{ GetWorkDir() string }); ok {
		if dir := info.GetWorkDir(); dir != "" {
			workspace = dir
		}
	}
	if workspace != "" {
		if absolute, err := filepath.Abs(workspace); err == nil {
			return normalizeWorkspacePath(absolute)
		}
	}
	return workspace
}
