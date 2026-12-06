package core

import (
	"errors"
	"fmt"
	"log/slog"
)

var errGoalSessionUnavailable = errors.New("goal session is disconnected")

// stopGoal records the stop request before calling the backend. This also
// fences recovery when /stop arrives during a reconnect delay.
func (e *Engine) stopGoal(key string, notifyQueued bool) (bool, error) {
	e.interactiveMu.Lock()
	state := e.interactiveStates[key]
	record, owned := e.goals.lookup(key)
	var g *goalRuntime
	if state != nil {
		g = state.goal
		if g != nil {
			owned = owned && record.BridgeSession == g.bridge.ID && record.Identity == g.record.Identity
		}
	}
	if g == nil {
		if !owned {
			e.interactiveMu.Unlock()
			return false, nil
		}
		if record.Paused && !record.PausePending {
			e.interactiveMu.Unlock()
			return true, nil
		}
		record.Paused, record.PausePending = true, true
		err := e.goals.update(key, record, false)
		e.interactiveMu.Unlock()
		return true, errors.Join(errGoalSessionUnavailable, err)
	}

	state.mu.Lock()
	if g.pausing || state.stopped {
		state.mu.Unlock()
		e.interactiveMu.Unlock()
		return true, errGoalSessionUnavailable
	}
	g.pausing = true
	g.stopEpoch++
	goal := activeGoal(g.session.GoalStatus()) || owned
	if !owned && goal {
		record = g.record
		owned = record.Identity.Scope != "" && record.Identity.ThreadID != "" &&
			g.bridge.GetAgentSessionID() == record.Identity.ThreadID
	}
	pending := state.pending
	state.pending = nil
	state.mu.Unlock()

	var saveErr error
	if owned {
		record.Paused, record.PausePending = true, true
		saveErr = e.goals.update(key, record, false)
	}
	e.interactiveMu.Unlock()
	if pending != nil {
		pending.resolve()
	}
	e.dropGoalInputs(state, notifyQueued)

	g.control.Lock()
	state.mu.Lock()
	as := state.agentSession
	state.mu.Unlock()
	err := errGoalSessionUnavailable
	if as != nil && as.Alive() {
		err = g.session.CancelTurn()
	}
	if err != nil && goal {
		state.mu.Lock()
		g.pausing = false
		g.hold = true
		g.pausePending = true
		g.enrolled = owned
		state.mu.Unlock()
		g.control.Unlock()
		e.dropGoalInputs(state, notifyQueued)
		return true, errors.Join(err, saveErr)
	}

	// A successful goal pause is durable on the backend. Retire this event
	// stream so any interrupted turn's tail cannot reach the next user turn.
	// Plain chats can also recover their conversation when CancelTurn fails.
	if owned && err == nil {
		record.PausePending = false
		saveErr = e.goals.update(key, record, false)
	}
	state.markStopped()
	g.control.Unlock()
	e.cleanupInteractiveState(key, state)
	e.hooks.Emit(HookEvent{Event: HookEventSessionEnded, SessionKey: key})
	return true, saveErr
}

func (e *Engine) dropGoalInputs(state *interactiveState, notify bool) {
	if notify {
		e.notifyDroppedQueuedMessages(state, fmt.Errorf("session cancelled"))
		return
	}
	state.mu.Lock()
	state.pendingMessages = nil
	state.mu.Unlock()
}

func (e *Engine) replyGoalStop(p Platform, replyCtx any, err error) {
	if err != nil {
		e.reply(p, replyCtx, e.i18n.Tf(MsgGoalStopFailed, err))
	} else {
		e.reply(p, replyCtx, e.i18n.T(MsgExecutionStopped))
	}
}

func (e *Engine) stopGoalFromCard(key string) bool {
	ok, err := e.stopGoal(key, true)
	if err == nil {
		return ok
	}
	e.interactiveMu.Lock()
	state := e.interactiveStates[key]
	e.interactiveMu.Unlock()
	if state != nil && state.goal != nil {
		state.mu.Lock()
		p, replyCtx := state.goal.platform, state.goal.replyCtx
		state.mu.Unlock()
		e.replyGoalStop(p, replyCtx, err)
	} else if record, exists := e.goals.lookup(key); exists {
		p := e.lookupReadyPlatform(record.Platform)
		if router, supported := p.(ReplyContextReconstructor); supported {
			if replyCtx, routeErr := router.ReconstructReplyCtx(record.SessionKey); routeErr == nil && replyCtx != nil {
				e.replyGoalStop(p, replyCtx, err)
				return ok
			}
		}
		slog.Warn("stop managed goal from card", "session", key, "error", err)
	}
	return ok
}
