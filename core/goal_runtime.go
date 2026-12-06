package core

import (
	"errors"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"time"
)

// A goal runtime has one backend event reader for the lifetime of the live
// attachment. Foreground subscribers only see their own turn's events.
type goalRuntime struct {
	key       string
	state     *interactiveState
	session   AgentGoalSession
	bridge    *Session
	sessions  *SessionManager
	record    managedGoal
	done      chan struct{}
	control   sync.Mutex // serializes Send and CancelTurn
	closeOnce sync.Once

	// Written by the reader before closing done.
	disconnected bool

	// Protected by state.mu.
	foreground    *goalForeground
	background    bool
	disconnecting bool
	pausing       bool
	hold          bool
	pausePending  bool
	stopEpoch     uint64
	enrolled      bool
	platform      Platform
	replyCtx      any
}

type goalForeground struct {
	events    chan Event
	done      chan struct{}
	input     queuedMessage
	action    string
	stopEpoch uint64
	accepted  bool
	retry     bool
}

func activeGoal(status string) bool { return strings.EqualFold(status, "active") }

func keepGoalSessionOpen(state *interactiveState) bool {
	goal, ok := state.agentSession.(AgentGoalSession)
	return ok && (goal.HasActiveTurn() || activeGoal(goal.GoalStatus()) ||
		(state.goal != nil && (state.goal.pausing || state.goal.foreground != nil || state.goal.background)))
}

func goalInputAction(content string) string {
	fields := strings.Fields(content)
	if len(fields) == 0 || fields[0] != "/goal" {
		return ""
	}
	if len(fields) == 1 {
		return "query"
	}
	args := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(content), "/goal"))
	switch args {
	case "status", "show", "help":
		return "query"
	case "pause", "clear":
		return args
	default:
		return "activate"
	}
}

func (e *Engine) startGoalReader(state *interactiveState, key, sessionKey string, session *Session, sessions *SessionManager, workspace string) {
	as, ok := state.agentSession.(AgentGoalSession)
	if !ok {
		return
	}
	record := managedGoal{
		SessionKey: sessionKey, BridgeSession: session.ID, Workspace: workspace,
		WorkDir: goalWorkDir(state.agent, workspace), Platform: state.platform.Name(),
	}
	if identity, ok := as.(AgentGoalIdentityProvider); ok {
		record.Identity = identity.GoalSessionIdentity()
	}
	g := &goalRuntime{
		key: key, state: state, session: as, bridge: session,
		sessions: sessions, record: record, done: make(chan struct{}),
		platform: state.platform, replyCtx: state.replyCtx,
	}
	if old, ok := e.goals.lookup(key); ok && old.Identity == record.Identity && old.BridgeSession == record.BridgeSession {
		g.enrolled = true
		g.hold = old.Paused
		g.pausePending = old.PausePending
	}
	state.goal = g
	state.eventsNeedResync = false
	go e.readGoalEvents(g, state.agentSession.Events())
}

func (e *Engine) readGoalEvents(g *goalRuntime, events <-chan Event) {
	defer close(g.done)
	e.syncGoalRecord(g)
	state := g.state
	stop := state.stopSignal()
	var textParts []string
	var p Platform
	var replyCtx any
	for {
		select {
		case <-e.ctx.Done():
			return
		case <-stop:
			return
		case event, ok := <-events:
			if !ok {
				g.disconnected = e.goalDisconnected(g)
				return
			}
			if event.Type == EventGoalStatus {
				e.syncGoalRecord(g)
				e.scheduleAgentSessionIdleClose(g.key, state)
				e.kickGoalQueue(g)
				continue
			}

			state.mu.Lock()
			fg := g.foreground
			state.mu.Unlock()
			if fg != nil && !event.Autonomous {
				select {
				case fg.events <- event:
					continue
				case <-fg.done:
					// The foreground turn finished before taking this event.
					continue
				case <-stop:
					return
				case <-e.ctx.Done():
					return
				}
			}
			state.mu.Lock()
			if !g.background {
				p, replyCtx = g.platform, g.replyCtx
				g.background = true
			}
			state.mu.Unlock()
			e.cancelAgentSessionIdleClose(state)
			e.syncGoalRecord(g)
			if e.relayGoalBackgroundEvent(g, p, replyCtx, &textParts, event) {
				state.mu.Lock()
				g.background = false
				state.mu.Unlock()
				e.scheduleAgentSessionIdleClose(g.key, state)
				e.kickGoalQueue(g)
			}
		}
	}
}

func (e *Engine) relayGoalBackgroundEvent(g *goalRuntime, p Platform, replyCtx any, parts *[]string, event Event) bool {
	switch event.Type {
	case EventText:
		*parts = append(*parts, event.Content)
	case EventResult:
		if !event.Done {
			return false
		}
		content := event.Content
		if content == "" {
			content = strings.Join(*parts, "")
		}
		*parts = nil
		if content != "" {
			g.bridge.AddHistory("assistant", content)
			g.sessions.Save()
			if text, _ := stripTrailingSilent(content); !isSilentReply(content) && strings.TrimSpace(text) != "" {
				for _, chunk := range SplitMessageCodeFenceAware(text, maxPlatformMessageLen) {
					e.sendForWorkspace(p, replyCtx, chunk, g.record.WorkDir)
				}
			}
		}
		return true
	case EventError:
		*parts = nil
		if event.Error != nil {
			userMsg, _ := e.agentErrorReply(event.Error)
			e.send(p, replyCtx, userMsg)
		}
		return true
	case EventModelSwitch:
		e.relayModelSwitch(p, replyCtx, g.key, event.ModelSwitch)
	case EventPermissionRequest:
		g.state.mu.Lock()
		autoApprove := g.state.approveAll
		g.state.mu.Unlock()
		decision := PermissionResult{Behavior: "deny", Message: "denied: no active user turn"}
		if autoApprove {
			decision = PermissionResult{Behavior: "allow", UpdatedInput: event.ToolInputRaw}
		}
		if err := g.session.RespondPermission(event.RequestID, decision); err != nil {
			slog.Warn("respond to autonomous goal permission", "session", g.key, "error", err)
		}
		if !autoApprove {
			e.send(p, replyCtx, e.i18n.Tf(MsgBackgroundAutoDenied, event.ToolName))
		}
	}
	return false
}

// syncGoalRecord enrolls only an explicit, accepted activation from the
// bridge. Merely attaching a thread with an active goal is not enrollment.
func (e *Engine) syncGoalRecord(g *goalRuntime) {
	state := g.state
	state.mu.Lock()
	defer state.mu.Unlock()
	if state.stopped || g.pausing || e.ctx.Err() != nil {
		return
	}
	status := strings.ToLower(g.session.GoalStatus())
	fg := g.foreground
	if fg != nil && fg.accepted && fg.action == "activate" && fg.stopEpoch == g.stopEpoch && status == "active" {
		g.hold = false
		g.pausePending = false
		g.enrolled = true
	}
	if !g.enrolled || g.record.Identity.ThreadID == "" || g.record.Identity.Scope == "" ||
		g.bridge.GetAgentSessionID() != g.record.Identity.ThreadID {
		return
	}
	record := g.record
	record.Paused = g.hold || status == "paused"
	record.PausePending = g.pausePending
	switch status {
	case "active", "paused":
		if err := e.goals.update(g.key, record, false); err != nil {
			slog.Error("persist managed goal", "session", g.key, "error", err)
		}
	case "", "complete", "completed", "cleared", "budgetlimited", "budget_limited", "usagelimited", "usage_limited", "blocked":
		if err := e.goals.update(g.key, record, true); err != nil {
			slog.Error("release managed goal", "session", g.key, "error", err)
		}
		g.enrolled = false
	}
}

func (e *Engine) queueForegroundGoalInput(state *interactiveState, input queuedMessage) {
	state.mu.Lock()
	g := state.goal
	if state.stopped || g.pausing {
		state.mu.Unlock()
		e.reply(input.platform, input.replyCtx, e.i18n.T(MsgPreviousProcessing))
		return
	}
	queued := g.background || g.session.HasActiveTurn()
	for _, pending := range state.pendingMessages {
		if pending.receivedOrder < input.receivedOrder {
			queued = true
			break
		}
	}
	if queued && len(state.pendingMessages) >= e.maxQueuedMessages {
		depth := len(state.pendingMessages)
		state.mu.Unlock()
		e.reply(input.platform, input.replyCtx, e.i18n.Tf(MsgQueueFull, depth))
		return
	}
	input.goalQueueNotified = queued
	state.pendingMessages = append(state.pendingMessages, input)
	state.mu.Unlock()
	if queued {
		e.reply(input.platform, input.replyCtx, e.i18n.T(MsgMessageQueued))
	}
}

func (e *Engine) kickGoalQueue(g *goalRuntime) {
	state := g.state
	state.mu.Lock()
	ready := !state.stopped && !g.pausing && !g.background &&
		!g.disconnecting && state.agentSession != nil && state.agentSession.Alive() &&
		!g.session.HasActiveTurn() && (len(state.pendingMessages) > 0 || state.restartAfterTurn)
	var lockGen uint64
	var locked bool
	if ready {
		lockGen, locked = g.bridge.TryLock()
	}
	state.mu.Unlock()
	if locked {
		go e.drainGoalQueue(state, lockGen)
	}
}

// drainGoalQueue owns the bridge session lock on entry and releases it on all paths.
func (e *Engine) drainGoalQueue(state *interactiveState, lockGen uint64) {
	g := state.goal
	for {
		state.mu.Lock()
		if e.ctx.Err() != nil || state.stopped || g.pausing {
			g.bridge.Unlock(lockGen)
			state.mu.Unlock()
			return
		}
		if as := state.agentSession; as != nil && !as.Alive() && !g.disconnecting {
			state.mu.Unlock()
			e.goalDisconnected(g)
			continue
		}
		if state.agentSession == nil && len(state.pendingMessages) > 0 && !e.hasRecoveringGoal(g.key, g.bridge) {
			agent, workspaceDir := state.agent, state.workspaceDir
			state.mu.Unlock()
			e.drainOrphanedQueue(g.bridge, g.sessions, g.key, agent, workspaceDir, lockGen, state)
			return
		}
		if state.agentSession == nil || !state.agentSession.Alive() || g.disconnecting || g.background || g.session.HasActiveTurn() {
			g.bridge.Unlock(lockGen)
			state.mu.Unlock()
			return
		}
		// A later request can append before the worker for the message
		// which acquired the bridge session lock has been scheduled.
		sort.SliceStable(state.pendingMessages, func(i, j int) bool {
			return state.pendingMessages[i].receivedOrder < state.pendingMessages[j].receivedOrder
		})
		for len(state.pendingMessages) > 0 && e.isQueuedUserMessageStaleForDrainLocked(state, state.pendingMessages[0].userMessageTimeMs) {
			state.pendingMessages = state.pendingMessages[1:]
		}
		if len(state.pendingMessages) == 0 {
			if state.restartAfterTurn {
				state.restartAfterTurn = false
				state.mu.Unlock()
				slog.Info("applying model switch deferred until turn completion", "session", g.key)
				e.cleanupInteractiveStateForRestart(g.key, state)
				e.scheduleGoalRecovery(g.key)
				e.drainOrphanedQueue(g.bridge, g.sessions, g.key, state.agent, g.record.Workspace, lockGen)
				return
			}
			g.bridge.Unlock(lockGen)
			state.mu.Unlock()
			e.scheduleAgentSessionIdleClose(g.key, state)
			return
		}
		input := state.pendingMessages[0]
		state.pendingMessages = state.pendingMessages[1:]
		fg := &goalForeground{events: make(chan Event), done: make(chan struct{}), input: input, stopEpoch: g.stopEpoch}
		if len(input.images) == 0 && len(input.files) == 0 {
			fg.action = goalInputAction(input.content)
		}
		g.foreground = fg
		state.platform, state.replyCtx = input.platform, input.replyCtx
		if state.currentMessageID != input.messageID {
			state.lastRecallProbeMessageID = ""
			state.lastRecallProbeAt = time.Time{}
			state.recallProbeInFlight = false
		}
		state.currentMessageID, state.fromVoice, state.sideText = input.messageID, input.fromVoice, ""
		state.currentTurnUserMessageTimeMs = input.userMessageTimeMs
		state.silentEmpty = input.silentEmpty
		state.deliveryLabel = input.deliveryLabel
		state.mu.Unlock()
		e.cancelAgentSessionIdleClose(state)

		e.runGoalInput(g, fg, lockGen)
		e.syncGoalRecord(g)

		state.mu.Lock()
		g.foreground = nil
		close(fg.done)
		state.currentMessageID = ""
		state.currentTurnUserMessageTimeMs = 0
		requeued := fg.retry && !state.stopped && !g.pausing
		notify := requeued && !input.goalQueueNotified
		if requeued {
			input.goalQueueNotified = true
			state.pendingMessages = append([]queuedMessage{input}, state.pendingMessages...)
		}
		state.mu.Unlock()
		if notify {
			e.reply(input.platform, input.replyCtx, e.i18n.T(MsgMessageQueued))
		}
	}
}

func (e *Engine) runGoalInput(g *goalRuntime, fg *goalForeground, lockGen uint64) {
	input := fg.input
	e.i18n.DetectAndSet(input.content)
	prompt := input.content
	agentType := g.state.agent.Name()
	var bootstrapHistory bool
	if fg.action == "" {
		prompt = e.buildSenderPrompt(prompt, input.userID, input.userName, input.msgPlatform, input.msgSessionKey, input.channelKey)
		prompt, bootstrapHistory = e.historyBootstrapPrompt(g.bridge, agentType, prompt)
	} else if args := strings.TrimSpace(strings.TrimPrefix(prompt, "/goal")); args != "" {
		prompt = "/goal " + args
	}

	var stopTyping func()
	if ti, ok := input.platform.(TypingIndicator); ok {
		stopTyping = ti.StartTyping(e.ctx, input.replyCtx)
	}
	stopRecallMonitor := e.startMessageRecallMonitor(g.key)
	defer stopRecallMonitor()

	sendDone := make(chan error, 1)
	go func() {
		g.control.Lock()
		defer g.control.Unlock()
		state := g.state
		state.mu.Lock()
		stopped := state.stopped || g.pausing
		as := state.agentSession
		disconnected := g.disconnecting || as == nil || !as.Alive()
		state.mu.Unlock()
		if stopped {
			sendDone <- contextCanceledGoalInput
			return
		}
		if disconnected {
			sendDone <- errGoalSessionUnavailable
			return
		}
		if input.modeOverride != "" {
			if switcher, ok := as.(LiveModeSwitcher); ok && switcher.SetLiveMode(input.modeOverride) {
				mode := "default"
				if a, ok := state.agent.(interface{ GetMode() string }); ok && a.GetMode() != "" {
					mode = a.GetMode()
				}
				defer switcher.SetLiveMode(mode)
			}
		}
		err := as.Send(prompt, input.messageID, input.images, input.files)
		if err == nil && bootstrapHistory {
			g.bridge.MarkHistoryBootstrapped(agentType)
			g.sessions.Save()
		}
		sendDone <- err
	}()
	e.processInteractiveEvents(g.state, g.bridge, g.sessions, g.key, input.messageID, time.Now(), stopTyping, sendDone, input.replyCtx, lockGen, fg)
}

var contextCanceledGoalInput = errors.New("goal input cancelled")

func (e *Engine) acceptGoalInput(g *goalRuntime, fg *goalForeground) {
	g.state.mu.Lock()
	if fg.accepted || g.state.stopped {
		g.state.mu.Unlock()
		return
	}
	fg.accepted = true
	g.platform, g.replyCtx = fg.input.platform, fg.input.replyCtx
	g.state.mu.Unlock()
	e.syncGoalRecord(g)
	g.bridge.AddHistory("user", fg.input.content)
	g.sessions.Save()
}

func (e *Engine) goalDisconnected(g *goalRuntime) bool {
	state := g.state
	state.mu.Lock()
	as := state.agentSession
	p, replyCtx := state.platform, state.replyCtx
	g.disconnecting = true
	state.mu.Unlock()
	if as == nil || e.ctx.Err() != nil {
		return false
	}
	e.closeInteractiveTransport(g.key, state, as, p, replyCtx)

	e.interactiveMu.Lock()
	state.mu.Lock()
	owned := e.interactiveStates[g.key] == state && !state.stopped && state.agentSession == as
	var lockGen uint64
	var drain bool
	recoverable := false
	if owned {
		state.agentSession = nil
		recoverable = e.hasRecoveringGoal(g.key, g.bridge)
		if !recoverable && !g.pausing && len(state.pendingMessages) > 0 {
			lockGen, drain = g.bridge.TryLock()
		}
	}
	state.mu.Unlock()
	e.interactiveMu.Unlock()
	if !owned {
		return false
	}
	if recoverable {
		e.scheduleGoalRecovery(g.key)
	} else if drain {
		go e.drainOrphanedQueue(g.bridge, g.sessions, g.key, state.agent, g.record.Workspace, lockGen, state)
	}
	return true
}

func (e *Engine) hasRecoveringGoal(key string, session *Session) bool {
	record, ok := e.goals.lookup(key)
	return ok && record.BridgeSession == session.ID && !record.Paused
}
