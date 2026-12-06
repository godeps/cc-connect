package core

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testGoalKey = "goal-test:chat:thread"

var testGoalIdentity = GoalSessionIdentity{ThreadID: "sandbox-thread", Scope: "sandbox-home-and-workspace"}

type goalTestPlatform struct{ replyCtxRecordingPlatform }

func newGoalTestPlatform() *goalTestPlatform {
	return &goalTestPlatform{replyCtxRecordingPlatform{stubPlatformEngine: stubPlatformEngine{n: "goal-test"}}}
}

func (*goalTestPlatform) ReconstructReplyCtx(key string) (any, error) {
	if key != testGoalKey {
		return nil, fmt.Errorf("unexpected goal route %q", key)
	}
	return "restored:" + key, nil
}

func (p *goalTestPlatform) saw(content, replyCtx string) bool {
	for _, event := range p.recordedEvents() {
		if event.replyCtx == replyCtx && strings.Contains(event.content, content) {
			return true
		}
	}
	return false
}

type goalTestAgent struct {
	mu          sync.Mutex
	status      string
	workDir     string
	sendErr     error
	startIDs    []string
	resumeIDs   []GoalSessionIdentity
	sent        []string
	current     *goalTestSession
	closeErr    error
	pauseErr    error
	pauseCalls  int
	failResumes int
	onAttach    []Event
}

func (*goalTestAgent) Name() string                                             { return "goal-test-agent" }
func (*goalTestAgent) Stop() error                                              { return nil }
func (*goalTestAgent) ListSessions(context.Context) ([]AgentSessionInfo, error) { return nil, nil }

func (a *goalTestAgent) GetWorkDir() string {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.workDir
}

func (a *goalTestAgent) start() *goalTestSession {
	s := &goalTestSession{agent: a, events: make(chan Event, 20)}
	s.alive.Store(true)
	for _, event := range a.onAttach {
		s.events <- event
	}
	a.onAttach = nil
	a.current = s
	return s
}

func (a *goalTestAgent) StartSession(_ context.Context, id string) (AgentSession, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.startIDs = append(a.startIDs, id)
	return a.start(), nil
}

func (a *goalTestAgent) ResumeGoalSession(_ context.Context, identity GoalSessionIdentity) (AgentSession, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.resumeIDs = append(a.resumeIDs, identity)
	if identity != testGoalIdentity {
		return nil, fmt.Errorf("wrong goal identity: %+v", identity)
	}
	if a.current != nil && a.current.Alive() {
		return nil, errors.New("goal already attached")
	}
	if a.failResumes > 0 {
		a.failResumes--
		return nil, errors.New("backend temporarily unavailable")
	}
	return a.start(), nil
}

func (a *goalTestAgent) live() *goalTestSession {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.current
}

func (a *goalTestAgent) calls() ([]string, []GoalSessionIdentity, []string, int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return slices.Clone(a.startIDs), slices.Clone(a.resumeIDs), slices.Clone(a.sent), a.pauseCalls
}

type goalTestSession struct {
	agent    *goalTestAgent
	events   chan Event
	eventsMu sync.Mutex
	alive    atomic.Bool
	busy     atomic.Bool
	raceSend atomic.Bool
	close    sync.Once
}

func (s *goalTestSession) Events() <-chan Event                           { return s.events }
func (s *goalTestSession) Alive() bool                                    { return s.alive.Load() }
func (s *goalTestSession) HasActiveTurn() bool                            { return s.busy.Load() }
func (*goalTestSession) CurrentSessionID() string                         { return testGoalIdentity.ThreadID }
func (*goalTestSession) GoalSessionIdentity() GoalSessionIdentity         { return testGoalIdentity }
func (*goalTestSession) RespondPermission(string, PermissionResult) error { return nil }

func (s *goalTestSession) GoalStatus() string {
	s.agent.mu.Lock()
	defer s.agent.mu.Unlock()
	return s.agent.status
}

func (s *goalTestSession) CancelTurn() error {
	a := s.agent
	a.mu.Lock()
	defer a.mu.Unlock()
	a.pauseCalls++
	if a.pauseErr != nil {
		return a.pauseErr
	}
	a.status = "paused"
	s.busy.Store(false)
	return nil
}

func (s *goalTestSession) Close() error {
	s.close.Do(func() {
		s.eventsMu.Lock()
		defer s.eventsMu.Unlock()
		s.alive.Store(false)
		close(s.events)
	})
	return s.agent.closeErr
}

func (s *goalTestSession) emit(event Event) {
	s.eventsMu.Lock()
	defer s.eventsMu.Unlock()
	if s.Alive() {
		s.events <- event
	}
}

func (s *goalTestSession) Send(prompt string, _ string, _ []ImageAttachment, _ []FileAttachment) error {
	if s.raceSend.Swap(false) {
		s.busy.Store(true)
		s.emit(Event{Type: EventText, Content: "autonomous ", Autonomous: true})
		return ErrAgentTurnBusy
	}
	a := s.agent
	a.mu.Lock()
	a.sent = append(a.sent, prompt)
	switch prompt {
	case "/goal clear":
		a.status = ""
	case "/goal status", "/goal show", "/goal help":
	default:
		if strings.HasPrefix(prompt, "/goal ") {
			a.status = "active"
		}
	}
	err := a.sendErr
	a.sendErr = nil
	a.mu.Unlock()
	if err != nil {
		return err
	}
	s.emit(Event{Type: EventText, Content: "answer to " + prompt})
	s.emit(Event{Type: EventResult, Done: true})
	return nil
}

func (s *goalTestSession) finishBackground(lastText string) {
	s.emit(Event{Type: EventText, Content: lastText, Autonomous: true})
	s.busy.Store(false)
	s.emit(Event{Type: EventResult, Done: true, Autonomous: true})
}

func newTestGoalEngine(t *testing.T, a *goalTestAgent, p *goalTestPlatform, path string) (*Engine, func()) {
	t.Helper()
	e := NewEngine("local-goals", a, []Platform{p}, path, LangEnglish)
	if err := e.Start(); err != nil {
		t.Fatal(err)
	}
	stop := sync.OnceFunc(func() {
		if err := e.Stop(); err != nil {
			t.Error(err)
		}
	})
	t.Cleanup(stop)
	return e, stop
}

func receiveGoalTestMessage(e *Engine, p *goalTestPlatform, id, content string) {
	e.ReceiveMessage(p, &Message{MessageID: id, SessionKey: testGoalKey, Platform: p.Name(), ReplyCtx: id, Content: content})
}

func waitGoalTest(t *testing.T, description string, ready func() bool) {
	t.Helper()
	deadline := time.Now().Add(8 * time.Second)
	for time.Now().Before(deadline) {
		if ready() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", description)
}

func waitGoalReply(t *testing.T, p *goalTestPlatform, content, replyCtx string) {
	t.Helper()
	waitGoalTest(t, content+" in "+replyCtx, func() bool { return p.saw(content, replyCtx) })
}

func TestGoalIdleCloseKeepsActiveGoalBetweenTurns(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	e.SetAgentSessionIdleTimeout(20 * time.Millisecond)
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")

	time.Sleep(65 * time.Millisecond)
	if !a.live().Alive() {
		t.Fatal("idle timeout closed a goal between turns")
	}

	// Even after the goal stops, a new backend turn can begin after the
	// timer has been armed and before it emits its first event.
	waitGoalTest(t, "initial foreground turn to unlock", func() bool { return !e.sessions.active(testGoalKey).Busy() })
	a.mu.Lock()
	a.status = "complete"
	a.mu.Unlock()
	as := a.live()
	as.emit(Event{Type: EventGoalStatus, Content: "complete"})
	waitGoalTest(t, "idle timer to arm", func() bool {
		e.interactiveMu.Lock()
		defer e.interactiveMu.Unlock()
		state := e.interactiveStates[testGoalKey]
		if state == nil {
			return false
		}
		state.mu.Lock()
		defer state.mu.Unlock()
		return state.agentSessionIdleToken != 0
	})
	as.busy.Store(true)
	time.Sleep(65 * time.Millisecond)
	if !as.Alive() {
		t.Fatal("idle expiry closed a backend turn before its first event")
	}

	as.finishBackground("final backend answer")
	waitGoalReply(t, p, "final backend answer", "create")
	waitGoalTest(t, "completed goal to close when idle", func() bool { return !as.Alive() })
}

func TestGoalForegroundAttachKeepsFirstBackgroundAndUserEvents(t *testing.T) {
	a := &goalTestAgent{
		status: "active",
		onAttach: []Event{
			{Type: EventText, Content: "buffered first event", Autonomous: true},
			{Type: EventResult, Done: true, Autonomous: true},
		},
	}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "attach", "new input")
	waitGoalReply(t, p, "buffered first event", "attach")
	waitGoalReply(t, p, "answer to new input", "attach")
	if _, owned := e.goals.lookup(testGoalKey); owned {
		t.Fatal("normal chat adopted a pre-existing backend goal")
	}
}

func TestGoalQueueRetriesOnlyDefinitelyUnsentInput(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")
	waitGoalTest(t, "foreground turn to unlock", func() bool { return !e.sessions.active(testGoalKey).Busy() })

	as := a.live()
	as.raceSend.Store(true)
	receiveGoalTestMessage(e, p, "first", "first queued input")
	waitGoalReply(t, p, e.i18n.T(MsgMessageQueued), "first")
	receiveGoalTestMessage(e, p, "second", "second queued input")
	waitGoalReply(t, p, e.i18n.T(MsgMessageQueued), "second")
	_, _, sent, _ := a.calls()
	if !slices.Equal(sent, []string{"/goal track changes"}) {
		t.Fatalf("inputs reached the active autonomous turn: %v", sent)
	}

	as.finishBackground("answer")
	waitGoalReply(t, p, "autonomous answer", "create")
	waitGoalReply(t, p, "answer to first queued input", "first")
	waitGoalReply(t, p, "answer to second queued input", "second")
	_, _, sent, _ = a.calls()
	if !slices.Equal(sent, []string{"/goal track changes", "first queued input", "second queued input"}) {
		t.Fatalf("unexpected submitted inputs: %v", sent)
	}
}

func TestGoalStopWhileDisconnectedFencesPendingRecovery(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")
	_ = a.live().Close()
	waitGoalTest(t, "recovery to schedule", func() bool {
		e.goals.mu.Lock()
		defer e.goals.mu.Unlock()
		_, running := e.goals.running[testGoalKey]
		return running
	})
	receiveGoalTestMessage(e, p, "stop", "/stop")
	waitGoalReply(t, p, "Could not confirm the goal was paused", "stop")
	time.Sleep(2 * initialGoalRecoveryDelay)
	_, resumed, _, _ := a.calls()
	if len(resumed) != 0 {
		t.Fatalf("a stopped goal was recovered: %+v", resumed)
	}
}

func TestGoalAmbiguousSendIsNeverReplayed(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")

	a.mu.Lock()
	a.sendErr = errors.New("turn start response lost")
	a.mu.Unlock()
	receiveGoalTestMessage(e, p, "ambiguous", "possibly accepted")
	waitGoalReply(t, p, "turn start response lost", "ambiguous")
	receiveGoalTestMessage(e, p, "next", "next real input")
	waitGoalReply(t, p, "answer to next real input", "next")
	_, _, sent, _ := a.calls()
	if !slices.Equal(sent, []string{"/goal track changes", "possibly accepted", "next real input"}) {
		t.Fatalf("ambiguous submission was repeated: %v", sent)
	}
}

func TestGoalCapablePlainChatRecoversWhenCancelFails(t *testing.T) {
	a := &goalTestAgent{pauseErr: errors.New("interrupt RPC failed")}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "before", "ordinary chat")
	waitGoalReply(t, p, "answer to ordinary chat", "before")
	receiveGoalTestMessage(e, p, "stop", "/stop")
	waitGoalReply(t, p, e.i18n.T(MsgExecutionStopped), "stop")
	receiveGoalTestMessage(e, p, "after", "resume ordinary chat")
	waitGoalReply(t, p, "answer to resume ordinary chat", "after")

	starts, resumes, _, _ := a.calls()
	if !slices.Equal(starts, []string{"", testGoalIdentity.ThreadID}) || len(resumes) != 0 {
		t.Fatalf("plain chat did not reuse the thread normally: starts=%v managed=%v", starts, resumes)
	}
}

func TestGoalCapablePlainChatDrainsQueueAfterDisconnect(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "before", "ordinary chat")
	waitGoalReply(t, p, "answer to ordinary chat", "before")

	as := a.live()
	as.busy.Store(true)
	receiveGoalTestMessage(e, p, "queued", "continue ordinary chat")
	waitGoalReply(t, p, e.i18n.T(MsgMessageQueued), "queued")
	if err := as.Close(); err != nil {
		t.Fatal(err)
	}
	waitGoalReply(t, p, "answer to continue ordinary chat", "queued")

	starts, resumes, inputs, _ := a.calls()
	if !slices.Equal(starts, []string{"", testGoalIdentity.ThreadID}) || len(resumes) != 0 ||
		!slices.Equal(inputs, []string{"ordinary chat", "continue ordinary chat"}) {
		t.Fatalf("unexpected starts, exact resumes, or input: %v, %v, %v", starts, resumes, inputs)
	}
}

func TestGoalRecoveryRejectsChangedWorkspace(t *testing.T) {
	workspace := t.TempDir()
	a := &goalTestAgent{workDir: workspace}
	p := newGoalTestPlatform()
	path := filepath.Join(t.TempDir(), "sessions.json")
	e, stop := newTestGoalEngine(t, a, p, path)
	receiveGoalTestMessage(e, p, "create", "/goal keep working")
	waitGoalReply(t, p, "answer to /goal keep working", "create")
	stop()

	a.mu.Lock()
	a.workDir = t.TempDir()
	a.mu.Unlock()
	p = newGoalTestPlatform()
	e, _ = newTestGoalEngine(t, a, p, path)
	record, ok := e.goals.lookup(testGoalKey)
	if !ok || record.WorkDir != normalizeWorkspacePath(workspace) {
		t.Fatalf("saved workspace mismatch: %+v", record)
	}
	if _, _, err := e.attachManagedGoal(testGoalKey, record); err == nil {
		t.Fatal("recovery accepted the wrong workspace")
	}
	starts, resumes, _, _ := a.calls()
	if len(starts) != 1 || len(resumes) != 0 {
		t.Fatalf("wrong workspace reached the adapter: starts=%v resumes=%v", starts, resumes)
	}
}

func TestGoalQueueKeepsInputThatAcquiredBridgeLockFirst(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")
	waitGoalTest(t, "foreground turn to unlock", func() bool { return !e.sessions.active(testGoalKey).Busy() })

	accepted, release := make(chan struct{}), make(chan struct{})
	releaseFirst := sync.OnceFunc(func() { close(release) })
	defer releaseFirst()
	go e.ReceiveMessage(p, &Message{
		MessageID: "first", SessionKey: testGoalKey, Platform: p.Name(), ReplyCtx: "first", Content: "first input",
		UserMessageTimeMs: 1000,
		OnAccepted: func() {
			close(accepted)
			<-release
		},
	})
	select {
	case <-accepted:
	case <-time.After(8 * time.Second):
		t.Fatal("first message did not acquire the bridge session lock")
	}
	e.ReceiveMessage(p, &Message{
		MessageID: "second", SessionKey: testGoalKey, Platform: p.Name(), ReplyCtx: "second", Content: "second input",
		UserMessageTimeMs: 2000,
	})
	waitGoalReply(t, p, e.i18n.T(MsgMessageQueued), "second")
	releaseFirst()
	waitGoalReply(t, p, "answer to first input", "first")
	waitGoalReply(t, p, "answer to second input", "second")
	_, _, sent, _ := a.calls()
	if !slices.Equal(sent, []string{"/goal track changes", "first input", "second input"}) {
		t.Fatalf("foreground admission reordered or lost queued inputs: %v", sent)
	}
}
