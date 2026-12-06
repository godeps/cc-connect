package codex

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/godeps/cc-connect/core"
)

func TestAppServerGoalAndSuccessorSurviveOldTurnEvents(t *testing.T) {
	s := &appServerSession{events: make(chan core.Event, 16)}
	s.threadID.Store("t")
	send := func(method, params string) { s.handleNotification(method, json.RawMessage(params)) }
	send("thread/goal/updated", `{"threadId":"foreign","goal":{"status":"active"}}`)
	if s.GoalStatus() != "" {
		t.Fatal("foreign goal attached")
	}
	send("thread/goal/updated", `{"threadId":"t","goal":{"status":"active"}}`)
	send("turn/started", `{"threadId":"t","turn":{"id":"1"}}`)
	send("turn/completed", `{"threadId":"t","turn":{"id":"1","status":"completed"}}`)
	send("turn/started", `{"threadId":"t","turn":{"id":"2"}}`)
	send("item/completed", `{"threadId":"t","turnId":"2","item":{"type":"agentMessage","text":"fresh"}}`)
	send("turn/started", `{"threadId":"t","turn":{"id":"2"}}`)
	send("turn/started", `{"threadId":"t","turn":{"id":"1"}}`)
	send("item/completed", `{"threadId":"t","turnId":"1","item":{"type":"agentMessage","text":"stale"}}`)
	send("error", `{"threadId":"t","turnId":"1","message":"old error"}`)
	send("thread/status/changed", `{"threadId":"t","status":{"type":"idle"}}`)
	send("turn/completed", `{"threadId":"t","turn":{"id":"1","status":"completed"}}`)
	if s.GoalStatus() != "active" || s.activeTurnID() != "2" || len(s.events) != 2 {
		t.Fatalf("goal=%q, turn=%q, events=%d", s.GoalStatus(), s.activeTurnID(), len(s.events))
	}
	send("turn/completed", `{"threadId":"t","turn":{"id":"2","status":"completed"}}`)
	send("turn/started", `{"threadId":"t","turn":{"id":"1"}}`)
	<-s.Events() // goal status
	<-s.Events() // first autonomous result
	if e := waitForEvent(t, s.Events()); !e.Autonomous || e.Type != core.EventText || e.Content != "fresh" {
		t.Fatalf("successor text = %#v", e)
	}
	if e := waitForEvent(t, s.Events()); !e.Autonomous || e.Type != core.EventResult || s.HasActiveTurn() {
		t.Fatalf("successor result = %#v, active = %v", e, s.HasActiveTurn())
	}
	old := s.observedGoalVersion()
	send("thread/goal/updated", `{"threadId":"t","goal":{"status":"paused"}}`)
	s.applyGoal(&threadGoal{Status: "active"}, &old)
	if s.GoalStatus() != "paused" {
		t.Fatal("old RPC response reactivated paused goal")
	}
}

func TestAppServerGoalEarlyForegroundResultWithFullEventChannel(t *testing.T) {
	s, stdin := newSendTestSession(t, "")
	s.events = make(chan core.Event, 1)
	s.applyGoal(nil, nil) // the server supports goals
	s.events <- core.Event{Type: core.EventGoalStatus, Content: "queued"}
	r, w := io.Pipe()
	t.Cleanup(func() {
		_ = w.Close()
		_ = r.Close()
		_ = s.Close()
	})
	s.wg.Add(1)
	go s.readLoop(r)

	done := make(chan error, 1)
	go func() { done <- s.Send("foreground input", "", nil, nil) }()
	req := waitForClientRequest(t, stdin)
	_, err := fmt.Fprintf(w, `{"method":"turn/started","params":{"threadId":"thread-1","turn":{"id":"one"}}}
{"method":"item/completed","params":{"threadId":"thread-1","turnId":"one","item":{"type":"agentMessage","text":"answer"}}}
{"method":"turn/completed","params":{"threadId":"thread-1","turn":{"id":"one","status":"completed"}}}
{"id":%v,"result":{"turn":{"id":"one"}}}
`, req.ID)
	if err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("turn/start blocked while foreground events awaited a subscriber")
	}
	if got := waitForEvent(t, s.Events()); got.Content != "queued" {
		t.Fatalf("first event = %#v", got)
	}
	if got := waitForEvent(t, s.Events()); got.Type != core.EventText || got.Content != "answer" || got.Autonomous {
		t.Fatalf("answer = %#v", got)
	}
	if got := waitForEvent(t, s.Events()); got.Type != core.EventResult || !got.Done || got.Autonomous || s.HasActiveTurn() {
		t.Fatalf("result = %#v, active = %v", got, s.HasActiveTurn())
	}
}

// Run on a transport upgrade against the executable shipped to the bridge.
// Only the inference endpoint is simulated. Codex persists and schedules real
// goal turns in a fresh home and communicates with the adapter over stdio.
func TestAppServerGoalWithInstalledCodex(t *testing.T) {
	bin := os.Getenv("CC_CONNECT_CODEX_PROTOCOL_TEST_BIN")
	if bin == "" {
		t.Skip("set CC_CONNECT_CODEX_PROTOCOL_TEST_BIN to test the installed app-server")
	}
	// The test provider lives on loopback, including when the host uses an outbound proxy.
	t.Setenv("NO_PROXY", "localhost,127.0.0.1,::1")
	t.Setenv("no_proxy", "localhost,127.0.0.1,::1")
	var requests atomic.Int32
	var holdAfter atomic.Int32
	holdAfter.Store(3)
	shutdown := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || !strings.HasSuffix(r.URL.Path, "/responses") {
			http.NotFound(w, r)
			return
		}
		n := requests.Add(1)
		if after := holdAfter.Load(); after > 0 && n > after {
			select {
			case <-shutdown:
				return
			case <-r.Context().Done():
				return
			case <-time.After(15 * time.Second):
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		id := fmt.Sprintf("response-%d", n)
		msg := fmt.Sprintf("stage %d", n)
		events := []any{
			map[string]any{"type": "response.created", "response": map[string]any{"id": id}},
			map[string]any{"type": "response.output_item.done", "item": map[string]any{"type": "message", "role": "assistant", "id": "msg-" + id, "phase": "final_answer", "content": []any{map[string]any{"type": "output_text", "text": msg}}}},
			map[string]any{"type": "response.completed", "response": map[string]any{"id": id, "usage": map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}},
		}
		for _, e := range events {
			b, _ := json.Marshal(e)
			if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
				return // The test client closed this response.
			}
		}
	}))
	defer server.Close()
	defer close(shutdown)
	home := t.TempDir()
	work := t.TempDir()
	cfg := fmt.Sprintf("model='gpt-5.4'\nmodel_provider='cc_test'\napproval_policy='never'\nsandbox_mode='read-only'\n[model_providers.cc_test]\nname='isolated local test'\nbase_url='%s/v1'\nwire_api='responses'\nrequest_max_retries=0\nstream_max_retries=0\n", server.URL)
	if err := os.WriteFile(filepath.Join(home, "config.toml"), []byte(cfg), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Second)
	defer cancel()
	configured, err := New(map[string]any{"backend": "app_server", "app_server_url": "stdio://", "cmd": bin, "work_dir": work, "mode": "suggest", "codex_home": home})
	if err != nil {
		t.Fatal(err)
	}
	other := configured.(*Agent)
	newSession := func(id string) *appServerSession {
		v, e := configured.StartSession(ctx, id)
		if e != nil {
			t.Fatal(e)
		}
		t.Cleanup(func() { _ = v.Close() })
		return v.(*appServerSession)
	}
	s := newSession("")
	identity := s.GoalSessionIdentity()
	wrong := identity
	wrong.Scope = "different"
	if _, e := other.ResumeGoalSession(ctx, wrong); e == nil {
		t.Fatal("resumed another scope")
	}
	if duplicate, e := other.ResumeGoalSession(ctx, identity); e == nil {
		_ = duplicate.Close()
		t.Fatal("allowed concurrent writer")
	}

	if e := s.Send("/goal Validate progress using the local test provider.", "", nil, nil); e != nil {
		t.Fatal(e)
	}
	done := 0
	for done < 3 {
		select {
		case e := <-s.Events():
			if e.Error != nil {
				t.Fatal(e.Error)
			}
			if e.Type == core.EventResult && e.Done && e.Autonomous {
				done++
			}
		case <-time.After(25 * time.Second):
			t.Fatalf("timed out after %d stages, %d requests, goal=%s", done, requests.Load(), s.GoalStatus())
		}
	}
	deadline := time.Now().Add(6 * time.Second)
	for !s.HasActiveTurn() && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !s.HasActiveTurn() {
		t.Fatal("expected autonomous successor after third turn")
	}
	if err := s.Send("ordinary queued input", "", nil, nil); !errors.Is(err, core.ErrAgentTurnBusy) {
		t.Fatalf("concurrent input status: %v", err)
	}
	if e := s.CancelTurn(); e != nil {
		t.Fatal(e)
	}
	if e := s.refreshGoal(); e != nil || s.GoalStatus() != "paused" {
		t.Fatalf("pause status=%s error=%v", s.GoalStatus(), e)
	}
	thread := s.CurrentSessionID()
	_ = s.Close()
	s = newSession(thread)
	if s.CurrentSessionID() != thread || s.GoalStatus() != "paused" {
		t.Fatalf("reconnect changed thread or goal status: %s / %s", s.CurrentSessionID(), s.GoalStatus())
	}
	before := requests.Load()
	time.Sleep(350 * time.Millisecond)
	if s.HasActiveTurn() || before != requests.Load() {
		t.Fatal("paused goal restarted on reconnect")
	}
	holdAfter.Store(before + 1)
	if e := s.Send("/goal resume", "", nil, nil); e != nil {
		t.Fatal(e)
	}
	deadline = time.Now().Add(8 * time.Second)
	for requests.Load() <= before && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if requests.Load() <= before {
		t.Fatal("explicit resume did not execute")
	}
	// Disconnect while the native goal is active, then attach without issuing a
	// new prompt or changing the persisted goal status.
	_ = s.Close()
	before = requests.Load()
	restored, e := other.ResumeGoalSession(ctx, identity)
	if e != nil {
		t.Fatal(e)
	}
	s = restored.(*appServerSession)
	t.Cleanup(func() { _ = s.Close() })
	if s.GoalStatus() != "active" {
		t.Fatalf("lost active goal on restart: %s", s.GoalStatus())
	}
	deadline = time.Now().Add(5 * time.Second)
	for requests.Load() <= before && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if requests.Load() <= before {
		t.Fatalf("active goal failed to continue after reconnect (requests=%d,activeTurn=%s)", before, s.activeTurnID())
	}
	if e := s.CancelTurn(); e != nil {
		t.Fatal(e)
	}
	holdAfter.Store(0)
	if err := s.Send("ordinary foreground turn", "", nil, nil); err != nil {
		t.Fatal(err)
	}
	var text string
	foregroundDone := false
	for !foregroundDone {
		select {
		case event, ok := <-s.Events():
			if !ok {
				t.Fatal("transport closed")
			}
			if event.Autonomous || event.Type == core.EventGoalStatus {
				continue
			}
			if event.Error != nil {
				t.Fatal(event.Error)
			}
			if event.Type == core.EventText {
				text += event.Content
			}
			if event.Type == core.EventResult && event.Done {
				if !strings.Contains(text, "stage ") {
					t.Fatalf("missing foreground response: %q", text)
				}
				foregroundDone = true
			}
		case <-ctx.Done():
			t.Fatal("foreground response timed out")
		}
	}
	t.Logf("thread=%s automatic turns=%d, preserved pause, resumed explicitly and recovered active work on the same thread", thread, done)
}

func TestAppServerCapacityRetryFences(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := &appServerSession{events: make(chan core.Event, 8), ctx: ctx, userTurn: "t", currentTurn: "t", retry: &appCapacityRetry{}}
	if s.scheduleCapacityRetry("other", "model at capacity") || s.scheduleCapacityRetry("t", "other error") {
		t.Fatal("retried unrelated failure")
	}
	s.observeItem("t", map[string]any{"type": "commandExecution"})
	if s.scheduleCapacityRetry("t", "model at capacity") {
		t.Fatal("retried after a tool was started")
	}
	s.retry = &appCapacityRetry{}
	s.goalStatus = "active"
	if s.scheduleCapacityRetry("t", "model at capacity") {
		t.Fatal("replayed a turn while the native goal scheduler was active")
	}
	s.goalStatus = ""
	s.retry.attempts = len(codexCapacityRetryDelays)
	if s.scheduleCapacityRetry("t", "model at capacity") {
		t.Fatal("exceeded retry budget")
	}
	s.retry.attempts = 0
	if !s.scheduleCapacityRetry("t", "model at capacity") || !s.HasActiveTurn() {
		t.Fatal("did not schedule rejected foreground input")
	}
	if err := s.CancelTurn(); err != nil || s.HasActiveTurn() {
		t.Fatalf("could not cancel capacity backoff: %v", err)
	}
}

func TestAppServerCapacityReplaysConfirmedRejectedInput(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r, w := io.Pipe()
	defer func() { _ = r.Close() }()
	defer func() { _ = w.Close() }()
	original := codexCapacityRetryDelays
	codexCapacityRetryDelays = []time.Duration{time.Millisecond}
	defer func() { codexCapacityRetryDelays = original }()
	input := map[string]any{"threadId": "thread", "input": "original input"}
	s := &appServerSession{events: make(chan core.Event, 8), ctx: ctx, cancel: cancel, stdin: w, pending: make(map[int64]chan rpcResponseEnvelope), userTurn: "one", currentTurn: "one", retry: &appCapacityRetry{params: input}}
	s.threadID.Store("thread")
	s.alive.Store(true)
	s.handleNotification("turn/completed", json.RawMessage(`{"threadId":"thread","turn":{"id":"one","status":"failed","error":{"message":"Selected model is at capacity"}}}`))
	var sent struct {
		ID     int64
		Method string
		Params map[string]any
	}
	if e := json.NewDecoder(r).Decode(&sent); e != nil {
		t.Fatal(e)
	}
	if sent.Method != "turn/start" || !reflect.DeepEqual(sent.Params, input) {
		t.Fatalf("wrong replay: %+v", sent)
	}
	s.handleResponse(rpcResponseEnvelope{ID: float64(sent.ID), Result: json.RawMessage(`{"turn":{"id":"two"}}`)})
	s.handleNotification("turn/completed", json.RawMessage(`{"threadId":"thread","turn":{"id":"two","status":"completed"}}`))
	if n := <-s.Events(); n.Type != core.EventThinking {
		t.Fatalf("missing retry notice: %+v", n)
	}
	if result := <-s.Events(); result.Type != core.EventResult || result.Autonomous || !result.Done || s.HasActiveTurn() {
		t.Fatalf("wrong terminal: %+v", result)
	}
}
