package core

import "testing"

func (a *goalTestAgent) SupportsGoalCommands() bool     { return true }
func (s *goalTestSession) GoalDetails() (string, error) { return "goal status " + s.GoalStatus(), nil }

func TestGoalControlsWhileAutonomousTurnRuns(t *testing.T) {
	a := &goalTestAgent{}
	p := newGoalTestPlatform()
	e, _ := newTestGoalEngine(t, a, p, "")
	receiveGoalTestMessage(e, p, "create", "/goal track changes")
	waitGoalReply(t, p, "answer to /goal track changes", "create")
	s := a.live()
	s.busy.Store(true)
	receiveGoalTestMessage(e, p, "query", "/goal status")
	waitGoalReply(t, p, "goal status active", "query")
	receiveGoalTestMessage(e, p, "pause", "/goal pause")
	waitGoalTest(t, "native pause of running goal", func() bool { return s.GoalStatus() == "paused" })
}
