package core

import "strings"

// Read-only goal queries and explicit pauses must not wait behind a long
// autonomous turn. Other controls use the ordinary input/ownership path.
func (e *Engine) liveGoalCommand(p Platform, msg *Message, args []string) (handled, supported bool) {
	var a Agent
	var key, workspace string
	var err error
	if workspace = e.sendWorkDirForSession(msg.SessionKey); workspace != "" {
		a, _, err = e.getOrCreateWorkspaceAgent(workspace)
	} else {
		a, _, key, workspace, err = e.commandContextWithWorkspace(p, msg)
	}
	if err != nil {
		return false, false
	}
	if workspace != "" {
		key = workspace + ":" + msg.SessionKey
	}
	cap, ok := a.(interface{ SupportsGoalCommands() bool })
	if !ok || !cap.SupportsGoalCommands() {
		return false, false
	}
	e.interactiveMu.Lock()
	state := e.interactiveStates[key]
	var g *goalRuntime
	if state != nil {
		g = state.goal
	}
	e.interactiveMu.Unlock()
	if len(args) == 1 && strings.EqualFold(args[0], "pause") {
		if ok, err := e.stopGoal(key, true); ok {
			e.replyGoalStop(p, msg.ReplyCtx, err)
			return true, true
		}
	}
	if g != nil && (len(args) == 0 || (len(args) == 1 && (strings.EqualFold(args[0], "status") || strings.EqualFold(args[0], "show")))) {
		if q, ok := g.session.(interface{ GoalDetails() (string, error) }); ok && g.session.Alive() {
			data, err := q.GoalDetails()
			if err != nil {
				e.reply(p, msg.ReplyCtx, e.i18n.Tf(MsgError, err))
			} else {
				e.reply(p, msg.ReplyCtx, data)
			}
			return true, true
		}
	}
	return false, true
}
