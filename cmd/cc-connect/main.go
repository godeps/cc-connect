package main

import (
	"os"

	"github.com/godeps/cc-connect/cli"
)

// These variables are set by the existing release build's -ldflags.
var (
	version   = "dev"
	commit    = "none"
	buildTime = "unknown"
)

func main() {
	cli.Run(os.Args[1:], cli.BuildInfo{Version: version, Commit: commit, BuildTime: buildTime})
}
