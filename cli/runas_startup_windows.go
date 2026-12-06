//go:build windows

package cli

import (
	"context"

	"github.com/godeps/cc-connect/config"
)

func runRunAsUserStartupChecks(_ context.Context, _ *config.Config) error {
	return nil
}
