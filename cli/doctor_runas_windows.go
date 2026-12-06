//go:build windows

package cli

import "fmt"

func runDoctor(args []string) {
	fmt.Println("doctor command is not supported on Windows")
}
