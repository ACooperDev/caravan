package main

import (
	"fmt"
	"net"

	"github.com/ACooperDev/caravan/internal/config"
)

// apiAddr is where Caravan's API listens on this PC, for AI clients and
// "caravan chat" / "caravan env": 127.0.0.1 and the saved port (8080 unless
// set with --port).
func apiAddr() string {
	port := config.DefaultAPIPort
	if st, err := config.LoadLeader(); err == nil {
		port = st.Port()
	}
	return fmt.Sprintf("127.0.0.1:%d", port)
}

// setAPIPort saves the API port chosen with --port (0: keep the saved one).
func setAPIPort(state *config.Leader, port int) error {
	if port == 0 {
		return nil
	}
	if port < 1 || port > 65535 {
		return fmt.Errorf("--port must be 1–65535")
	}
	if port == config.DefaultAPIPort {
		port = 0 // the default: nothing to save
	}
	if state.APIPort == port {
		return nil
	}
	state.APIPort = port
	return config.SaveLeader(state)
}

// checkAPIPort fails early, before any model loads, when another program
// already uses the API port.
func checkAPIPort() error {
	addr := apiAddr()
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		_, port, _ := net.SplitHostPort(addr)
		return fmt.Errorf("port %s, for Caravan's API, is in use by another program.\n"+
			"Pick another with --port (remembered), e.g. \"caravan launch --port 9000\" or \"caravan --port 9000\";\n"+
			"AI clients then use http://127.0.0.1:9000/v1", port)
	}
	ln.Close()
	return nil
}

// freePort picks a free port on this PC for llama-server, which only
// Caravan's own proxy talks to.
func freePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}
