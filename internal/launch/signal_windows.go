package launch

import "os"

// interrupt stops a process. Windows has no SIGINT for other processes, so
// it's killed; llama-server holds nothing that needs a clean shutdown.
func interrupt(p *os.Process) { p.Kill() }
