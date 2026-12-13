package hw

import (
	"syscall"
	"unsafe"
)

func detect(info *Info) {
	if total, avail, err := windowsMemory(); err != nil {
		info.Notes = append(info.Notes, "RAM: "+err.Error())
	} else {
		info.RAMTotal, info.RAMFree = total, avail
	}
	info.CPU = windowsCPUName()

	nv, err := nvidiaGPUs()
	if err != nil {
		info.Notes = append(info.Notes, "nvidia-smi: "+err.Error())
		info.GPUProblem = gpuProblem(err)
	}
	info.GPUs = append(info.GPUs, nv...)
	if len(info.GPUs) == 0 {
		info.Notes = append(info.Notes, "AMD and Intel GPUs aren't detected on Windows yet")
	}
}

// memoryStatusEx mirrors the Win32 MEMORYSTATUSEX struct.
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

func windowsMemory() (total, avail uint64, err error) {
	proc := syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	var m memoryStatusEx
	m.Length = uint32(unsafe.Sizeof(m))
	if r, _, callErr := proc.Call(uintptr(unsafe.Pointer(&m))); r == 0 {
		return 0, 0, callErr
	}
	return m.TotalPhys, m.AvailPhys, nil
}

func windowsCPUName() string {
	var key syscall.Handle
	path, _ := syscall.UTF16PtrFromString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`)
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, path, 0, syscall.KEY_READ, &key) != nil {
		return ""
	}
	defer syscall.RegCloseKey(key)
	name, _ := syscall.UTF16PtrFromString("ProcessorNameString")
	buf := make([]uint16, 256)
	n := uint32(len(buf) * 2)
	var typ uint32
	if syscall.RegQueryValueEx(key, name, nil, &typ, (*byte)(unsafe.Pointer(&buf[0])), &n) != nil {
		return ""
	}
	return syscall.UTF16ToString(buf)
}
