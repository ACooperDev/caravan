// Package gguf reads the header of a GGUF model file: its metadata and the
// name, shape and size of every tensor. It never reads the weights.
package gguf

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

// File is a parsed GGUF header.
type File struct {
	Version uint32
	KV      map[string]any // metadata; arrays of more than maxArray items aren't kept
	Tensors []Tensor       // in file order
	Size    int64          // file size in bytes
}

// Tensor describes one tensor. Size is the bytes it takes in the file
// (and, roughly, in memory once loaded).
type Tensor struct {
	Name   string
	Dims   []uint64
	Type   uint32
	Offset uint64 // from the start of the data section
	Size   uint64
}

// maxArray is the longest array kept in KV. Longer ones (vocabularies) are
// skipped; their length is kept under "<key>.len".
const maxArray = 4096

// Open parses the header of the GGUF file at path.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	g, err := Read(bufio.NewReaderSize(f, 1<<20), st.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return g, nil
}

// Read parses a GGUF header from r. size is the total file size, needed to
// work out the last tensor's size.
func Read(r io.Reader, size int64) (*File, error) {
	cr := &countReader{r: r}
	d := &decoder{r: cr}
	var magic [4]byte
	d.read(magic[:])
	if d.err == nil && string(magic[:]) != "GGUF" {
		return nil, errors.New("not a GGUF file")
	}
	g := &File{KV: map[string]any{}, Size: size}
	g.Version = d.u32()
	if d.err == nil && (g.Version < 2 || g.Version > 3) {
		return nil, fmt.Errorf("unsupported GGUF version %d", g.Version)
	}
	nTensors, nKV := d.u64(), d.u64()
	if d.err == nil && (nTensors > 1<<24 || nKV > 1<<20) {
		return nil, errors.New("implausible tensor or metadata count")
	}
	for i := uint64(0); i < nKV && d.err == nil; i++ {
		key := d.str()
		typ := d.u32()
		v := d.value(typ, key, g.KV)
		if d.err == nil && v != nil {
			g.KV[key] = v
		}
	}
	for i := uint64(0); i < nTensors && d.err == nil; i++ {
		t := Tensor{Name: d.str()}
		n := d.u32()
		if n > 8 {
			return nil, fmt.Errorf("tensor %s has %d dimensions", t.Name, n)
		}
		for j := uint32(0); j < n; j++ {
			t.Dims = append(t.Dims, d.u64())
		}
		t.Type = d.u32()
		t.Offset = d.u64()
		g.Tensors = append(g.Tensors, t)
	}
	if d.err != nil {
		return nil, d.err
	}

	// The data section starts at the next multiple of the alignment.
	align := uint64(32)
	if a, ok := g.Uint("general.alignment"); ok && a > 0 {
		align = a
	}
	dataStart := (uint64(cr.n) + align - 1) / align * align
	if size > 0 {
		sizeTensors(g.Tensors, uint64(size)-dataStart)
	}
	return g, nil
}

// sizeTensors sets each tensor's size from the gap to the next tensor.
func sizeTensors(ts []Tensor, dataLen uint64) {
	idx := make([]int, len(ts))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return ts[idx[a]].Offset < ts[idx[b]].Offset })
	for k, i := range idx {
		end := dataLen
		if k+1 < len(idx) {
			end = ts[idx[k+1]].Offset
		}
		if end > ts[i].Offset {
			ts[i].Size = end - ts[i].Offset
		}
	}
}

// Str returns a string value.
func (g *File) Str(key string) string {
	s, _ := g.KV[key].(string)
	return s
}

// Uint returns an integer value of any width.
func (g *File) Uint(key string) (uint64, bool) {
	switch v := g.KV[key].(type) {
	case uint8:
		return uint64(v), true
	case uint16:
		return uint64(v), true
	case uint32:
		return uint64(v), true
	case uint64:
		return v, true
	case int8:
		return uint64(max(v, 0)), true
	case int16:
		return uint64(max(v, 0)), true
	case int32:
		return uint64(max(v, 0)), true
	case int64:
		return uint64(max(v, 0)), true
	}
	return 0, false
}

// Uints returns an integer array, or a single integer repeated n times
// (GGUF stores per-layer values either way).
func (g *File) Uints(key string, n int) ([]uint64, bool) {
	if v, ok := g.Uint(key); ok {
		out := make([]uint64, n)
		for i := range out {
			out[i] = v
		}
		return out, true
	}
	arr, ok := g.KV[key].([]any)
	if !ok {
		return nil, false
	}
	out := make([]uint64, 0, len(arr))
	for _, a := range arr {
		tmp := File{KV: map[string]any{"x": a}}
		v, ok := tmp.Uint("x")
		if !ok {
			return nil, false
		}
		out = append(out, v)
	}
	return out, true
}

// Bools returns a bool array, or a single bool repeated n times.
func (g *File) Bools(key string, n int) ([]bool, bool) {
	if b, ok := g.KV[key].(bool); ok {
		out := make([]bool, n)
		for i := range out {
			out[i] = b
		}
		return out, true
	}
	arr, ok := g.KV[key].([]any)
	if !ok {
		return nil, false
	}
	out := make([]bool, 0, len(arr))
	for _, a := range arr {
		b, ok := a.(bool)
		if !ok {
			return nil, false
		}
		out = append(out, b)
	}
	return out, true
}

// Arch is the model architecture, e.g. "qwen35moe".
func (g *File) Arch() string { return g.Str("general.architecture") }

// ArchUint reads "<arch>.<key>".
func (g *File) ArchUint(key string) (uint64, bool) { return g.Uint(g.Arch() + "." + key) }

type countReader struct {
	r io.Reader
	n int64
}

func (c *countReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

type decoder struct {
	r   io.Reader
	err error
}

func (d *decoder) read(b []byte) {
	if d.err == nil {
		_, d.err = io.ReadFull(d.r, b)
		if d.err == io.ErrUnexpectedEOF || d.err == io.EOF {
			d.err = errors.New("file ends inside the header")
		}
	}
}

func (d *decoder) u8() uint8   { var b [1]byte; d.read(b[:]); return b[0] }
func (d *decoder) u16() uint16 { var b [2]byte; d.read(b[:]); return binary.LittleEndian.Uint16(b[:]) }
func (d *decoder) u32() uint32 { var b [4]byte; d.read(b[:]); return binary.LittleEndian.Uint32(b[:]) }
func (d *decoder) u64() uint64 { var b [8]byte; d.read(b[:]); return binary.LittleEndian.Uint64(b[:]) }

func (d *decoder) str() string {
	n := d.u64()
	if d.err != nil {
		return ""
	}
	if n > 1<<24 {
		d.err = errors.New("implausibly long string")
		return ""
	}
	b := make([]byte, n)
	d.read(b)
	return string(b)
}

// GGUF value types.
const (
	tU8 = iota
	tI8
	tU16
	tI16
	tU32
	tI32
	tF32
	tBool
	tString
	tArray
	tU64
	tI64
	tF64
)

func (d *decoder) value(typ uint32, key string, kv map[string]any) any {
	switch typ {
	case tU8:
		return d.u8()
	case tI8:
		return int8(d.u8())
	case tU16:
		return d.u16()
	case tI16:
		return int16(d.u16())
	case tU32:
		return d.u32()
	case tI32:
		return int32(d.u32())
	case tF32:
		return math.Float32frombits(d.u32())
	case tBool:
		return d.u8() != 0
	case tString:
		return d.str()
	case tU64:
		return d.u64()
	case tI64:
		return int64(d.u64())
	case tF64:
		return math.Float64frombits(d.u64())
	case tArray:
		et, n := d.u32(), d.u64()
		if d.err != nil {
			return nil
		}
		if et == tArray {
			d.err = errors.New("nested arrays aren't supported")
			return nil
		}
		keep := n <= maxArray
		var out []any
		if keep {
			out = make([]any, 0, n)
		}
		for i := uint64(0); i < n && d.err == nil; i++ {
			v := d.value(et, "", nil)
			if keep {
				out = append(out, v)
			}
		}
		if !keep {
			if kv != nil {
				kv[key+".len"] = n
			}
			return nil
		}
		return out
	}
	d.err = fmt.Errorf("unknown value type %d", typ)
	return nil
}
