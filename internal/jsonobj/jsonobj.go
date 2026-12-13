// Package jsonobj edits JSON objects in other programs' settings files
// (pi's models.json, OpenCode's opencode.json) without disturbing the rest.
package jsonobj

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
)

// Object is a JSON object that keeps its keys in order, with the values
// left as raw JSON, so a rewrite changes only what Caravan sets.
type Object struct {
	keys []string
	vals map[string]json.RawMessage
}

func Parse(data []byte) (*Object, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	tok, err := dec.Token()
	if err != nil {
		return nil, err
	}
	if d, ok := tok.(json.Delim); !ok || d != '{' {
		return nil, errors.New("not a JSON object")
	}
	o := &Object{vals: map[string]json.RawMessage{}}
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key := tok.(string) // object keys are always strings
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		if _, dup := o.vals[key]; !dup {
			o.keys = append(o.keys, key)
		}
		o.vals[key] = v
	}
	if _, err := dec.Token(); err != nil { // the closing brace
		return nil, err
	}
	if _, err := dec.Token(); err == nil {
		return nil, errors.New("extra data after the JSON object")
	}
	return o, nil
}

func (o *Object) Get(key string) (json.RawMessage, bool) {
	v, ok := o.vals[key]
	return v, ok
}

func (o *Object) SetRaw(key string, v json.RawMessage) {
	if o.vals == nil {
		o.vals = map[string]json.RawMessage{}
	}
	if _, ok := o.vals[key]; !ok {
		o.keys = append(o.keys, key)
	}
	o.vals[key] = v
}

// Set stores v (any JSON-encodable value) under key.
func (o *Object) Set(key string, v any) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		panic(err) // only called with plain values
	}
	o.SetRaw(key, bytes.TrimSpace(buf.Bytes()))
}

func (o *Object) SetDefault(key string, v any) {
	if _, ok := o.vals[key]; !ok {
		o.Set(key, v)
	}
}

func (o *Object) SetObject(key string, c *Object) {
	raw, err := c.Marshal()
	if err != nil {
		panic(err)
	}
	o.SetRaw(key, raw)
}

func (o *Object) Remove(key string) {
	if _, ok := o.vals[key]; !ok {
		return
	}
	delete(o.vals, key)
	for i, k := range o.keys {
		if k == key {
			o.keys = append(o.keys[:i], o.keys[i+1:]...)
			break
		}
	}
}

// Child returns the object under key (a new one if it's missing). Store it
// back with SetObject after changing it.
func (o *Object) Child(key string) (*Object, error) {
	raw, ok := o.vals[key]
	if !ok || string(raw) == "null" {
		return &Object{}, nil
	}
	c, err := Parse(raw)
	if err != nil {
		return nil, errors.New(`"` + key + `" isn't a JSON object`)
	}
	return c, nil
}

func (o *Object) Marshal() (json.RawMessage, error) {
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, k := range o.keys {
		if i > 0 {
			buf.WriteByte(',')
		}
		kb, err := json.Marshal(k)
		if err != nil {
			return nil, err
		}
		buf.Write(kb)
		buf.WriteByte(':')
		buf.Write(o.vals[k])
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// Len is the number of keys.
func (o *Object) Len() int { return len(o.keys) }

// WriteAtomic replaces path with data, so a reader never sees half a file.
func WriteAtomic(path string, data []byte, mode fs.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".caravan-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name()) // no-op after the rename
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmp.Name(), mode); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}
