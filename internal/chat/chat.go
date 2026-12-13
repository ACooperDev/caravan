// Package chat is a small terminal chat with the model Caravan runs, over
// its OpenAI-compatible API.
package chat

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// Message is one turn of the conversation.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Session is a conversation with one model.
type Session struct {
	BaseURL      string // e.g. http://127.0.0.1:8080
	Model        string
	System       string // optional system prompt
	Out          io.Writer
	ShowThinking bool // print the model's thinking (dimmed when Faint)
	Faint        bool // the output is a terminal: dim the thinking
	HTTP         *http.Client
	History      []Message
}

// Stats describe one reply.
type Stats struct {
	Tokens    int     // generated tokens
	PerSecond float64 // generation speed
	Stopped   bool    // the user stopped the reply
}

func (s Stats) String() string {
	if s.Tokens == 0 {
		return ""
	}
	out := fmt.Sprintf("%d tokens, %.1f tok/s", s.Tokens, s.PerSecond)
	if s.Stopped {
		out += ", stopped"
	}
	return out
}

const (
	faintOn  = "\x1b[2m"
	faintOff = "\x1b[22m"
)

// Reset starts the conversation over.
func (s *Session) Reset() { s.History = nil }

// Send sends the user's message and streams the reply to Out. Cancelling
// ctx stops the reply; what came so far stays in the conversation.
func (s *Session) Send(ctx context.Context, text string) (Stats, error) {
	msgs := make([]Message, 0, len(s.History)+2)
	if s.System != "" {
		msgs = append(msgs, Message{"system", s.System})
	}
	msgs = append(msgs, s.History...)
	msgs = append(msgs, Message{"user", text})
	body, _ := json.Marshal(map[string]any{
		"model": s.Model, "messages": msgs, "stream": true,
	})
	req, err := http.NewRequestWithContext(ctx, "POST", s.BaseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return Stats{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	client := s.HTTP
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return Stats{Stopped: true}, nil
		}
		return Stats{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return Stats{}, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(b)))
	}

	var reply strings.Builder
	var st Stats
	thinking := false // in the middle of printing thinking
	var first time.Time
	chunks := 0
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4<<20)
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content   string `json:"content"`
					Reasoning string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Timings *struct {
				PredictedN         int     `json:"predicted_n"`
				PredictedPerSecond float64 `json:"predicted_per_second"`
			} `json:"timings"`
		}
		if json.Unmarshal([]byte(data), &chunk) != nil {
			continue
		}
		if t := chunk.Timings; t != nil && t.PredictedN > 0 {
			st.Tokens, st.PerSecond = t.PredictedN, t.PredictedPerSecond
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		d := chunk.Choices[0].Delta
		if d.Reasoning != "" || d.Content != "" {
			chunks++
			if first.IsZero() {
				first = time.Now()
			}
		}
		if d.Reasoning != "" && s.ShowThinking {
			if !thinking {
				thinking = true
				if s.Faint {
					fmt.Fprint(s.Out, faintOn)
				}
			}
			fmt.Fprint(s.Out, d.Reasoning)
		}
		if d.Content != "" {
			if thinking {
				thinking = false
				if s.Faint {
					fmt.Fprint(s.Out, faintOff)
				}
				fmt.Fprint(s.Out, "\n\n")
			}
			if reply.Len() == 0 {
				d.Content = strings.TrimLeft(d.Content, "\n")
			}
			reply.WriteString(d.Content)
			fmt.Fprint(s.Out, d.Content)
		}
	}
	if thinking && s.Faint {
		fmt.Fprint(s.Out, faintOff)
	}
	fmt.Fprintln(s.Out)
	err = sc.Err()
	if ctx.Err() != nil {
		st.Stopped, err = true, nil
	}
	if st.Tokens == 0 && chunks > 1 {
		// No timings from the server (or stopped early): measure here,
		// roughly one token per streamed piece.
		st.Tokens = chunks
		if d := time.Since(first); d > 0 {
			st.PerSecond = float64(chunks-1) / d.Seconds()
		}
	}
	if err != nil && !errors.Is(err, context.Canceled) {
		return st, err
	}
	s.History = append(s.History, Message{"user", text}, Message{"assistant", reply.String()})
	return st, nil
}
