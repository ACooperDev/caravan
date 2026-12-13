package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// fakeServer streams a reply like llama-server: thinking, then content,
// then timings. It records each request's messages.
func fakeServer(t *testing.T, got *[][]Message, pause time.Duration) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []Message `json:"messages"`
			Stream   bool      `json:"stream"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		if !req.Stream {
			t.Error("not streamed")
		}
		*got = append(*got, req.Messages)
		w.Header().Set("Content-Type", "text/event-stream")
		send := func(s string) {
			fmt.Fprintf(w, "data: %s\n\n", s)
			w.(http.Flusher).Flush()
		}
		send(`{"choices":[{"delta":{"reasoning_content":"Hmm."}}]}`)
		send(`{"choices":[{"delta":{"content":"\n\nHello"}}]}`)
		for i := 0; i < 3; i++ {
			select {
			case <-r.Context().Done():
				return
			case <-time.After(pause):
			}
			send(`{"choices":[{"delta":{"content":" there"}}]}`)
		}
		send(`{"choices":[{"delta":{}}],"timings":{"predicted_n":5,"predicted_per_second":42.5}}`)
		send(`[DONE]`)
	}))
}

func TestSendStreamsAndKeepsHistory(t *testing.T) {
	var got [][]Message
	srv := fakeServer(t, &got, 0)
	defer srv.Close()
	var out strings.Builder
	s := &Session{BaseURL: srv.URL, Model: "m", System: "Be kind.", Out: &out, ShowThinking: true}

	st, err := s.Send(context.Background(), "hi")
	if err != nil {
		t.Fatal(err)
	}
	if out.String() != "Hmm.\n\nHello there there there\n" {
		t.Errorf("output %q", out.String())
	}
	if st.Tokens != 5 || st.PerSecond != 42.5 || st.String() != "5 tokens, 42.5 tok/s" {
		t.Errorf("stats %+v", st)
	}

	out.Reset()
	s.ShowThinking = false
	if _, err := s.Send(context.Background(), "again"); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out.String(), "Hmm") {
		t.Errorf("thinking shown though hidden: %q", out.String())
	}
	// Second request: system, first exchange (without the thinking), new message.
	want := []Message{{"system", "Be kind."}, {"user", "hi"}, {"assistant", "Hello there there there"}, {"user", "again"}}
	if fmt.Sprint(got[1]) != fmt.Sprint(want) {
		t.Errorf("history sent:\n got %v\nwant %v", got[1], want)
	}

	s.Reset()
	s.Send(context.Background(), "new")
	if len(got[2]) != 2 {
		t.Errorf("after reset, sent %v", got[2])
	}
}

func TestStopReply(t *testing.T) {
	var got [][]Message
	srv := fakeServer(t, &got, 300*time.Millisecond)
	defer srv.Close()
	var out strings.Builder
	s := &Session{BaseURL: srv.URL, Model: "m", Out: &out}
	ctx, cancel := context.WithTimeout(context.Background(), 450*time.Millisecond)
	defer cancel()
	st, err := s.Send(ctx, "hi")
	if err != nil {
		t.Fatal(err)
	}
	if !st.Stopped || strings.Count(out.String(), "there") != 1 {
		t.Errorf("stats %+v, output %q", st, out.String())
	}
	// What came so far stays in the conversation.
	if len(s.History) != 2 || s.History[1].Content != "Hello there" {
		t.Errorf("history %v", s.History)
	}
}

func TestServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"bad"}`, http.StatusInternalServerError)
	}))
	defer srv.Close()
	s := &Session{BaseURL: srv.URL, Model: "m", Out: &strings.Builder{}}
	if _, err := s.Send(context.Background(), "hi"); err == nil || !strings.Contains(err.Error(), "bad") {
		t.Errorf("error %v", err)
	}
	if len(s.History) != 0 {
		t.Error("failed message kept in history")
	}
}
