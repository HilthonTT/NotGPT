package client

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"notgpt/api"
)

// serve returns a client for a server that answers every request with h.
func serve(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return New(srv.URL+"/", "secret")
}

func TestGenerate(t *testing.T) {
	const (
		delta = "event: text_delta\ndata: {\"type\":\"text_delta\",\"text\":\"hi\"}\n\n"
		end   = "data: {\"type\":\"message_end\",\"stop_reason\":\"end_turn\"}\n\n"
	)
	tests := []struct {
		name, body string
		want       []string // event types
	}{
		{"complete", delta + end, []string{"text_delta", "message_end"}},
		{"CRLF and comments", strings.ReplaceAll(": ping\n\n"+delta+end, "\n", "\r\n"), []string{"text_delta", "message_end"}},
		{"data on two lines", "data: {\"type\":\ndata: \"message_end\"}\n\n", []string{"message_end"}},
		{"server error", "data: {\"type\":\"error\",\"error\":\"boom\"}\n\n", []string{"error"}},
		{"cut off", delta, []string{"text_delta", "error"}},
		{"cut off inside an event", delta + "data: {\"type\":", []string{"text_delta", "error"}},
		{"empty", "", []string{"error"}},
		{"bad JSON", delta + "data: {oops\n\n" + end, []string{"text_delta", "error"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := serve(t, func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, tt.body) })
			ch, err := c.Generate(t.Context(), "c1", api.GenerateRequest{})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for ev := range ch {
				got = append(got, ev.Type)
				if ev.Type == api.EventError && ev.Error == "" {
					t.Error("error event without a message")
				}
			}
			if fmt.Sprint(got) != fmt.Sprint(tt.want) {
				t.Errorf("got events %v, want %v", got, tt.want)
			}
		})
	}
}

// TestGenerateCancel checks that cancelling ends the stream without an error event.
func TestGenerateCancel(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "data: {\"type\":\"text_delta\"}\n\n")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ch, err := c.Generate(ctx, "c1", api.GenerateRequest{})
	if err != nil {
		t.Fatal(err)
	}
	<-ch
	cancel()
	select {
	case ev, ok := <-ch:
		if ok {
			t.Errorf("got %+v after cancelling", ev)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the channel was not closed")
	}
}

func TestPathsAreEscaped(t *testing.T) {
	var got string
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		got = r.Method + " " + r.RequestURI
		io.WriteString(w, "{}")
	})
	const id = "a/b?c"
	calls := map[string]func() error{
		"GET /api/conversations/a%2Fb%3Fc":    func() error { _, err := c.GetConversation(t.Context(), id); return err },
		"PATCH /api/conversations/a%2Fb%3Fc":  func() error { _, err := c.RenameConversation(t.Context(), id, "x"); return err },
		"DELETE /api/conversations/a%2Fb%3Fc": func() error { return c.DeleteConversation(t.Context(), id) },
		"POST /api/conversations/a%2Fb%3Fc/generate": func() error {
			ch, err := c.Generate(t.Context(), id, api.GenerateRequest{})
			if err == nil {
				for range ch {
				}
			}
			return err
		},
	}
	for want, do := range calls {
		if err := do(); err != nil || got != want {
			t.Errorf("sent %q (%v), want %q", got, err, want)
		}
	}
}

func TestErrors(t *testing.T) {
	tests := []struct {
		status     int
		body, want string
	}{
		{401, `{"title":"Unauthorized","detail":"token expired"}`, "Unauthorized (401): token expired"},
		{404, `{"title":"Not found"}`, "Not found (404)"},
		{400, `{"detail":"bad name"}`, "Bad Request (400): bad name"},
		{502, `<html>`, "Bad Gateway (502)"},
		{599, ``, "server error (599)"},
	}
	for _, tt := range tests {
		c := serve(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(tt.status)
			io.WriteString(w, tt.body)
		})
		_, err := c.Me(t.Context())
		if err == nil || err.Error() != tt.want {
			t.Errorf("status %d: got error %v, want %q", tt.status, err, tt.want)
		}
		if got := IsUnauthorized(fmt.Errorf("loading user: %w", err)); got != (tt.status == 401) {
			t.Errorf("status %d: IsUnauthorized = %v", tt.status, got)
		}
	}
	if IsUnauthorized(nil) || IsUnauthorized(errors.New("x")) {
		t.Error("IsUnauthorized must be false for other errors")
	}
}

// TestZeroHTTPClient checks that a Client made without New works.
func TestZeroHTTPClient(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer secret" {
			t.Errorf("Authorization = %q", got)
		}
	})
	if err := (&Client{BaseURL: c.BaseURL, Token: c.Token}).Health(t.Context()); err != nil {
		t.Error(err)
	}
}

func TestRequestAndResponseBodies(t *testing.T) {
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if want := `{"username":"ada","password":"pw"}`; string(body) != want {
			t.Errorf("body = %s, want %s", body, want)
		}
		if got := r.Header.Get("Content-Type"); got != "application/json" {
			t.Errorf("Content-Type = %q", got)
		}
		io.WriteString(w, `{"token":"t1","user":{"username":"ada"}}`)
	})
	got, err := c.Login(t.Context(), "ada", "pw")
	if err != nil || got.Token != "t1" || got.User.Username != "ada" {
		t.Errorf("Login = %+v, %v", got, err)
	}
}
