package client

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"notgpt/api"
)

// Generate starts a reply and returns a channel of stream events. The channel closes when the
// stream ends; cancel ctx to stop generation early. Unless ctx is cancelled, the stream always
// has a message_end or error event: one that breaks off gets an error event from the client.
func (c *Client) Generate(ctx context.Context, conversationID string, req api.GenerateRequest) (<-chan api.StreamEvent, error) {
	resp, err := c.request(ctx, http.MethodPost, conversationPath(conversationID)+"/generate", req)
	if err != nil {
		return nil, err
	}
	ch := make(chan api.StreamEvent, 64)
	go func() {
		defer close(ch)
		defer resp.Body.Close()
		// send gives up when ctx is cancelled, so an abandoned channel does not leak the goroutine.
		send := func(ev api.StreamEvent) bool {
			select {
			case ch <- ev:
				return true
			case <-ctx.Done():
				return false
			}
		}
		if err := readEvents(resp.Body, send); err != nil && ctx.Err() == nil {
			send(api.StreamEvent{Type: api.EventError, Error: err.Error()})
		}
	}()
	return ch, nil
}

// readEvents passes the server-sent events in r to send until the stream ends or send returns
// false. It returns an error if the stream breaks off before a message_end or error event.
func readEvents(r io.Reader, send func(api.StreamEvent) bool) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64<<10), 16<<20)
	var data []string // the data lines of the current event
	finished := false
	for sc.Scan() {
		line := sc.Text()
		if value, ok := strings.CutPrefix(line, "data:"); ok {
			data = append(data, strings.TrimPrefix(value, " "))
			continue
		}
		if line != "" || len(data) == 0 {
			continue // a comment, another field, or a blank line with no event before it
		}
		var ev api.StreamEvent
		if err := json.Unmarshal([]byte(strings.Join(data, "\n")), &ev); err != nil {
			return fmt.Errorf("bad stream event: %w", err)
		}
		data = nil
		if !send(ev) {
			return nil
		}
		if ev.Type == api.EventMessageEnd || ev.Type == api.EventError {
			finished = true
		}
	}
	if finished {
		return nil // the reply is complete, so a connection error after it does not matter
	}
	if err := sc.Err(); err != nil {
		return fmt.Errorf("reading the stream: %w", err)
	}
	return errors.New("the server closed the stream before the reply was finished")
}
