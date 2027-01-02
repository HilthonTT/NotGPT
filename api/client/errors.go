package client

import (
	"errors"
	"fmt"
	"net/http"

	"notgpt/api"
)

// Error is a non-2xx response.
type Error struct {
	Status  int
	Problem api.Problem
}

func (e *Error) Error() string {
	title := e.Problem.Title
	if title == "" {
		title = http.StatusText(e.Status)
	}
	if title == "" {
		title = "server error"
	}
	msg := fmt.Sprintf("%s (%d)", title, e.Status)
	if e.Problem.Detail != "" {
		msg += ": " + e.Problem.Detail
	}
	return msg
}

// IsUnauthorized reports whether err is, or wraps, a 401 from the server.
func IsUnauthorized(err error) bool {
	var e *Error
	return errors.As(err, &e) && e.Status == http.StatusUnauthorized
}
