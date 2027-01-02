package domain

import (
	"errors"
	"fmt"
	"testing"
)

func TestErrorIs(t *testing.T) {
	notFound := NewNotFound("User.NotFound", "The user was not found.")
	wrapped := fmt.Errorf("loading: %w", NewNotFound("User.NotFound", "No user 7."))
	if !errors.Is(wrapped, notFound) {
		t.Error("errors with the same code and type must match")
	}
	for _, other := range []error{
		NewNotFound("Chat.NotFound", ""), NewConflict("User.NotFound", ""), errors.New("User.NotFound"),
	} {
		if errors.Is(wrapped, other) {
			t.Errorf("%v must not match %v", wrapped, other)
		}
	}
}

func TestResult(t *testing.T) {
	if r := Success(7); !r.IsSuccess() || r.IsFailure() || r.Value() != 7 {
		t.Errorf("Success = %+v", r)
	}
	if r := Failure[int](NewProblem("A.B", "no")); r.IsSuccess() || !r.IsFailure() || r.Error().Code != "A.B" || r.Value() != 0 {
		t.Errorf("Failure = %+v", r)
	}
	if !SuccessUnit().IsSuccess() || !FailureUnit(NewProblem("A.B", "no")).IsFailure() {
		t.Error("unit results have the wrong outcome")
	}
}
