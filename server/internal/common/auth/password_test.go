package auth

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestPasswordHasher(t *testing.T) {
	h := NewPasswordHasher()
	hash, err := h.Hash(t.Context(), "correct horse")
	if err != nil || !strings.HasPrefix(hash, "$pbkdf2-sha512$i=220000$") {
		t.Fatalf("Hash = %q, %v", hash, err)
	}
	if other, _ := h.Hash(t.Context(), "correct horse"); other == hash {
		t.Error("two hashes of one password must differ in their salt")
	}
	for password, want := range map[string]bool{"correct horse": true, "Correct horse": false, "": false} {
		if got, err := h.Verify(t.Context(), password, hash); got != want || err != nil {
			t.Errorf("Verify(%q) = %v, %v, want %v", password, got, err, want)
		}
	}
}

// TestPasswordVector checks a PBKDF2-HMAC-SHA512 result computed by another implementation.
func TestPasswordVector(t *testing.T) {
	const hash = "$pbkdf2-sha512$i=1000$c2FsdHNhbHQ$Q6v4xwJ8a9nWPp2BeEoAYYhHSo2xRmPWART17vTpSxs"
	if ok, err := NewPasswordHasher().Verify(t.Context(), "password", hash); !ok || err != nil {
		t.Errorf("Verify = %v, %v", ok, err)
	}
}

func TestPasswordBadHash(t *testing.T) {
	const salt, key = "c2FsdHNhbHQ", "AAAAAAAAAAAAAAAAAAAAAA"
	for _, hash := range []string{
		"", "password", "$argon2id$v=19$m=19456,t=2,p=1$" + salt + "$" + key,
		"$pbkdf2-sha512$i=0$" + salt + "$" + key, "$pbkdf2-sha512$i=99999999$" + salt + "$" + key,
		"$pbkdf2-sha512$1000$" + salt + "$" + key, "$pbkdf2-sha512$i=1000$" + salt + "$",
		"$pbkdf2-sha512$i=1000$$" + key, "$pbkdf2-sha512$i=1000$!!$" + key,
	} {
		if ok, err := NewPasswordHasher().Verify(t.Context(), "x", hash); ok || !errors.Is(err, errPasswordHash) {
			t.Errorf("Verify with hash %q = %v, %v", hash, ok, err)
		}
	}
}

// TestPasswordWaitCancelled checks that a caller waiting for a slot stops when its request does.
func TestPasswordWaitCancelled(t *testing.T) {
	h := &PasswordHasher{slots: make(chan struct{}, 1)}
	h.slots <- struct{}{}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := h.Hash(ctx, "x"); !errors.Is(err, context.Canceled) {
		t.Errorf("Hash = %v, want context.Canceled", err)
	}
}
