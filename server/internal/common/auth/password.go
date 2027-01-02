package auth

import (
	"context"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha512"
	"crypto/subtle"
	"encoding/base64"
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
)

const (
	passwordScheme     = "pbkdf2-sha512"
	passwordIterations = 220_000
	passwordSaltSize   = 16
	passwordKeySize    = 32

	// maxPasswordIterations stops a corrupt hash from keeping a processor busy for minutes.
	maxPasswordIterations = 10_000_000
)

// errPasswordHash means a stored hash was not made by PasswordHasher.
var errPasswordHash = errors.New("unsupported password hash")

// PasswordHasher hashes passwords with PBKDF2-HMAC-SHA512, as "$pbkdf2-sha512$i=<iterations>$<salt>$<key>".
// The iteration count is part of the hash, so raising it later keeps old hashes valid.
//
// A hash keeps a core busy for a noticeable time, so only a limited number run at once and a burst
// of sign-ins waits its turn.
type PasswordHasher struct {
	slots chan struct{}
}

// NewPasswordHasher returns a hasher that leaves one processor free for other requests.
func NewPasswordHasher() *PasswordHasher {
	return &PasswordHasher{slots: make(chan struct{}, max(1, runtime.GOMAXPROCS(0)-1))}
}

// Hash returns a hash of password with a new random salt. It fails if ctx is cancelled while waiting.
func (h *PasswordHasher) Hash(ctx context.Context, password string) (string, error) {
	salt := make([]byte, passwordSaltSize)
	rand.Read(salt) // never fails
	key, err := h.deriveKey(ctx, password, salt, passwordIterations, passwordKeySize)
	if err != nil {
		return "", err
	}
	encode := base64.RawStdEncoding.EncodeToString
	return fmt.Sprintf("$%s$i=%d$%s$%s", passwordScheme, passwordIterations, encode(salt), encode(key)), nil
}

// Verify reports whether password matches a hash made by Hash. An unreadable hash is an error, so
// that damaged data does not look like a wrong password.
func (h *PasswordHasher) Verify(ctx context.Context, password, encodedHash string) (bool, error) {
	salt, want, iterations, err := parsePasswordHash(encodedHash)
	if err != nil {
		return false, err
	}
	got, err := h.deriveKey(ctx, password, salt, iterations, len(want))
	if err != nil {
		return false, err
	}
	return subtle.ConstantTimeCompare(got, want) == 1, nil
}

// deriveKey runs PBKDF2 once a slot is free. Once started, it always runs to its end.
func (h *PasswordHasher) deriveKey(ctx context.Context, password string, salt []byte, iterations, size int) ([]byte, error) {
	select {
	case h.slots <- struct{}{}:
		defer func() { <-h.slots }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return pbkdf2.Key(sha512.New, password, salt, iterations, size)
}

func parsePasswordHash(encoded string) (salt, key []byte, iterations int, err error) {
	parts := strings.Split(encoded, "$")
	if len(parts) != 5 || parts[0] != "" || parts[1] != passwordScheme {
		return nil, nil, 0, errPasswordHash
	}
	count, ok := strings.CutPrefix(parts[2], "i=")
	iterations, err = strconv.Atoi(count)
	if !ok || err != nil || iterations < 1 || iterations > maxPasswordIterations {
		return nil, nil, 0, errPasswordHash
	}
	salt, saltErr := base64.RawStdEncoding.DecodeString(parts[3])
	key, keyErr := base64.RawStdEncoding.DecodeString(parts[4])
	// A short key would match wrong passwords by chance.
	if saltErr != nil || keyErr != nil || len(salt) < 8 || len(key) < 16 || len(key) > sha512.Size {
		return nil, nil, 0, errPasswordHash
	}
	return salt, key, iterations, nil
}
