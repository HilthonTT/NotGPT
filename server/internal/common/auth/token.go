package auth

import (
	"crypto/hmac"
	"crypto/sha512"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
	"uuid"
)

const (
	// minSecretSize is the smallest key RFC 7518 allows for HS512.
	minSecretSize = sha512.Size
	// clockSkew is how far the clocks of two servers may differ.
	clockSkew = 30 * time.Second
)

// tokenEncoding is strict, so that a token has only one valid spelling.
var tokenEncoding = base64.RawURLEncoding.Strict()

// tokenHeader is the encoded header of every token.
var tokenHeader = tokenEncoding.EncodeToString([]byte(`{"alg":"HS512","typ":"JWT"}`))

// The reasons VerifyToken refuses a token.
var (
	ErrTokenInvalid = errors.New("invalid bearer token")
	ErrTokenExpired = errors.New("expired bearer token")
)

// TokenConfig configures a JWTManager.
type TokenConfig struct {
	Issuer    string
	Audience  string
	SecretKey string        // at least 64 bytes
	Lifetime  time.Duration // how long a token is valid
}

// TokenClaims says who a verified token belongs to.
type TokenClaims struct {
	Subject    string // the internal user ID
	IdentityID string
	Email      string
}

// JWTManager issues and verifies JSON Web Tokens signed with HMAC-SHA512 (HS512). It accepts only
// tokens of its own making: another algorithm, including "none", is refused.
type JWTManager struct {
	cfg TokenConfig
}

// NewJWTManager checks the configuration, because a short secret would let anyone forge tokens.
func NewJWTManager(cfg TokenConfig) (*JWTManager, error) {
	if len(cfg.SecretKey) < minSecretSize {
		return nil, fmt.Errorf("the token secret has %d bytes, but needs at least %d", len(cfg.SecretKey), minSecretSize)
	}
	if cfg.Lifetime <= 0 {
		return nil, errors.New("the token lifetime must be positive")
	}
	return &JWTManager{cfg: cfg}, nil
}

// jwtClaims is the payload of a token. Times are in Unix seconds.
type jwtClaims struct {
	ID         string `json:"jti"`
	Issuer     string `json:"iss"`
	Audience   string `json:"aud"`
	Subject    string `json:"sub"`
	IdentityID string `json:"identity_id,omitempty"`
	Email      string `json:"email,omitempty"`
	IssuedAt   int64  `json:"iat"`
	NotBefore  int64  `json:"nbf"`
	ExpiresAt  int64  `json:"exp"`
}

// CreateToken returns a signed token for a user. Permissions are not part of it: the guard looks
// them up, so that changes apply to tokens already issued.
func (m *JWTManager) CreateToken(userID uuid.UUID, identityID, email string) (string, error) {
	now := time.Now()
	payload, err := json.Marshal(jwtClaims{
		ID:         uuid.New().String(),
		Issuer:     m.cfg.Issuer,
		Audience:   m.cfg.Audience,
		Subject:    userID.String(),
		IdentityID: identityID,
		Email:      email,
		IssuedAt:   now.Unix(),
		NotBefore:  now.Unix(),
		ExpiresAt:  now.Add(m.cfg.Lifetime).Unix(),
	})
	if err != nil {
		return "", err
	}
	signed := tokenHeader + "." + tokenEncoding.EncodeToString(payload)
	return signed + "." + tokenEncoding.EncodeToString(m.sign(signed)), nil
}

// VerifyToken checks a token's signature, issuer, audience and validity period. It returns
// ErrTokenInvalid or ErrTokenExpired for a token that must be refused.
func (m *JWTManager) VerifyToken(token string) (TokenClaims, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 3 || parts[0] != tokenHeader {
		return TokenClaims{}, ErrTokenInvalid
	}
	signature, err := tokenEncoding.DecodeString(parts[2])
	if err != nil || !hmac.Equal(signature, m.sign(parts[0]+"."+parts[1])) {
		return TokenClaims{}, ErrTokenInvalid
	}
	payload, err := tokenEncoding.DecodeString(parts[1])
	if err != nil {
		return TokenClaims{}, ErrTokenInvalid
	}
	var c jwtClaims
	if err := json.Unmarshal(payload, &c); err != nil {
		return TokenClaims{}, ErrTokenInvalid
	}
	now := time.Now()
	if c.Issuer != m.cfg.Issuer || c.Audience != m.cfg.Audience || c.Subject == "" ||
		now.Add(clockSkew).Before(time.Unix(c.NotBefore, 0)) {
		return TokenClaims{}, ErrTokenInvalid
	}
	if !now.Add(-clockSkew).Before(time.Unix(c.ExpiresAt, 0)) {
		return TokenClaims{}, ErrTokenExpired
	}
	claims := TokenClaims{Subject: c.Subject, IdentityID: c.IdentityID, Email: c.Email}
	if claims.IdentityID == "" {
		claims.IdentityID = c.Subject
	}
	return claims, nil
}

func (m *JWTManager) sign(signed string) []byte {
	mac := hmac.New(sha512.New, []byte(m.cfg.SecretKey))
	mac.Write([]byte(signed))
	return mac.Sum(nil)
}
