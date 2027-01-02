package auth

import (
	"errors"
	"strings"
	"testing"
	"testing/synctest"
	"time"
	"uuid"
)

var testConfig = TokenConfig{
	Issuer: "notgpt", Audience: "notgpt-api", SecretKey: strings.Repeat("k", 64), Lifetime: time.Hour,
}

func newTokens(t *testing.T, cfg TokenConfig) *JWTManager {
	t.Helper()
	m, err := NewJWTManager(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func newToken(t *testing.T, m *JWTManager, identityID string) string {
	t.Helper()
	token, err := m.CreateToken(uuid.New(), identityID, "ada@example.com")
	if err != nil {
		t.Fatal(err)
	}
	return token
}

func TestTokenRoundTrip(t *testing.T) {
	m := newTokens(t, testConfig)
	id := uuid.New()
	for identityID, want := range map[string]string{"identity-1": "identity-1", "": id.String()} {
		token, err := m.CreateToken(id, identityID, "ada@example.com")
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.VerifyToken(token)
		if err != nil || got != (TokenClaims{Subject: id.String(), IdentityID: want, Email: "ada@example.com"}) {
			t.Errorf("VerifyToken = %+v, %v", got, err)
		}
	}
}

func TestTokenExpires(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := newTokens(t, testConfig)
		token := newToken(t, m, "")
		time.Sleep(time.Hour + clockSkew - time.Second)
		if _, err := m.VerifyToken(token); err != nil {
			t.Errorf("refused within the clock skew: %v", err)
		}
		time.Sleep(time.Second)
		if _, err := m.VerifyToken(token); !errors.Is(err, ErrTokenExpired) {
			t.Errorf("got %v, want ErrTokenExpired", err)
		}
	})
}

func TestTokenRefused(t *testing.T) {
	m := newTokens(t, testConfig)
	with := func(change func(*TokenConfig)) string {
		cfg := testConfig
		change(&cfg)
		return newToken(t, newTokens(t, cfg), "")
	}
	// resign gives a header and payload a valid signature.
	resign := func(header, payload string) string {
		signed := tokenEncoding.EncodeToString([]byte(header)) + "." + tokenEncoding.EncodeToString([]byte(payload))
		return signed + "." + tokenEncoding.EncodeToString(m.sign(signed))
	}
	const header = `{"alg":"HS512","typ":"JWT"}`
	const claims = `{"iss":"notgpt","aud":"notgpt-api","sub":"1","exp":99999999999}`
	if _, err := m.VerifyToken(resign(header, claims)); err != nil {
		t.Fatalf("the hand-made token must be valid: %v", err)
	}
	valid := strings.Split(newToken(t, m, ""), ".")
	none := tokenEncoding.EncodeToString([]byte(`{"alg":"none"}`))
	tests := map[string]string{
		"empty":               "",
		"not a token":         "abc",
		"no signature":        valid[0] + "." + valid[1] + ".",
		"extra part":          strings.Join(valid, ".") + ".x",
		"payload swapped":     valid[0] + "." + strings.Split(newToken(t, m, "admin"), ".")[1] + "." + valid[2],
		"algorithm none":      none + "." + valid[1] + ".",
		"other algorithm":     resign(`{"alg":"HS256","typ":"JWT"}`, claims),
		"other secret":        with(func(c *TokenConfig) { c.SecretKey = strings.Repeat("x", 64) }),
		"other issuer":        with(func(c *TokenConfig) { c.Issuer = "evil" }),
		"other audience":      with(func(c *TokenConfig) { c.Audience = "evil" }),
		"no subject":          resign(header, strings.Replace(claims, `"sub":"1"`, `"sub":""`, 1)),
		"not valid yet":       resign(header, strings.Replace(claims, `"sub"`, `"nbf":99999999998,"sub"`, 1)),
		"payload not JSON":    resign(header, "{"),
		"without expiry time": resign(header, `{"iss":"notgpt","aud":"notgpt-api","sub":"1"}`),
	}
	for name, token := range tests {
		want := ErrTokenInvalid
		if name == "without expiry time" {
			want = ErrTokenExpired
		}
		if got, err := m.VerifyToken(token); !errors.Is(err, want) || got != (TokenClaims{}) {
			t.Errorf("%s: got %+v, %v, want %v", name, got, err, want)
		}
	}
}

func TestTokenConfigChecked(t *testing.T) {
	for _, change := range []func(*TokenConfig){
		func(c *TokenConfig) { c.SecretKey = "" },
		func(c *TokenConfig) { c.SecretKey = strings.Repeat("k", 63) },
		func(c *TokenConfig) { c.Lifetime = 0 },
	} {
		cfg := testConfig
		change(&cfg)
		if _, err := NewJWTManager(cfg); err == nil {
			t.Errorf("accepted %+v", cfg)
		}
	}
}
