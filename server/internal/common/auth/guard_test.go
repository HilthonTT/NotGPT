package auth

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"
	"uuid"

	"notgpt/server/internal/common/domain"
)

// fakePermissions knows the users in its map and counts lookups.
type fakePermissions struct {
	users   map[string]UserPermissions
	err     error
	lookups int
}

func (f *fakePermissions) GetUserPermissions(_ context.Context, identityID string) (domain.Result[UserPermissions], error) {
	f.lookups++
	if u, ok := f.users[identityID]; ok || f.err != nil {
		return domain.Success(u), f.err
	}
	return domain.Failure[UserPermissions](domain.NewNotFound("Users.NotFound", "no such user")), nil
}

func permissions(codes ...string) UserPermissions {
	p := UserPermissions{UserID: uuid.New(), Permissions: map[string]struct{}{}}
	for _, c := range codes {
		p.Permissions[c] = struct{}{}
	}
	return p
}

// serve sends a request through h and returns the answer.
func serve(h http.HandlerFunc, authorization string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(http.MethodGet, "/", nil)
	if authorization != "" {
		r.Header.Set("Authorization", authorization)
	}
	w := httptest.NewRecorder()
	h(w, r)
	return w
}

// whoami answers with the caller's identity ID.
func whoami(w http.ResponseWriter, r *http.Request) {
	p, ok := PrincipalFromContext(r.Context())
	if !ok {
		p.IdentityID = "anonymous"
	}
	w.Write([]byte(p.IdentityID))
}

func TestGuard(t *testing.T) {
	tokens := newTokens(t, testConfig)
	g := NewGuard(tokens, &fakePermissions{users: map[string]UserPermissions{
		"admin": permissions(PermSystemRead), "user": permissions(),
	}}, NewCache())
	admin, user, gone := newToken(t, tokens, "admin"), newToken(t, tokens, "user"), newToken(t, tokens, "gone")

	tests := []struct {
		name, authorization string
		guarded, signedIn   int
		identified          string
	}{
		{"admin", "Bearer " + admin, 200, 200, "admin"},
		{"lower-case scheme", "bearer  " + admin, 200, 200, "admin"},
		{"no permission", "Bearer " + user, 403, 200, "user"},
		{"unknown user", "Bearer " + gone, 401, 401, "anonymous"},
		{"no header", "", 401, 401, "anonymous"},
		{"no token", "Bearer", 401, 401, "anonymous"},
		{"other scheme", "Basic " + admin, 401, 401, "anonymous"},
		{"bad token", "Bearer x" + admin, 401, 401, "anonymous"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := serve(g.RequirePermission(PermSystemRead, whoami), tt.authorization)
			if w.Code != tt.guarded {
				t.Errorf("guarded endpoint answered %d, want %d", w.Code, tt.guarded)
			}
			if w.Code != 200 && !strings.Contains(w.Body.String(), `"status":`) {
				t.Errorf("no problem details in %q", w.Body)
			}
			if (w.Header().Get("WWW-Authenticate") != "") != (w.Code == 401) {
				t.Errorf("WWW-Authenticate = %q with status %d", w.Header().Get("WWW-Authenticate"), w.Code)
			}
			if w := serve(g.RequirePermission("", whoami), tt.authorization); w.Code != tt.signedIn {
				t.Errorf("endpoint for signed-in users answered %d, want %d", w.Code, tt.signedIn)
			}
			if w := serve(g.Identify(whoami), tt.authorization); w.Code != 200 || w.Body.String() != tt.identified {
				t.Errorf("public endpoint answered %d %q, want %q", w.Code, w.Body, tt.identified)
			}
		})
	}
}

func TestGuardLookupFails(t *testing.T) {
	tokens := newTokens(t, testConfig)
	g := NewGuard(tokens, &fakePermissions{err: errors.New("database password is hunter2")}, NewCache())
	w := serve(g.RequirePermission("", whoami), "Bearer "+newToken(t, tokens, "user"))
	if w.Code != 500 || strings.Contains(w.Body.String(), "hunter2") {
		t.Errorf("answered %d %q, want 500 without the cause", w.Code, w.Body)
	}
}

// TestGuardCache checks that permissions are looked up once a minute, and right after Remove.
func TestGuardCache(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		tokens := newTokens(t, testConfig)
		users := &fakePermissions{users: map[string]UserPermissions{"user": permissions()}}
		cache := NewCache()
		h := NewGuard(tokens, users, cache).RequirePermission("", whoami)
		bearer := "Bearer " + newToken(t, tokens, "user")
		check := func(when string, status, lookups int) {
			t.Helper()
			if w := serve(h, bearer); w.Code != status || users.lookups != lookups {
				t.Errorf("%s: status %d after %d lookups, want %d after %d", when, w.Code, users.lookups, status, lookups)
			}
		}
		check("first request", 200, 1)
		check("second request", 200, 1)
		time.Sleep(permissionsTTL)
		check("after a minute", 200, 2)
		delete(users.users, "user")
		cache.Remove("user")
		check("after removal", 401, 3)
	})
}

// TestCacheStaleFill checks that permissions read before a change are not cached after it.
func TestCacheStaleFill(t *testing.T) {
	c := NewCache()
	_, _, generation := c.Get("user")
	c.Remove("user")
	c.SetIfCurrent("user", permissions(), time.Minute, generation)
	if _, found, _ := c.Get("user"); found {
		t.Error("stale permissions were cached")
	}
}

func TestCacheSweep(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		c := NewCache()
		c.SetIfCurrent("old", permissions(), time.Second, 0)
		time.Sleep(sweepInterval)
		c.SetIfCurrent("new", permissions(), time.Second, 0)
		if len(c.items) != 1 {
			t.Errorf("%d entries left, want only the new one", len(c.items))
		}
	})
}

func TestOwnerScope(t *testing.T) {
	scope := func(p *Principal) (*uuid.UUID, bool, int) {
		r := httptest.NewRequest(http.MethodGet, "/", nil)
		if p != nil {
			r = r.WithContext(context.WithValue(r.Context(), principalKey{}, *p))
		}
		w := httptest.NewRecorder()
		id, ok := OwnerScope(w, r, PermSystemManage)
		return id, ok, w.Code
	}
	user := Principal{UserID: uuid.New()}
	if id, ok, _ := scope(&user); !ok || id == nil || *id != user.UserID {
		t.Errorf("a user's scope is %v, %v", id, ok)
	}
	if id, ok, _ := scope(&Principal{Permissions: permissions(PermSystemManage).Permissions}); !ok || id != nil {
		t.Errorf("a manager's scope is %v, %v", id, ok)
	}
	if _, ok, status := scope(nil); ok || status != 401 {
		t.Errorf("an anonymous caller got %v, %d", ok, status)
	}
}
