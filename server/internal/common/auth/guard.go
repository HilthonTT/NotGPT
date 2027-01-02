package auth

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"strings"
	"time"
	"uuid"
)

// permissionsTTL is how long the guard may use cached permissions.
const permissionsTTL = time.Minute

// Principal is the authenticated caller of a request.
type Principal struct {
	UserID      uuid.UUID
	IdentityID  string
	Email       string
	Permissions map[string]struct{}
}

// HasPermission reports whether the caller has the permission code.
func (p Principal) HasPermission(code string) bool {
	_, ok := p.Permissions[code]
	return ok
}

type principalKey struct{}

// PrincipalFromContext returns the caller the guard stored in a request's context. It returns false
// for an anonymous caller.
func PrincipalFromContext(ctx context.Context) (Principal, bool) {
	p, ok := ctx.Value(principalKey{}).(Principal)
	return p, ok
}

// Guard checks bearer tokens and permissions for the modules' endpoints.
type Guard struct {
	tokens      *JWTManager
	permissions PermissionService
	cache       *Cache
}

// NewGuard returns a guard. Whoever changes a user's permissions must remove them from cache.
func NewGuard(tokens *JWTManager, permissions PermissionService, cache *Cache) *Guard {
	return &Guard{tokens: tokens, permissions: permissions, cache: cache}
}

// RequirePermission lets only callers with a permission through to next. Without a valid token of
// an active user the answer is 401, and without the permission 403. An empty permission lets every
// signed-in user through.
func (g *Guard) RequirePermission(permission string, next http.HandlerFunc) http.HandlerFunc {
	return g.withCaller(next, func(p Principal, signedIn bool) int {
		switch {
		case !signedIn:
			return http.StatusUnauthorized
		case permission != "" && !p.HasPermission(permission):
			return http.StatusForbidden
		}
		return http.StatusOK
	})
}

// Identify wraps a public endpoint that shows more to some callers. A caller without a valid token
// stays anonymous.
func (g *Guard) Identify(next http.HandlerFunc) http.HandlerFunc {
	return g.withCaller(next, func(Principal, bool) int { return http.StatusOK })
}

// withCaller authenticates the caller and calls next if check returns 200. Any other status is the
// answer.
func (g *Guard) withCaller(next http.HandlerFunc, check func(p Principal, signedIn bool) int) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		principal, signedIn, err := g.authenticate(r)
		if err != nil {
			slog.ErrorContext(r.Context(), "could not look up the caller's permissions", "error", err)
			writeProblem(w, http.StatusInternalServerError)
			return
		}
		if status := check(principal, signedIn); status != http.StatusOK {
			writeProblem(w, status)
			return
		}
		if signedIn {
			r = r.WithContext(context.WithValue(r.Context(), principalKey{}, principal))
		}
		next(w, r)
	}
}

// authenticate returns the caller, or false without a valid token of an active user.
func (g *Guard) authenticate(r *http.Request) (Principal, bool, error) {
	scheme, token, _ := strings.Cut(strings.TrimSpace(r.Header.Get("Authorization")), " ")
	if !strings.EqualFold(scheme, "Bearer") {
		return Principal{}, false, nil
	}
	claims, err := g.tokens.VerifyToken(strings.TrimSpace(token))
	if err != nil {
		return Principal{}, false, nil
	}
	user, ok, err := g.userPermissions(r.Context(), claims.IdentityID)
	if err != nil || !ok {
		return Principal{}, false, err
	}
	return Principal{
		UserID:      user.UserID,
		IdentityID:  claims.IdentityID,
		Email:       claims.Email,
		Permissions: user.Permissions,
	}, true, nil
}

// userPermissions returns a user's permissions, from the cache if possible. It returns false for an
// unknown or deactivated user.
func (g *Guard) userPermissions(ctx context.Context, identityID string) (UserPermissions, bool, error) {
	cached, found, generation := g.cache.Get(identityID)
	if found {
		return cached, true, nil
	}
	res, err := g.permissions.GetUserPermissions(ctx, identityID)
	if err != nil || res.IsFailure() {
		return UserPermissions{}, false, err
	}
	g.cache.SetIfCurrent(identityID, res.Value(), permissionsTTL, generation)
	return res.Value(), true, nil
}

// OwnerScope says whose data the caller may see: everyone's (nil) with managePermission, and
// otherwise only their own. Without a caller it answers 401 and returns false.
func OwnerScope(w http.ResponseWriter, r *http.Request, managePermission string) (*uuid.UUID, bool) {
	principal, ok := PrincipalFromContext(r.Context())
	if !ok {
		writeProblem(w, http.StatusUnauthorized)
		return nil, false
	}
	if principal.HasPermission(managePermission) {
		return nil, true
	}
	return &principal.UserID, true
}

// writeProblem answers with an RFC 9457 error body, the format of api.Problem.
func writeProblem(w http.ResponseWriter, status int) {
	if status == http.StatusUnauthorized {
		w.Header().Set("WWW-Authenticate", "Bearer")
	}
	w.Header().Set("Content-Type", "application/problem+json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(struct {
		Title  string `json:"title"`
		Status int    `json:"status"`
	}{http.StatusText(status), status})
}
