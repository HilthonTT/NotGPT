// Package auth authenticates requests: it hashes passwords, signs and verifies bearer tokens, and
// guards endpoints by permission. It uses only the standard library.
package auth

import (
	"context"
	"uuid"

	"notgpt/server/internal/common/domain"
)

// System permissions guard the host's own endpoints.
const (
	PermSystemRead   = "system:read"
	PermSystemManage = "system:manage"
)

// UserPermissions holds a user's internal ID and permission codes. It is cached and shared between
// requests, so Permissions must not be changed.
type UserPermissions struct {
	UserID      uuid.UUID
	Permissions map[string]struct{}
}

// PermissionService looks up permissions for the guard. The identity module implements it, so that
// common does not have to import a module.
type PermissionService interface {
	// GetUserPermissions fails with a domain error for an unknown or deactivated user.
	GetUserPermissions(ctx context.Context, identityID string) (domain.Result[UserPermissions], error)
}
