package api

import "time"

// RegisterRequest creates an account.
type RegisterRequest struct {
	Username string `json:"username"`
	Password string `json:"password"`
}

// LoginRequest signs in to an account.
type LoginRequest struct {
	Username string `json:"username"`
	Password string `json:"password"`
}

// AuthResponse answers a registration or login. Token goes in the Authorization header as a bearer token.
type AuthResponse struct {
	Token string `json:"token"`
	User  User   `json:"user"`
}

// User is an account.
type User struct {
	ID        string    `json:"id"`
	Username  string    `json:"username"`
	CreatedAt time.Time `json:"created_at"`
	Usage     Usage     `json:"usage"`
}

// Usage counts what a user has generated.
type Usage struct {
	Generations  int64 `json:"generations"`
	PromptTokens int64 `json:"prompt_tokens"`
	OutputTokens int64 `json:"output_tokens"`
}
