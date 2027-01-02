// Package client is a Go client for the NotGPT HTTP API.
package client

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"notgpt/api"
)

// Client talks to a NotGPT server.
type Client struct {
	BaseURL string
	Token   string
	HTTP    *http.Client // nil means http.DefaultClient
}

// New returns a client for baseURL (e.g. http://localhost:7777).
func New(baseURL, token string) *Client {
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), Token: token, HTTP: &http.Client{}}
}

// conversationPath returns the path of a conversation.
func conversationPath(id string) string { return "/api/conversations/" + url.PathEscape(id) }

// request sends body as JSON, if there is one. A response outside 2xx is returned as an *Error;
// otherwise the caller must close the response body.
func (c *Client) request(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var r io.Reader
	if body != nil {
		b, err := json.Marshal(body)
		if err != nil {
			return nil, err
		}
		r = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, r)
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.Token != "" {
		req.Header.Set("Authorization", "Bearer "+c.Token)
	}
	httpClient := c.HTTP
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 300 {
		defer resp.Body.Close()
		e := &Error{Status: resp.StatusCode}
		_ = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&e.Problem)
		return nil, e
	}
	return resp, nil
}

// do sends a request whose response body does not matter.
func (c *Client) do(ctx context.Context, method, path string, body any) error {
	resp, err := c.request(ctx, method, path, body)
	if err != nil {
		return err
	}
	return resp.Body.Close()
}

// fetch sends a request and decodes the JSON response as a T.
func fetch[T any](ctx context.Context, c *Client, method, path string, body any) (T, error) {
	var out T
	resp, err := c.request(ctx, method, path, body)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	err = json.NewDecoder(resp.Body).Decode(&out)
	return out, err
}

// Health checks that the server is up, waiting at most 3 seconds.
func (c *Client) Health(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	return c.do(ctx, http.MethodGet, "/health", nil)
}

// Register creates an account and signs in to it. It does not set c.Token.
func (c *Client) Register(ctx context.Context, username, password string) (api.AuthResponse, error) {
	return fetch[api.AuthResponse](ctx, c, http.MethodPost, "/api/auth/register", api.RegisterRequest{Username: username, Password: password})
}

// Login signs in. It does not set c.Token.
func (c *Client) Login(ctx context.Context, username, password string) (api.AuthResponse, error) {
	return fetch[api.AuthResponse](ctx, c, http.MethodPost, "/api/auth/login", api.LoginRequest{Username: username, Password: password})
}

// Logout ends the session of c.Token.
func (c *Client) Logout(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/api/auth/logout", nil)
}

// Me returns the signed-in user.
func (c *Client) Me(ctx context.Context) (api.User, error) {
	return fetch[api.User](ctx, c, http.MethodGet, "/api/me", nil)
}

// Models lists the models the server can run.
func (c *Client) Models(ctx context.Context) ([]api.ModelInfo, error) {
	return fetch[[]api.ModelInfo](ctx, c, http.MethodGet, "/api/models", nil)
}

// ListConversations lists the user's conversations, without their messages.
func (c *Client) ListConversations(ctx context.Context) ([]api.ConversationSummary, error) {
	return fetch[[]api.ConversationSummary](ctx, c, http.MethodGet, "/api/conversations", nil)
}

// CreateConversation starts an empty conversation.
func (c *Client) CreateConversation(ctx context.Context, req api.CreateConversationRequest) (api.Conversation, error) {
	return fetch[api.Conversation](ctx, c, http.MethodPost, "/api/conversations", req)
}

// GetConversation returns a conversation with its messages.
func (c *Client) GetConversation(ctx context.Context, id string) (api.Conversation, error) {
	return fetch[api.Conversation](ctx, c, http.MethodGet, conversationPath(id), nil)
}

// RenameConversation changes the title of a conversation.
func (c *Client) RenameConversation(ctx context.Context, id, title string) (api.Conversation, error) {
	return fetch[api.Conversation](ctx, c, http.MethodPatch, conversationPath(id), api.UpdateConversationRequest{Title: title})
}

// DeleteConversation deletes a conversation.
func (c *Client) DeleteConversation(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodDelete, conversationPath(id), nil)
}
