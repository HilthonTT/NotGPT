package domain

import "time"

// FormatUTC formats a timestamp as an ISO-8601 UTC string.
func FormatUTC(t time.Time) string {
	return t.UTC().Format(time.RFC3339Nano)
}
