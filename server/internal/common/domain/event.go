package domain

import (
	"time"
	"uuid"
)

// DomainEvent is implemented by all aggregate domain events persisted to the module outbox.
type DomainEvent interface {
	EventID() uuid.UUID
	OccurredOnUTC() time.Time
	EventType() string
}

// BaseDomainEvent carries the metadata of every domain event. Type is not part of the JSON, so it
// has to be stored next to the event and set again after decoding.
type BaseDomainEvent struct {
	ID            uuid.UUID `json:"id"`
	OccurredAtUTC time.Time `json:"occurredOnUtc"`
	Type          string    `json:"-"`
}

// NewBaseDomainEvent returns the metadata of an event that happened at now. IDs are version 7
// UUIDs, which sort by creation time.
func NewBaseDomainEvent(eventType string, now time.Time) BaseDomainEvent {
	return BaseDomainEvent{
		ID:            uuid.NewV7(),
		OccurredAtUTC: now.UTC(),
		Type:          eventType,
	}
}

func (e BaseDomainEvent) EventID() uuid.UUID       { return e.ID }
func (e BaseDomainEvent) OccurredOnUTC() time.Time { return e.OccurredAtUTC }
func (e BaseDomainEvent) EventType() string        { return e.Type }
