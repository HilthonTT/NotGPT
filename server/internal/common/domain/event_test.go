package domain

import (
	"testing"
	"time"
	"uuid"
)

func TestAggregateEvents(t *testing.T) {
	now := time.Date(2027, 1, 2, 12, 0, 0, 0, time.FixedZone("CET", 3600))
	first, second := NewBaseDomainEvent("first", now), NewBaseDomainEvent("second", now)
	var a Aggregate
	a.Raise(first)
	a.Raise(second)

	events := a.DomainEvents()
	if len(events) != 2 || events[0].EventType() != "first" || events[1].EventType() != "second" {
		t.Fatalf("DomainEvents = %+v", events)
	}
	events[0] = second
	if a.DomainEvents()[0].EventType() != "first" {
		t.Error("changing the returned slice changed the aggregate")
	}
	a.ClearDomainEvents()
	if n := len(a.DomainEvents()); n != 0 {
		t.Errorf("%d events left after clearing", n)
	}
}

func TestNewBaseDomainEvent(t *testing.T) {
	now := time.Date(2027, 1, 2, 12, 0, 0, 0, time.FixedZone("CET", 3600))
	a, b := NewBaseDomainEvent("x", now), NewBaseDomainEvent("x", now)
	if a.EventID() == uuid.Nil() || a.EventID().Compare(b.EventID()) >= 0 {
		t.Errorf("IDs %s and %s must be set and increasing", a.EventID(), b.EventID())
	}
	if got := FormatUTC(a.OccurredOnUTC()); got != "2027-01-02T11:00:00Z" {
		t.Errorf("occurred at %s", got)
	}
}
