package domain

import "slices"

// Aggregate collects domain events. Aggregate roots embed it.
type Aggregate struct {
	events []DomainEvent
}

// Raise records an event.
func (a *Aggregate) Raise(evt DomainEvent) {
	a.events = append(a.events, evt)
}

// DomainEvents returns a copy of the recorded events, oldest first.
func (a *Aggregate) DomainEvents() []DomainEvent {
	return slices.Clone(a.events)
}

// ClearDomainEvents forgets the recorded events, once they have been saved.
func (a *Aggregate) ClearDomainEvents() {
	a.events = nil
}
