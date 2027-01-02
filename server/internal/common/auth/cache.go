package auth

import (
	"maps"
	"sync"
	"time"
)

// sweepInterval is how often expired entries of users who never came back are removed.
const sweepInterval = time.Minute

type cacheEntry struct {
	val       UserPermissions
	expiresAt time.Time
}

// Cache keeps users' permissions in memory for a short time, by identity ID. It is safe for
// concurrent use.
type Cache struct {
	mu         sync.Mutex
	items      map[string]cacheEntry
	generation uint64 // counts removals
	nextSweep  time.Time
}

// NewCache returns an empty cache.
func NewCache() *Cache {
	return &Cache{items: make(map[string]cacheEntry)}
}

// Get returns the cached permissions. After a miss, look them up and pass the returned generation
// to SetIfCurrent.
func (c *Cache) Get(identityID string) (val UserPermissions, found bool, generation uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.items[identityID]
	if !ok || !time.Now().Before(entry.expiresAt) {
		return UserPermissions{}, false, c.generation
	}
	return entry.val, true, c.generation
}

// SetIfCurrent caches permissions, unless Remove was called since Get returned generation: they may
// have been read before the change. One generation for all users avoids a marker for each removal.
func (c *Cache) SetIfCurrent(identityID string, val UserPermissions, ttl time.Duration, generation uint64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if generation != c.generation {
		return
	}
	now := time.Now()
	if !now.Before(c.nextSweep) {
		maps.DeleteFunc(c.items, func(_ string, entry cacheEntry) bool { return !now.Before(entry.expiresAt) })
		c.nextSweep = now.Add(sweepInterval)
	}
	c.items[identityID] = cacheEntry{val: val, expiresAt: now.Add(ttl)}
}

// Remove forgets a user's permissions. Call it after changing their roles or deactivating them.
func (c *Cache) Remove(identityID string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.generation++
	delete(c.items, identityID)
}
