package tensor

import (
	"runtime"
	"sync"
	"sync/atomic"
)

var workers atomic.Int64

func init() { workers.Store(int64(runtime.GOMAXPROCS(0))) }

// SetWorkers sets how many goroutines parallel loops may use (n <= 0 means GOMAXPROCS).
func SetWorkers(n int) {
	if n <= 0 {
		n = runtime.GOMAXPROCS(0)
	}
	workers.Store(int64(n))
}

// Workers reports the current worker count.
func Workers() int { return int(workers.Load()) }

// For splits [0, n) into contiguous chunks of at least grain items and runs fn on each chunk
// concurrently. It returns when every chunk is done.
func For(n, grain int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}

	if grain < 1 {
		grain = 1
	}

	w := Workers()
	if maxW := (n + grain - 1) / grain; w > maxW {
		w = maxW
	}

	if w <= 1 {
		fn(0, n)
		return
	}

	chunk := (n + w - 1) / w
	var wg sync.WaitGroup
	for lo := 0; lo < n; lo += chunk {
		hi := min(lo+chunk, n)
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
	}

	wg.Wait()
}

// SumSquares returns the sum of x[i]^2, computed in parallel with float64 partial sums.
func SumSquares(x []float32) float64 {
	w := Workers()
	parts := make([]float64, w+1) // one slot per chunk
	var idx atomic.Int64

	For(len(x), 1<<14, func(lo, hi int) {
		var s float64 // private to this goroutine
		for _, v := range x[lo:hi] {
			s += float64(v) * float64(v)
		}
		parts[idx.Add(1)-1] = s // each chunk writes its own slot
	})
	var total float64

	for _, p := range parts {
		total += p
	}

	return total
}
