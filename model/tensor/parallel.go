package tensor

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// workers is the most goroutines a parallel loop may use.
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
	grain = max(grain, 1)
	// Use no more chunks than fit grain items each, so small loops stay on one goroutine.
	numChunks := min(Workers(), n/grain)
	if numChunks <= 1 {
		fn(0, n)
		return
	}
	// Chunk i covers [i*n/numChunks, (i+1)*n/numChunks): the sizes differ by at most one and
	// none is smaller than grain.
	var wg sync.WaitGroup
	wg.Add(numChunks - 1)
	for i := range numChunks - 1 {
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(i*n/numChunks, (i+1)*n/numChunks)
	}
	// The calling goroutine takes the last chunk instead of sitting idle.
	fn((numChunks-1)*n/numChunks, n)
	wg.Wait()
}

// sumBlock is the number of elements each partial sum of SumSquares covers.
const sumBlock = 1 << 14

// SumSquares returns the sum of x[i]^2, computed in parallel with float64 partial sums. The
// partial sums cover fixed blocks and are added in block order, so the result is the same for
// any worker count.
func SumSquares(x []float32) float64 {
	numBlocks := (len(x) + sumBlock - 1) / sumBlock
	partials := make([]float64, numBlocks)
	For(numBlocks, 1, func(lo, hi int) {
		for blk := lo; blk < hi; blk++ {
			var sum float64
			for _, v := range x[blk*sumBlock : min((blk+1)*sumBlock, len(x))] {
				sum += float64(v) * float64(v)
			}
			partials[blk] = sum
		}
	})
	var total float64
	for _, sum := range partials {
		total += sum
	}
	return total
}

// Zero sets every element of x to 0.
func Zero(x []float32) {
	For(len(x), 1<<16, func(lo, hi int) {
		clear(x[lo:hi])
	})
}

// Scale multiplies every element of x by s.
func Scale(x []float32, s float32) {
	For(len(x), 1<<16, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			x[i] *= s
		}
	})
}
