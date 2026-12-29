package tensor

import (
	"math"
	"sync"
	"testing"
)

// useWorkers sets the worker count for one test and restores the default afterwards.
func useWorkers(t *testing.T, n int) {
	t.Helper()
	SetWorkers(n)
	t.Cleanup(func() { SetWorkers(0) })
}

// TestForChunks checks that For visits every index exactly once and that no chunk is
// smaller than grain unless the whole range is.
func TestForChunks(t *testing.T) {
	for _, workers := range []int{1, 2, 3, 8} {
		useWorkers(t, workers)
		for n := range 40 {
			for grain := 1; grain <= 9; grain++ {
				var mu sync.Mutex
				visits := make([]int, n)
				For(n, grain, func(lo, hi int) {
					mu.Lock()
					defer mu.Unlock()
					if hi-lo < grain && hi-lo != n {
						t.Errorf("workers=%d n=%d grain=%d: chunk [%d,%d) is too small", workers, n, grain, lo, hi)
					}
					for i := lo; i < hi; i++ {
						visits[i]++
					}
				})
				for i, count := range visits {
					if count != 1 {
						t.Fatalf("workers=%d n=%d grain=%d: index %d visited %d times", workers, n, grain, i, count)
					}
				}
			}
		}
	}
}

// TestSumSquaresDeterministic checks that the result is bit-identical for any worker count.
func TestSumSquaresDeterministic(t *testing.T) {
	x := make([]float32, 200_003)
	for i := range x {
		x[i] = float32(math.Sin(float64(i))) * float32(i%97)
	}
	useWorkers(t, 1)
	want := SumSquares(x)
	for _, workers := range []int{2, 3, 7, 12} {
		SetWorkers(workers)
		if got := SumSquares(x); got != want {
			t.Errorf("workers=%d: got %v, want %v", workers, got, want)
		}
	}
	if got := SumSquares(nil); got != 0 {
		t.Errorf("SumSquares(nil) = %v, want 0", got)
	}
}
