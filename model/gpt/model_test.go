package gpt

import (
	"slices"
	"testing"
)

// TestForwardRejectsBadInput checks that invalid calls return an error instead of panicking.
func TestForwardRejectsBadInput(t *testing.T) {
	m, err := New(tinyCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string]struct {
		inputs, targets   []int32
		batchSize, seqLen int
	}{
		"negative dimensions": {[]int32{1}, nil, -1, -1},
		"empty batch":         {nil, nil, 0, 0},
		"length mismatch":     {[]int32{1, 2}, nil, 1, 3},
		"sequence too long":   {make([]int32, 9), nil, 1, 9},
		"input out of range":  {[]int32{23}, nil, 1, 1},
		"target out of range": {[]int32{1}, []int32{23}, 1, 1},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("Forward panicked: %v", r)
				}
			}()
			if _, err := m.Forward(tc.inputs, tc.targets, tc.batchSize, tc.seqLen); err == nil {
				t.Error("Forward accepted invalid input")
			}
		})
	}
}

// TestFailedForwardKeepsState checks that a rejected Forward leaves the previous pass intact, so
// a following Backward does not mix the old and new batches.
func TestFailedForwardKeepsState(t *testing.T) {
	m, err := New(tinyCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward([]int32{1, 2, 3}, []int32{2, 3, 4}, 1, 3); err != nil {
		t.Fatal(err)
	}
	if err := m.Backward(1); err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(m.gradMem)

	bad := map[string]struct{ inputs, targets []int32 }{
		"input":  {[]int32{5, 99}, []int32{1, 1}},
		"target": {[]int32{5, 6}, []int32{1, 99}},
	}
	for name, tc := range bad {
		if _, err := m.Forward(tc.inputs, tc.targets, 1, 2); err == nil {
			t.Fatalf("bad %s was accepted", name)
		}
		m.ZeroGrad()
		if err := m.Backward(1); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(m.gradMem, want) {
			t.Errorf("bad %s: a rejected Forward changed the gradients", name)
		}
	}
}
