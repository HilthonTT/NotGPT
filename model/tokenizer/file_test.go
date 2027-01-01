package tokenizer

import "testing"

// TestHashIgnoresNilLists checks that a nil list and an empty one give the same hash, since
// they describe the same vocabulary.
func TestHashIgnoresNilLists(t *testing.T) {
	a, err := New(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	b, err := New([][2]int32{}, []string{})
	if err != nil {
		t.Fatal(err)
	}
	if a.Hash() != b.Hash() {
		t.Errorf("nil lists hash to %s, empty lists to %s", a.Hash(), b.Hash())
	}
}

// TestFromJSONRejectsMalformedMerges checks that a merge must have exactly two tokens.
func TestFromJSONRejectsMalformedMerges(t *testing.T) {
	for _, data := range []string{
		`{"merges":[[97]]}`,
		`{"merges":[[97,98,99]]}`,
		`{"merges":[[]]}`,
	} {
		if _, err := FromJSON([]byte(data)); err == nil {
			t.Errorf("FromJSON accepted %s", data)
		}
	}
	tok, err := FromJSON([]byte(`{"merges":[[97,98]],"special":["<s>"]}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := string(tok.TokenBytes(256)); got != "ab" {
		t.Errorf("TokenBytes(256) = %q, want %q", got, "ab")
	}
}
