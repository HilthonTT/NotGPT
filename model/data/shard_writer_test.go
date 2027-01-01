package data

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// checkFile compares a file with the little-endian encoding of want.
func checkFile(t *testing.T, path string, want any) {
	t.Helper()
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := binary.Write(&b, binary.LittleEndian, want); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, b.Bytes()) {
		t.Errorf("%s holds % x, want % x", filepath.Base(path), got, b.Bytes())
	}
}

// TestShardWriter checks the bytes of each file, and that rejected documents leave no trace.
func TestShardWriter(t *testing.T) {
	prefix := filepath.Join(t.TempDir(), "new", "src.train")
	w, err := newShardWriter(prefix, true)
	if err != nil {
		t.Fatal(err)
	}
	defer w.close()
	if err := w.add([]int32{1, 65535, 3}, []uint8{0, 1, 1}); err != nil {
		t.Fatal(err)
	}
	for name, ids := range map[string][]int32{"negative": {5, -1}, "too big": {5, 65536}, "mask length": {5}} {
		if err := w.add(ids, []uint8{1, 1}); err == nil {
			t.Errorf("%s: add accepted it", name)
		}
	}
	if err := w.add([]int32{4}, []uint8{1}); err != nil {
		t.Fatal(err)
	}
	for range 2 { // closing twice is fine
		if err := w.close(); err != nil {
			t.Fatal(err)
		}
	}
	if w.n != 4 {
		t.Errorf("n = %d, want 4", w.n)
	}
	checkFile(t, prefix+".bin", []uint16{1, 65535, 3, 4})
	checkFile(t, prefix+".idx", []uint64{0, 3, 4})
	checkFile(t, prefix+".mask", []uint8{0, 1, 1, 1})
}

// TestShardWriterNoMask checks that shards without a mask get no mask file.
func TestShardWriterNoMask(t *testing.T) {
	prefix := filepath.Join(t.TempDir(), "src.val")
	w, err := newShardWriter(prefix, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.add([]int32{7}, nil); err != nil {
		t.Fatal(err)
	}
	if err := w.close(); err != nil {
		t.Fatal(err)
	}
	checkFile(t, prefix+".bin", []uint16{7})
	if _, err := os.Stat(prefix + ".mask"); !os.IsNotExist(err) {
		t.Errorf("a mask file exists: %v", err)
	}
}

// TestShardWriterCreateFails checks that a writer that cannot create all its files leaves none
// behind.
func TestShardWriterCreateFails(t *testing.T) {
	dir := t.TempDir()
	prefix := filepath.Join(dir, "src.train")
	if err := os.Mkdir(prefix+".mask", 0o755); err != nil { // in the way of the mask file
		t.Fatal(err)
	}
	if _, err := newShardWriter(prefix, true); err == nil {
		t.Fatal("newShardWriter succeeded")
	}
	for _, ext := range []string{".bin", ".idx"} {
		if _, err := os.Stat(prefix + ext); !os.IsNotExist(err) {
			t.Errorf("%s was left behind: %v", ext, err)
		}
	}
}
