package train

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"time"
)

// Status is written to runs/<run>/status.json while training, for "notgpt-train status".
type Status struct {
	Run          string  `json:"run"`
	Stage        string  `json:"stage"`
	Preset       string  `json:"preset"`
	Params       int     `json:"params"`
	State        string  `json:"state"` // starting, running, then finished, stopped or failed
	Error        string  `json:"error,omitempty"`
	PID          int     `json:"pid"`
	Step         int     `json:"step"`
	MaxSteps     int     `json:"max_steps"`
	Loss         float32 `json:"loss"` // a moving average, steadier than LastLoss
	LastLoss     float32 `json:"last_loss"`
	ValLoss      float32 `json:"val_loss,omitempty"`
	BestValLoss  float32 `json:"best_val_loss,omitempty"`
	LR           float32 `json:"lr"`
	GradNorm     float32 `json:"grad_norm"`
	TokensPerSec float64 `json:"tokens_per_sec"`
	TokensSeen   int64   `json:"tokens_seen"`
	TrainTokens  int64   `json:"train_tokens"`
	ElapsedSec   float64 `json:"elapsed_sec"`
	ETASec       float64 `json:"eta_sec"`
	StartedAt    string  `json:"started_at"`
	UpdatedAt    string  `json:"updated_at"`
	Checkpoint   string  `json:"checkpoint,omitempty"`
	LastSample   string  `json:"last_sample,omitempty"`
	Kernels      string  `json:"kernels"`
	Threads      int     `json:"threads"`
}

// Metric is one line of runs/<run>/metrics.jsonl.
type Metric struct {
	Step     int     `json:"step"`
	Loss     float32 `json:"loss"`
	ValLoss  float32 `json:"val_loss,omitempty"`
	LR       float32 `json:"lr"`
	GradNorm float32 `json:"grad_norm"`
	TokSec   float64 `json:"tok_s"`
	Time     int64   `json:"t"`
}

// ReadStatus reads a run's status file.
func ReadStatus(runDir string) (Status, error) {
	var s Status
	b, err := os.ReadFile(filepath.Join(runDir, "status.json"))
	if err != nil {
		return s, err
	}
	return s, json.Unmarshal(b, &s)
}

// ReadMetrics reads every metric line of a run. It skips lines that do not parse, such as one cut
// short by a crash.
func ReadMetrics(runDir string) ([]Metric, error) {
	f, err := os.Open(filepath.Join(runDir, "metrics.jsonl"))
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var out []Metric
	sc := bufio.NewScanner(f)

	for sc.Scan() {
		var m Metric
		if json.Unmarshal(sc.Bytes(), &m) == nil {
			out = append(out, m)
		}
	}

	return out, sc.Err()
}

// writeStatus saves the status to status.json. A failure is only logged: the status is for
// watching the run, and losing one update must not stop training.
func (t *Trainer) writeStatus() {
	t.status.UpdatedAt = now()
	if err := writeJSONAtomic(filepath.Join(t.dir, "status.json"), t.status); err != nil {
		t.logf("writing status: %v", err)
	}
}

// writeJSONAtomic writes v as indented JSON to path through a temporary file, so a reader never
// sees half a file.
func writeJSONAtomic(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

// now returns the current time for the status and checkpoints.
func now() string {
	return time.Now().Format(time.RFC3339)
}
