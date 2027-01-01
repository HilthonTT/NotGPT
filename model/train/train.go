package train

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"time"

	"notgpt/model/chatfmt"
	"notgpt/model/data"
	"notgpt/model/gpt"
	"notgpt/model/tensor"
	"notgpt/model/tokenizer"
)

// Trainer runs one training run. Its files live in runs/<run>/:
//
//	options.json   the options, so --resume can reuse them
//	latest.ngpt    the latest checkpoint, with latest.opt holding its optimizer state
//	best.ngpt      the checkpoint with the lowest validation loss so far
//	status.json    the run's progress (Status), for "notgpt-train status"
//	metrics.jsonl  one Metric per step
type Trainer struct {
	WS   data.Workspace
	Opt  Options
	Logf func(format string, args ...any)

	dir     string
	model   *gpt.Model
	tok     *tokenizer.Tokenizer
	tokJSON []byte // the tokenizer, embedded in every checkpoint
	train   *data.Loader
	val     *data.Loader // nil when the stage has no validation shards
	status  Status
	started time.Time
	metrics *os.File
}

// valSeed seeds the validation windows. Every evaluation draws the same ones, so the losses compare.
const valSeed = 42

func (t *Trainer) logf(format string, args ...any) {
	if t.Logf != nil {
		t.Logf(format, args...)
	}
}

// Run trains until the run reaches Opt.Steps. When ctx is cancelled it saves a checkpoint and
// returns ctx.Err(). With resume it continues the run in WS.Run(Opt.Run) with its saved options,
// except for Threads and a larger Steps; without it, that run must not have a checkpoint yet.
func (t *Trainer) Run(ctx context.Context, resume bool) (err error) {
	t.dir = t.WS.Run(t.Opt.Run)
	if err := os.MkdirAll(t.dir, 0o755); err != nil {
		return err
	}
	if resume {
		if err := t.loadSavedOptions(); err != nil {
			return err
		}
	} else if _, err := os.Stat(t.latestPath()); err == nil {
		return fmt.Errorf("run %q already has a checkpoint: resume it, or pick another name", t.Opt.Run)
	}
	t.Opt.Defaults()
	tensor.SetWorkers(t.Opt.Threads)

	// From here on the outcome, setup failures included, goes into status.json.
	t.started = time.Now()
	t.status = Status{Run: t.Opt.Run, Stage: t.Opt.Stage, State: "starting", PID: os.Getpid(), StartedAt: now()}
	defer func() { t.finish(err) }()

	if err := t.setup(resume); err != nil {
		return err
	}
	return t.loop(ctx)
}

// loadSavedOptions replaces Opt with the options saved by the run being resumed, keeping the
// caller's Threads, and its Steps when larger, so a finished run can be extended.
func (t *Trainer) loadSavedOptions() error {
	b, err := os.ReadFile(filepath.Join(t.dir, "options.json"))
	if err != nil {
		return fmt.Errorf("cannot resume %q: %w", t.Opt.Run, err)
	}
	var saved Options
	if err := json.Unmarshal(b, &saved); err != nil {
		return fmt.Errorf("cannot resume %q: options.json: %w", t.Opt.Run, err)
	}
	saved.Run = t.Opt.Run // the folder may have been renamed
	saved.Threads = t.Opt.Threads
	saved.Steps = max(saved.Steps, t.Opt.Steps)
	t.Opt = saved
	return nil
}

// finish records how the run ended in status.json and closes the metrics file.
func (t *Trainer) finish(err error) {
	if t.metrics != nil {
		if cerr := t.metrics.Close(); cerr != nil {
			t.logf("closing metrics: %v", cerr)
		}
	}
	switch {
	case err == nil:
		t.status.State = "finished"
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		t.status.State = "stopped"
	default:
		t.status.State = "failed"
		t.status.Error = err.Error()
	}
	t.writeStatus()
}

// setup loads or creates the model and opens the data and the run's files.
func (t *Trainer) setup(resume bool) error {
	if err := t.loadModel(resume); err != nil {
		return err
	}
	o := &t.Opt
	if o.SeqLen <= 0 || o.SeqLen > t.model.Config.MaxSeqLen {
		o.SeqLen = t.model.Config.MaxSeqLen
	}
	if err := t.openData(); err != nil {
		return err
	}
	if err := writeJSONAtomic(filepath.Join(t.dir, "options.json"), o); err != nil {
		return err
	}
	if err := t.openMetrics(resume); err != nil {
		return err
	}
	t.initStatus(resume)

	c := t.model.Config
	t.logf("model: %s, %.2fM params (L=%d C=%d H=%d T=%d V=%d), kernels=%s, threads=%d",
		o.Preset, float64(c.NumParams())/1e6, c.NumLayers, c.Channels, c.NumHeads, c.MaxSeqLen, c.VocabSize,
		tensor.Backend, tensor.Workers())
	t.logf("data: %s, %.1fM training tokens; %d tokens per step",
		o.Stage, float64(t.train.Tokens())/1e6, t.tokensPerStep())
	return nil
}

// loadModel resumes the run's latest checkpoint, starts from Opt.InitCheckpoint, or creates a
// new model of Opt.Preset with the workspace tokenizer, in that order of preference.
func (t *Trainer) loadModel(resume bool) error {
	o := &t.Opt
	switch {
	case resume:
		h, err := t.loadCheckpoint(t.latestPath())
		if err != nil {
			return err
		}
		if err := t.model.LoadOptimizer(filepath.Join(t.dir, "latest.opt")); err != nil {
			t.logf("no usable optimizer state (%v); continuing with fresh moments", err)
		}
		t.logf("resumed %s at step %d (%s)", o.Run, t.model.Step, h.Stage)
	case o.InitCheckpoint != "":
		h, err := t.loadCheckpoint(o.InitCheckpoint)
		if err != nil {
			return err
		}
		t.model.Step = 0 // a new run: the schedule starts over
		t.logf("initialised from %s (step %d, %s)", o.InitCheckpoint, h.Step, h.Stage)
	default:
		tok, err := tokenizer.Load(t.WS.Tokenizer())
		if err != nil {
			return fmt.Errorf("load tokenizer (run: notgpt-train tokenizer train): %w", err)
		}
		cfg, err := presetConfig(o.Preset, tok.VocabSize())
		if err != nil {
			return err
		}
		if t.model, err = gpt.New(cfg, o.Seed); err != nil {
			return err
		}
		t.tok = tok
	}
	// A checkpoint's model may not be the size the options name: record what it really is.
	o.Preset = presetName(t.model.Config)
	var err error
	t.tokJSON, err = t.tok.MarshalJSON()
	return err
}

// loadCheckpoint loads a checkpoint and the tokenizer embedded in it.
func (t *Trainer) loadCheckpoint(path string) (gpt.CheckpointHeader, error) {
	m, h, err := gpt.Load(path)
	if err != nil {
		return h, err
	}
	tok, err := tokenizer.FromJSON(h.Tokenizer)
	if err != nil {
		return h, fmt.Errorf("%s: tokenizer: %w", path, err)
	}
	if tok.VocabSize() != m.Config.VocabSize {
		return h, fmt.Errorf("%s: the tokenizer has %d tokens, the model %d", path, tok.VocabSize(), m.Config.VocabSize)
	}
	t.model, t.tok = m, tok
	return h, nil
}

// presetConfig returns the configuration of a preset for a vocabulary of vocabSize tokens.
func presetConfig(name string, vocabSize int) (gpt.Config, error) {
	c, ok := gpt.Presets[name]
	if !ok {
		var names []string
		for n := range gpt.Presets {
			names = append(names, n)
		}
		slices.Sort(names)
		return c, fmt.Errorf("unknown preset %q (want one of %v)", name, names)
	}
	c.VocabSize = vocabSize
	return c, c.Validate()
}

// presetName returns the name of the preset c was made from, or "custom".
func presetName(c gpt.Config) string {
	for name, p := range gpt.Presets {
		p.VocabSize = c.VocabSize
		if p == c {
			return name
		}
	}
	return "custom"
}

// openData checks that the stage's shards were built with the model's tokenizer and opens the
// training and validation loaders.
func (t *Trainer) openData() error {
	o := t.Opt
	if err := checkShards(t.WS, o.Stage, t.tok); err != nil {
		return err
	}
	mix, err := data.ParseMix(o.DataMix)
	if err != nil {
		return err
	}
	opt := data.LoaderOptions{
		Mix:     mix,
		Aligned: o.Stage == "sft",
		Pad:     padID(t.tok),
		// A resumed run draws other windows than the ones it already trained on.
		Seed: o.Seed + uint64(t.model.Step),
	}
	if t.train, err = data.OpenLoader(t.WS, o.Stage, "train", opt); err != nil {
		return err
	}
	opt.Seed = valSeed
	t.val, err = data.OpenLoader(t.WS, o.Stage, "val", opt)
	if errors.Is(err, data.ErrNoShards) {
		t.logf("no validation data: %v", err)
		t.val, err = nil, nil
	}
	return err
}

// padID returns the token that fills a window past the end of the data. It is never a target, so
// any valid token does; Pad is the natural one when the tokenizer has it.
func padID(tok *tokenizer.Tokenizer) int32 {
	for _, s := range []string{chatfmt.Pad, chatfmt.EndOfText} {
		if id := tok.SpecialID(s); id >= 0 {
			return id
		}
	}
	return 0
}

// checkShards reports a shard of the stage built with another tokenizer than tok.
func checkShards(ws data.Workspace, stage string, tok *tokenizer.Tokenizer) error {
	metas, err := data.ListShards(ws, stage)
	if err != nil {
		return err
	}
	for _, m := range metas {
		if m.TokenizerHash != tok.Hash() {
			return fmt.Errorf("shard %s was built with a different tokenizer; rebuild with: notgpt-train data build --stage %s", m.Source, stage)
		}
	}
	return nil
}

// openMetrics opens metrics.jsonl, appending to it when resuming and starting it over otherwise.
func (t *Trainer) openMetrics(resume bool) error {
	flags := os.O_CREATE | os.O_WRONLY | os.O_APPEND
	if !resume {
		flags |= os.O_TRUNC
	}
	var err error
	t.metrics, err = os.OpenFile(filepath.Join(t.dir, "metrics.jsonl"), flags, 0o644)
	return err
}

// initStatus fills in the status for the start of training. A resumed run keeps its token count
// and best validation loss.
func (t *Trainer) initStatus(resume bool) {
	o, s := t.Opt, &t.status
	if resume {
		if prev, err := ReadStatus(t.dir); err == nil {
			s.BestValLoss, s.TokensSeen = prev.BestValLoss, prev.TokensSeen
		}
	}
	s.Preset = o.Preset
	s.Params = t.model.Config.NumParams()
	s.State = "running"
	s.Step = t.model.Step
	s.MaxSteps = o.Steps
	s.TrainTokens = t.train.Tokens()
	s.Kernels = tensor.Backend
	s.Threads = tensor.Workers()
	t.writeStatus()
}

// tokensPerStep is how many tokens one optimizer step trains on.
func (t *Trainer) tokensPerStep() int { return t.Opt.BatchSize * t.Opt.SeqLen * t.Opt.AccumSteps }

func (t *Trainer) latestPath() string { return filepath.Join(t.dir, "latest.ngpt") }
