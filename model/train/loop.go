package train

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"time"

	"notgpt/model/chatfmt"
	"notgpt/model/gpt"
)

// sampleTokens is the length of the text sample printed every SampleEvery steps.
const sampleTokens = 120

// loop runs optimizer steps until the run reaches Opt.Steps, then saves. When ctx is cancelled it
// saves after the step in progress and returns ctx.Err().
func (t *Trainer) loop(ctx context.Context) error {
	o := t.Opt
	inputs := make([]int32, o.BatchSize*o.SeqLen)
	targets := make([]int32, len(inputs))
	firstStep := t.model.Step // for the ETA, which only counts this session's steps

	for t.model.Step < o.Steps {
		if ctx.Err() != nil {
			return t.saveThen(ctx.Err())
		}
		lr := o.LRAt(t.model.Step) // the schedule counts steps from 0: this is the one about to run
		began := time.Now()
		loss, gradNorm, err := t.trainStep(lr, inputs, targets)
		if err != nil {
			return err
		}
		if !isFinite(loss) {
			return fmt.Errorf("the loss is %v at step %d; try a lower learning rate", loss, t.model.Step)
		}
		t.recordStep(loss, lr, gradNorm, time.Since(began), firstStep)
		if err := t.afterStep(); err != nil {
			return err
		}
	}
	return t.save()
}

// trainStep runs one optimizer step at learning rate lr, accumulating gradients over AccumSteps
// batches. It returns the mean loss of the batches and the gradient norm before clipping.
func (t *Trainer) trainStep(lr float32, inputs, targets []int32) (loss, gradNorm float32, err error) {
	o := t.Opt
	t.model.ZeroGrad()
	var sum float64
	for range o.AccumSteps {
		t.train.Next(o.BatchSize, o.SeqLen, inputs, targets)
		batchLoss, err := t.model.Forward(inputs, targets, o.BatchSize, o.SeqLen)
		if err != nil {
			return 0, 0, err
		}
		// Each batch contributes 1/AccumSteps, so the step follows the mean loss.
		if err := t.model.Backward(1 / float32(o.AccumSteps)); err != nil {
			return 0, 0, err
		}
		sum += float64(batchLoss)
	}
	gradNorm = t.model.ClipGradNorm(o.GradClip)
	if !isFinite(gradNorm) {
		// Clipping cannot repair an Inf or NaN gradient; stepping with it would ruin the weights.
		return 0, gradNorm, fmt.Errorf("the gradient norm is %v at step %d; try a lower learning rate", gradNorm, t.model.Step)
	}
	cfg := gpt.DefaultAdamW(lr)
	cfg.WeightDecay = o.WeightDecay
	t.model.AdamW(cfg)
	return float32(sum / float64(o.AccumSteps)), gradNorm, nil
}

// recordStep updates the status after a step, which took the given time. firstStep is the step
// this session started at.
func (t *Trainer) recordStep(loss, lr, gradNorm float32, took time.Duration, firstStep int) {
	s := &t.status
	if s.Loss == 0 {
		s.Loss = loss // the first step: nothing to smooth yet
	} else {
		s.Loss = 0.9*s.Loss + 0.1*loss
	}
	s.Step = t.model.Step
	s.LastLoss, s.LR, s.GradNorm = loss, lr, gradNorm
	tokens := t.tokensPerStep()
	s.TokensSeen += int64(tokens)
	s.TokensPerSec = float64(tokens) / max(took.Seconds(), 1e-9)

	elapsed := time.Since(t.started).Seconds()
	s.ElapsedSec = elapsed
	if done := s.Step - firstStep; done > 0 {
		s.ETASec = elapsed / float64(done) * float64(t.Opt.Steps-s.Step)
	}
}

// afterStep runs what is due after the step just taken: evaluation, the metric line, checkpoints,
// a text sample, the log line and the status file.
func (t *Trainer) afterStep() error {
	o, s := t.Opt, &t.status
	step, last := t.model.Step, t.model.Step == o.Steps
	m := Metric{Step: step, Loss: s.LastLoss, LR: s.LR, GradNorm: s.GradNorm, TokSec: s.TokensPerSec, Time: time.Now().Unix()}

	if due(step, o.EvalEvery) || last {
		val, err := t.evaluate()
		if err != nil {
			return err
		}
		m.ValLoss, s.ValLoss = val, val
		if val > 0 && (s.BestValLoss == 0 || val < s.BestValLoss) {
			s.BestValLoss = val
			if err := t.saveCheckpoint(filepath.Join(t.dir, "best.ngpt")); err != nil {
				return err
			}
		}
	}
	if err := t.writeMetric(m); err != nil {
		return err
	}
	if due(step, o.SaveEvery) && !last { // the loop saves after the last step
		if err := t.save(); err != nil {
			return err
		}
	}
	if due(step, o.SampleEvery) {
		s.LastSample = t.sample()
		t.logf("sample at step %d: %q", step, s.LastSample)
	}
	t.logStep(m)
	t.writeStatus()
	return nil
}

// due reports whether something that happens every n steps is due at step. It never is for n <= 0.
func due(step, n int) bool { return n > 0 && step%n == 0 }

// logStep prints one progress line.
func (t *Trainer) logStep(m Metric) {
	line := fmt.Sprintf("step %d/%d  loss %.4f  lr %.2e  norm %.2f  %.0f tok/s",
		m.Step, t.Opt.Steps, m.Loss, m.LR, m.GradNorm, m.TokSec)
	if m.ValLoss > 0 {
		line += fmt.Sprintf("  val %.4f", m.ValLoss)
	}
	t.logf("%s", line)
}

// writeMetric appends m to metrics.jsonl.
func (t *Trainer) writeMetric(m Metric) error {
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	_, err = t.metrics.Write(append(b, '\n'))
	return err
}

// evaluate returns the mean validation loss over EvalBatches batches, the same ones each time,
// or 0 without validation data.
func (t *Trainer) evaluate() (float32, error) {
	if t.val == nil {
		return 0, nil
	}
	o := t.Opt
	t.val.Reseed(valSeed)
	inputs := make([]int32, o.BatchSize*o.SeqLen)
	targets := make([]int32, len(inputs))
	var sum float64
	n := 0
	for range o.EvalBatches {
		t.val.Next(o.BatchSize, o.SeqLen, inputs, targets)
		if !hasTarget(targets) {
			continue // the loss of a batch with nothing to predict is undefined
		}
		loss, err := t.model.Forward(inputs, targets, o.BatchSize, o.SeqLen)
		if err != nil {
			return 0, err
		}
		sum += float64(loss)
		n++
	}
	if n == 0 {
		return 0, nil
	}
	return float32(sum / float64(n)), nil
}

func hasTarget(targets []int32) bool {
	for _, tg := range targets {
		if tg >= 0 {
			return true
		}
	}
	return false
}

// sample generates a short text from the start of a document, to show what the model has learned.
func (t *Trainer) sample() string {
	// What precedes every document; any token will do for a tokenizer without it.
	start := max(t.tok.SpecialID(chatfmt.EndOfText), 0)
	sess := t.model.NewSession()
	sampler := gpt.NewSampler(t.Opt.Seed + uint64(t.model.Step))
	dec := t.tok.NewStreamDecoder()
	var out strings.Builder
	logits, err := sess.Feed(start)
	for i := 0; err == nil && i < sampleTokens; i++ {
		id := sampler.Sample(logits, sess.Tokens())
		if id == start {
			break // the end of the document
		}
		out.WriteString(dec.Push(id))
		logits, err = sess.Feed(id) // fails once the context window is full
	}
	out.WriteString(dec.Flush())
	return out.String()
}

// save writes latest.ngpt and its optimizer state.
func (t *Trainer) save() error {
	path := t.latestPath()
	if err := t.saveCheckpoint(path); err != nil {
		return err
	}
	if err := t.model.SaveOptimizer(filepath.Join(t.dir, "latest.opt")); err != nil {
		return err
	}
	t.status.Checkpoint = path
	return nil
}

// saveThen saves and returns err, or the save's error joined to it.
func (t *Trainer) saveThen(err error) error {
	if serr := t.save(); serr != nil {
		return fmt.Errorf("%w (and saving failed: %v)", err, serr)
	}
	return err
}

// saveCheckpoint writes the model, with the run's details and tokenizer, to path.
func (t *Trainer) saveCheckpoint(path string) error {
	return t.model.Save(path, gpt.CheckpointHeader{
		Stage:     t.Opt.Stage,
		Run:       t.Opt.Run,
		ValLoss:   t.status.ValLoss,
		Tokenizer: t.tokJSON,
		CreatedAt: now(),
	})
}

func isFinite(f float32) bool { return !math.IsNaN(float64(f)) && !math.IsInf(float64(f), 0) }
