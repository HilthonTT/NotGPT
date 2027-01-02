package domain

import (
	"math"
	"testing"
	"uuid"
)

func TestValidatorRules(t *testing.T) {
	tests := []struct {
		name  string
		check func(v *Validator)
		want  string // "code: description", or empty when the rule passes
	}{
		{"blank", func(v *Validator) { v.NotEmpty("F", " \t") }, "F.NotEmpty: 'F' must not be empty."},
		{"not blank", func(v *Validator) { v.NotEmpty("F", "x") }, ""},
		{"nil UUID", func(v *Validator) { v.NotEmptyUUID("F", uuid.Nil()) }, "F.NotEmpty: 'F' must not be empty."},
		{"UUID", func(v *Validator) { v.NotEmptyUUID("F", uuid.New()) }, ""},
		{"too short", func(v *Validator) { v.MinLength("F", "éé", 3) }, "F.MinLength: 'F' must be at least 3 characters."},
		{"long enough", func(v *Validator) { v.MinLength("F", "ééé", 3) }, ""},
		{"too long", func(v *Validator) { v.MaxLength("F", "abcd", 3) }, "F.MaxLength: 'F' must be 3 characters or fewer."},
		{"characters, not bytes", func(v *Validator) { v.MaxLength("F", "ééé", 3) }, ""},
		{"wrong length", func(v *Validator) { v.Length("F", "ab", 3) }, "F.Length: 'F' must be 3 characters."},
		{"format", func(v *Validator) { v.Format("F", false) }, "F.InvalidFormat: 'F' is not in the correct format."},
		{"not greater", func(v *Validator) { v.GreaterThan("F", 0.5, 0.5) }, "F.GreaterThan: 'F' must be greater than 0.5."},
		{"large limit", func(v *Validator) { v.LessThanOrEqual("F", 3e7, 2e7) }, "F.LessThanOrEqual: 'F' must be less than or equal to 20000000."},
		{"at the limit", func(v *Validator) { v.LessThanOrEqual("F", 2, 2) }, ""},
		{"out of range", func(v *Validator) { v.Between("F", 3, 0, 2) }, "F.OutOfRange: 'F' must be between 0 and 2."},
		{"NaN", func(v *Validator) { v.Between("F", math.NaN(), 0, 2) }, "F.OutOfRange: 'F' must be between 0 and 2."},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var v Validator // the zero value must work
			tt.check(&v)
			err, failed := v.Err()
			if failed != (tt.want != "") {
				t.Fatalf("failed = %v, want %q", failed, tt.want)
			}
			if failed && (len(err.ValidationErrors) != 1 || err.ValidationErrors[0].Error() != tt.want) {
				t.Errorf("got %v, want %q", err.ValidationErrors, tt.want)
			}
		})
	}
}

func TestValidatorKeepsFirstErrorPerField(t *testing.T) {
	v := NewValidator().NotEmpty("A", "").MinLength("A", "", 3).NotEmpty("B", "")
	err, failed := v.Err()
	if !failed || err.Code != "General.Validation" || err.Type != ErrorTypeValidation {
		t.Fatalf("Err = %+v, %v", err, failed)
	}
	if got := err.ValidationErrors; len(got) != 2 || got[0].Code != "A.NotEmpty" || got[1].Code != "B.NotEmpty" {
		t.Errorf("errors = %v", got)
	}
}
