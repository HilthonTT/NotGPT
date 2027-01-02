package domain

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
	"uuid"
)

// Validation rule names. A validation error code is "<Field>.<Rule>" (conformance spec §5.1).
const (
	RuleNotEmpty        = "NotEmpty"
	RuleMinLength       = "MinLength"
	RuleMaxLength       = "MaxLength"
	RuleLength          = "Length"
	RuleInvalidFormat   = "InvalidFormat"
	RuleGreaterThan     = "GreaterThan"
	RuleLessThanOrEqual = "LessThanOrEqual"
	RuleOutOfRange      = "OutOfRange"
)

// Validator checks every field and keeps at most one error per field: the first rule that fails.
// Check rules in the order NotEmpty, length, format, numeric. The zero value is ready to use.
type Validator struct {
	errs   []Error
	failed map[string]bool
}

// NewValidator returns a validator without errors.
func NewValidator() *Validator { return &Validator{} }

// Rule records "<field>.<rule>" when ok is false and the field has no error yet.
func (v *Validator) Rule(field, rule string, ok bool, description string) *Validator {
	if ok || v.failed[field] {
		return v
	}
	if v.failed == nil {
		v.failed = map[string]bool{}
	}
	v.failed[field] = true
	v.errs = append(v.errs, NewValidationFieldError(field+"."+rule, description))
	return v
}

// NotEmpty fails for a blank string.
func (v *Validator) NotEmpty(field, value string) *Validator {
	return v.Rule(field, RuleNotEmpty, strings.TrimSpace(value) != "", fmt.Sprintf("'%s' must not be empty.", field))
}

// NotEmptyUUID fails for the empty UUID.
func (v *Validator) NotEmptyUUID(field string, value uuid.UUID) *Validator {
	return v.Rule(field, RuleNotEmpty, value != uuid.Nil(), fmt.Sprintf("'%s' must not be empty.", field))
}

// MinLength fails for fewer than minimum characters.
func (v *Validator) MinLength(field, value string, minimum int) *Validator {
	return v.Rule(field, RuleMinLength, utf8.RuneCountInString(value) >= minimum,
		fmt.Sprintf("'%s' must be at least %d characters.", field, minimum))
}

// MaxLength fails for more than maximum characters.
func (v *Validator) MaxLength(field, value string, maximum int) *Validator {
	return v.Rule(field, RuleMaxLength, utf8.RuneCountInString(value) <= maximum,
		fmt.Sprintf("'%s' must be %d characters or fewer.", field, maximum))
}

// Length fails unless value has exactly exact characters.
func (v *Validator) Length(field, value string, exact int) *Validator {
	return v.Rule(field, RuleLength, utf8.RuneCountInString(value) == exact,
		fmt.Sprintf("'%s' must be %d characters.", field, exact))
}

// Format fails when ok is false; the caller checks the format.
func (v *Validator) Format(field string, ok bool) *Validator {
	return v.Rule(field, RuleInvalidFormat, ok, fmt.Sprintf("'%s' is not in the correct format.", field))
}

// GreaterThan fails unless value > limit.
func (v *Validator) GreaterThan(field string, value, limit float64) *Validator {
	return v.Rule(field, RuleGreaterThan, value > limit, fmt.Sprintf("'%s' must be greater than %s.", field, number(limit)))
}

// LessThanOrEqual fails unless value <= limit.
func (v *Validator) LessThanOrEqual(field string, value, limit float64) *Validator {
	return v.Rule(field, RuleLessThanOrEqual, value <= limit,
		fmt.Sprintf("'%s' must be less than or equal to %s.", field, number(limit)))
}

// Between fails unless minimum <= value <= maximum.
func (v *Validator) Between(field string, value, minimum, maximum float64) *Validator {
	return v.Rule(field, RuleOutOfRange, value >= minimum && value <= maximum,
		fmt.Sprintf("'%s' must be between %s and %s.", field, number(minimum), number(maximum)))
}

// Err returns the General.Validation error when any rule failed.
func (v *Validator) Err() (Error, bool) {
	if len(v.errs) == 0 {
		return Error{}, false
	}
	// Cloned, so checking more rules later cannot change an error already returned.
	return NewValidation(slices.Clone(v.errs)...), true
}

// number formats x in full, where %v would write 20000000 as 2e+07.
func number(x float64) string { return strconv.FormatFloat(x, 'f', -1, 64) }
