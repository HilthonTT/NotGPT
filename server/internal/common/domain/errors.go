package domain

// ErrorType classifies domain and validation failures for HTTP ProblemDetails mapping.
type ErrorType int

const (
	ErrorTypeFailure    ErrorType = 0
	ErrorTypeValidation ErrorType = 1
	ErrorTypeProblem    ErrorType = 2
	ErrorTypeNotFound   ErrorType = 3
	ErrorTypeConflict   ErrorType = 4
)

// Error represents an expected domain, application, or validation error.
type Error struct {
	Code             string    `json:"code"`
	Description      string    `json:"description"`
	Type             ErrorType `json:"type"`
	ValidationErrors []Error   `json:"-"`
}

func (e Error) Error() string {
	return e.Code + ": " + e.Description
}

// Is makes errors.Is match errors with the same code and type. Without it errors.Is never matches,
// because ValidationErrors makes Error uncomparable. Use errors.Is, not ==, which panics.
func (e Error) Is(target error) bool {
	t, ok := target.(Error)
	return ok && e.Code == t.Code && e.Type == t.Type
}

// NewFailure returns an unexpected failure.
func NewFailure(code, description string) Error {
	return Error{Code: code, Description: description, Type: ErrorTypeFailure}
}

// NewValidationFieldError returns the error of one field, to be wrapped by NewValidation.
func NewValidationFieldError(code, description string) Error {
	return Error{Code: code, Description: description, Type: ErrorTypeValidation}
}

// NewValidation returns a validation error that holds the errors of the fields.
func NewValidation(errs ...Error) Error {
	return Error{
		Code:             "General.Validation",
		Description:      "One or more validation errors occurred.",
		Type:             ErrorTypeValidation,
		ValidationErrors: errs,
	}
}

// NewProblem returns an error for a request that breaks a business rule.
func NewProblem(code, description string) Error {
	return Error{Code: code, Description: description, Type: ErrorTypeProblem}
}

// NewNotFound returns an error for something that does not exist.
func NewNotFound(code, description string) Error {
	return Error{Code: code, Description: description, Type: ErrorTypeNotFound}
}

// NewConflict returns an error for a clash with existing data.
func NewConflict(code, description string) Error {
	return Error{Code: code, Description: description, Type: ErrorTypeConflict}
}
