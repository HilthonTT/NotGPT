package domain

// Result represents the outcome of an operation that returns a value or a typed domain Error.
type Result[T any] struct {
	value     T
	err       Error
	isSuccess bool
}

// Success returns a successful result holding val.
func Success[T any](val T) Result[T] {
	return Result[T]{value: val, isSuccess: true}
}

// Failure returns a failed result.
func Failure[T any](err Error) Result[T] {
	return Result[T]{err: err}
}

// SuccessUnit returns a successful result without a value.
func SuccessUnit() Result[struct{}] {
	return Success(struct{}{})
}

// FailureUnit returns a failed result of an operation without a value.
func FailureUnit(err Error) Result[struct{}] {
	return Failure[struct{}](err)
}

func (r Result[T]) IsSuccess() bool { return r.isSuccess }
func (r Result[T]) IsFailure() bool { return !r.isSuccess }

// Value returns the value, or the zero value if the operation failed.
func (r Result[T]) Value() T { return r.value }

// Error returns the error, or the zero Error if the operation succeeded.
func (r Result[T]) Error() Error { return r.err }
