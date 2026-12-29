package tensor

// The kernels are function variables so kernels_simd.go can swap in vectorised versions at init.
var (
	// Dot returns sum(a[i]*b[i]) over len(a); b must be at least as long as a.
	Dot = dotGeneric
	// Dot4 returns the dot products of four rows a0..a3 with the same vector b, over len(b).
	// Sharing b between four rows means it is loaded once per four multiply-adds.
	Dot4 = dot4Generic
	// Axpy computes y += alpha*x over len(x).
	Axpy = axpyGeneric
	// Axpy4 computes y += d0*x0 + d1*x1 + d2*x2 + d3*x3 over len(y), loading and storing y once
	// instead of four times.
	Axpy4 = axpy4Generic
)

// Backend names the kernel implementation in use ("generic" or "avx2"). It is a variable so
// kernels_simd.go can set it along with the kernels.
var Backend = "generic"

func dotGeneric(a, b []float32) float32 {
	n := len(a)
	b = b[:n]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func dot4Generic(a0, a1, a2, a3, b []float32) (float32, float32, float32, float32) {
	n := len(b)
	a0, a1, a2, a3 = a0[:n], a1[:n], a2[:n], a3[:n]
	var s0, s1, s2, s3 float32
	for i, bv := range b {
		s0 += a0[i] * bv
		s1 += a1[i] * bv
		s2 += a2[i] * bv
		s3 += a3[i] * bv
	}
	return s0, s1, s2, s3
}

func axpyGeneric(alpha float32, x, y []float32) {
	n := len(x)
	y = y[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		y[i] += alpha * x[i]
		y[i+1] += alpha * x[i+1]
		y[i+2] += alpha * x[i+2]
		y[i+3] += alpha * x[i+3]
	}
	for ; i < n; i++ {
		y[i] += alpha * x[i]
	}
}

func axpy4Generic(d0, d1, d2, d3 float32, x0, x1, x2, x3, y []float32) {
	n := len(y)
	x0, x1, x2, x3 = x0[:n], x1[:n], x2[:n], x3[:n]
	for i := range y {
		y[i] += d0*x0[i] + d1*x1[i] + d2*x2[i] + d3*x3[i]
	}
}
