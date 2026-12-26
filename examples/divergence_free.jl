# Run with julia --project examples/divergence_free.jl
using AbstractGPs: GP
using FunctionalGPs
using LinearAlgebra: diag
using Statistics: cov

# A stream function ψ gives velocity (∂ᵧψ, -∂ₓψ). Measuring the divergence
# requires two derivatives of ψ per argument, so use a Matérn-5/2 prior.
Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
stream = HalfIntegerMaternKernel(2, [0.8, 0.8])
velocity = OperatorKernel(stream, (Dy, -Dx))

X = [[0.0, 0.0], [0.3, 0.4], [0.1, -0.5]]
Y = [[0.4, -0.2], [-0.3, 0.6]]
δ = EvaluationFunctional(X)
u = δ ∘ Select(1)
v = EvaluationFunctional(Y) ∘ Select(2)
divergence = (δ ∘ Dx ∘ Select(1)) + (δ ∘ Dy ∘ Select(2))
field = FunctionalGaussian(GP(velocity); u, v, divergence)

# Off-axis velocity measurements are correlated even though the divergence
# has zero covariance with every measurement and zero variance everywhere.
cross = cov(field, :u, :v)
@assert abs(cross[1, 1]) > 1.0e-3
@assert cross[1, 1] ≈ cov(field, :v, :u)[1, 1]
for component in (:u, :v)
    @assert maximum(abs, cov(field, :divergence, component)) < 1.0e-12
end
variances = diag(cov(field, :divergence))
@assert maximum(abs, variances) < 1.0e-12
println("Velocity cross-covariance at the first pair = ", cross[1, 1])
println("Divergence variances = ", variances)
