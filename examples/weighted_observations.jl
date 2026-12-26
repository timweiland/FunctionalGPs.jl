# Run with: julia --project examples/weighted_observations.jl
using FunctionalGPs
using AbstractGPs
using KernelFunctions
using SparseArrays
using LinearAlgebra

# Sensors report averages of adjacent latent point values and an endpoint contrast.
X = collect(range(0.0, 1.0; length = 5))
L = EvaluationFunctional(X)
W = sparse(
    [
        0.5 0.5 0.0 0.0 0.0
        0.0 0.0 0.5 0.5 0.0
        -1.0 0.0 0.0 0.0 1.0
    ]
)
weighted = LinearMapFunctional(W, L)  # equivalently W * L
truth(x) = sin(2π * x)
y_weighted = W * truth.(X)

prior = GP(with_lengthscale(SqExponentialKernel(), 0.25))
points = EvaluationFunctional([0.15, 0.65])
y_points = truth.([0.15, 0.65])

# Prepare entries and operators for a downstream approximation or solver.
# This construction does no inference, factorisation, or dense materialisation.
C = weighted(weighted(prior.kernel))
R = weighted(points(prior.kernel))
local_block = C[[1, 3], [1, 3]]
cross_column = R[:, 1]
variances = diag(C)
product = C * [1.0, -1.0, 0.5]
println("Weighted observation variances: ", variances)

# Named blocks retain the correlations between the two observation types.
joint = FunctionalGaussian(prior; weighted = weighted, points = points)
@assert cov(joint, :weighted)[1, 3] ≈ C[1, 3]
@assert cov(joint, :weighted, :points)[:, 1] ≈ cross_column

# Optional standalone dense conditioning for this small example.
# Noise is specified in sensor-output coordinates. If instead input point noise
# has covariance Σ, its mapped covariance is W * Σ * transpose(W).
post = condition_on_observation(
    prior, LinearObservation(points, y_points; noise = 0.01^2)
)
post = condition_on_observation(
    post, LinearObservation(weighted, y_weighted; noise = 0.02^2)
)
X_test = collect(range(0.0, 1.0; length = 51))
μ, σ² = mean_and_var(post(X_test))
println("Posterior mean at x = 0.5: ", μ[26])
println("Posterior standard deviation at x = 0.5: ", sqrt(σ²[26]))

# Small dense references for verifying the transformation formula only.
K = Matrix(L(L(prior.kernel)))
@assert Matrix(cov(joint, :weighted)) ≈ W * K * transpose(W)
@assert Matrix(cov(joint, :weighted, :points)) ≈ W * Matrix(L(points(prior.kernel)))

# Operator composition is available when sensors aggregate derivatives instead.
weighted_derivatives = weighted ∘ PartialDerivative((1,))
@assert output_shape(weighted_derivatives) == (3,)
