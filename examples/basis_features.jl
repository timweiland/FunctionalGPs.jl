using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra

# Polynomial reproduction data for an external Bayes–Sard solver.
Φ = PolynomialBasis(2)
values = EvaluationFunctional([0.0, 0.5, 1.0])
slope = EvaluationFunctional([0.25]) ∘ PartialDerivative((1,))
target = IntegralFunctional(Interval(0.0, 1.0))
fg = FunctionalGaussian(GP(Matern52Kernel()); values, slope, target)
P = designmatrix(fg, Φ)
obs = vcat(block_range(fg, :values), block_range(fg, :slope))
m = vec(designmatrix(fg, Φ, :target))
data = (; K = cov(fg)[obs, obs], b = cov(fg)[obs, end], P = P[obs, :], m)

# A solver can impose data.P' * w == data.m. Simpson's rule, with zero
# weight on the slope, is one example satisfying the reproduction constraint.
w = [1, 4, 1, 0] ./ 6
@assert data.P' * w ≈ data.m
@assert data.m ≈ [1, 1 / 2, 1 / 3]

# A different model uses the same columns with a proper Gaussian prior.
C = Diagonal([1.0, 0.4, 0.1])
prior = GP(FeatureKernel(Φ, C))
finite = FunctionalGaussian(prior; values, slope, target)
A, coefficients, B = feature_factors(cov(finite, :values, :target))
@assert coefficients === C
@assert A * C * B' ≈ cov(finite, :values, :target)
v = ones(length(finite))
@assert cov(finite) * v ≈ P * (C * (P' * v))

println("Target moments = ", m)
println("Prior variance of the integral = ", only(var(finite.target)))
