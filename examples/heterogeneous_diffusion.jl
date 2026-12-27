using FunctionalGPs, AbstractGPs, KernelFunctions, LinearAlgebra

# Observe the negative divergence of κ ∇u together with point values of u.
κ(x) = 1 + x[1]^2
function dκ(x, α)
    α == (1, 0) && return 2x[1]
    α == (0, 1) && return zero(x[1])
    return nothing
end

Dx, Dy = PartialDerivative((1, 0)), PartialDerivative((0, 1))
A = MultiplyBy(κ; derivative = dκ)
diffusion = -sum(D -> D ∘ A ∘ D, (Dx, Dy))

prior = GP(Matern52Kernel())
X = [[-0.8, 0.1], [0.0, 0.4], [0.3, -0.5], [0.7, 0.2]]
δ = EvaluationFunctional(X)
values = EvaluationFunctional([[0.1, 0.3], [0.9, -0.2]])
joint = FunctionalGaussian(prior; values, forcing = δ ∘ diffusion)

# Independently expand the product rule and sample each coefficient at X.
expanded = Diagonal(-κ.(X)) * (δ ∘ Laplacian(2)) +
    Diagonal(-2 .* first.(X)) * (δ ∘ Dx)
reference = FunctionalGaussian(prior; values, forcing = expanded)
@assert Matrix(cov(joint)) ≈ Matrix(cov(reference))
println("Value–forcing covariance:")
display(Matrix(cov(joint, :values, :forcing)))
