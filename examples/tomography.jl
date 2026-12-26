# Run with: julia --project=. examples/tomography.jl
using FunctionalGPs
using AbstractGPs
using KernelFunctions
import KernelFunctions: ⊗

# Three paths through a unit square. Each detector measures the integrated
# attenuation along its ray. Two local probes measure attenuation directly.
segments = [
    ([0.0, 0.1], [1.0, 0.8]),
    ([0.0, 0.9], [1.0, 0.2]),
    ([0.3, 0.0], [0.6, 1.0]),
]
rays = LineIntegral(segments; panels = 12)
points = EvaluationFunctional([[0.5, 0.5], [0.8, 0.1]])

# A separable prior keeps the per-coordinate kernel matrices lazy.
k = with_lengthscale(SqExponentialKernel(), 0.3)
prior = GP(AbstractGPs.ConstMean(1.0), k ⊗ k)
joint = FunctionalGaussian(prior; points, rays)
point_ray = cov(joint, :points, :rays)
ray_ray = cov(joint, :rays)

println("Expected ray integrals = ", mean(joint.rays))
println("Covariance of probe 1 and ray 3 = ", point_ray[1, 3])
println("Covariance of rays 1 and 2 = ", ray_ray[1, 2])

# A constant mean of one integrates to each path length.
@assert mean(joint.rays) ≈ [hypot(1, 0.7), hypot(1, 0.7), hypot(0.3, 1)]
@assert point_ray[1, 3] ≈ cov(joint, :rays, :points)[3, 1]
