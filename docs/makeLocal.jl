using Documenter
using InteractiveUtils
using AbstractTrees
using Changelog
using XCALibre

ENV["GKSwstype"] = "100"

# the jldoctest cases run in docs/: clear the files of a previous build's run, which a new run refuses to overwrite
foreach(f -> rm(joinpath(@__DIR__, f); force=true, recursive=true), ("log.txt", "case.json", "residuals.csv", "results", "postProcessing", "XCALibre.foam"))

# Generate a Documenter-friendly changelog from CHANGELOG.md plus unreleased entries
include(joinpath(@__DIR__, "..", "changelog", "assemble.jl"))
changelog_file = tempname() * ".md"
# CI clones shallowly, so PR numbers cannot be looked up from history here
write(changelog_file, with_section(release_section("Unreleased"; fill_links=false)))
Changelog.generate(
    Changelog.Documenter(),
    changelog_file,
    joinpath(@__DIR__, "src", "release_notes.md");
    repo = "mberto79/XCALibre.jl",
)

USER_GUIDE_PAGES = Any[
    "0_introduction_and_workflow.md",
    "1_preprocessing.md",
    "2_physics_and_models.md",
    "3_numerical_setup.md",
    "4_runtime_and_solvers.md",
    "5_postprocessing.md",
    "6_distributed_mpi.md"
]

EXAMPLES_PAGES = Any[
    "01_2d-isothermal-backward-facing-step.md",
    "02_2d-incompressible-transient-cylinder.md",
    "03_2d-constant-temperature-flat-plate.md",
    "04_2d-inflow-using-Flux.md",
    "05_2d-aerofoil-inflow-optimisation.md",
    "06_2d-laplace-solver.md",
    "07_2d-bump-komegaSST.md",
    "08_2d-conjugate-heat-transfer.md"
]

makedocs(
    sitename = "XCALibre.jl",
    format = Documenter.HTML(size_threshold=nothing),
    # doctest = false, # only set to false when sorting out docs structure
    modules = [XCALibre],
    pages = [
        "Home" => "index.md",
        "quick_start.md",
        "Examples" => "examples/" .* EXAMPLES_PAGES,
        "User Guide" => "user_guide/" .* USER_GUIDE_PAGES,
        hide("Theory Guide" => "theory_guide/introduction.md"),
        "benchmarks.md",
        "contributor_guide.md",
        "reference.md",
        "release_notes.md",
        "Migrating to 0.8" => "migration_0.8.md"
    ]
)

foreach(rm, filter(endswith(".vtk"), readdir("docs", join=true)))
foreach(rm, filter(endswith(".vtu"), readdir("docs", join=true)))