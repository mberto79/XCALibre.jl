# Clock (host) and StepData (its isbits copy for kernels)
@testset "Clock and StepData" begin
    c = Clock(Float32; time=1, dt=0.5)
    @test c isa Clock{Float32} && c.step == 0 && c.taken == 0 && c.pass == 1
    s = StepData(c)
    @test isbits(s) && s.rdt == 2f0 && s.time == 1f0
    @test StepData(Clock()).rdt == 0.0
end
