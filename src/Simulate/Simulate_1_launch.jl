export launch_settings, with_launch

launch_settings(hw::Hardware) = launch_settings(hw.backend, hw.workgroup)

"""
    with_launch(f, hardware::Hardware)

Runs `f()` with the launch settings (workgroup, static CPU schedule) taken from `hardware`.
"""
with_launch(f::F, hw::Hardware) where F = ScopedValues.with(f, LAUNCH => launch_settings(hw))
