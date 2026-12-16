* changed: The driver keeps old levels and predicts explicitly read fields at each step start, as algorithms declare in `setup`; `LaggedTerms` and `extrapolate_lagged!` are removed.
* changed: `ddt_correction!(flux, rD, rDf, U_eqn)` replaces `TimeFlux`, `begin_time_flux!`, `time_flux!` and `OldPressure`; old levels come from one store per field (`old(region, φ)`).
* changed: Energy rates dp/dt and d(ρK)/dt read old levels kept by the driver (`rate`, `ddt!`); `TimeRate`, `rate!` and the energy fields `prevP`, `prevRhoK` are removed.
