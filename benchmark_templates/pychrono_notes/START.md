# Generic PyChrono notes

Use these notes to write and run your own scripts. They are not a test contract
and they do not define required measurements.

1. Read `python.txt` in this folder. That path is the PyChrono interpreter for
   this machine. Call it directly; do not search the rest of the disk for other
   CAD or harness programs.
2. A script typically creates `chrono.ChSystemNSC()` or `chrono.ChSystemSMC()`,
   adds bodies, joints or contact shapes, then advances time with
   `system.DoStepDynamics(dt)`.
3. You choose the solver, timestep, duration, materials, loads and recorded
   quantities. Save your scripts and any logs you want to keep in this workspace.
4. Visual shapes are not contact shapes. Collision requires collision shapes and
   enabled contact. Keep mass, length, time and force units consistent.

```text
import pychrono as chrono

system = chrono.ChSystemNSC()
ground = chrono.ChBody()
ground.SetFixed(True)
system.Add(ground)
system.DoStepDynamics(0.001)
print(system.GetChTime())
```
