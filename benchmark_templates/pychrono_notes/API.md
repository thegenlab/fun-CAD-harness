# Common PyChrono calls

These names match current `pychrono.core` usage. Consult local docstrings on the
interpreter from `python.txt` when a signature differs.

| Topic | Typical calls |
|---|---|
| Import | `import pychrono as chrono` |
| System | `ChSystemNSC()`, `ChSystemSMC()`, `DoStepDynamics(dt)`, `GetChTime()` |
| Body | `ChBody()`, `SetPos`, `SetRot`, `SetMass`, `SetInertiaXX`, `SetFixed`, `Add` |
| Frame | `ChVector3d(x, y, z)`, `ChQuaterniond(w, x, y, z)`, `ChFramed` |
| Joint | `ChLinkLockRevolute`, `Initialize(body1, body2, frame)` |
| Contact | `ChContactMaterialNSC` / `ChContactMaterialSMC`; add collision shapes separately from visual shapes |
| Mesh contact | `ChTriangleMeshConnected`, `ChCollisionShapeTriangleMesh` |

Angles are radians. Convert CAD millimetres yourself if the model uses metres.
