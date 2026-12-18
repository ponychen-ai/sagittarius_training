import sys
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from pxr import Usd, UsdPhysics
stage = Usd.Stage.Open(sys.argv[1])
print("RESULT defaultPrim:", stage.GetDefaultPrim().GetPath())
nb = nj = 0
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        print("RESULT ARTICULATION ROOT:", p.GetPath())
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        nb += 1
    if p.IsA(UsdPhysics.Joint):
        nj += 1
print("RESULT rigid bodies:", nb, " joints:", nj)
app.close()
