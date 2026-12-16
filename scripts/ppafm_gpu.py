"""Initialise ppafm's OpenCL backend. Works around Apple OpenCL rejecting the quoted include path ppafm 0.4.1 passes."""
import pyopencl as cl
import ppafm.ocl.field as FFcl, ppafm.ocl.relax as oclr
from ppafm.ocl import oclUtils


class _Env(oclUtils.OCLEnvironment):
    def loadProgram(self, fname):
        with open(fname) as f:
            return cl.Program(self.ctx, f.read()).build(options=["-I", str(self.CL_PATH)])


_done = None


def init():
    global _done                       # a second call would create a new GPU context and break existing simulators
    if _done: return _done
    names = [p.name for p in cl.get_platforms()]
    i = next((k for k, n in enumerate(names) if "Apple" in n), 0)
    env = _Env(i_platform=i) if "Apple" in names[i] else oclUtils.OCLEnvironment(i_platform=i)
    FFcl.init(env); oclr.init(env)
    _done = names[i]; return _done
