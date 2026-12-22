"""Import-only stub: VoMP imports gsplat at module level but uses it only for Gaussian-splat inputs. We run VoMP on
meshes, so any real use is an error, never a silent fallback."""


def rasterization(*args, **kwargs):
    raise NotImplementedError("gsplat stub: Gaussian-splat rendering is not available (mesh inputs only)")
