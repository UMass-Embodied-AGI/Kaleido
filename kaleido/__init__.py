"""Kaleido: open-ended social response generation (perspective induction S1 -> population simulation S2).

Every script runs as `python -m kaleido.<stage>.<script>` (or `python kaleido/<stage>/<script>.py`). The input domain is chosen by the
environment variable KALEIDO_DOMAIN (video | movie_clip | reddit | weibo, default video; see kaleido/domain.py). A domain may reword the
prompt text of the S1/S2 modules (e.g. "video" -> "post" for Reddit threads); that rewording is applied here, when a module is imported,
so the modules themselves stay domain-free."""
import importlib.abc, importlib.machinery, importlib.util, sys

class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        from kaleido import domain
        src = self.get_data(self.path).decode("utf-8")
        return compile(domain.rewrite(fullname, src), self.path, "exec", dont_inherit=True)

class _Finder(importlib.abc.MetaPathFinder):
    """kaleido.s1.* / kaleido.s2.* modules are compiled from their (reworded) source, never from a bytecode cache"""
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(("kaleido.s1.", "kaleido.s2.")): return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"): continue
            spec = f.find_spec(fullname, path, target)
            if spec is not None:
                if spec.origin and spec.origin.endswith(".py"): spec.loader = _Loader(fullname, spec.origin)
                return spec
        return None

if not any(isinstance(f, _Finder) for f in sys.meta_path): sys.meta_path.insert(0, _Finder())
