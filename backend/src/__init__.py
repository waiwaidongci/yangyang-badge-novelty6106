try:  # pragma: no cover - compatibility loader must never break app startup
    from src._allocation_compat import install as _install_allocation_compat

    _install_allocation_compat()
except Exception:
    pass
