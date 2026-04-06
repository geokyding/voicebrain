"""Component registry for dynamic model/module instantiation."""

from __future__ import annotations

from typing import Any, Callable, Dict, Type


class Registry:
    """A generic registry that maps names to classes/factories.

    Usage::

        MODEL_REGISTRY = Registry("model")

        @MODEL_REGISTRY.register("vits")
        class VITSModel(nn.Module):
            ...

        model = MODEL_REGISTRY.build("vits", hidden=192)
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._registry: Dict[str, Type | Callable] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def registered_names(self) -> list[str]:
        return list(self._registry.keys())

    def register(self, name: str) -> Callable:
        """Decorator to register a class or factory function."""

        def decorator(cls_or_fn: Type | Callable) -> Type | Callable:
            if name in self._registry:
                raise ValueError(
                    f"[{self._name}] '{name}' is already registered "
                    f"by {self._registry[name]}"
                )
            self._registry[name] = cls_or_fn
            return cls_or_fn

        return decorator

    def get(self, name: str) -> Type | Callable:
        if name not in self._registry:
            raise KeyError(
                f"[{self._name}] '{name}' not found. "
                f"Available: {self.registered_names}"
            )
        return self._registry[name]

    def build(self, name: str, **kwargs: Any) -> Any:
        """Instantiate a registered class/factory with the given kwargs."""
        cls_or_fn = self.get(name)
        return cls_or_fn(**kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __repr__(self) -> str:
        return f"Registry(name={self._name}, items={self.registered_names})"


# Global registries
MODEL_REGISTRY = Registry("model")
ENCODER_REGISTRY = Registry("encoder")
VOCODER_REGISTRY = Registry("vocoder")
DATASET_REGISTRY = Registry("dataset")
LOSS_REGISTRY = Registry("loss")
OPTIMIZER_REGISTRY = Registry("optimizer")
SCHEDULER_REGISTRY = Registry("scheduler")
