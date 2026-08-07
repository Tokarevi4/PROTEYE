from __future__ import annotations

from typing import Any, TypeVar


T = TypeVar("T")


class ComponentRegistry:
    """
    Registry for dynamically discoverable ProtEye components.

    Components are registered by name and can later be retrieved
    without introducing direct dependencies between the registry
    and concrete implementations.
    """

    def __init__(self) -> None:
        self._components: dict[str, type[Any]] = {}

    def register(
        self,
        name: str,
        component: type[T],
    ) -> type[T]:
        """
        Register a component under a unique name.
        """

        if name in self._components:
            raise ValueError(
                f"Component '{name}' is already registered."
            )

        self._components[name] = component

        return component

    def get(self, name: str) -> type[Any]:
        """
        Retrieve a registered component by name.
        """

        try:
            return self._components[name]
        except KeyError as exc:
            raise KeyError(
                f"Component '{name}' is not registered."
            ) from exc

    def contains(self, name: str) -> bool:
        """
        Check whether a component is registered.
        """

        return name in self._components

    def names(self) -> tuple[str, ...]:
        """
        Return names of all registered components.
        """

        return tuple(self._components.keys())

    def unregister(self, name: str) -> None:
        """
        Remove a component from the registry.
        """

        if name not in self._components:
            raise KeyError(
                f"Component '{name}' is not registered."
            )

        del self._components[name]

    def clear(self) -> None:
        """
        Remove all registered components.
        """

        self._components.clear()

    def __contains__(self, name: str) -> bool:
        return self.contains(name)

    def __len__(self) -> int:
        return len(self._components)