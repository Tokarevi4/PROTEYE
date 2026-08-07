"""
Tests for ProtEye interfaces and protocols.
"""

from __future__ import annotations

from typing import Any

import torch

from interfaces.base_component import BaseComponent
from interfaces.base_dataset import BaseDataset
from interfaces.base_encoder import BaseEncoder
from interfaces.base_explainer import BaseExplainer
from interfaces.base_model import BaseModel
from interfaces.base_predictor import BasePredictor
from interfaces.base_trainer import BaseTrainer
from interfaces.drug_encoder import DrugEncoder
from interfaces.fusion_module import FusionModule
from interfaces.graph_builder import GraphBuilder
from interfaces.mutation_encoder import MutationEncoder
from interfaces.protein_encoder import ProteinEncoder
from interfaces.registry import ComponentRegistry


# ---------------------------------------------------------------------------
# Test implementations
# ---------------------------------------------------------------------------


class DummyComponent(BaseComponent):
    """Minimal implementation of BaseComponent."""

    pass


class DummyDataset:
    """Minimal implementation of BaseDataset."""

    def __init__(self) -> None:
        self.samples = ["sample_1", "sample_2", "sample_3"]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> str:
        return self.samples[index]

    def get_sample(self, index: int) -> str:
        return self.samples[index]

    def metadata(self) -> dict[str, Any]:
        return {
            "name": "dummy_dataset",
            "size": len(self.samples),
        }

    @property
    def name(self) -> str:
        return "DummyDataset"


class DummyEncoder:
    """Minimal implementation of BaseEncoder."""

    def __init__(self, embedding_dim: int = 32) -> None:
        self._embedding_dim = embedding_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            inputs.shape[0],
            self._embedding_dim,
        )

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim


class DummyProteinEncoder(DummyEncoder):
    """Minimal protein encoder."""

    @property
    def name(self) -> str:
        return "DummyProteinEncoder"


class DummyDrugEncoder(DummyEncoder):
    """Minimal drug encoder."""

    @property
    def name(self) -> str:
        return "DummyDrugEncoder"


class DummyMutationEncoder(DummyEncoder):
    """Minimal mutation encoder."""

    @property
    def name(self) -> str:
        return "DummyMutationEncoder"


class DummyFusion:
    """Minimal implementation of FusionModule."""

    def __init__(self, output_dim: int = 64) -> None:
        self._output_dim = output_dim

    def forward(
        self,
        *inputs: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        return torch.cat(inputs, dim=-1)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def name(self) -> str:
        return "DummyFusion"


class DummyGraphBuilder:
    """Minimal implementation of GraphBuilder."""

    def build(
        self,
        data: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "nodes": data,
            "edges": [],
        }

    def validate(self, graph: Any) -> bool:
        return (
            isinstance(graph, dict)
            and "nodes" in graph
            and "edges" in graph
        )

    @property
    def name(self) -> str:
        return "DummyGraphBuilder"


class DummyModel:
    """Minimal implementation of BaseModel."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs

    def predict(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward(inputs)

    @property
    def name(self) -> str:
        return "DummyModel"

    def get_config(self) -> dict[str, Any]:
        return {
            "type": "dummy",
        }


class DummyTrainer:
    """Minimal implementation of BaseTrainer."""

    def fit(
        self,
        model: Any,
        train_data: Any,
        validation_data: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "status": "trained",
        }

    def evaluate(
        self,
        model: Any,
        data: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        return {
            "loss": 0.0,
        }

    def save_checkpoint(
        self,
        path: str,
        **kwargs: Any,
    ) -> None:
        return None

    def load_checkpoint(
        self,
        path: str,
        **kwargs: Any,
    ) -> None:
        return None

    @property
    def name(self) -> str:
        return "DummyTrainer"


class DummyPredictor:
    """Minimal implementation of BasePredictor."""

    def predict(
        self,
        model: Any,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        return model.predict(inputs)

    def predict_batch(
        self,
        model: Any,
        inputs: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        return model.predict(inputs)

    @property
    def name(self) -> str:
        return "DummyPredictor"


class DummyExplainer:
    """Minimal implementation of BaseExplainer."""

    def explain(
        self,
        model: Any,
        sample: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {
            "prediction": model.predict(sample),
        }

    def summarize(
        self,
        explanation: Any,
    ) -> dict[str, Any]:
        return {
            "type": "dummy",
            "available": True,
        }

    @property
    def name(self) -> str:
        return "DummyExplainer"


# ---------------------------------------------------------------------------
# BaseComponent
# ---------------------------------------------------------------------------


def test_base_component() -> None:
    component = DummyComponent()

    assert component.name == "DummyComponent"
    assert component.get_config() == {}
    assert component.summary() == "DummyComponent"


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def test_dataset_protocol() -> None:
    dataset = DummyDataset()

    assert isinstance(dataset, BaseDataset)

    assert len(dataset) == 3
    assert dataset[0] == "sample_1"
    assert dataset.get_sample(1) == "sample_2"

    metadata = dataset.metadata()

    assert metadata["name"] == "dummy_dataset"
    assert metadata["size"] == 3


# ---------------------------------------------------------------------------
# Encoder protocols
# ---------------------------------------------------------------------------


def test_encoder_protocol() -> None:
    encoder = DummyEncoder(embedding_dim=32)

    assert isinstance(encoder, BaseEncoder)
    assert encoder.embedding_dim == 32

    inputs = torch.randn(4, 10)
    output = encoder.forward(inputs)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (4, 32)


def test_protein_encoder_protocol() -> None:
    encoder = DummyProteinEncoder(128)

    assert isinstance(encoder, ProteinEncoder)
    assert encoder.embedding_dim == 128
    assert encoder.name == "DummyProteinEncoder"


def test_drug_encoder_protocol() -> None:
    encoder = DummyDrugEncoder(256)

    assert isinstance(encoder, DrugEncoder)
    assert encoder.embedding_dim == 256
    assert encoder.name == "DummyDrugEncoder"


def test_mutation_encoder_protocol() -> None:
    encoder = DummyMutationEncoder(64)

    assert isinstance(encoder, MutationEncoder)
    assert encoder.embedding_dim == 64
    assert encoder.name == "DummyMutationEncoder"


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def test_fusion_protocol() -> None:
    fusion = DummyFusion(output_dim=64)

    assert isinstance(fusion, FusionModule)
    assert fusion.output_dim == 64
    assert fusion.name == "DummyFusion"

    protein = torch.randn(4, 32)
    drug = torch.randn(4, 32)

    output = fusion.forward(protein, drug)

    assert output.shape == (4, 64)


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def test_graph_builder_protocol() -> None:
    builder = DummyGraphBuilder()

    assert isinstance(builder, GraphBuilder)

    graph = builder.build(["A", "B", "C"])

    assert builder.validate(graph)
    assert graph["nodes"] == ["A", "B", "C"]
    assert graph["edges"] == []


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_model_protocol() -> None:
    model = DummyModel()

    assert isinstance(model, BaseModel)
    assert model.name == "DummyModel"

    inputs = torch.randn(4, 16)

    output = model.forward(inputs)
    prediction = model.predict(inputs)

    assert torch.equal(output, inputs)
    assert torch.equal(prediction, inputs)

    assert model.get_config()["type"] == "dummy"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def test_trainer_protocol() -> None:
    trainer = DummyTrainer()

    assert isinstance(trainer, BaseTrainer)
    assert trainer.name == "DummyTrainer"

    result = trainer.fit(
        DummyModel(),
        DummyDataset(),
    )

    assert result["status"] == "trained"

    metrics = trainer.evaluate(
        DummyModel(),
        DummyDataset(),
    )

    assert metrics["loss"] == 0.0


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------


def test_predictor_protocol() -> None:
    predictor = DummyPredictor()
    model = DummyModel()

    assert isinstance(predictor, BasePredictor)
    assert predictor.name == "DummyPredictor"

    inputs = torch.randn(4, 16)

    prediction = predictor.predict(
        model,
        inputs,
    )

    assert torch.equal(prediction, inputs)


# ---------------------------------------------------------------------------
# Explainer
# ---------------------------------------------------------------------------


def test_explainer_protocol() -> None:
    explainer = DummyExplainer()
    model = DummyModel()

    assert isinstance(explainer, BaseExplainer)
    assert explainer.name == "DummyExplainer"

    sample = torch.randn(2, 8)

    explanation = explainer.explain(
        model,
        sample,
    )

    assert "prediction" in explanation

    summary = explainer.summarize(explanation)

    assert summary["type"] == "dummy"
    assert summary["available"] is True


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_component_registry() -> None:
    registry = ComponentRegistry()

    assert len(registry) == 0
    assert registry.names() == ()

    registry.register(
        "dummy_model",
        DummyModel,
    )

    assert len(registry) == 1
    assert registry.contains("dummy_model")
    assert "dummy_model" in registry

    component = registry.get("dummy_model")

    assert component is DummyModel

    registry.unregister("dummy_model")

    assert len(registry) == 0
    assert not registry.contains("dummy_model")


def test_registry_duplicate_registration() -> None:
    registry = ComponentRegistry()

    registry.register(
        "dummy_model",
        DummyModel,
    )

    try:
        registry.register(
            "dummy_model",
            DummyModel,
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Duplicate registration must raise ValueError."
        )


def test_registry_unknown_component() -> None:
    registry = ComponentRegistry()

    try:
        registry.get("unknown")
    except KeyError:
        pass
    else:
        raise AssertionError(
            "Unknown component must raise KeyError."
        )