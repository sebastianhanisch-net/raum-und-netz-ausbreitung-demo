"""Gemeinsame Fixtures: Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture
def pfad_graph():
    """Pfad 0-1-2-3-4 und Dreieck 5-6-7, Knoten 8 allein: Clustergrößen 5, 3, 1. Handrechnung."""
    a = np.array([0, 1, 2, 3, 5, 6, 7], dtype=np.int64)
    b = np.array([1, 2, 3, 4, 6, 7, 5], dtype=np.int64)
    return a, b, 9


@pytest.fixture
def torus3():
    """3 x 3-Torus, 4er-Nachbarschaft: 18 Kanten, Grad 4."""
    import rna_gitter as G

    return G.torus_kanten(3, 4)
