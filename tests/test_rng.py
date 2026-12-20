"""Zufallsquelle: Known-Answer-Test von SplitMix64, Vektorfassung gleich der skalaren Folge, Kopie gleich der Vorlage, kein numpy-Zufall im Kern."""

import re
from pathlib import Path

import numpy as np
import pytest

import rna_rng
import rna_strom as S

ROOT = Path(__file__).resolve().parent.parent
VORLAGE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def test_bekannte_ausgabe_seed_null():
    """SplitMix64 mit Seed 0: die ersten drei Ausgaben (Known-Answer-Test der Referenzimplementierung)."""
    g = rna_rng.SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


@pytest.mark.parametrize("seed", [0, 1, 12345, 2 ** 63 + 5])
def test_vektorfolge_gleich_der_skalaren_folge(seed):
    g = rna_rng.SplitMix64(seed)
    folge = np.array([g.random() for _ in range(200)])
    assert np.array_equal(folge, S.uniform(seed, np.arange(1, 201)))


def test_zufallszahlen_liegen_in_null_bis_eins_und_sind_gleichverteilt():
    u = S.uniform(99, np.arange(1, 200001))
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 4 * (1 / 12 / 200000) ** 0.5
    assert abs((u < 0.3).mean() - 0.3) < 4 * (0.3 * 0.7 / 200000) ** 0.5


def test_ableiten_ist_deterministisch_und_trennt_stroeme():
    assert S.ableiten(7, 1, 2) == S.ableiten(7, 1, 2)
    werte = {S.ableiten(7, 1, i) for i in range(1000)} | {S.ableiten(8, 1, 0)}
    assert len(werte) == 1001


def test_kopie_gleich_der_vorlage():
    if not VORLAGE.exists():
        pytest.skip("Vorlage tools/templates/rng_splitmix64_exact.py nicht gefunden (Demo einzeln ausgecheckt)")
    assert (ROOT / "rna_rng.py").read_bytes() == VORLAGE.read_bytes()


def test_kein_numpy_zufall_im_kern():
    for pfad in ROOT.glob("rna_*.py"):
        if pfad.name == "rna_presets.py":      # der Würfel-Knopf der Seitenleiste (Python-random) ist kein Kern
            continue
        text = pfad.read_text(encoding="utf-8")
        assert not re.search(r"default_rng|np\.random|import random\b", text), pfad.name
