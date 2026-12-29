"""Parâmetros comuns aos seis treinos e identificação do ambiente."""
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path

VERSAO_AVALIACAO = 'discos_moveis_v2'
PERFIS_TREINO = ('original',)


def ambiente():
    return dict(python=platform.python_version(), plataforma=platform.platform(),
                maquina=platform.machine(),
                bibliotecas={n: version(n) for n in ('numpy','pygame','matplotlib')})


def codigo():
    raiz = Path(__file__).resolve().parents[1]
    fontes = sorted(raiz.glob('*.py')) + sorted((raiz/'simulacao').glob('*.py'))
    return {f.relative_to(raiz).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in fontes}
