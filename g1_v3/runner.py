"""O runner do PPO, com UMA adição: o estado do currículo da v3 vai para o checkpoint.

⚠ ZERO IMPORT DE CÓDIGO DO PROJETO. Só `mjlab`, que é framework.

POR QUE ISTO EXISTE. As sessões do Colab e do RunPod morrem, e um bloco de iterações atravessa
vários reinícios. O `mjlab` persiste só o `common_step_counter` (`mjlab/rl/runner.py:73`). Sem
isto, o `Curriculo` (níveis, degraus, a tabela das células e os balanceadores B/C) volta ao
começo a cada retomada, e o currículo fica não-monotônico. Origem: `g1_limpo/runner.py`.

⚠ O caminho é o SUPORTADO, e não um monkeypatch: `register_mjlab_task` aceita `runner_cls`
(`mjlab/tasks/registry.py:27`), e o `tarefa.py` (D10) o passa.

⚠ O QUE VAI: `env.v3_cur.estado()` (§6.7), em tipos do Python. O QUE NÃO VAI: o estado de
episódio (cadeia, alvos, buffers de comando). Um resume começa com todos os envs em reset, e
salvá-los criaria a chance de restaurar um alvo de uma pose que não existe mais.
"""
from __future__ import annotations

import math

import torch
from mjlab.rl import MjlabOnPolicyRunner

__all__ = ["RunnerV3"]

# Termos da observação com escala FIXA (média 0 e o desvio abaixo; `algoritmo.fixa_normalizador`). Nomes de
# `observacoes.grupos`. Os one-hot e os canais do currículo valem 1: são constantes por milhares de iterações. O `mapa`
# já vem em [0, 1] e, normalizado, seria ruído no terreno plano. Os termos da caixa valem 0,1: enquanto só há ANDAR eles
# valem zero, e com a estatística empírica entrariam com ganho de 16,7 na abertura da fatia B. Os desvios vêm da medida
# no model_11200. O `privilegiados` (13/11, M7) tem ordem de grandeza 1 (flag, h, lacuna, z da etapa; 20/11, T13, era log1p(σ)): escala fixa 1.
# O `fase` (16/11, T4; seno e cosseno, ordem 0,7) não está aqui: passa pelo normalizador empírico.
_FIXOS = {"tarefa": 1.0, "mapa": 1.0, "alvo_macro": 1.0, "niveis": 1.0, "degrau": 1.0, "massa": 1.0,
          "tarefa_critico": 1.0, "privilegiados": 1.0, "caixa": 0.1, "caixa_verdade": 0.1, "alvo_verdade": 0.1,
          "referencia": 0.1, "forca_caixa": 0.3}

# Iterações só do crítico quando a retomada recria o crítico: na t28 o crítico aleatório estragou o ator em ~200 its.
AQUECE_ITS = 150


class RunnerV3(MjlabOnPolicyRunner):
    """O runner do mjlab, mais o estado do `Curriculo` no checkpoint (chave `v3_curriculo`), o std por junta e as
    fatias da observação que ficam fora do normalizador (`_fixa_obs`)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._embrulha_log()
        self._fixa_obs()

    def _fixa_obs(self) -> None:
        """Entrega ao algoritmo as fatias dos termos `_FIXOS` do ator e do crítico, pelos NOMES dos termos, cada uma
        com o seu desvio. No crítico, guarda também a fatia do `alvo_macro`, que a vantagem usa como grupo.

        ⚠ O layout é posicional: a fatia sai de `active_terms` e `group_obs_term_dim`, nunca de um índice escrito à mão.
        A trava é o tamanho: com normalizador, a soma dos termos tem de ser a entrada da rede.
        """
        om = self.env.unwrapped.observation_manager
        fatias = {}
        for grupo in ("actor", "critic"):
            i, fatias[grupo] = 0, []
            for nome, dim in zip(om.active_terms[grupo], om.group_obs_term_dim[grupo]):
                n = math.prod(dim)
                if nome in _FIXOS:
                    fatias[grupo].append((slice(i, i + n), _FIXOS[nome]))
                if grupo == "critic" and nome == "alvo_macro":
                    self.alg.fatia_alvo = slice(i, i + n)
                i += n
            nz = getattr(self.alg, grupo).obs_normalizer
            assert not hasattr(nz, "_mean") or nz._mean.shape[-1] == i, (grupo, nz._mean.shape, i)
        self.alg.fatias_fixas = fatias

    def _embrulha_log(self) -> None:
        """Embrulha `logger.log` e grava `Policy/std/<junta>` = média em 0 do `action_std` (S §14, H6).

        ⚠ O rsl_rl grava só `Policy/mean_std` (logger.py:211): a média das 29 juntas esconde qual junta explora.
        Os nomes são os da ação (`target_names`, a ordem do vetor de ação). O rsl_rl chama `log` só por nome.
        Também imprime o fim do aquecimento do crítico (T30), na última iteração em que o ator ficou parado.
        """
        original = self.logger.log

        def log(**kw):
            original(**kw)
            if self.alg.congelado and self.alg.aquece_its == 0:
                print(f"[g1_v3] fim do aquecimento do crítico na it {kw['it']}: o ator aprende a partir da próxima.")
            if self.logger.writer is None:
                return
            std = kw["action_std"]
            std = std.mean(dim=0) if std.dim() == 2 else std
            nomes = self.env.unwrapped.action_manager.get_term("joint_pos").target_names
            for nome, v in zip(nomes, std.tolist()):
                self.logger.writer.add_scalar(f"Policy/std/{nome}", v, kw["it"])

        self.logger.log = log

    def save(self, path: str, infos=None) -> None:
        infos = {**(infos or {}), "v3_curriculo": self.env.unwrapped.v3_cur.estado()}
        super().save(path, infos)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None) -> dict:
        # 23/11, T14: o `alvo_macro` do crítico mudou de forma (13 → 11 canais) e o `load_state_dict` estrito falha. Com a forma
        # do crítico do checkpoint diferente da atual, carrega só o ator e a iteração (o `load_cfg` do rsl_rl 5.4.0,
        # `ppo.py:372`): o crítico nasce novo, e o estado do Adam do ator vem do checkpoint (T32). O ator não muda de forma.
        salvo = torch.load(path, map_location="cpu", weights_only=False)
        critico = salvo.get("critic_state_dict", {})
        atual = self.alg._raw_critic.state_dict()
        recria = load_cfg is None and any(k not in atual or atual[k].shape != v.shape for k, v in critico.items())
        if recria:
            load_cfg = {"actor": True, "critic": False, "optimizer": False, "iteration": True}
            self.alg.aquece_its = AQUECE_ITS
            print("[g1_v3] a forma do crítico do checkpoint difere da atual: carrega o ator e a iteração; "
                  "o otimizador do ator e a taxa vêm do checkpoint (a taxa vale depois do aquecimento); "
                  f"o crítico nasce novo, e o ator fica congelado por {AQUECE_ITS} its.")
        carregado = super().load(path, load_cfg, strict, map_location)
        if recria:
            # T32: o otimizador do rsl_rl é `optimizer(chain(actor, critic))` (ppo.py:92-94): os primeiros índices do estado
            # salvo são do ator. O estado vai para os `Parameter` do otimizador atual; o crítico fica sem estado.
            guardado = salvo["optimizer_state_dict"]
            for i, p in enumerate(self.alg._raw_actor.parameters()):
                est = {k: v.clone() for k, v in guardado["state"].get(i, {}).items()}
                for k in ("exp_avg", "exp_avg_sq"):
                    if k in est and est[k].shape != p.shape:
                        raise ValueError(f"estado do Adam do parâmetro {i} do ator: {k} tem forma {tuple(est[k].shape)}, "
                                         f"o parâmetro tem {tuple(p.shape)}")
                self.alg.optimizer.state[p] = {k: v if k == "step" else v.to(p.device) for k, v in est.items()}
            self.alg.lr_retomada = guardado["param_groups"][0]["lr"]
        estado = (carregado or {}).get("v3_curriculo")
        if not estado:
            # ⚠ Não falha: um checkpoint anterior à v3 não tem a chave, e o currículo novo
            # começa do zero (o aviso é para o dono não estranhar a rampa no início).
            print("[g1_v3] checkpoint SEM estado de currículo: o currículo recomeça do zero. "
                  "Esperado só ao retomar de um checkpoint anterior à v3.")
            return carregado
        self.env.unwrapped.v3_cur.carrega(estado)
        print(f"[g1_v3] currículo restaurado: it={estado['it']}")
        return carregado
