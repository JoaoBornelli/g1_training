"""Testes do aquecimento do crítico (T30; spec t30-aquecimento-do-critico.md, §4).

Quando a retomada recria o crítico, o ator fica parado por `AQUECE_ITS` iterações: só o crítico aprende. Escritos antes
do código de T30: falham no código de 62818a6.

O PPO é o real (`PPOPorTarefa` sobre `MLPModel` e `RolloutStorage` do rsl_rl), com 4 envs e 24 passos. Sem `mjlab` e sem
o ambiente de simulação: o ciclo é `act` → `process_env_step` → `compute_returns` → `update`, como no `learn`.
"""
import contextlib
import io
import os
import tempfile
import types
import unittest
import unittest.mock

import torch
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from g1_v3.algoritmo import PPOPorTarefa
from g1_v3.runner import AQUECE_ITS, RunnerV3

N_ENVS, PASSOS, D_ATOR, D_CRITICO = 4, 24, 6, 8


def obs_do_passo(seed):
    """Observação com o one-hot da tarefa nas 6 últimas colunas do crítico (a asserção de `compute_returns` as exige)."""
    g = torch.Generator().manual_seed(seed)
    critico = torch.randn(N_ENVS, D_CRITICO, generator=g)
    critico[:, -6:] = 0.0
    tarefa = torch.randint(0, 6, (N_ENVS,), generator=g)
    critico[torch.arange(N_ENVS), D_CRITICO - 6 + tarefa] = 1.0
    return TensorDict({"actor": torch.randn(N_ENVS, D_ATOR, generator=g), "critic": critico}, batch_size=[N_ENVS])


def alg_real():
    torch.manual_seed(0)
    obs = obs_do_passo(0)
    grupos = {"actor": ["actor"], "critic": ["critic"]}
    ator = MLPModel(obs, grupos, "actor", 3, hidden_dims=(16,), obs_normalization=True,
                    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"})
    critico = MLPModel(obs, grupos, "critic", 1, hidden_dims=(16,), obs_normalization=True)
    storage = RolloutStorage("rl", N_ENVS, PASSOS, obs, [3])
    alg = PPOPorTarefa(ator, critico, storage, num_learning_epochs=1, num_mini_batches=4, device="cpu")
    alg.train_mode()  # o `learn` do runner chama isto no início
    return alg


def ciclo(alg, seed):
    for i in range(PASSOS):
        alg.act(obs_do_passo(seed * 1000 + i))
        alg.process_env_step(obs_do_passo(seed * 1000 + i + 1), torch.randn(N_ENVS), torch.zeros(N_ENVS), {})
    alg.compute_returns(obs_do_passo(seed * 1000 + PASSOS))
    alg.update()


def estado(modulo):
    return {k: v.clone() for k, v in modulo.state_dict().items()}


def pesos(modulo):
    return {k: v.detach().clone() for k, v in modulo.named_parameters()}


class TestAquecimentoNoCiclo(unittest.TestCase):
    def test_ciclo_no_aquecimento_so_mexe_no_critico(self):
        alg = alg_real()
        alg.aquece_its = 1
        ator0, critico0, lr0 = estado(alg.actor), estado(alg.critic), alg.learning_rate
        ciclo(alg, 1)
        ator1 = estado(alg.actor)
        for k in ator0:  # pesos, std da ação e estatística do normalizador do ator, bit a bit
            self.assertTrue(torch.equal(ator0[k], ator1[k]), k)
        critico1 = estado(alg.critic)
        self.assertTrue(any(not torch.equal(critico0[k], critico1[k]) for k in critico0))
        self.assertEqual(alg.learning_rate, lr0)
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], lr0)
        # 04/12, T31: a trava da taxa. O KL deste teste é 0 (o ator não muda), então a agenda não mexeria na taxa de qualquer jeito;
        # a trava é conferida no `desired_kl`, que fica em None enquanto o ator está congelado
        self.assertIsNone(alg.desired_kl)

    def test_aquecimento_acaba_em_uma_iteracao_e_o_ator_volta_a_mudar(self):
        alg = alg_real()
        kl0 = alg.desired_kl
        self.assertIsNotNone(kl0)
        alg.aquece_its = 1
        ciclo(alg, 1)
        self.assertEqual(alg.aquece_its, 0)
        pesos1 = pesos(alg.actor)
        ciclo(alg, 2)
        pesos2 = pesos(alg.actor)
        self.assertTrue(any(not torch.equal(pesos1[k], pesos2[k]) for k in pesos1))
        self.assertEqual(alg.desired_kl, kl0)  # 04/12, T31: o fim do aquecimento devolve o `desired_kl`


class TestLoadLigaOAquecimento(unittest.TestCase):
    def _runner(self, alg, critico_atual=None):
        obj = object.__new__(RunnerV3)
        obj.alg = alg
        obj.alg._raw_critic = types.SimpleNamespace(state_dict=lambda: critico_atual)
        obj.env = types.SimpleNamespace(unwrapped=types.SimpleNamespace(v3_cur=unittest.mock.Mock()))
        return obj

    def _carrega(self, obj, critico_do_checkpoint, otimizador=None):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = os.path.join(pasta, "model.pt")
            torch.save({"critic_state_dict": critico_do_checkpoint, "optimizer_state_dict": otimizador}, caminho)
            with unittest.mock.patch.object(MjlabOnPolicyRunner, "load", return_value={"v3_curriculo": {"it": 5}}), \
                    contextlib.redirect_stdout(io.StringIO()) as saida:
                obj.load(caminho)
        return saida.getvalue()

    def _alg_com_adam_salvo(self):
        """Um alg com o Adam do checkpoint (taxa 5e-5, estado no ator e no crítico) e um alg novo (taxa 1e-3, sem estado)."""
        origem = alg_real()
        ciclo(origem, 1)
        for g in origem.optimizer.param_groups:  # a agenda adaptativa mexeu na taxa no `update`: fixa a do checkpoint
            g["lr"] = 5e-5
        return origem.optimizer.state_dict(), alg_real()

    def test_critico_de_outra_forma_liga_o_aquecimento(self):
        salvo, alg = self._alg_com_adam_salvo()
        obj = self._runner(alg, {"w": torch.zeros(3, 2)})
        mensagem = self._carrega(obj, {"w": torch.zeros(4, 2)}, salvo)
        self.assertEqual(obj.alg.aquece_its, AQUECE_ITS)
        self.assertIn(f"congelado por {AQUECE_ITS} its", mensagem)

    def test_critico_de_outra_forma_traz_o_adam_do_ator_e_a_taxa(self):
        salvo, alg = self._alg_com_adam_salvo()
        obj = self._runner(alg, {"w": torch.zeros(3, 2)})
        self._carrega(obj, {"w": torch.zeros(4, 2)}, salvo)
        ator = list(alg.actor.parameters())
        critico = list(alg.critic.parameters())
        self.assertEqual(len(ator) + len(critico), len(salvo["state"]))
        for i, p in enumerate(ator):  # índice do estado salvo = posição no `chain(ator, crítico)`
            for k, v in salvo["state"][i].items():
                self.assertTrue(torch.equal(alg.optimizer.state[p][k], v), (i, k))
        for p in critico:
            self.assertNotIn(p, alg.optimizer.state)
        self.assertEqual(alg.lr_retomada, 5e-5)
        self.assertEqual(alg.learning_rate, 1e-3)  # durante o aquecimento a taxa é a do cfg

    def test_forma_do_adam_diferente_falha(self):
        salvo, alg = self._alg_com_adam_salvo()
        salvo["state"][0]["exp_avg"] = torch.zeros(1)
        obj = self._runner(alg, {"w": torch.zeros(3, 2)})
        with self.assertRaisesRegex(ValueError, "exp_avg"):
            self._carrega(obj, {"w": torch.zeros(4, 2)}, salvo)

    def test_critico_da_mesma_forma_nao_aquece(self):
        alg = alg_real()
        obj = self._runner(alg, {"w": torch.zeros(3, 2)})
        self._carrega(obj, {"w": torch.ones(3, 2)})
        self.assertEqual(obj.alg.aquece_its, 0)
        self.assertIsNone(alg.lr_retomada)
        self.assertEqual(len(alg.optimizer.state), 0)  # com a mesma forma o `load` do rsl_rl (mockado aqui) cuida do otimizador


class TestTaxaDaRetomada(unittest.TestCase):
    def test_fim_do_aquecimento_poe_a_taxa_do_checkpoint(self):
        alg = alg_real()
        alg.lr_retomada = 5e-5
        alg.aquece_its = 1
        ciclo(alg, 1)
        self.assertEqual(alg.learning_rate, 1e-3)
        self.assertEqual(alg.optimizer.param_groups[0]["lr"], 1e-3)
        for i in range(PASSOS):  # a 2ª iteração, sem o `update`: o fim do aquecimento acontece no `compute_returns`
            alg.act(obs_do_passo(2000 + i))
            alg.process_env_step(obs_do_passo(2001 + i), torch.randn(N_ENVS), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs_do_passo(2000 + PASSOS))
        self.assertEqual(alg.learning_rate, 5e-5)
        for g in alg.optimizer.param_groups:
            self.assertEqual(g["lr"], 5e-5)

    def test_sem_lr_retomada_a_taxa_nao_muda_no_fim_do_aquecimento(self):
        alg = alg_real()
        alg.aquece_its = 1
        ciclo(alg, 1)
        for i in range(PASSOS):
            alg.act(obs_do_passo(2000 + i))
            alg.process_env_step(obs_do_passo(2001 + i), torch.randn(N_ENVS), torch.zeros(N_ENVS), {})
        alg.compute_returns(obs_do_passo(2000 + PASSOS))
        self.assertFalse(alg.congelado)
        self.assertEqual(alg.learning_rate, 1e-3)


if __name__ == "__main__":
    unittest.main()
