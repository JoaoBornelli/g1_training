"""Testes de g1_v3/observacoes.py (D2 do plano, §6.3, §6.4, §6.5; S §19.1; PD-25, PD-28). Escritos antes do código.

Casos: one-hot da tarefa; ordem dos termos do ator e do crítico (§6.5); atraso por termo (capacidade 3 no cfg,
PD-28); núcleo do mapa (`passo_de_percepcao`, chão plano); guarda de `atualiza_percepcao` (um cálculo por passo,
com `_calcula_percepcao` e `_calcula_caixa` trocados por contadores); `referencia_do_alvo` com alvo −1 (zero) e a referência carregada
por `knobs.caminho`.
"""
import dataclasses
import math
import types
import unittest
from unittest import mock

import torch

from g1_v3 import observacoes
from g1_v3.alvos import Referencias
from g1_v3.percepcao_lidar import FiltroDeElevacao
from g1_v3.knobs import ALVOS, ATIVO, TAREFAS, caminho

ATOR = ["giro_base", "gravidade", "comando", "fase", "juntas", "vel_juntas", "acao", "tarefa", "caixa", "mapa"]  # §6.5
CRITICO = ATOR + ["vel_lin_base", "caixa_verdade", "alvo_verdade", "alvo_macro", "referencia",
                  "niveis", "degrau", "massa", "forca_caixa", "privilegiados",  # M7 (13/11)
                  "tarefa_critico"]  # §6.5, o último é o grupo de D9
COM_ATRASO = ["giro_base", "gravidade", "juntas", "vel_juntas", "mapa"]  # §6.5: atraso 0–1 em cinco termos
K_PERC = ATIVO.percepcao
CPU = "cpu"


def chao_plano(R=None):
    # sensor a 0,8 m do chão, raios para baixo entre 8° e 60°: todos acertam o chão (dist ≤ 5,75 m < 6 m)
    R = K_PERC.raios_por_passo if R is None else R
    az = torch.linspace(0, 2 * math.pi, R)
    el = torch.linspace(math.radians(-60), math.radians(-8), R)
    dirs = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
    dist = (0.8 / -torch.sin(el)).unsqueeze(0)  # (1,R)
    return dirs, dist


class ObservacoesTest(unittest.TestCase):

    def test_um_de_seis_one_hot_da_tarefa(self):
        # TAREFAS (knobs): 0 ANDAR, 3 BOTAR; 6 canais (§6.5 `tarefa`)
        env = types.SimpleNamespace(v3_tarefa=torch.tensor([0, 3], dtype=torch.long))
        out = observacoes.um_de_seis(env)
        self.assertEqual(out.shape, (2, 6))
        self.assertEqual(out.tolist(), [[1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]])

    def _env_macro(self, idx, pega=False, bota=False, perdeu=False):
        n = len(idx)
        flag = lambda v: torch.full((n,), v, dtype=torch.bool)
        return types.SimpleNamespace(v3_alvo_idx=torch.tensor(idx, dtype=torch.long), v3_pega_fechada=flag(pega),
                                     v3_bota_fechada=flag(bota), v3_perdeu=flag(perdeu))

    def test_alvo_macro_tem_10_posicoes_e_cada_caso_da_prioridade(self):
        # 03/12, T28: 6 etapas (o B2 saiu) + pega fechada + bota fechada + perda + nenhum = 10 canais (eram 11)
        p3, b3 = ALVOS.index("P3"), ALVOS.index("B3")
        self.assertEqual(observacoes.N_ALVO_MACRO, 10)
        casos = [  # (env, posição acesa)
            (self._env_macro([0, p3, b3]), [0, p3, b3]),  # o índice, sem fecho nem perda
            (self._env_macro([-1]), [9]),  # nenhum
            (self._env_macro([p3], pega=True), [6]),  # pega fechada, com o índice no P3
            (self._env_macro([ALVOS.index("P2")], pega=True), [ALVOS.index("P2")]),  # pega fechada fora do P3: o índice
            (self._env_macro([-1], bota=True), [7]),  # bota fechada (o índice cai no fecho: −1)
            (self._env_macro([p3], pega=True, bota=True), [7]),  # bota fechada vence pega fechada
            (self._env_macro([-1, p3], bota=True, perdeu=True), [8, 8]),  # a perda vence tudo
        ]
        for env, acesas in casos:
            out = observacoes.alvo_macro(env)
            self.assertEqual(out.shape, (len(acesas), 10))
            self.assertEqual(out.sum(-1).tolist(), [1.0] * len(acesas))
            self.assertEqual(out.argmax(-1).tolist(), acesas)

    def test_privilegiados_tem_4_colunas_na_ordem_do_termo(self):
        # 20/11, T13: o canal 3 é o z da etapa corrente (era o log1p do σ); fora de etapa (índice −1) vale 0
        z = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        env = types.SimpleNamespace(
            v3_fase_marcha=torch.tensor([0.0, 0.25]), v3_marcha_on=torch.tensor([False, True]),
            v3_h=torch.tensor([1.0, 0.4]), v3_phi_melhor=torch.tensor([0.5, 0.2]), v3_phi=torch.tensor([-1.0, 0.7]),
            v3_sigma=torch.tensor([0.3, 8.0]), v3_alvo_idx=torch.tensor([3, -1]), v3_cur=types.SimpleNamespace(z=z))
        out = observacoes.privilegiados(env)
        self.assertEqual(out.shape, (2, 4))
        esperado = torch.tensor([[0.0, 1.0, 0.5, 0.6],  # Φ −1 (sem alvo) conta como 0: lacuna 0,5; etapa P3: z = 0,6
                                 [1.0, 0.4, 0.0, 0.0]])  # Φ acima do melhor: lacuna 0; sem etapa: z = 0
        self.assertTrue(torch.allclose(out, esperado, atol=1e-6), f"{out}")
        # o σ não entra mais no crítico: mudar o σ não muda o canal 3
        env.v3_sigma = torch.tensor([5.0, 0.01])
        self.assertTrue(torch.allclose(observacoes.privilegiados(env)[:, 3], esperado[:, 3], atol=1e-6))

    def test_privilegiados_com_fase_da_o_seno_e_o_cosseno_de_2_pi_fase(self):
        # T4: fase 0, 0,25 e 0,5 → (0, 1), (1, 0), (0, −1); o `fase=True` lê só o `v3_fase_marcha`
        env = types.SimpleNamespace(v3_fase_marcha=torch.tensor([0.0, 0.25, 0.5]))
        out = observacoes.privilegiados(env, fase=True)
        self.assertEqual(out.shape, (3, 2))
        esperado = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]])
        self.assertTrue(torch.allclose(out, esperado, atol=1e-6), f"{out}")

    def test_ordem_dos_termos_do_ator_e_do_critico(self):
        grupos = observacoes.grupos(ATIVO)
        self.assertEqual(list(grupos["actor"].terms), ATOR)
        self.assertEqual(list(grupos["critic"].terms), CRITICO)

    def test_sem_percepcao_o_mapa_sai_dos_dois_grupos_e_a_ordem_fica(self):
        # §6.5: com `Percepcao.ligada` False, `mapa` não entra no ator nem no crítico; o resto mantém a ordem
        k = dataclasses.replace(ATIVO, percepcao=dataclasses.replace(ATIVO.percepcao, ligada=False))
        grupos = observacoes.grupos(k)
        self.assertEqual(list(grupos["actor"].terms), [t for t in ATOR if t != "mapa"])
        self.assertEqual(list(grupos["critic"].terms), [t for t in CRITICO if t != "mapa"])

    def test_cinco_termos_com_atraso_tem_capacidade_3_no_cfg(self):
        # PD-28: capacidade 3 desde o build; o evento `atraso` (D7) baixa o teto para 1 no startup
        termos = observacoes.grupos(ATIVO)["actor"].terms
        for nome in COM_ATRASO:
            self.assertEqual(termos[nome].delay_max_lag, 3, nome)

    def test_mapa_de_chao_plano_tem_alturas_zero_onde_ha_confianca(self):
        # núcleo `passo_de_percepcao` (§6.3): (E,882) = 441 alturas, depois 441 confianças
        filtro = FiltroDeElevacao(1, CPU, K_PERC)
        dirs, dist = chao_plano()
        E = 1
        z = torch.zeros(E)
        out = observacoes.passo_de_percepcao(
            filtro, dist, dirs,
            sensor_pos_w=torch.tensor([[0.0, 0.0, 0.8]]),
            sensor_rot_w=torch.eye(3).expand(E, 3, 3),
            base_pos_w=torch.zeros(E, 3), rumo=z, z_pe_min_w=z,
            incl_imu=torch.eye(3).expand(E, 3, 3),
            capsulas_w=torch.tensor([[[[-50.0, 50.0, 0.0], [-50.0, 50.0, 1.0]]]]),  # uma cápsula longe
            raios=torch.tensor([0.05]),
            dxy_b=torch.zeros(E, 2), dpsi=z, z_ref=z, dt=0.02,
            k=K_PERC, gerador=None)
        self.assertEqual(out.shape, (E, 882))
        h, conf = out[:, :441], out[:, 441:]
        vistas = conf > 0
        self.assertTrue(bool(vistas.any()))  # o chão foi visto em alguma célula
        self.assertLess(float(h[vistas].abs().max()), 0.01)

    def test_guarda_calcula_a_percepcao_uma_vez_por_passo(self):
        # `atualiza_percepcao` só chama `_calcula_percepcao` e `_calcula_caixa` uma vez por common_step_counter
        env = types.SimpleNamespace(common_step_counter=5, v3_percepcao_passo=-1,
                                    v3_mapa_obs=None, v3_caixa_obs=None,
                                    scene=types.SimpleNamespace(sensors={"lidar": None}))  # com o lidar na cena
        with mock.patch.object(observacoes, "_calcula_percepcao",
                               return_value=torch.zeros(1, 882)) as calc, \
             mock.patch.object(observacoes, "_calcula_caixa",
                               return_value=torch.zeros(1, 11)) as caixa:
            observacoes.atualiza_percepcao(env)
            observacoes.atualiza_percepcao(env)  # mesmo passo
            self.assertEqual(calc.call_count, 1)
            self.assertEqual(caixa.call_count, 1)
            env.common_step_counter = 6
            observacoes.atualiza_percepcao(env)  # passo seguinte
            self.assertEqual(calc.call_count, 2)
            self.assertEqual(caixa.call_count, 2)

    def test_cena_sem_lidar_nao_calcula_percepcao_mesmo_com_ativo_ligado(self):
        # a cena sai do `k` do make_env_cfg; com o lidar fora da cena, a guarda não lê o sensor, mesmo com ATIVO ligado
        self.assertTrue(ATIVO.percepcao.ligada)  # pré-condição: o ATIVO do módulo diz "ligada"
        env = types.SimpleNamespace(common_step_counter=5, v3_percepcao_passo=-1, v3_mapa_obs=None, v3_caixa_obs=None,
                                    scene=types.SimpleNamespace(sensors={}))  # sem "lidar"
        with mock.patch.object(observacoes, "_calcula_percepcao", return_value=torch.zeros(1, 882)) as calc, \
             mock.patch.object(observacoes, "_calcula_caixa", return_value=torch.zeros(1, 11)):
            observacoes.atualiza_percepcao(env)  # antes do conserto: _calcula_percepcao roda e lê sensors["lidar"]
        self.assertEqual(calc.call_count, 0)
        self.assertIsNone(env.v3_mapa_obs)

    def test_referencia_com_alvo_menos_um_e_zero(self):
        # §6.6: zero (não NaN) quando o alvo é −1; `v3_ref` é o Referencias carregado do npz (§6.4)
        ref = Referencias(str(caminho(ATIVO.contrato.referencias)), CPU)
        indice = torch.tensor([-1, -1], dtype=torch.long)
        out = observacoes.referencia_do_alvo(indice, torch.tensor([0.3, 0.3]),
                                             torch.tensor([0.10, 0.10]), ref, ATIVO.alvos, torch.zeros(2))
        self.assertEqual(out.shape, (2, 8))
        self.assertFalse(bool(torch.isnan(out).any()))
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_referencia_no_b1_usa_o_topo_de_destino(self):
        # F9 S4: a referência do crítico é a do Φ (`recompensas.ref_do_alvo`); no B1 a pelve sai do topo de destino
        ref = Referencias(str(caminho(ATIVO.contrato.referencias)), CPU)
        # 03/12, T28: a referência mede o apoio da caixa (o `s` que afasta as palmas no B1): sem apoio, s = 0
        env = types.SimpleNamespace(v3_alvo_idx=torch.tensor([ALVOS.index("B1")]), v3_topo=torch.tensor([0.30]),
                                    v3_topo_destino=torch.tensor([0.55]), v3_meia=torch.tensor([0.10]), v3_ref=ref,
                                    v3_massa=torch.ones(1),
                                    scene={"apoio_caixa": types.SimpleNamespace(data=types.SimpleNamespace(force=torch.zeros(1, 1, 3)))},
                                    sim=types.SimpleNamespace(mj_model=types.SimpleNamespace(
                                        opt=types.SimpleNamespace(gravity=(0.0, 0.0, -9.81)))))
        s0 = torch.zeros(1)
        do_destino = observacoes.referencia_do_alvo(env.v3_alvo_idx, env.v3_topo_destino, env.v3_meia, ref, ATIVO.alvos, s0)
        do_topo = observacoes.referencia_do_alvo(env.v3_alvo_idx, env.v3_topo, env.v3_meia, ref, ATIVO.alvos, s0)
        self.assertFalse(torch.allclose(do_destino, do_topo))  # o teste discrimina os dois topos
        self.assertTrue(torch.allclose(observacoes.referencia(env), do_destino))

    def test_referencia_no_p3_e_no_b3_usa_a_pelve_com_caixa_e_a_de_pe(self):
        # 23/11, T14: o P3 (o P4 antigo) tem a pelve com caixa e tronco 0; o B3 (o B4 antigo), a pelve de pé e tronco 0
        ref = Referencias(str(caminho(ATIVO.contrato.referencias)), CPU)
        a = torch.tensor([0.10], dtype=torch.float64)
        for nome, pelve in (("P3", ref.pelve_com_caixa(a)), ("B3", torch.tensor([ref.pelve_de_pe], dtype=torch.float64))):
            with self.subTest(alvo=nome):
                out = observacoes.referencia_do_alvo(torch.tensor([ALVOS.index(nome)]), torch.tensor([0.3]), a, ref,
                                                     ATIVO.alvos, torch.zeros(1, dtype=torch.float64))
                self.assertAlmostEqual(float(out[0, 6]), float(pelve[0]), places=6)
                self.assertEqual(float(out[0, 7]), 0.0)

    def _calcula_caixa_com(self, tarefa, alvo_idx, aviso):
        # `_calcula_caixa` com a visibilidade, as cápsulas, o estimador e o alvo no frame trocados por falsos
        robo = mock.MagicMock()
        robo.find_sites.return_value = ([0], None)
        robo.data.site_pos_w = torch.zeros(1, 1, 3)
        robo.data.site_quat_w = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        robo.data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        caixa = types.SimpleNamespace(data=types.SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.5]]), root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]])))
        estimador = mock.MagicMock()
        estimador.saida_b.return_value = torch.zeros(1, 8)
        env = types.SimpleNamespace(scene={"robot": robo, "box": caixa}, common_step_counter=3, step_dt=0.02,
                                    v3_meia=torch.tensor([0.1]), v3_odo=None, v3_estimador=estimador,
                                    v3_tarefa=torch.tensor([tarefa]), v3_alvo_idx=torch.tensor([alvo_idx]),
                                    v3_alvo_w=torch.zeros(1, 3), v3_aviso=torch.tensor([aviso]),
                                    v3_cur=types.SimpleNamespace(degrau_global=lambda: 0))
        with mock.patch.object(observacoes, "_capsulas_w", return_value=(torch.zeros(1, 33, 2, 3), torch.zeros(33))), \
                mock.patch.object(observacoes, "visivel", return_value=torch.ones(1, dtype=torch.bool)), \
                mock.patch.object(observacoes, "alvo_no_frame_da_base", return_value=torch.ones(1, 3)):
            return observacoes._calcula_caixa(env)[:, 8:11]  # o alvo: os 3 últimos canais da caixa

    def test_botar_sem_aviso_mostra_o_alvo_mesmo_sem_indice(self):
        # F9 R5: no BOTAR o canal do alvo zera com o latch do aviso, e não com o índice −1 (fecho do B3)
        alvo = self._calcula_caixa_com(TAREFAS.index("BOTAR"), -1, False)
        self.assertEqual(alvo.tolist(), [[1.0, 1.0, 1.0]])

    def test_botar_com_aviso_zera_o_alvo(self):
        alvo = self._calcula_caixa_com(TAREFAS.index("BOTAR"), ALVOS.index("B3"), True)
        self.assertEqual(float(alvo.abs().max()), 0.0)

    def test_fora_do_botar_alvo_sem_indice_zera(self):
        # a regra de fora do BOTAR não muda: sem índice (−1), o alvo zera
        alvo = self._calcula_caixa_com(TAREFAS.index("PEGAR"), -1, False)
        self.assertEqual(float(alvo.abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
