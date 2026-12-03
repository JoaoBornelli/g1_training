"""Testes de g1_v3/alvos.py (B0 do plano, §6.3; S §8, §8.2, I §4.2). Escritos antes do código.

Convenções que o teste assume (o plano não fixa todas; ver a resposta de B0):
- todo tensor tem forma (E,), com E = 1 aqui; quaternion em wxyz; `indice` é long (E,) com a posição
  em ALVOS; `tempos` é (6,) na ordem de ALVOS.
"""
import math
import unittest

import torch

from g1_v3 import alvos
from g1_v3.knobs import ALVOS, ATIVO, caminho

K_AL = ATIVO.alvos
K_DET = ATIVO.detector
DEV = "cpu"
T = torch.float64
IDX = {nome: i for i, nome in enumerate(ALVOS)}  # P0=0 … P3=3, B1=4, B3=5 (03/12, T28: o B2 saiu)


def t(*valores):
    return torch.tensor(list(valores), dtype=T)


def quat_eixo_z(graus):
    # rotação em torno de z, wxyz
    a = math.radians(graus) / 2
    return torch.tensor([[math.cos(a), 0.0, 0.0, math.sin(a)]], dtype=T)


def quat_eixo_x(graus):
    # rotação em torno de x, wxyz
    a = math.radians(graus) / 2
    return torch.tensor([[math.cos(a), math.sin(a), 0.0, 0.0]], dtype=T)


class TestReferencias(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)

    def _h(self, valor):
        return torch.tensor([valor], dtype=T)

    def test_nos_da_grade_batem_com_o_npz(self):
        # Nós (topo, meia) devolvem a grade do referencias.npz: grade_pelve/tronco/recuo, shape (6, 3).
        import numpy as np
        d = np.load(str(caminho(ATIVO.contrato.referencias)), allow_pickle=False)
        ref = self.ref
        for k, h in enumerate(d["topos"]):
            for j, a in enumerate(d["meias"]):
                ht = self._h(float(h))
                at = torch.tensor([float(a)], dtype=T)
                with self.subTest(topo=k, meia=j):
                    self.assertAlmostEqual(ref.pelve_z(ht, at).item(), d["grade_pelve"][k, j], places=6)
                    self.assertAlmostEqual(ref.tronco(ht, at).item(), d["grade_tronco"][k, j], places=6)
                    self.assertAlmostEqual(ref.recuo(ht, at).item(), d["grade_recuo"][k, j], places=6)

    def test_media_no_meio_de_dois_nos_de_altura(self):
        # Interpolação bilinear: no meio de dois nós de h, a pelve é a média dos dois nós.
        ref = self.ref
        a = ref.meias[0].reshape(1)
        for k in range(len(ref.topos) - 1):
            h0, h1 = ref.topos[k].item(), ref.topos[k + 1].item()
            meio = ref.pelve_z(self._h((h0 + h1) / 2), a)
            media = (ref.pelve_z(self._h(h0), a) + ref.pelve_z(self._h(h1), a)) / 2
            with self.subTest(k=k):
                self.assertAlmostEqual(meio.item(), media.item(), places=6)

    def test_media_no_meio_de_duas_meias_arestas(self):
        # No meio de duas meias arestas (0,07 e 0,10), a pelve é a média dos dois nós de a.
        ref = self.ref
        h = self._h(ref.topos[2].item())
        a0, a1 = ref.meias[0].item(), ref.meias[1].item()
        meio = ref.pelve_z(h, self._h((a0 + a1) / 2))
        media = (ref.pelve_z(h, self._h(a0)) + ref.pelve_z(h, self._h(a1))) / 2
        self.assertAlmostEqual(meio.item(), media.item(), places=6)

    def test_clamp_abaixo_de_zero_e_acima_de_055(self):
        # S §8.1: h fora da grade é preso nas bordas 0 e 0,55 m.
        ref = self.ref
        a = ref.meias[1].reshape(1)
        self.assertAlmostEqual(ref.pelve_z(self._h(-0.1), a).item(),
                               ref.pelve_z(self._h(0.0), a).item(), places=9)
        self.assertAlmostEqual(ref.pelve_z(self._h(0.7), a).item(),
                               ref.pelve_z(self._h(0.55), a).item(), places=9)

    def test_clamp_da_meia_aresta(self):
        # a abaixo de 0,07 ou acima de 0,13 é preso nas bordas da grade (§6.3 "com clamp na grade").
        ref = self.ref
        h = self._h(ref.topos[2].item())
        self.assertAlmostEqual(ref.pelve_z(h, self._h(0.0)).item(),
                               ref.pelve_z(h, self._h(ref.meias[0].item())).item(), places=9)
        self.assertAlmostEqual(ref.pelve_z(h, self._h(0.2)).item(),
                               ref.pelve_z(h, self._h(ref.meias[-1].item())).item(), places=9)


class TestFrameDaCaixa(unittest.TestCase):

    def test_caixa_girada_30_graus_dá_eixo_x_a_30(self):
        # PD-29: eixo x = coluna 0 da matriz; robô a 0°.
        m = alvos.frame_da_caixa(quat_eixo_z(30.0), t(0.0))
        ang = math.degrees(math.atan2(m[0, 1, 0].item(), m[0, 0, 0].item()))
        self.assertAlmostEqual(ang, 30.0, delta=0.01)

    def test_caixa_girada_50_graus_dá_eixo_x_a_menos_40(self):
        # Face mais perta do robô: 50° − 90° = −40°.
        m = alvos.frame_da_caixa(quat_eixo_z(50.0), t(0.0))
        ang = math.degrees(math.atan2(m[0, 1, 0].item(), m[0, 0, 0].item()))
        self.assertAlmostEqual(ang, -40.0, delta=0.01)


class TestInclinacaoDaCaixa(unittest.TestCase):

    CIMA_Z = torch.tensor([[0.0, 0.0, 1.0]], dtype=T)

    def _graus(self, quat, cima_b=None):
        cima_b = self.CIMA_Z if cima_b is None else torch.tensor([cima_b], dtype=T)
        return math.degrees(alvos.inclinacao_da_caixa(quat, cima_b).item())

    def test_tombo_da_face_de_cima_em_x(self):
        # T27: o cubo tombado 90° NÃO conta como nivelado (a conta antiga, `abs().max`, dava 0° para 90°); de cabeça para baixo dá 180°
        for graus in (0.0, 20.0, 90.0, 180.0):
            with self.subTest(graus=graus):
                self.assertAlmostEqual(self._graus(quat_eixo_x(graus)), graus, delta=1e-3)

    def test_face_de_cima_capturada_em_outro_eixo(self):
        # o x da caixa para cima (giro de −90° em y): com cima_b = x a inclinação é 0°; com cima_b = z, 90°
        a = math.radians(-90.0) / 2
        quat = torch.tensor([[math.cos(a), 0.0, math.sin(a), 0.0]], dtype=T)
        self.assertAlmostEqual(self._graus(quat, (1.0, 0.0, 0.0)), 0.0, delta=1e-3)
        self.assertAlmostEqual(self._graus(quat), 90.0, delta=1e-3)

    def test_rumo_nao_muda_e_a_convencao_do_quaternio_e_R_vezes_cima_b(self):
        # R = Rz(30°)·Rx(20°) (wxyz). Rz·(Rx·ey) = Rz·(0, cos20, sin20): o z do mundo é sin20, então cima_b = y dá 70°; com z dá 20°,
        # igual ao valor sem rumo. A convenção Rᵀ·cima_b daria outro número com rumo e tombo ≠ 0
        a, b = math.radians(30.0) / 2, math.radians(20.0) / 2
        qz, qx = (math.cos(a), 0.0, 0.0, math.sin(a)), (math.cos(b), math.sin(b), 0.0, 0.0)
        w = qz[0] * qx[0] - qz[1] * qx[1] - qz[2] * qx[2] - qz[3] * qx[3]
        x = qz[0] * qx[1] + qz[1] * qx[0] + qz[2] * qx[3] - qz[3] * qx[2]
        y = qz[0] * qx[2] - qz[1] * qx[3] + qz[2] * qx[0] + qz[3] * qx[1]
        z = qz[0] * qx[3] + qz[1] * qx[2] - qz[2] * qx[1] + qz[3] * qx[0]
        quat = torch.tensor([[w, x, y, z]], dtype=T)
        self.assertAlmostEqual(self._graus(quat), 20.0, delta=1e-3)
        self.assertAlmostEqual(self._graus(quat, (0.0, 1.0, 0.0)), 70.0, delta=1e-3)


class TestPalmasAlvoCaixa(unittest.TestCase):

    def test_P0_com_a_010(self):
        # S §8.2 e T11a: P0 = (−(a + p0_frente), ±(a + palma_face + folga_p1), palma_z_frac·a) = (−0,15; ±0,165; 0,05).
        out = alvos.palmas_alvo_caixa(torch.tensor([IDX["P0"]]), torch.tensor([0.10], dtype=T), K_AL, t(0.0))
        self.assertEqual(tuple(out.shape), (1, 2, 3))
        for p in out[0].tolist():
            self.assertAlmostEqual(p[0], -0.15, delta=1e-6)
            self.assertAlmostEqual(abs(p[1]), 0.165, delta=1e-6)
            self.assertAlmostEqual(p[2], 0.05, delta=1e-6)
        self.assertLess(out[0, 0, 1].item() * out[0, 1, 1].item(), 0.0)  # uma palma de cada lado

    def test_B1_com_a_010_se_afasta_com_o_apoio(self):
        # 03/12, T28: B1 = (0, ±(a + palma_face + s·afasta_b1), palma_z_frac·a): s = 0 (caixa no ar) as palmas na face,
        # (0; ±0,145; 0,05); s = 1 (a laje com o peso) afastadas de afasta_b1, (0; ±0,195; 0,05).
        for s, y in ((0.0, 0.145), (1.0, 0.195), (0.5, 0.17)):
            with self.subTest(s=s):
                out = alvos.palmas_alvo_caixa(torch.tensor([IDX["B1"]]), torch.tensor([0.10], dtype=T), K_AL, t(s))
                for p in out[0].tolist():
                    self.assertAlmostEqual(p[0], 0.0, delta=1e-6)
                    self.assertAlmostEqual(abs(p[1]), y, delta=1e-6)
                    self.assertAlmostEqual(p[2], 0.05, delta=1e-6)

    def test_P1_ao_lado_da_face_e_P2_encostado(self):
        # 18/11, T11a: P1 = (0; ±(a + palma_face + folga_p1); 0) = (0; ±0,165; 0), sem tocar; P2 = (0; ±(a + palma_face); 0)
        # = (0; ±0,145; 0), a almofada na face. Antes os dois tinham o mesmo ponto, a 0,035 da face. 03/12, T28: z = 0,5·a nos dois.
        for nome, y in (("P1", 0.165), ("P2", 0.145)):
            with self.subTest(alvo=nome):
                out = alvos.palmas_alvo_caixa(torch.tensor([IDX[nome]]), torch.tensor([0.10], dtype=T), K_AL, t(0.0))
                for p in out[0].tolist():
                    self.assertAlmostEqual(p[0], 0.0, delta=1e-6)
                    self.assertAlmostEqual(abs(p[1]), y, delta=1e-6)
                    self.assertAlmostEqual(p[2], 0.05, delta=1e-6)
        # a folga cabe na tolerância do P1: a política que vai direto ao contato (o ponto do P2) ainda fecha o P1
        self.assertLess(K_AL.folga_p1, K_AL.tol_palma)

    def test_palma_face_e_a_face_da_almofada_a_frente_do_punho(self):
        # 18/11, T11a: o alvo sai da geometria. `palma_face` = centro + meia espessura da almofada da palma, e esse valor
        # passa do raio da cápsula `*_wrist_collision` do g1.xml (0,035): com a mão plana, a almofada toca antes do punho.
        from g1_v3 import cena
        self.assertAlmostEqual(K_AL.palma_face, cena._PALM_DZ + cena._PAD_HALF[1], delta=1e-9)
        self.assertGreater(K_AL.palma_face, 0.035)
        # A mão plana contra um plano, no modelo que a cena monta (qpos0: punho reto): o alcance de cada peça ao longo da
        # normal da palma, medido do sítio. O plano toca primeiro a peça de maior alcance: a almofada, e não o punho.
        import mujoco
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec
        modelo = cena.add_pads_de_palma(get_spec(), ATIVO.cena).compile()
        dado = mujoco.MjData(modelo)
        mujoco.mj_forward(modelo, dado)
        nomes = {modelo.geom(g).name for g in range(modelo.ngeom)}
        for lado, sinal in (("left", -1.0), ("right", 1.0)):
            with self.subTest(mao=lado):
                self.assertNotIn(f"{lado}_hand_collision", nomes)  # a cápsula da mão do fabricante saiu
                pad, punho = modelo.geom(f"{lado}_palm_pad"), modelo.geom(f"{lado}_wrist_collision")
                sitio = dado.site(f"{lado}_palm").xpos
                normal = dado.geom_xmat[pad.id].reshape(3, 3)[:, 1] * sinal  # da palma para fora
                self.assertEqual(punho.type[0], mujoco.mjtGeom.mjGEOM_CAPSULE)
                eixo = dado.geom_xmat[punho.id].reshape(3, 3)[:, 2]  # a cápsula: raio size[0], meio comprimento size[1]
                alcance_pad = normal @ (dado.geom_xpos[pad.id] - sitio) + pad.size[1]
                alcance_punho = normal @ (dado.geom_xpos[punho.id] - sitio) + abs(normal @ eixo) * punho.size[1] + punho.size[0]
                self.assertAlmostEqual(alcance_pad, K_AL.palma_face, delta=1e-6)
                self.assertGreater(alcance_pad, alcance_punho + 0.005)  # margem acima de 5 mm sobre o punho

    def test_alvos_sem_uso_dao_zero_e_nao_nan(self):
        # §6.3: P3 e B3 não usam as palmas; devolvem 0, nunca NaN (§6.6).
        for nome in ("P3", "B3"):
            with self.subTest(alvo=nome):
                out = alvos.palmas_alvo_caixa(torch.tensor([IDX[nome]]), torch.tensor([0.10], dtype=T), K_AL, t(0.0))
                self.assertFalse(torch.isnan(out).any().item())
                self.assertEqual(out.abs().sum().item(), 0.0)


class TestCaixaAlvoW(unittest.TestCase):

    def test_P3_com_base_na_origem_e_rumo_zero(self):
        # S §8.2; 23/11, T14: P3 (o P4 antigo) com z = chão + z_transporte (0,90), e xy de caixa_transporte_b(a).
        ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)
        a = torch.tensor([0.10], dtype=T)
        zeros3 = torch.zeros(1, 3, dtype=T)
        zero1 = torch.zeros(1, dtype=T)
        out = alvos.caixa_alvo_w(torch.tensor([IDX["P3"]]), zeros3, zeros3, zeros3,
                                 zero1, zero1, a, ref, K_AL)
        self.assertAlmostEqual(out[0, 2].item(), 0.90, delta=1e-9)
        xy = ref.caixa_transporte_b(a)[0, :2]
        self.assertTrue(torch.allclose(out[0, :2], xy, atol=1e-6))

    def test_B1_e_a_soltura_sem_altura_a_mais(self):
        # 23/11, T14: o B1 (levar ao destino e apoiar) mira a soltura, sem o `b1_alto` do B1 antigo; a pega + `p3_alto` do P3
        # antigo também saiu (o P3 mira o ponto de transporte)
        ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)
        a = torch.tensor([0.10], dtype=T)
        zero1 = torch.zeros(1, dtype=T)
        soltura = torch.tensor([[0.5, 0.1, 0.3]], dtype=T)
        out = alvos.caixa_alvo_w(torch.tensor([IDX["B1"]]), torch.zeros(1, 3, dtype=T), soltura, torch.zeros(1, 3, dtype=T),
                                 zero1, zero1, a, ref, K_AL)
        self.assertTrue(torch.allclose(out, soltura, atol=1e-12))

    def test_alvos_sem_uso_dao_zero_e_nao_nan(self):
        # §6.3: P0, P1, P2 e B3 não usam a caixa-alvo; devolvem 0, nunca NaN.
        ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)
        a = torch.tensor([0.10], dtype=T)
        zeros3 = torch.zeros(1, 3, dtype=T)
        zero1 = torch.zeros(1, dtype=T)
        for nome in ("P0", "P1", "P2", "B3"):
            with self.subTest(alvo=nome):
                out = alvos.caixa_alvo_w(torch.tensor([IDX[nome]]), zeros3, zeros3, zeros3,
                                         zero1, zero1, a, ref, K_AL)
                self.assertFalse(torch.isnan(out).any().item())
                self.assertEqual(out.abs().sum().item(), 0.0)


def _tempos():
    # tempo de permanência de cada alvo, na ordem de ALVOS (§8.2); 0 onde o plano não dá tempo.
    return torch.tensor([0.0, 0.0, 0.0, K_AL.tempo_p3, K_AL.tempo_b1, K_AL.tempo_b3], dtype=T)


class TestAvanca(unittest.TestCase):

    def test_P3_avanca_no_passo_25_com_ok_sempre(self):
        # §8.2: tempo_p3 = 0,5 s; com passo de 0,02 s, são 25 passos. Antes do 25, fica em P3.
        idx = torch.tensor([IDX["P3"]])
        rel = torch.zeros(1, dtype=T)
        ok = torch.ones(1, dtype=torch.bool)
        for passo in range(1, 26):
            idx, rel, _ = alvos.avanca(idx, ok, rel, 0.02, _tempos())
            if passo < 25:
                self.assertEqual(idx.item(), IDX["P3"], f"avançou cedo no passo {passo}")
        self.assertEqual(idx.item(), IDX["B1"])

    def test_ok_falso_no_passo_10_zera_o_relogio(self):
        # Sem o reset, o avanço sairia no passo 25. Com o reset no 10, a contagem recomeça e o
        # avanço sai no passo 35 (25 passos ok depois do 10). Checa 25 (ainda não) e 35 (já).
        idx = torch.tensor([IDX["P3"]])
        rel = torch.zeros(1, dtype=T)
        for passo in range(1, 36):
            ok = torch.tensor([passo != 10])
            idx, rel, _ = alvos.avanca(idx, ok, rel, 0.02, _tempos())
            if passo == 25:
                self.assertEqual(idx.item(), IDX["P3"], "o relógio não zerou no passo 10")
        self.assertEqual(idx.item(), IDX["B1"])

    def test_P2_avanca_no_mesmo_passo(self):
        # §6.3 e B0: P2 tem tempo 0 e avança no primeiro passo com ok.
        idx = torch.tensor([IDX["P2"]])
        rel = torch.zeros(1, dtype=T)
        idx, _, _ = alvos.avanca(idx, torch.ones(1, dtype=torch.bool), rel, 0.02, _tempos())
        self.assertEqual(idx.item(), IDX["P3"])

    def test_depois_do_B3_o_indice_vira_menos_1(self):
        # 23/11, T14: o B3 (ficar de pé) é a última etapa; o avanço depois dele dá −1 (nenhum), e não o índice 6
        idx = torch.tensor([IDX["B3"]])
        idx, _, avancou = alvos.avanca(idx, torch.ones(1, dtype=torch.bool), torch.zeros(1, dtype=T), 0.02,
                                       torch.zeros(6, dtype=T))
        self.assertTrue(avancou.item())
        self.assertEqual(idx.item(), -1)


class TestDetectaFim(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)

    def _entradas(self, vel_juntas):
        ref = self.ref
        pelve = torch.tensor([ref.pelve_de_pe], dtype=T)
        tronco = torch.zeros(1, dtype=T)  # desvio do tronco da vertical (rad); 0 na pose de pé
        palmas = ref.palmas_de_pe_b.unsqueeze(0).to(T)
        ref_pelve = torch.tensor([ref.pelve_de_pe], dtype=T)
        ref_palmas = ref.palmas_de_pe_b.unsqueeze(0).to(T)
        juntas = torch.full((1, 29), vel_juntas, dtype=T)
        return pelve, tronco, palmas, juntas, ref_pelve, ref_palmas

    def _roda(self, vel_juntas, passos):
        pelve, tronco, palmas, juntas, ref_pelve, ref_palmas = self._entradas(vel_juntas)
        rel = torch.zeros(1, dtype=T)
        avisos = []
        for _ in range(passos):
            aviso, rel = alvos.detecta_fim(pelve, tronco, palmas, juntas, ref_pelve, ref_palmas,
                                           rel, 0.02, K_DET)
            avisos.append(bool(aviso.reshape(-1)[0].item()))
        return avisos

    def test_juntas_com_0_1_avisa_no_passo_25(self):
        # I §4.2: estável por 0,5 s com |q̇| médio 0,1 < 0,2 → 25 passos de 0,02 s.
        avisos = self._roda(0.1, 26)
        self.assertFalse(avisos[23], "avisou antes de 0,5 s")
        self.assertTrue(avisos[24], "não avisou no passo 25")

    def test_juntas_com_0_3_nunca_avisa(self):
        # |q̇| médio 0,3 > 0,2 (juntas_paradas): não está parado, nunca avisa.
        self.assertFalse(any(self._roda(0.3, 100)))


class TestBaseParaMundo(unittest.TestCase):
    # F9 R3: núcleo único base → mundo (base + R(rumo)·p), no lugar das cópias de eventos, caixa_alvo_w e driver.

    def test_rumo_90_leva_x_a_y_somado_a_base(self):
        p = torch.tensor([[1.0, 0.0]], dtype=T)
        out = alvos.base_para_mundo(torch.zeros(1, 2, dtype=T), t(math.pi / 2), p)
        self.assertTrue(torch.allclose(out, torch.tensor([[0.0, 1.0]], dtype=T), atol=1e-12))
        out = alvos.base_para_mundo(torch.tensor([[2.0, 3.0]], dtype=T), t(math.pi / 2), p)
        self.assertTrue(torch.allclose(out, torch.tensor([[2.0, 4.0]], dtype=T), atol=1e-12))

    def test_caixa_alvo_p3_com_rumo_90_usa_o_mesmo_nucleo(self):
        # Guarda de regressão da troca na conta inline de caixa_alvo_w: P3 com rumo 90° e base (1, 2).
        ref = alvos.Referencias(str(caminho(ATIVO.contrato.referencias)), DEV)
        a = torch.tensor([0.10], dtype=T)
        base = torch.tensor([[1.0, 2.0, 0.0]], dtype=T)
        out = alvos.caixa_alvo_w(torch.tensor([IDX["P3"]]), torch.zeros(1, 3, dtype=T), torch.zeros(1, 3, dtype=T),
                                 base, t(math.pi / 2), torch.zeros(1, dtype=T), a, ref, K_AL)
        tb = ref.caixa_transporte_b(a)[0]
        esperado = alvos.base_para_mundo(base[:, :2], t(math.pi / 2), tb[None, :2])
        self.assertTrue(torch.allclose(out[:, :2], esperado, atol=1e-9))


if __name__ == "__main__":
    unittest.main()
